"""Real-data path, CPU only, no network: env/prepare_data.py shard writer (fake tokenizer) and train/data.py
MemmapTokens / --data fineweb on a tiny synthetic .bin.

- shards: dataset order, val first then train, whole documents, EOT after each, uint16 little-endian round trip,
  .tmp files renamed, meta.json counts == file sizes; a second run with the same params is skipped, other params redo
- worker pool (ordered imap) gives the same bytes as in-process
- MemmapTokens: shapes/dtype, y is x shifted by one, every row equals the file at some start, last window reachable,
  returned tensors are not overwritten by later next() calls (CPU), too-short file and dtype mismatch raise
- make_data("fineweb") resolves $PAIA_DATA_DIR/fineweb_edu_gpt2/train.bin and directory --data-path
- vocab_touch: uniform synthetic matches 1-(1-1/V)^N
"""
import argparse
import json
import os

import numpy as np
import pytest
import torch

from env import prepare_data as pd
from train.data import MemmapTokens, make_data


def fake_encode(text):
    """Deterministic stand-in for tiktoken: one token per word (id = word length * 100 + first char)."""
    return [(len(w) * 100 + ord(w[0])) % pd.GPT2_VOCAB for w in text.split()] + [pd.EOT]


DOCS = [" ".join(f"w{i}x{j}" for j in range(3 + i % 5)) for i in range(40)]


def _args(out, val=10, train=60):
    return argparse.Namespace(out=str(out), source="fake/src", config="cfg", train_tokens=train, val_tokens=val,
                              workers=0)


def _expected(val, train):
    ids = [fake_encode(d) for d in DOCS]
    v, t, i = [], [], 0
    while len(v) < val:
        v += ids[i]; i += 1
    while len(t) < train:
        t += ids[i]; i += 1
    return v, t, i


def test_write_shards_order_split_and_meta(tmp_path):
    meta = pd.prepare(_args(tmp_path), texts=iter(DOCS), encode=fake_encode)
    v, t, ndocs = _expected(10, 60)
    got_v = np.fromfile(tmp_path / "val.bin", dtype="<u2")
    got_t = np.fromfile(tmp_path / "train.bin", dtype="<u2")
    assert got_v.tolist() == v and got_t.tolist() == t
    assert got_v[-1] == pd.EOT and got_t[-1] == pd.EOT
    assert meta["splits"]["val"]["tokens"] == len(v) and meta["splits"]["train"]["tokens"] == len(t)
    assert meta["docs"] == ndocs
    assert not [p for p in os.listdir(tmp_path) if p.endswith(".tmp")]
    m = json.load(open(tmp_path / "meta.json"))
    assert m["params"]["dtype"] == "uint16" and m["tokenizer"] == "tiktoken gpt2"


def test_second_run_skips_and_param_change_redoes(tmp_path):
    pd.prepare(_args(tmp_path), texts=iter(DOCS), encode=fake_encode)

    def boom():
        raise AssertionError("source read although outputs are complete")
        yield  # pragma: no cover

    pd.prepare(_args(tmp_path), texts=boom(), encode=fake_encode)  # skipped
    meta = pd.prepare(_args(tmp_path, train=30), texts=iter(DOCS), encode=fake_encode)
    assert meta["params"]["train_tokens_target"] == 30
    assert os.path.getsize(tmp_path / "train.bin") == 2 * meta["splits"]["train"]["tokens"]


def test_source_too_short_raises(tmp_path):
    with pytest.raises(RuntimeError, match="ran out"):
        pd.write_shards(iter(DOCS[:3]), str(tmp_path), 10, 10_000, encode=fake_encode)


def test_pool_matches_inprocess(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    pd.write_shards(iter(DOCS), str(a), 10, 60, encode=fake_encode, workers=0)
    pd.write_shards(iter(DOCS), str(b), 10, 60, encode=fake_encode, workers=3, chunksize=2)
    for s in ("val", "train"):
        assert (a / f"{s}.bin.tmp").read_bytes() == (b / f"{s}.bin.tmp").read_bytes()


def _bin(path, n=5000):
    tok = (np.arange(n) * 7919 % 50257).astype("<u2")
    tok.tofile(path)
    return tok


def test_memmap_windows(tmp_path):
    tok = _bin(tmp_path / "train.bin")
    d = MemmapTokens(str(tmp_path / "train.bin"), batch=6, seq=32, device="cpu", seed=3)
    first = d.next()
    keep = [t.clone() for t in first]
    index = {int(v): i for i, v in enumerate(tok.tolist())}  # values are distinct for n < 50257
    for _ in range(4):
        x, y = d.next()
        assert x.shape == (6, 32) and y.shape == (6, 32) and x.dtype == torch.int64
        assert torch.equal(x[:, 1:], y[:, :-1])
        for r in range(6):
            s = index[int(x[r, 0])]
            assert x[r].tolist() == tok[s:s + 32].tolist() and y[r].tolist() == tok[s + 1:s + 33].tolist()
    assert torch.equal(first[0], keep[0]) and torch.equal(first[1], keep[1])  # no aliasing of staging buffers


def test_memmap_last_window_reachable_and_short_file(tmp_path):
    tok = _bin(tmp_path / "train.bin", n=9)
    d = MemmapTokens(str(tmp_path / "train.bin"), batch=64, seq=8, device="cpu")  # exactly one window
    x, y = d.next()
    assert (x == torch.from_numpy(tok[:8].astype(np.int64))).all() and int(y[0, -1]) == int(tok[8])
    with pytest.raises(ValueError, match="need"):
        MemmapTokens(str(tmp_path / "train.bin"), batch=1, seq=9, device="cpu")


def test_meta_checks(tmp_path):
    _bin(tmp_path / "train.bin")
    (tmp_path / "meta.json").write_text(json.dumps({"params": {"dtype": "uint32"}}))
    with pytest.raises(ValueError, match="uint16"):
        MemmapTokens(str(tmp_path), batch=1, seq=8, device="cpu")
    (tmp_path / "meta.json").write_text(json.dumps({"params": {"dtype": "uint16"}, "vocab_size": 50257}))
    with pytest.raises(ValueError, match="vocab"):
        make_data("memmap", 1, 8, 256, "cpu", path=str(tmp_path / "train.bin"))
    assert make_data("memmap", 1, 8, 50304, "cpu", path=str(tmp_path)).meta["vocab_size"] == 50257


def test_fineweb_source_resolution(tmp_path, monkeypatch):
    sub = tmp_path / "fineweb_edu_gpt2"
    sub.mkdir()
    _bin(sub / "train.bin")
    monkeypatch.setenv("PAIA_DATA_DIR", str(tmp_path))
    d = make_data("fineweb", 2, 16, 50304, "cpu")
    assert d.path == str(sub / "train.bin") and d.next()[0].shape == (2, 16)
    assert make_data("fineweb", 2, 16, 50304, "cpu", path=str(sub)).path == str(sub / "train.bin")


def test_vocab_touch_uniform_prediction(tmp_path):
    _bin(tmp_path / "train.bin", n=40_000)
    t = pd.vocab_touch(str(tmp_path / "train.bin"), batches=3)
    assert abs(t["uniform_predicted"] - 0.479) < 0.002
    assert abs(t["uniform"]["median"] - t["uniform_predicted"]) < 0.01
    assert 0 < t["real"]["median"] <= 32768 / 50304 + 1e-9
    assert t["zipf_s1.1"]["median"] < t["uniform"]["median"]
