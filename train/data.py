"""Token batches for the training harness. Both sources hand out (x, y) already on the GPU.

    data = make_data("synthetic", batch=8, seq=1024, vocab=50304, device=dev, seed=1234 + rank)
    x, y = data.next()        # int64 (B, T) each, on `device`

SyntheticTokens: tokens are generated once on the HOST from a fixed seed (uniform over the vocabulary, or Zipf-like
with --dist zipf), kept in a small pool of pinned buffers, and copied host->device with non_blocking=True on every
step. So each step does the same PCIe H2D a real loader does (B*(T+1)*8 bytes per rank). Results using it must say
"synthetic tokens". The pool is never written after creation, so in-flight async copies cannot race with the host.

MemmapTokens: a flat uint16 token file (nanoGPT .bin shard, as written by env/prepare_data.py), random windows per
step, staged through two pinned buffers (an event guards each buffer before the host overwrites it). Same interface.
`--data fineweb` = MemmapTokens on $PAIA_DATA_DIR/fineweb_edu_gpt2/train.bin (default ~/paia_data); --data-path may
point to a .bin file or to a directory holding train.bin.
"""
import json
import os

import numpy as np
import torch

FINEWEB_SUBDIR = "fineweb_edu_gpt2"


class SyntheticTokens:
    def __init__(self, batch, seq, vocab, device, seed=1234, dist="uniform", pool=4, zipf_s=1.1):
        g = torch.Generator().manual_seed(seed)
        n = batch * (seq + 1)
        pin = torch.device(device).type == "cuda"
        self.device, self.batch, self.seq, self.dist = device, batch, seq, dist
        self.pool = []
        if dist == "zipf":
            # p(rank k) ~ 1/(k+1)^s over a random permutation of the vocabulary (frequent tokens not just ids 0..k)
            p = 1.0 / torch.arange(1, vocab + 1, dtype=torch.float64) ** zipf_s
            perm = torch.randperm(vocab, generator=g)
        for _ in range(pool):
            if dist == "uniform":
                t = torch.randint(0, vocab, (n,), generator=g, dtype=torch.int64)
            elif dist == "zipf":
                t = perm[torch.multinomial(p, n, replacement=True, generator=g)]
            else:
                raise ValueError(f"unknown token distribution {dist!r} (uniform|zipf)")
            t = t.view(batch, seq + 1)
            self.pool.append(t.pin_memory() if pin else t)
        self.i = 0

    def next(self):
        host = self.pool[self.i % len(self.pool)]
        self.i += 1
        dev = host.to(self.device, non_blocking=True)  # PCIe H2D on the current stream, like a real loader
        return dev[:, :-1], dev[:, 1:]


def dataset_meta(path):
    """meta.json written next to the .bin by env/prepare_data.py (None if absent)."""
    p = os.path.join(os.path.dirname(os.path.abspath(path)), "meta.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


class MemmapTokens:
    def __init__(self, path, batch, seq, device, seed=1234, vocab=None):
        if os.path.isdir(path):
            path = os.path.join(path, "train.bin")
        self.path = path
        self.meta = dataset_meta(path)
        if self.meta is not None:
            dt = self.meta.get("params", {}).get("dtype", "uint16")
            if dt != "uint16":
                raise ValueError(f"{path}: meta.json says dtype {dt}, reader expects uint16")
            if vocab is not None and self.meta.get("vocab_size", 0) > vocab:
                raise ValueError(f"{path}: tokenizer vocab {self.meta['vocab_size']} > model vocab {vocab}")
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        if len(self.data) < seq + 1:
            raise ValueError(f"{path}: {len(self.data)} tokens, need >= {seq + 1}")
        self.device, self.batch, self.seq = device, batch, seq
        self.rng = np.random.default_rng(seed)
        self.cuda = torch.device(device).type == "cuda"
        self.bufs = [torch.empty(batch, seq + 1, dtype=torch.int64, pin_memory=self.cuda) for _ in range(2)]
        self.events = [None, None]
        self.i = 0

    def next(self):
        k = self.i % 2
        self.i += 1
        if self.events[k] is not None:
            self.events[k].synchronize()  # the H2D that last read this buffer has finished
        # a window is seq+1 tokens; valid starts are 0 .. len-seq-1 inclusive
        starts = self.rng.integers(0, len(self.data) - self.seq, self.batch)
        win = np.stack([self.data[s:s + self.seq + 1] for s in starts]).astype(np.int64)
        self.bufs[k].copy_(torch.from_numpy(win))
        if self.cuda:
            dev = self.bufs[k].to(self.device, non_blocking=True)
            self.events[k] = torch.cuda.Event()
            self.events[k].record()
        else:
            dev = self.bufs[k].clone()  # .to("cpu") would alias the staging buffer, overwritten two calls later
        return dev[:, :-1], dev[:, 1:]


def fineweb_path(path=None):
    if path:
        return path
    root = os.environ.get("PAIA_DATA_DIR", os.path.expanduser("~/paia_data"))
    return os.path.join(root, FINEWEB_SUBDIR, "train.bin")


def make_data(source, batch, seq, vocab, device, seed=1234, dist="uniform", path=None):
    if source == "synthetic":
        return SyntheticTokens(batch, seq, vocab, device, seed=seed, dist=dist)
    if source == "memmap":
        if not path:
            raise ValueError("--data memmap needs --data-path <tokens.bin>")
        return MemmapTokens(path, batch, seq, device, seed=seed, vocab=vocab)
    if source == "fineweb":
        return MemmapTokens(fineweb_path(path), batch, seq, device, seed=seed, vocab=vocab)
    raise ValueError(f"unknown data source {source!r} (synthetic|memmap|fineweb)")
