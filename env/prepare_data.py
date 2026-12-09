"""Real text for the GPT harness: a GPT-2-tokenized slice of FineWeb-Edu as flat uint16 shards (nanoGPT .bin layout),
read by train/data.py MemmapTokens (`train.py --data fineweb`).

    python env/prepare_data.py --out ~/paia_data/fineweb_edu_gpt2 --workers 7          # download + tokenize
    python env/prepare_data.py --out ~/paia_data/fineweb_edu_gpt2 --touch-only          # vocab-touch stat only

Layout of --out: val.bin, train.bin (little-endian uint16 token ids, documents concatenated, EOT=50256 after each
document), meta.json (source, config, docs, tokens, tokenizer, date, script commit, provenance).

Reproducible split: the stream is read in dataset order (HF streaming, fixed config); the first documents up to
--val-tokens go to val.bin, the following ones up to --train-tokens to train.bin (whole documents, so the counts
overshoot by < 1 doc). Tokenization is spread over --workers processes with an ordered imap, so the output does not
depend on the worker count.

Idempotent: outputs are written as *.tmp and renamed; meta.json is written last. If meta.json exists with the same
parameters and the .bin sizes match its token counts, the download is skipped.

Vocab-touch stat (embedding-gradient sparsity): fraction of the 50304 padded vocabulary rows touched
by the inputs of one global batch = 4 ranks x micro-batch 8 x seq 1024 = 32768 tokens, random windows as
MemmapTokens draws them. Real data vs uniform synthetic (predicted 1-(1-1/V)^N = 0.479) vs Zipf synthetic.
"""
import argparse
import datetime
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from env.meta import collect_meta, synced_commit  # noqa: E402

EOT = 50256          # GPT-2 <|endoftext|>
GPT2_VOCAB = 50257
PADDED_VOCAB = 50304  # train/model.py vocab_size
FORMAT = "flat uint16 little-endian token ids, EOT 50256 appended after every document (nanoGPT .bin)"

_ENC = None


def _gpt2_encode(text):
    """Worker-side tokenizer (tiktoken gpt2). encode_ordinary: a literal '<|endoftext|>' in the text is plain text."""
    global _ENC
    if _ENC is None:
        import tiktoken
        _ENC = tiktoken.get_encoding("gpt2")
    ids = _ENC.encode_ordinary(text)
    ids.append(EOT)
    return np.array(ids, dtype=np.int32)  # compact pickle back to the parent (range-checked there)


def fineweb_texts(name, config, split="train"):
    """Document texts in dataset order (HF streaming; nothing is cached to disk besides small hub metadata)."""
    from datasets import load_dataset
    ds = load_dataset(name, name=config, split=split, streaming=True)
    for row in ds:
        yield row["text"]


def write_shards(texts, out, val_tokens, train_tokens, encode=_gpt2_encode, workers=0, chunksize=64, log_every=20e6):
    """Tokenize `texts` in order into out/val.bin.tmp then out/train.bin.tmp. Returns per-split {docs, tokens}.
    workers=0 tokenizes in-process (tests); otherwise an ordered multiprocessing imap."""
    os.makedirs(out, exist_ok=True)
    splits = [("val", val_tokens), ("train", train_tokens)]
    stats = {s: {"docs": 0, "tokens": 0} for s, _ in splits}
    pool = None
    if workers > 0:
        import multiprocessing as mp
        # spawn, not fork: by now the HF client may have started threads (fork of a threaded process can deadlock)
        pool = mp.get_context("spawn").Pool(workers)
        it = pool.imap(encode, texts, chunksize=chunksize)
    else:
        it = map(encode, texts)
    t0, next_log = time.time(), log_every
    si = 0
    f = open(os.path.join(out, f"{splits[0][0]}.bin.tmp"), "wb")
    try:
        for ids in it:
            arr = np.asarray(ids, dtype=np.int64)
            if arr.size and (arr.min() < 0 or arr.max() >= GPT2_VOCAB):
                raise ValueError(f"token id out of range [0, {GPT2_VOCAB}): {arr.min()}..{arr.max()}")
            name, target = splits[si]
            f.write(arr.astype("<u2").tobytes())
            stats[name]["docs"] += 1
            stats[name]["tokens"] += int(arr.size)
            total = sum(s["tokens"] for s in stats.values())
            if total >= next_log:
                dt = time.time() - t0
                print(f"[prep] {total / 1e6:.0f}M tokens, {total / dt / 1e6:.2f} M tok/s, {dt:.0f} s", flush=True)
                next_log += log_every
            if stats[name]["tokens"] >= target:
                f.close()
                si += 1
                if si == len(splits):
                    break
                f = open(os.path.join(out, f"{splits[si][0]}.bin.tmp"), "wb")
        else:
            raise RuntimeError(f"source ran out: {stats} < targets {dict(splits)}")
    finally:
        if not f.closed:
            f.close()
        if pool is not None:
            pool.terminate()
            pool.join()
    return stats


def params(args):
    """What must match for an existing output to be reused."""
    return {"source": args.source, "config": args.config, "split": "train", "val_tokens_target": args.val_tokens,
            "train_tokens_target": args.train_tokens, "tokenizer": "tiktoken gpt2 (encode_ordinary)", "eot": EOT,
            "dtype": "uint16", "format": FORMAT}


def existing_ok(out, want):
    p = os.path.join(out, "meta.json")
    if not os.path.exists(p):
        return False
    with open(p) as fh:
        m = json.load(fh)
    if m.get("params") != want:
        print(f"[prep] {p} has different params: {m.get('params')} != {want}")
        return False
    for s in ("train", "val"):
        b = os.path.join(out, f"{s}.bin")
        if not os.path.exists(b) or os.path.getsize(b) != 2 * m["splits"][s]["tokens"]:
            print(f"[prep] {b} missing or size != 2 x {m['splits'][s]['tokens']}")
            return False
    return True


def prepare(args, texts=None, encode=_gpt2_encode):
    want = params(args)
    if existing_ok(args.out, want):
        print(f"[prep] {args.out} already complete with matching meta.json: skipping download")
        return json.load(open(os.path.join(args.out, "meta.json")))
    t0 = time.time()
    src = {}
    if texts is None:
        import datasets
        src = {"datasets_version": datasets.__version__}
        try:  # dataset revision (stream order is only fixed for a fixed revision)
            from huggingface_hub import HfApi
            src["dataset_revision"] = HfApi().dataset_info(args.source).sha
        except Exception as e:  # provenance must not kill the job
            src["dataset_revision"] = f"unknown ({type(e).__name__})"
        texts = fineweb_texts(args.source, args.config)
    stats = write_shards(texts, args.out, args.val_tokens, args.train_tokens, encode=encode, workers=args.workers)
    for s in ("val", "train"):
        os.replace(os.path.join(args.out, f"{s}.bin.tmp"), os.path.join(args.out, f"{s}.bin"))
    meta = {"params": want, "source": args.source, "config": args.config, "splits": stats,
            "docs": sum(s["docs"] for s in stats.values()), "tokens": sum(s["tokens"] for s in stats.values()),
            "tokenizer": "tiktoken gpt2", "vocab_size": GPT2_VOCAB, "date": datetime.date.today().isoformat(),
            "script": "env/prepare_data.py", "script_commit": synced_commit(), "seconds": round(time.time() - t0, 1),
            "split_rule": "dataset order; first docs up to val_tokens_target -> val.bin, next up to "
                          "train_tokens_target -> train.bin (whole docs)", **src, "provenance": collect_meta()}
    tmp = os.path.join(args.out, "meta.json.tmp")
    with open(tmp, "w", newline="\n") as fh:
        json.dump(meta, fh, indent=1)
    os.replace(tmp, os.path.join(args.out, "meta.json"))
    print(f"[prep] wrote {args.out}: val {stats['val']}, train {stats['train']} in {meta['seconds']} s")
    return meta


def touch_fraction(tokens, vocab=PADDED_VOCAB):
    return np.unique(tokens).size / vocab


def vocab_touch(train_bin, ranks=4, micro=8, seq=1024, batches=50, seed=0, vocab=PADDED_VOCAB):
    """Fraction of `vocab` embedding rows touched by the inputs of one global batch (ranks x micro x seq tokens),
    real windows (drawn like MemmapTokens) vs uniform and Zipf synthetic (drawn like SyntheticTokens)."""
    data = np.memmap(train_bin, dtype=np.uint16, mode="r")
    rng = np.random.default_rng(seed)
    n = ranks * micro * seq

    def stats(xs):
        xs = np.asarray(xs)
        return {"median": float(np.median(xs)), "min": float(xs.min()), "max": float(xs.max()), "batches": len(xs)}

    real = []
    for _ in range(batches):
        starts = rng.integers(0, len(data) - seq, ranks * micro)
        real.append(touch_fraction(np.concatenate([data[s:s + seq] for s in starts]), vocab))
    uni = [touch_fraction(rng.integers(0, vocab, n), vocab) for _ in range(batches)]
    p = 1.0 / np.arange(1, vocab + 1, dtype=np.float64) ** 1.1  # SyntheticTokens zipf_s=1.1
    p /= p.sum()
    zipf = [touch_fraction(rng.choice(vocab, n, p=p), vocab) for _ in range(batches)]
    whole = np.zeros(vocab, dtype=np.int64)
    for i in range(0, len(data), 1 << 26):
        whole += np.bincount(data[i:i + (1 << 26)], minlength=vocab)[:vocab]
    return {"batch": f"{ranks} ranks x micro-batch {micro} x seq {seq} = {n} input tokens", "vocab": vocab,
            "uniform_predicted": 1 - (1 - 1 / vocab) ** n, "real": stats(real), "uniform": stats(uni),
            "zipf_s1.1": stats(zipf), "train_tokens": int(len(data)),
            "vocab_rows_ever_seen_in_train": int((whole > 0).sum()),
            "note": "input-side (wte gather) rows only; the tied lm_head gradient is dense regardless"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a = p.add_argument
    a("--out", default=os.path.expanduser("~/paia_data/fineweb_edu_gpt2"))
    a("--source", default="HuggingFaceFW/fineweb-edu")
    a("--config", default="sample-10BT")
    a("--train-tokens", type=int, default=200_000_000)
    a("--val-tokens", type=int, default=5_000_000)
    a("--workers", type=int, default=max(1, (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
                                             else os.cpu_count() or 2) - 1))
    a("--touch-only", action="store_true", help="skip preparation, only compute the vocab-touch stat")
    a("--touch-batches", type=int, default=50)
    a("--touch-out", default=None, help="write the vocab-touch stat JSON here (e.g. $SCR/vocab_touch.json)")
    args = p.parse_args(argv)
    if not args.touch_only:
        prepare(args)
    t = vocab_touch(os.path.join(args.out, "train.bin"), batches=args.touch_batches)
    print(f"[touch] {t['batch']}, vocab {t['vocab']}: rows touched per batch (median [min, max] over {t['real']['batches']})")
    for k in ("real", "uniform", "zipf_s1.1"):
        s = t[k]
        print(f"[touch]   {k:10s} {s['median']:.3f} [{s['min']:.3f}, {s['max']:.3f}]")
    print(f"[touch]   uniform predicted 1-(1-1/V)^N = {t['uniform_predicted']:.3f}; "
          f"rows ever seen in train.bin: {t['vocab_rows_ever_seen_in_train']}")
    if args.touch_out:
        mp = os.path.join(args.out, "meta.json")
        dm = json.load(open(mp)) if os.path.exists(mp) else None
        with open(args.touch_out, "w", newline="\n") as fh:
            json.dump({"meta": collect_meta(), "dataset_meta": {k: v for k, v in (dm or {}).items()
                                                                  if k != "provenance"}, "vocab_touch": t}, fh, indent=1)


if __name__ == "__main__":
    main()
