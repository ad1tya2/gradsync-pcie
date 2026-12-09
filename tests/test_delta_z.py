"""train/delta_z.py (dz): 4 gloo CPU ranks, tiny GPT, fp32 compute (replicas fp32, deltas still int8/fp16 on the
wire); plus a 1-rank NCCL fp16 smoke test of the stream/event path on the local GPU.

- replicas bitwise identical across ranks (bits 8, 16)
- bits=off follows single-process AdamW (train.make_optimizer) on the averaged gradient
- bits=8: per step max|master - replica| <= max|delta|/127 per group, no growth over 50 steps; loss close to bits=off
- bytes: int8 payload = (1/2 + 1/64) x fp16; train.run --strategy dz writes a sane JSON
- grad accumulation: K micro-steps of b == one of K*b (off: tight, 8: loose); inf in a non-last micro-step skips the
  step on every rank and the next step starts clean; defer + accumulation raises
- activation checkpointing on == off, bitwise (bits off)
"""
import json
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from train import delta_z
from train.model import CONFIGS, GPT, GPTConfig
from train.train import make_optimizer, parse_args, run

WORLD, B, LR = 4, 2, 6e-4
CFG = CONFIGS["tiny"]


def _port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _batch(step):
    g = torch.Generator().manual_seed(100 + step)
    t = torch.randint(0, CFG.vocab_size, (WORLD * B, CFG.block_size + 1), generator=g)
    return t[:, :-1], t[:, 1:]


def _worker(rank, port, out_dir, bits, steps, pipeline=True, coalesce=1, tag=""):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD)
    torch.manual_seed(0)
    model = GPT(CFG)
    st = delta_z.wrap(model, bits=bits, block=128, track=1, coalesce=coalesce, check=1)
    opt = st.optimizer(LR, "foreach", pipeline=pipeline)
    losses = []
    for i in range(steps):
        x, y = _batch(i)
        loss = model(x[rank * B:(rank + 1) * B], y[rank * B:(rank + 1) * B])[1]
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        lt = loss.detach().clone()
        dist.all_reduce(lt)
        losses.append(lt.item() / WORLD)
    torch.save({"reps": [g.rep.clone() for g in st.groups], "stats": st.stats, "losses": losses,
                "params": {n: p.detach().clone() for n, p in model.named_parameters()}, "report": st.report(),
                "mismatches": st.mismatches},
               os.path.join(out_dir, f"{bits}{tag}_rank{rank}.pt"))
    dist.destroy_process_group()


def _spawn(tmp_path, bits, steps, pipeline=True, coalesce=1):
    tag = f"_p{int(pipeline)}_c{coalesce}"
    mp.spawn(_worker, args=(_port(), str(tmp_path), bits, steps, pipeline, coalesce, tag), nprocs=WORLD, join=True)
    return [torch.load(tmp_path / f"{bits}{tag}_rank{r}.pt") for r in range(WORLD)]


@pytest.mark.parametrize("bits", ["8", "4", "16", "off"])
def test_pipelined_and_coalesced_bit_exact(tmp_path, bits):
    """Per-group pipelined AdamW (coalesce 1, 2, 3 = all of root, h.0, h.1) == one-shot AdamW + broadcast, bitwise."""
    ref = _spawn(tmp_path, bits, 4, pipeline=False)
    for c in (1, 2, 3):
        got = _spawn(tmp_path, bits, 4, pipeline=True, coalesce=c)
        for r in range(WORLD):
            assert all(torch.equal(a, b) for a, b in zip(ref[r]["reps"], got[r]["reps"])), (c, r)
            assert all(torch.equal(ref[r]["params"][n], p) for n, p in got[r]["params"].items()), (c, r)
            assert ref[r]["losses"] == got[r]["losses"]


def _reference(steps):
    torch.manual_seed(0)
    model = GPT(CFG)
    opt, _ = make_optimizer(model, LR, torch.device("cpu"), "foreach")
    losses = []
    for i in range(steps):
        loss = model(*_batch(i))[1]  # mean over all WORLD*B sequences == mean of the per-rank means
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
    return {n: p.detach() for n, p in model.named_parameters()}, losses


@pytest.mark.parametrize("bits", ["8", "4", "16"])
def test_replicas_bitwise_identical(tmp_path, bits):
    outs = _spawn(tmp_path, bits, 6)
    for r in range(1, WORLD):
        for a, b in zip(outs[0]["reps"], outs[r]["reps"]):
            assert torch.equal(a, b), f"rank {r} replica differs"
    assert all(o["mismatches"] == 0 for o in outs)  # PAIA_DZ_CHECK path agrees


def test_off_matches_single_process_adamw(tmp_path):
    outs = _spawn(tmp_path, "off", 5)
    ref, ref_losses = _reference(5)
    torch.testing.assert_close(outs[0]["losses"], ref_losses, rtol=1e-5, atol=1e-6)
    got = outs[0]["params"]
    assert set(got) == set(ref)
    num = sum((got[n].double() - p.double()).pow(2).sum() for n, p in ref.items())
    den = sum(p.double().pow(2).sum() for p in ref.values())
    # whole-model norm: AdamW turns summation noise on ~zero gradients (attention key bias) into +-lr steps
    print(f"[dz] off vs reference AdamW: relative param error {(num / den).sqrt().item():.2e}")
    assert (num / den).sqrt().item() < 1e-5


@pytest.mark.parametrize("bits,qmax,tol", [("8", 127, 1e-3), ("4", 7, 1e-3)])
def test_quantized_error_feedback_bounded(tmp_path, bits, qmax, tol):
    outs = _spawn(tmp_path, bits, 50)
    off = _spawn(tmp_path, "off", 50)
    for o in outs:  # each rank checks its own shards
        assert len(o["stats"]) == 50
        errs = []
        for step in o["stats"]:
            for name, dmax, err in step:  # rounding error <= s/2 = block absmax / (2 qmax) <= dmax / (2 qmax)
                assert err <= dmax / (2 * qmax) * (1 + 1e-5) + 1e-7, (name, dmax, err)
            errs.append(max(e for _, _, e in step))
        assert max(errs[-10:]) <= 2 * max(errs[:10]), errs  # residual is fed back, not accumulated
    diff = max(abs(a - b) for a, b in zip(outs[0]["losses"], off[0]["losses"]))
    print(f"[dz] int{bits} vs off: max loss diff {diff:.2e}, max err first/last 10 steps {max(errs[:10]):.2e} "
          f"{max(errs[-10:]):.2e}")
    assert diff < tol, diff  # random tokens: loss stays ~ln(256), only the two trajectories are compared


def test_quantize_roundtrip_and_bytes():
    d = torch.randn(4 * 1024) * 1e-3
    d[:128] = 0  # all-zero block: scale 0 must not give NaN
    buf = delta_z.quantize(d, torch.zeros_like(d), 128)
    assert buf.dtype == torch.uint8 and buf.numel() == d.numel() + d.numel() // 128 * 4
    back = delta_z.dequantize(buf.view(1, -1), d.numel(), 128)
    assert torch.isfinite(back).all() and (back[:128] == 0).all()
    amax = d.view(-1, 128).abs().amax(1, keepdim=True)
    assert ((back - d).view(-1, 128).abs() <= amax / 254 * (1 + 1e-5)).all()


def test_quantize4_roundtrip_bytes_and_layout():
    d = torch.randn(4 * 1024) * 1e-3
    d[:128] = 0  # all-zero block: scale 0 must not give NaN
    d[128:256] = torch.linspace(-1, 1, 128) * 7e-3  # covers every code -7..7
    buf = delta_z.quantize(d, torch.zeros_like(d), 128, bits=4)
    assert buf.dtype == torch.uint8 and buf.numel() == d.numel() // 2 + d.numel() // 128 * 4
    assert (buf[:64] == 0).all()  # zero codes are zero bytes (two's complement nibbles)
    back = delta_z.dequantize(buf.view(1, -1), d.numel(), 128, bits=4)
    assert torch.isfinite(back).all() and (back[:128] == 0).all()
    amax = d.view(-1, 128).abs().amax(1, keepdim=True)
    assert ((back - d).view(-1, 128).abs() <= amax / 14 * (1 + 1e-5)).all()
    s = amax[1].item() / 7  # element 2i in the low nibble: codes of the linspace block, decoded by hand
    q = (d[128:256] / s).round().clamp(-7, 7).to(torch.int32)
    assert set(q.tolist()) == set(range(-7, 8))
    b = buf[64:128].to(torch.int32)
    assert torch.equal(b & 15, q[0::2] & 15) and torch.equal(b >> 4, q[1::2] & 15)


def test_payload_bytes_ratio(tmp_path):
    b8, b4, b16, boff = (_spawn(tmp_path, b, 1)[0]["report"]["gather_bytes_per_rank_per_step"]
                         for b in ("8", "4", "16", "off"))
    assert b8 / b16 == pytest.approx(0.5 + 1 / 64) and b4 / b16 == pytest.approx(0.25 + 1 / 64)
    assert boff == 2 * b16  # CPU replicas are fp32: "off" sends fp32 masters


def _fp16_worker(rank, port, out_dir, bits, coalesce):
    """fp16 block replicas at world 4 (the cluster path): broadcast rank-specific master updates, no forward."""
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD)
    torch.manual_seed(0)
    st = delta_z.wrap(GPT(CFG), bits=bits, block=128, param_dtype=torch.float16, track=1, coalesce=coalesce)
    gen = torch.Generator().manual_seed(rank)
    for _ in range(20):
        for g in st.groups:
            g.master.add_(torch.randn(g.S, generator=gen) * 1e-3)
        st.broadcast()
    reps = [g.rep.clone() for g in st.groups]
    st._check()
    clean = st.mismatches
    if rank == 1:  # one flipped ulp on one rank must be caught
        st.groups[1].rep[5] = torch.nextafter(st.groups[1].rep[5], torch.tensor(9.0, dtype=torch.float16))
    st._check()
    torch.save({"reps": reps, "stats": st.stats, "check": (clean, st.mismatches),
                "dtypes": [g.rep.dtype for g in st.groups]}, os.path.join(out_dir, f"fp16_{bits}_rank{rank}.pt"))
    dist.destroy_process_group()


@pytest.mark.parametrize("bits,coalesce", [("8", 1), ("16", 1), ("8", 2), ("4", 1), ("4", 2),
                                           ("off", 2)])  # off+2: fp32|fp16 mixed
def test_fp16_replicas_world4(tmp_path, bits, coalesce):
    mp.spawn(_fp16_worker, args=(_port(), str(tmp_path), bits, coalesce), nprocs=WORLD, join=True)
    outs = [torch.load(tmp_path / f"fp16_{bits}_rank{r}.pt") for r in range(WORLD)]
    assert outs[0]["dtypes"][0] == torch.float32 and outs[0]["dtypes"][1] == torch.float16
    assert all(o["check"] == (0, 1) for o in outs), [o["check"] for o in outs]
    for r in range(1, WORLD):
        assert all(torch.equal(a, b) for a, b in zip(outs[0]["reps"], outs[r]["reps"])), f"rank {r}"
    for o in outs:  # fp16 rounding of the replica (|w| < ~4 here: ulp/2 <= 2e-3) plus the int8 step, not growing
        errs = [max(e for _, _, e in step) for step in o["stats"]]
        assert max(errs) < 3e-3 and max(errs[-5:]) <= 2 * max(errs[:5]), errs


R = 4  # sequences per rank per optimizer step in the accumulation tests


def _accum_worker(rank, port, out_dir, bits, K, ckpt, steps, tag, inject_step=None):
    """K micro-steps of R/K sequences per rank, loss / K (as train.py). inject_step: rank 1 puts an inf into h.0's
    grad in micro-step 0 of that step (fp32 compute, ShardScaler on CPU)."""
    from train.zero2 import ShardScaler
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD)
    torch.manual_seed(0)
    model = GPT(CFG, checkpoint=ckpt)
    st = delta_z.wrap(model, bits=bits, block=128, check=1)
    opt = st.optimizer(LR, "foreach")
    scaler = ShardScaler(torch.device("cpu"), init_scale=2.0 ** 10, enabled=inject_step is not None)
    calls, inject = [0], [False]
    model.transformer.h[0].register_forward_pre_hook(lambda m, a: calls.__setitem__(0, calls[0] + 1))
    model.transformer.h[0].mlp.c_fc.weight.register_hook(
        lambda g: g.index_fill(0, torch.tensor([0]), float("inf")) if inject[0] else g)
    mb, losses, done = R // K, [], []
    for i in range(steps):
        g = torch.Generator().manual_seed(100 + i)
        t = torch.randint(0, CFG.vocab_size, (WORLD * R, CFG.block_size + 1), generator=g)[rank * R:(rank + 1) * R]
        acc = 0.0
        for m in range(K):
            inject[0] = rank == 1 and i == inject_step and m == 0
            x = t[m * mb:(m + 1) * mb]
            loss = model(x[:, :-1], x[:, 1:])[1]
            scaler.scale(loss / K).backward()
            acc += loss.item() / K
        done.append(scaler.step(opt))
        scaler.update()
        opt.zero_grad(set_to_none=True)
        losses.append(acc)
    torch.save({"reps": [g.rep.clone() for g in st.groups], "masters": [g.master.clone() for g in st.groups],
                "losses": losses, "calls": calls[0], "done": done, "scale": scaler.get_scale(),
                "mismatches": st.mismatches}, os.path.join(out_dir, f"{tag}_rank{rank}.pt"))
    dist.destroy_process_group()


def _accum(tmp_path, bits, K, ckpt=False, steps=4, inject_step=None):
    tag = f"acc_{bits}_k{K}_c{int(ckpt)}_i{inject_step}"
    mp.spawn(_accum_worker, args=(_port(), str(tmp_path), bits, K, ckpt, steps, tag, inject_step), nprocs=WORLD,
             join=True)
    return [torch.load(tmp_path / f"{tag}_rank{r}.pt") for r in range(WORLD)]


def _rel(a, b):
    num = sum((x.double() - y.double()).pow(2).sum() for x, y in zip(a, b))
    return (num / sum(y.double().pow(2).sum() for y in b)).sqrt().item()


@pytest.mark.parametrize("bits,tol", [("off", 1e-5), ("8", 1e-3), ("4", 1e-3)])
def test_grad_accum_matches_big_batch(tmp_path, bits, tol):
    """K micro-steps of R/K sequences == one micro-step of R: same master weights (each rank checks its shards)."""
    ref = _accum(tmp_path, bits, 1)
    for K, ckpt in ((2, False), (4, False), (2, True)):
        got = _accum(tmp_path, bits, K, ckpt)
        for r in range(WORLD):
            assert got[r]["mismatches"] == 0
            err = _rel(got[r]["masters"], ref[r]["masters"])
            print(f"[dz] bits {bits} K={K} ckpt={ckpt} rank {r}: relative master error vs K=1 {err:.2e}")
            assert err < tol, (K, ckpt, r, err)
            torch.testing.assert_close(got[r]["losses"], ref[r]["losses"], rtol=1e-5, atol=1e-5)


def test_checkpoint_bit_exact(tmp_path):
    """Activation checkpointing (block recompute re-fires the pre-hook) changes nothing, bitwise."""
    for K in (1, 2):
        off, on = _accum(tmp_path, "off", K, False), _accum(tmp_path, "off", K, True)
        assert off[0]["calls"] == 4 * K and on[0]["calls"] == 8 * K  # recompute really ran (forward + backward)
        for r in range(WORLD):
            assert all(torch.equal(a, b) for a, b in zip(off[r]["reps"], on[r]["reps"])), (K, r)
            assert all(torch.equal(a, b) for a, b in zip(off[r]["masters"], on[r]["masters"])), (K, r)
            assert off[r]["losses"] == on[r]["losses"]


def test_grad_accum_inf_in_first_micro_step(tmp_path):
    """An inf on rank 1 in micro-step 0 of step 2 survives the accumulation: every rank skips step 2, and zero_grad
    resets the master grads, so step 3 steps again (no stale inf)."""
    outs = _accum(tmp_path, "8", 2, steps=5, inject_step=2)
    for o in outs:
        assert o["done"] == [True, True, False, True, True] and o["scale"] == 2.0 ** 9, (o["done"], o["scale"])
        assert all(torch.isfinite(m).all() for m in o["masters"])
    for r in range(1, WORLD):
        assert all(torch.equal(a, b) for a, b in zip(outs[0]["reps"], outs[r]["reps"]))


def test_defer_with_grad_accum_raises():
    with pytest.raises(ValueError, match="grad-accum 1"):
        parse_args(["--strategy", "dz", "--dz-defer", "1", "--grad-accum", "2"])


def _run_worker(rank, port, out, extra=()):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD)
    run(parse_args(["--model", "tiny", "--device", "cpu", "--precision", "fp32", "--micro-batch", "2",
                    "--warmup", "3", "--windows", "2", "--window-steps", "2", "--strategy", "dz", "--dz-bits", "8",
                    "--threads", "1", "--loss-log", "--out", out, *extra]))
    dist.destroy_process_group()


@pytest.mark.parametrize("extra", [(), ("--grad-accum", "2", "--checkpoint"), ("--dz-grad-bits", "8"),
                                   ("--dz-grad-bits", "8", "--grad-accum", "2"),
                                   ("--dz-bits", "4", "--dz-grad-bits", "8"),
                                   ("--dz-grad-bits", "8", "--dz-grad-sr", "--lr-warmup", "3", "--lr-decay", "cosine")])
def test_train_run_dz(tmp_path, extra):
    out = str(tmp_path / "dz.json")
    mp.spawn(_run_worker, args=(_port(), out, extra), nprocs=WORLD, join=True)
    res = json.loads(open(out).read())
    bits = extra[extra.index("--dz-bits") + 1] if "--dz-bits" in extra else "8"
    assert res["status"] == "ok" and res["derived"]["hook_used"].startswith(f"dz ({bits} delta")
    gb = 8 if "--dz-grad-bits" in extra else 16
    assert res["derived"]["dz"]["grad_bits"] == gb and f"grad {gb}-bit" in res["derived"]["hook_used"]
    assert res["derived"]["dz"]["bits"] == bits
    assert res["derived"]["grad_reduce_dtype"].startswith("int8 blockwise" if "--dz-grad-bits" in extra else "fp32 (dz")
    assert all(0 < x < 20 for x in res["loss_curve"])
    assert res["derived"]["dz"]["grad_sr"] == ("--dz-grad-sr" in extra)


@pytest.mark.skipif(not torch.cuda.is_available() or not delta_z.triton, reason="needs CUDA + Triton")
@pytest.mark.parametrize("bits", [8, 4])
@pytest.mark.parametrize("rep_dtype", [torch.float16, torch.float32])
def test_triton_codec_matches_torch(rep_dtype, bits):
    dev = torch.device("cuda", 0)
    world, S, blk = 4, 128 * 13, 128  # 13 blocks per rank: exercises the partial last Triton program
    g = torch.Generator(device=dev).manual_seed(0)
    rep = (torch.randn(world * S, device=dev, generator=g) * 0.05).to(rep_dtype)
    master = rep.float() + torch.randn(world * S, device=dev, generator=g) * 1e-3
    master[S:S + 128] = rep[S:S + 128].float()  # a zero-delta block
    pls = [delta_z.quantize(master[r * S:(r + 1) * S], rep[r * S:(r + 1) * S], blk, use_triton=t, bits=bits)
           for t in (False, True) for r in range(world)]
    for a, b in zip(pls[:world], pls[world:]):
        assert torch.equal(a, b)  # same codes and fp32 scales, bit for bit
    buf = torch.stack(pls[world:])
    ref, got = rep.clone(), rep.clone()
    delta_z.dequant_add(ref, buf, S, blk, use_triton=False, bits=bits)
    delta_z.dequant_add(got, buf, S, blk, use_triton=True, bits=bits)
    # fp32 FMA contraction may differ from torch's mul-then-add by one rounding
    torch.testing.assert_close(got, ref, rtol=2 ** -10 if rep_dtype == torch.float16 else 1e-6, atol=1e-9)
    assert (got != rep).any() and torch.equal(got[S:S + 128], rep[S:S + 128])


@pytest.mark.skipif(not torch.cuda.is_available() or not delta_z.triton, reason="needs CUDA + Triton")
@pytest.mark.parametrize("bits", [8, 4])
def test_triton_dequant_coalesced_world4(bits):
    """[4, total] coalesced buffer (root fp32 + two fp16 groups), decoded from column slices: Triton == torch path.
    The root payload (S = 128*13: 1716 bytes) leaves the next slice only 4-byte aligned."""
    dev, world, blk = torch.device("cuda", 0), 4, 128
    g = torch.Generator(device=dev).manual_seed(1)
    groups = [(128 * 13, torch.float32), (128 * 7, torch.float16), (128 * 5, torch.float16)]
    reps, rows = [], [[] for _ in range(world)]
    for S, dt in groups:
        rp = (torch.randn(world * S, device=dev, generator=g) * 0.05).to(dt)
        reps.append(rp)
        for r in range(world):
            m = rp[r * S:(r + 1) * S].float() + torch.randn(S, device=dev, generator=g) * 10.0 ** -(2 + r)
            rows[r].append(delta_z.quantize(m, rp[r * S:(r + 1) * S], blk, use_triton=True, bits=bits))
    buf = torch.stack([torch.cat(x) for x in rows])
    o = 0
    for (S, dt), rp in zip(groups, reps):
        n = delta_z.code_bytes(S, bits) + S // blk * 4
        b = buf[:, o:o + n]
        ref, got = rp.clone(), rp.clone()
        delta_z.dequant_add(ref, b, S, blk, use_triton=False, bits=bits)
        delta_z.dequant_add(got, b, S, blk, use_triton=True, bits=bits)
        torch.testing.assert_close(got, ref, rtol=2 ** -10 if dt == torch.float16 else 1e-6, atol=1e-9)
        for r in range(world):  # each rank's rows got its own (differently scaled) delta
            assert (got[r * S:(r + 1) * S] != rp[r * S:(r + 1) * S]).any()
        o += n
    assert o == buf.shape[1]


@pytest.mark.skipif(not torch.cuda.is_available() or not dist.is_nccl_available(), reason="needs CUDA + NCCL")
@pytest.mark.parametrize("ckpt,coalesce,stale", [(False, 1, 0), (True, 2, 0), (False, 2, 1)])
def test_gpu_fp16_smoke(ckpt, coalesce, stale):
    """1-rank NCCL: fp16 block replicas, fp32 root, comm stream + events, ShardScaler; same batch -> loss falls."""
    from train.zero2 import ShardScaler
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{_port()}", rank=0, world_size=1)
    try:
        dev = torch.device("cuda", 0)
        torch.manual_seed(0)
        cfg = GPTConfig(n_layer=2, n_head=4, n_embd=128, vocab_size=1024, block_size=128)
        model = GPT(cfg, checkpoint=ckpt).to(dev)
        st = delta_z.wrap(model, bits="8", block=128, param_dtype=torch.float16, coalesce=coalesce, stale=stale)
        assert model.transformer.h[0].attn.c_attn.weight.dtype == torch.float16
        assert model.transformer.wte.weight.dtype == torch.float32
        opt, scaler = st.optimizer(1e-3), ShardScaler(dev)
        opt.scaler = scaler  # stale grads are rescaled to the current loss scale
        x = torch.randint(0, cfg.vocab_size, (4, 128), device=dev)
        losses = []
        for _ in range(8):
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(x, x.roll(-1, 1))[1]
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            losses.append(loss.item())
        torch.cuda.synchronize()
        assert all(torch.isfinite(torch.tensor(losses))) and losses[-1] < losses[0], losses
        for g in st.groups:
            err = (g.master - g.rep[g.lo:g.lo + g.S].float()).abs().max().item()
            assert err < 1e-2, (g.name, err)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available() or not dist.is_nccl_available(), reason="needs CUDA + NCCL")
def test_gpu_stale_overflow_recovers():
    """An inf in a stale group's grad at step 2 reaches the scaler at step 3 (one skipped step, scale halved once);
    the skipped step must still refresh the stale grads, or the same inf skips every later step."""
    from train.zero2 import ShardScaler
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{_port()}", rank=0, world_size=1)
    try:
        dev = torch.device("cuda", 0)
        torch.manual_seed(0)
        cfg = GPTConfig(n_layer=2, n_head=4, n_embd=128, vocab_size=1024, block_size=128)
        model = GPT(cfg).to(dev)
        st = delta_z.wrap(model, bits="8", block=128, param_dtype=torch.float16, coalesce=2, stale=1)
        opt, scaler = st.optimizer(1e-3), ShardScaler(dev)
        opt.scaler = scaler
        bad = torch.ones((), device=dev)
        model.transformer.wte.weight.register_hook(lambda g: g * bad)  # root: in the stale unit
        x = torch.randint(0, cfg.vocab_size, (4, 128), device=dev)
        scales = []
        for i in range(7):
            bad.fill_(float("inf") if i == 1 else 1.0)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(x, x.roll(-1, 1))[1]
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            scales.append(scaler._scale.item())
        torch.cuda.synchronize()
        assert scales[-1] == scales[0] / 2, scales      # exactly one skipped step
        assert scales[1] == scales[0] and scales[2] == scales[0] / 2, scales
        assert all(torch.isfinite(g.master).all() for g in st.groups)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available() or not dist.is_nccl_available(), reason="needs CUDA + NCCL")
def test_gpu_stale_uses_previous_true_gradient():
    """GPU path of the real runs (fp16 autocast, ShardScaler, comm/decode streams, coalesce 4 so the stale unit is
    root + h.0..h.2): after each backward every stale group's mgrad must equal autograd's (scaled) gradient of the
    previous step's weights and batch, rescaled to this step's loss scale."""
    from train.zero2 import ShardScaler
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{_port()}", rank=0, world_size=1)
    try:
        dev = torch.device("cuda", 0)
        torch.manual_seed(0)
        cfg = GPTConfig(n_layer=5, n_head=4, n_embd=128, vocab_size=1024, block_size=128)
        model = GPT(cfg).to(dev)
        st = delta_z.wrap(model, bits="8", block=128, param_dtype=torch.float16, coalesce=4, stale=1)
        stale = [g for g in st.groups if g.stale]
        assert [g.name for g in stale] == ["root", "h.0", "h.1", "h.2"]
        opt, scaler = st.optimizer(1e-3), ShardScaler(dev)
        opt.scaler = scaler
        g_ = torch.Generator().manual_seed(1)
        prev, worst = None, 0.0
        for i in range(6):
            x = torch.randint(0, cfg.vocab_size, (4, 128), generator=g_).to(dev)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(x, x.roll(-1, 1))[1]
            refs = []
            for g in stale:  # same weights, same batch: autograd's gradient of the scaled loss
                gs = torch.autograd.grad(scaler.scale(loss), g.params, retain_graph=True)
                r = torch.zeros(g.numel, device=dev)
                for p, gp in zip(g.params, gs):
                    r[g.offs[p]:g.offs[p] + p.numel()] = gp.float().reshape(-1)
                refs.append(r)
            s_now = scaler._scale.item()
            scaler.scale(loss).backward()
            torch.cuda.synchronize()
            for g, r in zip(stale, refs):
                got = g.mgrad[:g.numel].float()
                if prev is None:
                    assert torch.count_nonzero(got) == 0, g.name
                else:
                    want = prev[0][stale.index(g)] * (s_now / prev[1])
                    err = ((got - want).abs().max() / want.abs().max()).item()
                    worst = max(worst, err)
                    assert err < 2e-2, (i, g.name, err)
            prev = (refs, s_now)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
        assert worst < 2e-2
    finally:
        dist.destroy_process_group()


def _gpu_gloo_worker(rank, port, out_dir, coalesce, defer):
    """4 gloo ranks sharing the local GPU: fp16 replicas, Triton codec and all three streams at world 4."""
    from train.zero2 import ShardScaler
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD)
    dev = torch.device("cuda", 0)
    torch.manual_seed(0)
    cfg = GPTConfig(n_layer=3, n_head=4, n_embd=128, vocab_size=1000, block_size=128)  # odd root shard: unaligned
    model = GPT(cfg, checkpoint=True).to(dev)
    st = delta_z.wrap(model, bits="8", block=128, param_dtype=torch.float16, coalesce=coalesce, check=1,
                      defer=defer)
    opt, scaler = st.optimizer(1e-3), ShardScaler(dev)
    opt.scaler = scaler
    g = torch.Generator().manual_seed(rank)
    for _ in range(8):
        x = torch.randint(0, cfg.vocab_size, (4, 128), generator=g).to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(x, x.roll(-1, 1))[1]
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.save({"reps": [x.rep.cpu() for x in st.groups], "mism": st.mismatches},
               os.path.join(out_dir, f"gg{coalesce}d{defer}_r{rank}.pt"))
    dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available() or not delta_z.triton, reason="needs CUDA + Triton")
def test_gpu_world4_coalesce_defer_bit_exact(tmp_path):
    out = {}
    for c, d in ((1, 0), (2, 0), (2, 2)):  # defer 2: h.1, h.2 updated on the comm stream after the step
        mp.spawn(_gpu_gloo_worker, args=(_port(), str(tmp_path), c, d), nprocs=WORLD, join=True)
        out[c, d] = [torch.load(tmp_path / f"gg{c}d{d}_r{r}.pt") for r in range(WORLD)]
    assert all(o["mism"] == 0 for k in out for o in out[k])
    for k in ((2, 0), (2, 2)):
        for r in range(WORLD):
            assert all(torch.equal(a, b) for a, b in zip(out[1, 0][r]["reps"], out[k][r]["reps"])), (k, r)


def _defer_worker(rank, port, out_dir, defer, coalesce):
    """Loss-scaled (ShardScaler on CPU) dz with inf injected on rank 1: step 2 into h.1 (the last block), step 4
    into h.0; both steps must be skipped on every rank whatever is deferred."""
    from train.zero2 import ShardScaler
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD)
    torch.manual_seed(0)
    model = GPT(CFG)
    st = delta_z.wrap(model, bits="8", block=128, coalesce=coalesce, defer=defer)
    opt = st.optimizer(LR, "foreach")
    opt.scaler = scaler = ShardScaler(torch.device("cpu"), init_scale=2.0 ** 10, growth_interval=2)
    inject = [None]
    for i, b in enumerate(model.transformer.h):
        b.mlp.c_fc.weight.register_hook(
            lambda g, i=i: g.index_fill(0, torch.tensor([0]), float("inf")) if inject[0] == i else g)
    losses, done = [], []
    for step in range(7):
        inject[0] = {2: 1, 4: 0}.get(step) if rank == 1 else None
        x, y = _batch(step)
        loss = model(x[rank * B:(rank + 1) * B], y[rank * B:(rank + 1) * B])[1]
        scaler.scale(loss).backward()
        done.append(scaler.step(opt))
        scaler.update()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
    st.flush()
    torch.save({"reps": [g.rep.clone() for g in st.groups], "losses": losses, "done": done,
                "scale": scaler.get_scale(), "report": st.report()},
               os.path.join(out_dir, f"d{defer}c{coalesce}_r{rank}.pt"))
    dist.destroy_process_group()


def test_defer_bit_exact_with_skipped_steps(tmp_path):
    def go(d, c):
        mp.spawn(_defer_worker, args=(_port(), str(tmp_path), d, c), nprocs=WORLD, join=True)
        return [torch.load(tmp_path / f"d{d}c{c}_r{r}.pt") for r in range(WORLD)]
    ref = go(0, 1)
    assert ref[0]["done"] == [True, True, False, True, False, True, True]
    for d, c in ((1, 1), (2, 1), (1, 2), (2, 2)):
        got = go(d, c)
        assert got[0]["report"]["defer"] == d
        for r in range(WORLD):
            assert got[r]["done"] == ref[r]["done"] and got[r]["scale"] == ref[r]["scale"], (d, c)
            assert got[r]["losses"] == ref[r]["losses"], (d, c, r)
            assert all(torch.equal(a, b) for a, b in zip(ref[r]["reps"], got[r]["reps"])), (d, c, r)


def _stale_worker(rank, port, out_dir, stale, steps, tag):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD)
    torch.manual_seed(0)
    model = GPT(CFG)
    st = delta_z.wrap(model, bits="8", block=128, check=1, stale=stale)
    opt = st.optimizer(LR, "foreach")
    mg, masters = [], []
    for i in range(steps):
        x, y = _batch(i)
        model(x[rank * B:(rank + 1) * B], y[rank * B:(rank + 1) * B])[1].backward()
        mg.append([g.mgrad.clone() for g in st.groups])  # what this step's AdamW will use
        opt.step()
        opt.zero_grad(set_to_none=True)
        masters.append([g.master.clone() for g in st.groups])
    torch.save({"mg": mg, "masters": masters, "reps": [g.rep.clone() for g in st.groups],
                "mismatches": st.mismatches, "report": st.report()}, os.path.join(out_dir, f"{tag}_rank{rank}.pt"))
    dist.destroy_process_group()


def test_stale_first_unit(tmp_path):
    """stale=1 (unit 0 = root): root steps with the previous step's reduced grad (zero at step 1); every other group
    is exact at step 1; replicas stay identical across ranks."""
    outs = {}
    for k in (0, 1):
        mp.spawn(_stale_worker, args=(_port(), str(tmp_path), k, 3, f"stale{k}"), nprocs=WORLD, join=True)
        outs[k] = [torch.load(tmp_path / f"stale{k}_rank{r}.pt") for r in range(WORLD)]
    for r in range(WORLD):
        ref, got = outs[0][r], outs[1][r]
        assert got["report"]["stale_groups"] == ["root"] and got["mismatches"] == 0
        assert torch.count_nonzero(got["mg"][0][0]) == 0                 # step 1: root has no stale grad yet
        assert torch.equal(got["mg"][1][0], ref["mg"][0][0])              # step 2 uses step 1's reduced root grad
        assert all(torch.equal(a, b) for a, b in zip(got["masters"][0][1:], ref["masters"][0][1:]))  # blocks exact
        assert not torch.equal(got["masters"][0][0], ref["masters"][0][0])  # root differs (no real update at step 1)
    for r in range(1, WORLD):
        assert all(torch.equal(a, b) for a, b in zip(outs[1][0]["reps"], outs[1][r]["reps"]))


def _stale_truth_worker(rank, port, out_dir, steps):
    """world 1: at every step the stale group (root) must step with exactly the gradient autograd gives for the
    previous step's weights and batch (checked against a separate autograd.grad pass on the same weights)."""
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    torch.manual_seed(0)
    model = GPT(CFG)
    st = delta_z.wrap(model, bits="8", block=128, stale=1)
    root = st.groups[0]
    opt = st.optimizer(LR, "foreach")
    prev, errs = None, []
    for i in range(steps):
        x, y = _batch(i)
        x, y = x[:B], y[:B]
        gs = torch.autograd.grad(model(x, y)[1], root.params)
        ref = torch.zeros(root.P)
        for p, gp in zip(root.params, gs):
            ref[root.offs[p]:root.offs[p] + p.numel()] = gp.reshape(-1)
        model(x, y)[1].backward()
        got = root.mgrad[:root.numel]
        errs.append(None if prev is None else (got - prev[:root.numel]).abs().max().item())
        if prev is None:
            assert torch.count_nonzero(got) == 0
        prev = ref
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.save({"errs": errs, "scale": max(prev.abs().max().item(), 1e-12)}, os.path.join(out_dir, "truth.pt"))
    dist.destroy_process_group()


def test_stale_uses_previous_true_gradient(tmp_path):
    mp.spawn(_stale_truth_worker, args=(_port(), str(tmp_path), 5), nprocs=1, join=True)
    r = torch.load(tmp_path / "truth.pt")
    assert all(e <= 1e-5 * r["scale"] for e in r["errs"][1:]), r


def _half_worker(rank, port, out_dir):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD)
    x, y = _batch(0)
    mg = {}
    for mode in ("0", "half", "rs", "halftail"):
        os.environ["PAIA_DZ_NOSYNC"] = mode
        torch.manual_seed(0)
        model = GPT(CFG)
        st = delta_z.wrap(model, bits="8", block=128, coalesce=2)
        model(x[rank * B:(rank + 1) * B], y[rank * B:(rank + 1) * B])[1].backward()
        mg[mode] = ([g.mgrad.clone() for g in st.groups], [g in st.units[0] for g in st.groups])
    os.environ.pop("PAIA_DZ_NOSYNC")
    torch.save(mg, os.path.join(out_dir, f"half_rank{rank}.pt"))
    dist.destroy_process_group()


def test_nosync_half_floor(tmp_path):
    """Timing floor PAIA_DZ_NOSYNC=half: first half of each shard is the real reduce-scatter, the rest the local
    gradient; halftail does that for unit 0's groups only and is exact elsewhere."""
    mp.spawn(_half_worker, args=(_port(), str(tmp_path)), nprocs=WORLD, join=True)
    for r in range(WORLD):
        mg = torch.load(tmp_path / f"half_rank{r}.pt")
        exact, loc, tail = mg["0"][0], mg["rs"][0], mg["0"][1]
        assert any(tail) and not all(tail)
        for i, (a, h, l, t) in enumerate(zip(exact, mg["half"][0], loc, tail)):
            k = a.numel() // 2
            torch.testing.assert_close(h[:k], a[:k])
            torch.testing.assert_close(h[k:], l[k:])
            ht = mg["halftail"][0][i]
            torch.testing.assert_close(ht, h if t else a)


def _stale_off_worker(rank, port, out_dir, steps, coalesce):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD)
    torch.manual_seed(0)
    model = GPT(CFG)
    st = delta_z.wrap(model, bits="off", block=128, coalesce=coalesce, stale=1)
    opt = st.optimizer(LR, "foreach")
    for i in range(steps):
        x, y = _batch(i)
        model(x[rank * B:(rank + 1) * B], y[rank * B:(rank + 1) * B])[1].backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.save({"params": {n: p.detach().clone() for n, p in model.named_parameters()},
                "stale_groups": st.report()["stale_groups"]}, os.path.join(out_dir, f"so_rank{rank}.pt"))
    dist.destroy_process_group()


def _delayed_reference(steps, stale_groups):
    """Single-process AdamW on the full batch where the stale groups' parameters step with the previous step's
    gradient (zeros at step 1, as dz does), all others with the current one."""
    torch.manual_seed(0)
    model = GPT(CFG)
    opt, _ = make_optimizer(model, LR, torch.device("cpu"), "foreach")
    pre = [("transformer.wte.", "transformer.wpe.", "transformer.ln_f.") if g == "root" else (f"transformer.{g}.",)
           for g in stale_groups]
    stale = [p for n, p in model.named_parameters() if any(n.startswith(x) for t in pre for x in t)]
    prev = [torch.zeros_like(p) for p in stale]
    for i in range(steps):
        model(*_batch(i))[1].backward()
        for k, p in enumerate(stale):
            cur = p.grad.clone()
            p.grad.copy_(prev[k])
            prev[k] = cur
        opt.step()
        opt.zero_grad(set_to_none=True)
    return {n: p.detach() for n, p in model.named_parameters()}, len(stale)


@pytest.mark.parametrize("coalesce", [1, 2])
def test_stale_off_matches_delayed_adamw(tmp_path, coalesce):
    """End to end at world 4 (bits off, so exact): dz --dz-stale 1 == plain AdamW with a hand-delayed gradient on
    unit 0's parameters, over 8 steps (covers the cross-rank reduce, the divide and the update, not just the grad)."""
    steps = 8
    mp.spawn(_stale_off_worker, args=(_port(), str(tmp_path), steps, coalesce), nprocs=WORLD, join=True)
    got = torch.load(tmp_path / "so_rank0.pt")
    ref, n_stale = _delayed_reference(steps, got["stale_groups"])
    assert n_stale > 0 and (coalesce == 1) == (got["stale_groups"] == ["root"])
    num = sum((got["params"][n].double() - p.double()).pow(2).sum() for n, p in ref.items())
    den = sum(p.double().pow(2).sum() for p in ref.values())
    plain, _ = _reference(steps)  # sensitivity: the undelayed run must be far from dz-stale
    far = sum((got["params"][n].double() - p.double()).pow(2).sum() for n, p in plain.items())
    print(f"[dz] stale vs delayed AdamW {(num / den).sqrt().item():.2e}, vs undelayed {(far / den).sqrt().item():.2e}")
    assert (num / den).sqrt().item() < 1e-5
    assert (far / den).sqrt().item() > 1e-3


def _a2a_worker(rank, port, out_dir):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD)
    x, y = _batch(0)
    mg = {}
    for mode in ("0", "a2a", "a2a8"):
        os.environ["PAIA_DZ_NOSYNC"] = mode
        torch.manual_seed(0)
        model = GPT(CFG)
        st = delta_z.wrap(model, bits="8", block=128, coalesce=2)
        model(x[rank * B:(rank + 1) * B], y[rank * B:(rank + 1) * B])[1].backward()
        mg[mode] = [g.mgrad.clone() for g in st.groups]
    os.environ.pop("PAIA_DZ_NOSYNC")
    torch.save(mg, os.path.join(out_dir, f"a2a_rank{rank}.pt"))
    dist.destroy_process_group()


def test_nosync_a2a_reduce_scatter(tmp_path):
    """Transport probes: the gradient reduce-scatter as an fp16/fp32 all-to-all + local sum equals NCCL-style
    reduce-scatter (up to summation order); the int8 all-to-all is within blockwise quantisation error."""
    mp.spawn(_a2a_worker, args=(_port(), str(tmp_path)), nprocs=WORLD, join=True)
    for r in range(WORLD):
        mg = torch.load(tmp_path / f"a2a_rank{r}.pt")
        for ex, a, q in zip(mg["0"], mg["a2a"], mg["a2a8"]):
            torch.testing.assert_close(a, ex, rtol=1e-5, atol=1e-7)
            # each rank's chunk is off by <= s/2 per element, s = absmax/127 of its 128-block, summed over WORLD ranks;
            # per block, bounded by WORLD * (max |reduced grad| over the block's inputs) / 127 (loose but per block)
            eb = (q - ex).abs().view(-1, 128).amax(1)
            assert (eb <= WORLD * ex.abs().view(-1, 128).amax(1).clamp_min(ex.abs().max() * 1e-3) / 127 * 4 + 1e-12).all()


@pytest.mark.skipif(not torch.cuda.is_available() or delta_z.triton is None, reason="needs CUDA + Triton")
@pytest.mark.parametrize("dt", [torch.float16, torch.float32])
def test_gquant_triton_matches_torch(dt):
    torch.manual_seed(0)
    world, S, block = 4, 128 * 37, 128
    x = (torch.randn(world, S, device="cuda") * torch.logspace(-3, 2, S, device="cuda")).to(dt)
    a, b = delta_z.gquantize(x, block, True), delta_z.gquantize(x, block, False)
    assert a.shape[1] % 16 == 0 and a.shape == b.shape
    assert torch.equal(a[:, :S], b[:, :S])  # codes bitwise; scales may differ by an ulp (absmax / 127)
    sl = slice(S, S + S // block * 4)
    torch.testing.assert_close(a[:, sl].view(torch.float32), b[:, sl].view(torch.float32), rtol=1e-6, atol=0)
    o1 = torch.empty(S, device="cuda", dtype=dt)
    o2 = torch.empty(S, device="cuda", dtype=dt)
    delta_z.gdequant_sum(a, o1, S, block, True)
    delta_z.gdequant_sum(a, o2, S, block, False)
    torch.testing.assert_close(o1, o2, rtol=1e-3 if dt == torch.float16 else 1e-6, atol=1e-6)
    # fused form used by DeltaZ._rs: scale and write (or accumulate) straight into an fp32 dst
    base = torch.randn(S, device="cuda")
    for add in (False, True):
        f1, f2 = base.clone(), base.clone()
        delta_z.gdequant_sum(a, f1, S, block, True, scale=0.25, add=add)
        delta_z.gdequant_sum(a, f2, S, block, False, scale=0.25, add=add)
        torch.testing.assert_close(f1, f2, rtol=1e-6, atol=1e-6)
        o32 = torch.empty(S, device="cuda")
        delta_z.gdequant_sum(a, o32, S, block, True)
        torch.testing.assert_close(f1, o32 * 0.25 + (base if add else 0), rtol=1e-6, atol=1e-6)
    ref = x.float().sum(0)
    err = (o1.float() - ref).abs().view(-1, block).amax(1)
    bound = x.float().abs().view(world, -1, block).amax(2).sum(0) / 127 / 2 * 1.01 + (1e-2 if dt == torch.float16 else 0)
    assert (err <= bound * (1 + 1e-3) + ref.abs().view(-1, block).amax(1) * 1e-3).all()
    # a NaN / inf gradient must stay non-finite in its block after quantise + sum (the GradScaler has to see it)
    for bad in (float("nan"), float("inf")):
        y = x.clone()
        y[2, 5 * block + 3] = bad
        o = torch.empty(S, device="cuda", dtype=dt)
        for tri in (True, False):
            delta_z.gdequant_sum(delta_z.gquantize(y, block, tri), o, S, block, tri)
            assert not torch.isfinite(o[5 * block:6 * block]).all(), (bad, tri)


def test_grad_bits_8_is_a2a8_and_validates(monkeypatch):
    with pytest.raises(ValueError):
        delta_z.DeltaZ.__init__(object.__new__(delta_z.DeltaZ), GPT(CFG), grad_bits=4)
    monkeypatch.setenv("PAIA_DZ_NOSYNC", "half")
    with pytest.raises(ValueError):
        delta_z.DeltaZ.__init__(object.__new__(delta_z.DeltaZ), GPT(CFG), grad_bits=8)


@pytest.mark.parametrize("coalesce", [1, 3])
def test_ag_padding_changes_nothing(tmp_path, monkeypatch, coalesce):
    """16-byte padding of the int8 all-gather payloads (default) gives bitwise the same replicas as no padding."""
    reps = {}
    for pad in ("0", "1"):
        monkeypatch.setenv("PAIA_DZ_AG_PAD", pad)
        d = tmp_path / pad
        d.mkdir()
        outs = _spawn(d, "8", 4, coalesce=coalesce)
        assert outs[0]["report"]["ag_pad"] == (pad == "1")
        reps[pad] = outs[0]["reps"]
    assert all(torch.equal(a, b) for a, b in zip(reps["0"], reps["1"]))


@pytest.mark.parametrize("bits,coalesce", [("8", 1), ("8", 3), ("4", 3)])
def test_direct_pack_changes_nothing(tmp_path, monkeypatch, bits, coalesce):
    """Quantizing straight into the padded unit buffer (default) gives bitwise the same replicas as pad + cat."""
    reps = {}
    for pack in ("cat", "direct"):
        monkeypatch.setenv("PAIA_DZ_PACK", pack)
        d = tmp_path / pack
        d.mkdir()
        outs = _spawn(d, bits, 4, coalesce=coalesce)
        assert outs[0]["report"]["pack_direct"] == (pack == "direct")
        reps[pack] = outs[0]["reps"]
    assert all(torch.equal(x, y) for x, y in zip(reps["cat"], reps["direct"]))


@pytest.mark.parametrize("bits", [8, 4])
def test_quantize_into_out_slice(bits):
    S, blk = 128 * 5, 128
    g = torch.Generator().manual_seed(3)
    rep = torch.randn(S, generator=g) * 0.05
    master = rep + torch.randn(S, generator=g) * 1e-3
    ref = delta_z.quantize(master, rep, blk, bits=bits)
    buf = torch.zeros(16 + ref.numel() + 16, dtype=torch.uint8)
    got = delta_z.quantize(master, rep, blk, bits=bits, out=buf[16:16 + ref.numel()])
    assert torch.equal(got, ref) and torch.equal(buf[16:16 + ref.numel()], ref)
    assert not buf[:16].any() and not buf[-16:].any()
    with pytest.raises(ValueError):
        delta_z.quantize(master, rep, blk, bits=bits, out=buf[:ref.numel() - 1])


def test_stale_with_grad_accum_raises():
    with pytest.raises(ValueError, match="--dz-stale needs --grad-accum 1"):
        parse_args(["--strategy", "dz", "--dz-stale", "1", "--grad-accum", "2"])


def test_train_run_dz_stale(tmp_path):
    out = str(tmp_path / "dz.json")
    mp.spawn(_run_worker, args=(_port(), out, ("--dz-stale", "1", "--dz-coalesce", "2")), nprocs=WORLD, join=True)
    res = json.loads(open(out).read())
    assert res["status"] == "ok" and res["derived"]["dz"]["stale_groups"] == ["root", "h.0"]
    out2 = str(tmp_path / "dz2.json")
    mp.spawn(_run_worker, args=(_port(), out2, ("--dz-stale", "1", "--dz-coalesce", "2", "--dz-root-alone")),
             nprocs=WORLD, join=True)
    r2 = json.loads(open(out2).read())["derived"]["dz"]
    assert r2["stale_groups"] == ["root"] and r2["units"][:2] == [["root"], ["h.0", "h.1"]]
    assert all(0 < x < 20 for x in res["loss_curve"])


def test_grad_sr_needs_grad_bits_8():
    with pytest.raises(ValueError, match="grad_sr"):
        delta_z.DeltaZ.__init__(object.__new__(delta_z.DeltaZ), GPT(CFG), grad_bits=16, grad_sr=True)


@pytest.mark.parametrize("tri", [False, True])
def test_gquant_stochastic_rounding_unbiased(tri):
    """Stochastic rounding: deterministic per seed, differs across seeds, and the mean of the dequantised sum over
    many seeds approaches the exact sum (round-to-nearest keeps a fixed bias)."""
    if tri and (not torch.cuda.is_available() or delta_z.triton is None):
        pytest.skip("needs CUDA + Triton")
    dev = "cuda" if tri else "cpu"
    torch.manual_seed(0)
    world, S, block = 4, 128 * 6, 128
    x = torch.randn(world, S, device=dev) * torch.logspace(-2, 1, S, device=dev)
    a1, a2 = delta_z.gquantize(x, block, tri, sr_seed=7), delta_z.gquantize(x, block, tri, sr_seed=7)
    assert torch.equal(a1, a2)
    assert not torch.equal(a1[:, :S], delta_z.gquantize(x, block, tri, sr_seed=8)[:, :S])
    rn = delta_z.gquantize(x, block, tri)
    sl = slice(S, S + S // block * 4)
    assert torch.equal(a1[:, sl], rn[:, sl])  # same scales
    assert (a1[:, :S].view(torch.int8).int() - rn[:, :S].view(torch.int8).int()).abs().max() <= 1
    ref = x.sum(0)
    o = torch.empty(S, device=dev)
    acc = torch.zeros(S, device=dev)
    n = 400
    for k in range(n):
        delta_z.gdequant_sum(delta_z.gquantize(x, block, tri, sr_seed=1000 + k), o, S, block, tri)
        acc += o
    delta_z.gdequant_sum(rn, o, S, block, tri)
    step = x.abs().view(world, -1, block).amax(2).sum(0).repeat_interleave(block) / 127  # one code step, summed
    err_sr = ((acc / n - ref) / step).abs()
    err_rn = ((o - ref) / step).abs()
    assert err_sr.mean() < 0.06 and err_sr.mean() < err_rn.mean() / 3, (err_sr.mean(), err_rn.mean())


def test_lr_factor():
    from train.train import lr_factor
    assert lr_factor(0, 0, "none", 10, 0.1) == 1.0
    assert lr_factor(0, 4, "none", 10, 0.1) == 0.25 and lr_factor(3, 4, "none", 10, 0.1) == 1.0
    assert lr_factor(4, 4, "cosine", 10, 0.1) == pytest.approx(1.0)
    assert lr_factor(9, 4, "cosine", 10, 0.1) == pytest.approx(0.1)
    assert lr_factor(50, 4, "cosine", 10, 0.1) == pytest.approx(0.1)
    assert 0.1 < lr_factor(6, 4, "cosine", 10, 0.1) < 1.0


@pytest.mark.parametrize("gb", ["16", "8"])
def test_train_run_dz_gdiag(tmp_path, monkeypatch, capfd, gb):
    """PAIA_DZ_GDIAG runs (extra all-to-all + reductions) and leaves training intact."""
    monkeypatch.setenv("PAIA_DZ_GDIAG", "1:2")
    out = str(tmp_path / "dz.json")
    mp.spawn(_run_worker, args=(_port(), out, ("--dz-grad-bits", gb)), nprocs=WORLD, join=True)
    res = json.loads(open(out).read())
    assert res["status"] == "ok"
    lines = [ln for ln in capfd.readouterr().out.splitlines() if ln.startswith("[dz-gdiag]")]
    assert lines and all(" step 1 " in ln or " step 2 " in ln for ln in lines)
    if gb == "16":
        assert all("rel_err 0.0000e+00" in ln for ln in lines)


def _fused_rs_worker(rank, port, out_dir):
    """DeltaZ._rs int8 path (fused 1/world scaling into the dequantise-sum) against the unfused formula it replaces:
    flat / pre -> codes -> sum -> / post, built here from the same codec calls."""
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD)
    torch.manual_seed(0)
    st = delta_z.wrap(GPT(CFG), bits="8", block=128, param_dtype=torch.float16, grad_bits=8)
    res = {}
    for g in st.groups[:2]:
        torch.manual_seed(100 + rank)
        flat = (torch.randn(g.P) * 50).to(g.red)
        st._rs(g, flat.clone(), add=False)
        got = g.mgrad.clone()
        st._rs(g, flat.clone(), add=True)
        got2 = g.mgrad.clone()
        send = delta_z.gquantize((flat / st.pre).view(WORLD, g.S), 128, False)
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send)
        out = torch.empty(g.S, dtype=torch.float32)
        delta_z.gdequant_sum(recv, out, g.S, 128, False)
        st.g8_fuse = False
        st._rs(g, flat.clone(), add=False)
        old = g.mgrad.clone()
        st.g8_fuse = True
        res[g.name] = (got, got2, out / st.post, old)
    torch.save(res, os.path.join(out_dir, f"frs{rank}.pt"))
    dist.destroy_process_group()


def test_fused_int8_rs_matches_unfused(tmp_path):
    mp.spawn(_fused_rs_worker, args=(_port(), str(tmp_path)), nprocs=WORLD, join=True)
    for r in range(WORLD):
        for name, (got, got2, ref, old) in torch.load(tmp_path / f"frs{r}.pt").items():
            assert torch.equal(got, ref), name  # power-of-two pre/post: the same codes and the same fp32 values
            torch.testing.assert_close(got2, 2 * ref, rtol=1e-6, atol=0)
            # the unfused path (PAIA_DZ_G8_FUSE=0) = the fused result rounded once to fp16
            assert torch.equal(old, got.to(torch.float16).float()), name


def test_train_run_dz_loss_chunk_matches(tmp_path):
    # --loss-chunk (chunked, checkpointed LM head + CE) under dz: same loss curve as the full loss
    curves = []
    for tag, extra in (("full", ("--grad-accum", "2", "--checkpoint")),
                       ("chunk", ("--grad-accum", "2", "--checkpoint", "--loss-chunk", "16"))):
        out = str(tmp_path / f"{tag}.json")
        mp.spawn(_run_worker, args=(_port(), out, extra), nprocs=WORLD, join=True)
        res = json.loads(open(out).read())
        assert res["status"] == "ok"
        curves.append(res["loss_curve"])
    assert len(curves[0]) == len(curves[1]) > 0
    for a, b in zip(*curves):
        assert abs(a - b) < 1e-4 * max(1.0, abs(a)), (a, b)


@pytest.mark.skipif(not torch.cuda.is_available() or not delta_z.triton, reason="needs CUDA + Triton")
@pytest.mark.parametrize("bits", [8, 4])
def test_quantize_into_out_slice_triton(bits):
    """The timed path: Triton codec writing into a 16-byte-offset slot of a wider buffer == its own allocation."""
    dev, S, blk = torch.device("cuda", 0), 128 * 13, 128
    g = torch.Generator(device=dev).manual_seed(4)
    rep = (torch.randn(S, device=dev, generator=g) * 0.05).half()
    master = rep.float() + torch.randn(S, device=dev, generator=g) * 1e-3
    ref = delta_z.quantize(master, rep, blk, use_triton=True, bits=bits)
    buf = torch.zeros(32 + ref.numel() + 16, dtype=torch.uint8, device=dev)
    delta_z.quantize(master, rep, blk, use_triton=True, bits=bits, out=buf[32:32 + ref.numel()])
    assert torch.equal(buf[32:32 + ref.numel()], ref)
    assert not buf[:32].any() and not buf[32 + ref.numel():].any()
