"""Single local GPU (GTX 1650 Super, sm_75): fp16 autocast + GradScaler forward/backward, synthetic H2D data, and the
CUDA-event path of the bucket tracer under a 1-rank DDP. Correctness only, never timing. Skipped without CUDA."""
import socket

import pytest
import torch
import torch.distributed as dist

from train.bucket_trace import BucketTracer
from train.data import SyntheticTokens
from train.model import CONFIGS, GPT, GPTConfig
from train.train import build_ddp, install_hook, make_optimizer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
DEV = torch.device("cuda", 0)


def test_synthetic_tokens_pinned_and_shifted():
    d = SyntheticTokens(batch=3, seq=16, vocab=256, device=DEV, seed=1, pool=2)
    assert all(t.is_pinned() for t in d.pool)
    x, y = d.next()
    assert x.device.type == "cuda" and x.shape == y.shape == (3, 16) and x.dtype == torch.int64
    torch.testing.assert_close(x[:, 1:], y[:, :-1])
    z = SyntheticTokens(batch=3, seq=1000, vocab=256, device=DEV, seed=1, dist="zipf", pool=1)
    counts = torch.bincount(z.pool[0].flatten(), minlength=256).sort(descending=True).values
    assert counts[0] > 10 * counts[128]  # heavy head, unlike uniform


@pytest.mark.parametrize("ckpt", [False, True])
def test_fp16_autocast_gradscaler(ckpt):
    torch.manual_seed(0)
    cfg = GPTConfig(n_layer=2, n_head=4, n_embd=128, vocab_size=1024, block_size=128)
    model = GPT(cfg, checkpoint=ckpt).to(DEV)
    opt, _ = make_optimizer(model, 1e-3, DEV)
    scaler = torch.amp.GradScaler("cuda")
    data = SyntheticTokens(batch=4, seq=128, vocab=cfg.vocab_size, device=DEV, seed=0, pool=1)
    losses = []
    for _ in range(5):
        x, y = data.next()
        with torch.autocast("cuda", dtype=torch.float16):
            logits, loss = model(x, y)
        assert logits.dtype == torch.float16
        scaler.scale(loss).backward()
        assert all(p.grad.dtype == torch.float32 and torch.isfinite(p.grad).all() for p in model.parameters())
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
    assert losses[-1] < losses[0]  # same batch every step: must go down


@pytest.mark.skipif(not dist.is_nccl_available(), reason="needs NCCL (gloo+CUDA crashes on Windows)")
def test_bucket_tracer_cuda_events():
    """1-rank DDP on the GPU: CUDA-event timeline is ordered and the traced all-reduce leaves gradients intact."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    try:
        torch.manual_seed(0)
        cfg = CONFIGS["tiny"]
        model = GPT(cfg).to(DEV)
        ref = GPT(cfg).to(DEV)
        ref.load_state_dict(model.state_dict())
        ddp = build_ddp(model, DEV, bucket_cap_mb=0.02)
        tracer = BucketTracer(model, DEV)
        assert install_hook(ddp, "stock", dist.group.WORLD, tracer) == "stock-py"
        data = SyntheticTokens(batch=2, seq=cfg.block_size, vocab=cfg.vocab_size, device=DEV, seed=0, pool=1)
        x, y = data.next()
        for _ in range(3):
            model.zero_grad(set_to_none=True)
            tracer.begin_step()
            ddp(x, y)[1].backward()
            row = tracer.end_step()
        ref(x, y)[1].backward()
        for (n, p), q in zip(model.named_parameters(), ref.parameters()):
            torch.testing.assert_close(p.grad, q.grad, rtol=1e-5, atol=1e-6, msg=n)
        assert row["n_buckets"] > 1
        for b in row["buckets"]:
            assert -0.05 <= b["ready_ms"] <= b["launch_ms"] + 0.05 <= b["done_ms"] + 0.1 <= row["step_ms"] + 0.2, b
        assert row["tail_ms"] is not None
    finally:
        dist.destroy_process_group()
