"""GPT(loss_chunk=N): chunked, checkpointed LM head + cross-entropy gives the same loss and gradients (CPU)."""
import pytest
import torch

from train.model import CONFIGS, GPT


@pytest.mark.parametrize("chunk", [7, 16, 64, 1000])
def test_loss_chunk_matches_full(chunk):
    torch.manual_seed(0)
    ref = GPT(CONFIGS["tiny"])
    ch = GPT(CONFIGS["tiny"], loss_chunk=chunk)
    ch.load_state_dict(ref.state_dict())
    assert ch.lm_head.weight is ch.transformer.wte.weight  # still tied after loading
    x = torch.randint(0, 256, (2, 32))
    y = torch.randint(0, 256, (2, 32))
    _, l_ref = ref(x, y)
    logits, l_ch = ch(x, y)
    assert logits is None
    torch.testing.assert_close(l_ch, l_ref, rtol=1e-6, atol=1e-6)
    l_ref.backward()
    l_ch.backward()
    for (n, a), (_, b) in zip(ref.named_parameters(), ch.named_parameters()):
        torch.testing.assert_close(b.grad, a.grad, rtol=1e-5, atol=1e-6, msg=n)


def test_loss_chunk_eval_returns_logits():
    m = GPT(CONFIGS["tiny"], loss_chunk=8).eval()
    x = torch.randint(0, 256, (1, 16))
    logits, loss = m(x, x)
    assert logits.shape == (1, 16, 256) and loss is not None


def _z3_worker(rank, port, out, extra):
    import torch.distributed as dist
    from train.train import parse_args, run
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    run(parse_args(["--model", "tiny", "--precision", "fp16", "--micro-batch", "2", "--warmup", "2", "--windows", "1",
                    "--window-steps", "3", "--strategy", "zero2", "--zero2-dtype", "fp16", "--zero2-reshard",
                    "--checkpoint", "--loss-log", "--out", out, *extra]))
    dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (FSDP2)")
def test_zero3_loss_chunk_runs(tmp_path):
    # FSDP2 with reshard after forward: the chunked head recomputes lm_head (root unit) during backward
    import json
    import socket
    import torch.multiprocessing as mp
    curves = []
    for tag, extra in (("full", ()), ("chunk", ("--loss-chunk", "16"))):
        s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
        out = str(tmp_path / f"{tag}.json")
        mp.spawn(_z3_worker, args=(port, out, extra), nprocs=1, join=True)
        res = json.loads(open(out).read())
        assert res["status"] == "ok"
        curves.append(res["loss_curve"])
    for a, b in zip(*curves):
        assert abs(a - b) < 2e-2, (a, b)  # fp16 autocast: chunked sums round differently
