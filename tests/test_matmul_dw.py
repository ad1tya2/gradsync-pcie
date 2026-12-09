"""dw_gemm vs torch.mm. Correctness only (local GTX 1650 Super or any sm_75 GPU). Never timing.

Tile-aligned shapes (M, N multiples of the 128 CTA tile, K a multiple of 32). fp16 relative 1e-3.
beta 0 and 1, device output and mapped-host output (cudaHostAlloc Mapped|Portable).
"""
import os
import time

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")

# (M, N, K). 3072x1024 and 1024x4096 are 350M Linear dW tiles (qkv, fc_proj) with a short K.
SHAPES = [
    (128, 128, 128),
    (256, 128, 64),
    (128, 384, 96),
    (384, 256, 128),
    (1024, 1024, 128),
    (3072, 1024, 64),
    (1024, 4096, 64),
]


@pytest.fixture(scope="module")
def api():
    from matmul.ext import alloc_mapped, dw_gemm, ext
    return dw_gemm, alloc_mapped, ext()


def rel_err(got, ref):
    g = got.detach().to(device=ref.device, dtype=torch.float32).reshape(-1)
    r = ref.detach().float().reshape(-1)
    return ((g - r).norm() / r.norm().clamp(min=1e-6)).item()


def _inputs(m, n, k, seed):
    g = torch.Generator(device="cuda")
    g.manual_seed(seed)
    dy = (torch.randn(k, m, device="cuda", dtype=torch.float16, generator=g) * 0.1).contiguous()
    x = (torch.randn(k, n, device="cuda", dtype=torch.float16, generator=g) * 0.1).contiguous()
    return dy, x


def _ref(dy, x, c):
    acc = torch.mm(dy.t(), x).float()
    if c is not None:
        acc = acc + c.float()
    return acc.half()


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("beta", [0.0, 1.0])
@pytest.mark.parametrize("mapped", [False, True])
def test_dw_vs_torch(api, shape, beta, mapped):
    dw_gemm, alloc_mapped, _ = api
    m, n, k = shape
    dy, x = _inputs(m, n, k, m * 100000 + n * 100 + k + int(beta) * 3 + int(mapped))
    c = torch.randn(m, n, device="cuda", dtype=torch.float16) * 0.1 if beta else None
    ref = _ref(dy, x, c)
    hold = None
    if mapped:
        cpu, dptr = alloc_mapped(m * n)
        hold = cpu
        out = dptr
    else:
        out = torch.empty(m, n, device="cuda", dtype=torch.float16)
    dw_gemm(dy, x, out, beta=beta, c=c)
    torch.cuda.synchronize()
    got = hold.view(m, n) if mapped else out
    err = rel_err(got, ref)
    assert err <= 1e-3, f"shape {(m, n, k)} beta {beta} mapped {mapped} rel {err:.3e}"


def test_beta0_ignores_c(api):
    dw_gemm, _, _ = api
    m = n = k = 128
    dy, x = _inputs(m, n, k, 7)
    c = torch.full((m, n), 3.0, device="cuda", dtype=torch.float16)
    out = torch.empty(m, n, device="cuda", dtype=torch.float16)
    dw_gemm(dy, x, out, beta=0.0, c=c)
    torch.cuda.synchronize()
    assert rel_err(out, _ref(dy, x, None)) <= 1e-3


def test_beta1_both_mapped(api):
    """C and D both in mapped host memory (the beta=1 host partial)."""
    dw_gemm, alloc_mapped, _ = api
    m, n, k = 256, 128, 64
    dy, x = _inputs(m, n, k, 11)
    c_dev = torch.randn(m, n, device="cuda", dtype=torch.float16) * 0.1
    cpu_c, cptr = alloc_mapped(m * n)
    cpu_d, dptr = alloc_mapped(m * n)
    cpu_c.copy_(c_dev.detach().reshape(-1).cpu())
    dw_gemm(dy, x, dptr, beta=1.0, c=cptr)
    torch.cuda.synchronize()
    assert rel_err(cpu_d.view(m, n), _ref(dy, x, c_dev)) <= 1e-3


def test_progress_flag_roundtrip(api):
    _, _, ex = api
    flag = torch.zeros(32, dtype=torch.int32)  # 128 bytes, two 64-byte slots
    ex.progress_start(int(flag.data_ptr()))
    try:
        ex.progress_record(1)
        assert ex.progress_wait(int(flag.data_ptr()), 1, 5000) == 0
        assert int(flag[0].item()) == 1
        t0 = time.perf_counter()
        assert ex.progress_wait(int(flag.data_ptr()) + 64, 1, 300) == 1
        assert time.perf_counter() - t0 < 2.0
    finally:
        ex.progress_stop()


@pytest.mark.skipif(not os.path.isdir("/dev/shm"), reason="no /dev/shm")
def test_shm_register_matches_torch(api):
    dw_gemm, _, _ = api
    from matmul.ext import MappedShm

    m, n, k = 128, 128, 64
    dy, x = _inputs(m, n, k, 19)
    path = f"/dev/shm/paia_dw_test_{os.getpid()}"
    nbytes = m * n * 2
    try:
        shm = MappedShm(path, nbytes, create=True)
    except RuntimeError as e:
        pytest.skip(f"cudaHostRegister of /dev/shm failed here: {e}")
    try:
        dw_gemm(dy, x, shm.dev, beta=0.0)
        torch.cuda.synchronize()
        got = shm.tensor(count=m * n).view(m, n)
        assert rel_err(got, _ref(dy, x, None)) <= 1e-3
    finally:
        shm.close(unlink=True)
