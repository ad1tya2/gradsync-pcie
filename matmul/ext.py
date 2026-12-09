"""CUTLASS Sm75 dW GEMM and mapped-host helpers.

    from matmul.ext import dw_gemm, alloc_mapped, build
    dw_gemm(dy, x, out, beta=0.0, c=None)
        dy [K, M] fp16 CUDA row-major, x [K, N] fp16 CUDA row-major.
        out is an fp16 CUDA tensor [M, N], or an int device pointer (device memory, or the
        pointer returned by cudaHostGetDevicePointer for mapped pinned host memory).
        beta 0 skips the C load; beta 1 adds C (tensor or device pointer, same shape as out).
        Launches on the current CUDA stream and does not synchronize.

    cpu, dev_ptr = alloc_mapped(numel)   # cudaHostAlloc Mapped|Portable, fp16 CPU tensor
    MappedShm(path, nbytes, create=False)  # mmap + cudaHostRegister, shared across ranks

Build: torch.utils.cpp_extension.load, CUDA_HOME from the environment, TORCH_CUDA_ARCH_LIST=7.5.
Rank 0 compiles; other ranks load the cached extension after a barrier (build()).
"""
import atexit
import ctypes
import mmap
import os

import torch

_EXT = None
_HERE = os.path.dirname(os.path.abspath(__file__))
_INC = os.path.abspath(os.path.join(_HERE, "..", "third_party", "cutlass", "include"))


def _load():
    gemm_h = os.path.join(_INC, "cutlass", "gemm", "device", "gemm.h")
    if not os.path.isfile(gemm_h):
        raise RuntimeError(f"CUTLASS headers missing ({gemm_h}). Run: bash scripts/get_cutlass.sh")
    if not os.environ.get("CUDA_HOME"):
        raise RuntimeError("CUDA_HOME is not set (e.g. /usr/local/cuda-12.6)")
    # This tree is sm_75 only (2080 Ti / 1650 Super). One arch keeps the CUTLASS build tractable.
    os.environ["TORCH_CUDA_ARCH_LIST"] = "7.5"
    from torch.utils.cpp_extension import load

    print("[dw_gemm] loading extension (a cold CUTLASS compile takes several minutes)", flush=True)
    return load(
        name="paia_dw_gemm",
        sources=[os.path.join(_HERE, "dw_gemm.cu")],
        extra_include_paths=[_INC],
        extra_cuda_cflags=[
            "-O3", "-std=c++20", "-DNDEBUG",
            "--expt-relaxed-constexpr", "--expt-extended-lambda",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_HALF2_OPERATORS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        ],
        with_cuda=True,
        verbose=os.environ.get("PAIA_EXT_VERBOSE") == "1",
    )


def ext():
    """Compiled extension. Builds on first use (or loads TORCH_EXTENSIONS_DIR)."""
    global _EXT
    if _EXT is None:
        _EXT = _load()
    return _EXT


def _stop_progress():
    if _EXT is not None:
        try:
            _EXT.progress_stop()
        except Exception:
            pass


atexit.register(_stop_progress)


def build(rank=0, group=None):
    """Multi-rank build: rank 0 compiles, everyone else loads after a barrier."""
    import torch.distributed as dist

    if rank == 0:
        ext()
    if group is not None:
        dist.barrier(group=group)
    return ext()


def _ptr(obj, what):
    if obj is None:
        return 0
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, torch.Tensor):
        if not obj.is_cuda:
            raise TypeError(f"{what} is a CPU tensor; pass the mapped device pointer, not the tensor")
        if not obj.is_contiguous():
            raise ValueError(f"{what} must be contiguous")
        return int(obj.data_ptr())
    raise TypeError(f"{what}: expected a CUDA tensor or an int device pointer")


def dw_gemm(dy, x, out, beta=0.0, c=None):
    """dW = dY^T @ X (+ beta * C). See module docstring for layouts."""
    if dy.dtype != torch.float16 or x.dtype != torch.float16:
        raise TypeError("dy and x must be fp16")
    if not dy.is_cuda or not x.is_cuda:
        raise TypeError("dy and x must be CUDA tensors")
    if not dy.is_contiguous() or not x.is_contiguous():
        raise ValueError("dy and x must be contiguous")
    if dy.dim() != 2 or x.dim() != 2:
        raise ValueError("dy is [K, M], x is [K, N]")
    k, m = dy.shape
    kx, n = x.shape
    if k != kx:
        raise ValueError("dy.shape[0] must equal x.shape[0] (K, tokens)")
    if isinstance(out, torch.Tensor):
        if out.dtype != torch.float16 or not out.is_cuda or not out.is_contiguous():
            raise ValueError("out tensor must be contiguous fp16 CUDA [M, N]")
        if tuple(out.shape) != (m, n):
            raise ValueError(f"out shape {tuple(out.shape)} != {(m, n)}")
    if beta != 0.0 and c is None:
        raise ValueError("beta != 0 requires C")
    ext().dw_gemm(_ptr(dy, "dy"), _ptr(x, "x"), _ptr(out, "out"), _ptr(c, "c"),
                  int(m), int(n), int(k), float(beta))


def alloc_mapped(numel):
    """cudaHostAlloc(Mapped|Portable) fp16 buffer. Returns (cpu_tensor, device_pointer)."""
    cpu, dev = ext().alloc_mapped(int(numel))
    return cpu, int(dev)


def cutlass_tag():
    path = os.path.join(_HERE, "..", "third_party", "cutlass", "VERSION")
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return "missing"


class MappedShm:
    """mmap a file (typically under /dev/shm) and cudaHostRegister it so every rank shares the bytes.

    create=True truncates the file to nbytes. Callers that share the file must create it on one
    rank, barrier, then construct with create=False on the others. tensor() is a CPU view; kernel
    stores go through .dev (the cudaHostGetDevicePointer). Keep this object alive while the tensor
    or the mapping is in use. close() unregisters.
    """

    def __init__(self, path, nbytes, create=False):
        self.path = path
        self.nbytes = int(nbytes)
        flags = os.O_RDWR | (os.O_CREAT | os.O_TRUNC if create else 0)
        self.fd = os.open(path, flags, 0o600)
        if create:
            os.ftruncate(self.fd, self.nbytes)
        self.mm = mmap.mmap(self.fd, self.nbytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        self.addr = ctypes.addressof(ctypes.c_char.from_buffer(self.mm))
        self.dev = int(ext().register_host(self.addr, self.nbytes))
        self._closed = False

    def tensor(self, dtype=torch.float16, count=None):
        if count is None:
            count = self.nbytes // torch.empty(0, dtype=dtype).element_size()
        return torch.frombuffer(self.mm, dtype=dtype, count=int(count))

    def close(self, unlink=False):
        if self._closed:
            return
        self._closed = True
        try:
            ext().unregister_host(self.addr)
        finally:
            self.mm.close()
            os.close(self.fd)
            if unlink:
                try:
                    os.remove(self.path)
                except OSError:
                    pass
