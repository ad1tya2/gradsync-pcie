"""Small CUDA extension for the route benchmarks (torch.utils.cpp_extension.load_inline, built once per node).

    from bench.kernels import ext, build
    build(rank, group)                # multi-rank: rank 0 compiles, the others load after a barrier
    ext().add_(dst, src)              # dst += src  (fp32 / fp16, contiguous, same device)
    ext().zc_copy(dst, src, n, ctas, threads, dst_wrap, src_wrap)
                                      # SM-driven copy of n bytes between raw addresses (device or mapped host);
                                      # wrap != 0 cycles that side through a power-of-two ring of wrap bytes
    ext().memcpy_async(dst, src, n)   # cudaMemcpyAsync(cudaMemcpyDefault) on the current stream (copy engine)
    ext().memcpy_ring(dst, src, n, chunk, dst_wrap, src_wrap)  # the same in chunks, optionally through a ring
    ext().host_device_ptr(p)          # cudaHostGetDevicePointer for registered host memory

zc_copy is the "zero-copy" path: a kernel whose loads (H2D direction) or stores (D2H direction) go straight over
PCIe to mapped pinned host memory, as NCCL's SHM transport does. memcpy_async is the copy-engine path on the same
buffers. Everything takes raw addresses so both can be pointed at exactly the same bytes.
All launches use torch's current stream, so `with torch.cuda.stream(s):` selects the stream.
"""
import os

import torch

_EXT = None

CPP = r"""
#include <torch/extension.h>
void add_(torch::Tensor dst, torch::Tensor src);
void zc_copy(int64_t dst, int64_t src, int64_t nbytes, int64_t ctas, int64_t threads, int64_t dst_wrap, int64_t src_wrap);
void memcpy_async(int64_t dst, int64_t src, int64_t nbytes);
void memcpy_ring(int64_t dst, int64_t src, int64_t nbytes, int64_t chunk, int64_t dst_wrap, int64_t src_wrap);
int64_t host_device_ptr(int64_t host_ptr);
"""

CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>

#define CK(x) do { cudaError_t e_ = (x); TORCH_CHECK(e_ == cudaSuccess, #x " failed: ", cudaGetErrorString(e_)); } while (0)

// dst += src. Vector path moves 16 bytes per load/store (float4 = 4 fp32, or 8 fp16 as 4 half2);
// fp16 is added in fp32 and rounded once per element, like a single NCCL reduction step.
__global__ void add_f32(float* __restrict__ d, const float* __restrict__ s, int64_t n, bool vec) {
    int64_t tid = blockIdx.x * (int64_t)blockDim.x + threadIdx.x, stride = (int64_t)gridDim.x * blockDim.x;
    int64_t nv = vec ? n / 4 : 0;
    for (int64_t i = tid; i < nv; i += stride) {
        float4 a = reinterpret_cast<float4*>(d)[i];
        float4 b = reinterpret_cast<const float4*>(s)[i];
        a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
        reinterpret_cast<float4*>(d)[i] = a;
    }
    for (int64_t i = nv * 4 + tid; i < n; i += stride) d[i] += s[i];
}

__global__ void add_f16(__half* __restrict__ d, const __half* __restrict__ s, int64_t n, bool vec) {
    int64_t tid = blockIdx.x * (int64_t)blockDim.x + threadIdx.x, stride = (int64_t)gridDim.x * blockDim.x;
    int64_t nv = vec ? n / 8 : 0;
    for (int64_t i = tid; i < nv; i += stride) {
        float4 a = reinterpret_cast<float4*>(d)[i];
        float4 b = reinterpret_cast<const float4*>(s)[i];
        __half2* ah = reinterpret_cast<__half2*>(&a);
        const __half2* bh = reinterpret_cast<const __half2*>(&b);
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            float2 x = __half22float2(ah[k]), y = __half22float2(bh[k]);
            ah[k] = __floats2half2_rn(x.x + y.x, x.y + y.y);
        }
        reinterpret_cast<float4*>(d)[i] = a;
    }
    for (int64_t i = nv * 8 + tid; i < n; i += stride) d[i] = __float2half(__half2float(d[i]) + __half2float(s[i]));
}

void add_(torch::Tensor dst, torch::Tensor src) {
    TORCH_CHECK(dst.is_cuda() && src.device() == dst.device(), "add_: both tensors on the same CUDA device");
    TORCH_CHECK(dst.is_contiguous() && src.is_contiguous() && dst.numel() == src.numel(), "add_: contiguous, same numel");
    TORCH_CHECK(dst.scalar_type() == src.scalar_type(), "add_: same dtype");
    int64_t n = dst.numel();
    if (n == 0) return;
    c10::cuda::CUDAGuard g(dst.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    bool vec = (reinterpret_cast<uintptr_t>(dst.data_ptr()) % 16 == 0) && (reinterpret_cast<uintptr_t>(src.data_ptr()) % 16 == 0);
    int threads = 256;
    // grid-stride loop; the cap (8 waves of 4 blocks per SM on a 68-SM 2080 Ti) is just "enough to fill any GPU here"
    int64_t blocks = std::min<int64_t>((n / 4 + threads - 1) / threads + 1, 4 * 68 * 8);
    if (dst.scalar_type() == at::kFloat)
        add_f32<<<blocks, threads, 0, stream>>>(dst.data_ptr<float>(), src.data_ptr<float>(), n, vec);
    else if (dst.scalar_type() == at::kHalf)
        add_f16<<<blocks, threads, 0, stream>>>(reinterpret_cast<__half*>(dst.data_ptr<at::Half>()),
                                               reinterpret_cast<const __half*>(src.data_ptr<at::Half>()), n, vec);
    else TORCH_CHECK(false, "add_: fp32 or fp16 only");
    CK(cudaGetLastError());
}

// Byte copy between raw addresses with 16-byte vectors; each thread keeps UNROLL loads in flight before storing,
// which matters over PCIe where every zero-copy access pays the full round trip.
#define UNROLL 4
// dmask/smask: -1 for a plain copy, or (ring size in 16-byte units) - 1 to wrap that side around a power-of-two ring
// (the reused-staging-ring experiment: same bytes moved, small host footprint, one launch).
__global__ void zc_copy_k(int4* __restrict__ d, const int4* __restrict__ s, int64_t nv, int64_t dmask, int64_t smask) {
    int64_t tid = blockIdx.x * (int64_t)blockDim.x + threadIdx.x, stride = (int64_t)gridDim.x * blockDim.x;
    int64_t i = tid;
    for (; i + (UNROLL - 1) * stride < nv; i += UNROLL * stride) {
        int4 r[UNROLL];
        #pragma unroll
        for (int k = 0; k < UNROLL; k++) r[k] = s[(i + k * stride) & smask];
        #pragma unroll
        for (int k = 0; k < UNROLL; k++) d[(i + k * stride) & dmask] = r[k];
    }
    for (; i < nv; i += stride) d[i & dmask] = s[i & smask];
}

__global__ void zc_copy_tail(char* d, const char* s, int64_t n) {
    int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i < n) d[i] = s[i];
}

static int64_t wrap_mask(int64_t wrap) {
    if (wrap == 0) return -1;
    TORCH_CHECK(wrap % 16 == 0 && ((wrap / 16) & (wrap / 16 - 1)) == 0, "zc_copy: ring size must be 16 x a power of two");
    return wrap / 16 - 1;
}

void zc_copy(int64_t dst, int64_t src, int64_t nbytes, int64_t ctas, int64_t threads, int64_t dst_wrap, int64_t src_wrap) {
    TORCH_CHECK(dst % 16 == 0 && src % 16 == 0, "zc_copy: 16-byte aligned addresses");
    TORCH_CHECK(ctas > 0 && threads > 0 && threads <= 1024, "zc_copy: bad launch shape");
    auto stream = at::cuda::getCurrentCUDAStream();
    int64_t nv = nbytes / 16, tail = nbytes - nv * 16;
    TORCH_CHECK(!(tail && (dst_wrap || src_wrap)), "zc_copy: ring mode needs nbytes % 16 == 0");
    if (nv) zc_copy_k<<<ctas, threads, 0, stream>>>(reinterpret_cast<int4*>(dst), reinterpret_cast<const int4*>(src), nv,
                                                     wrap_mask(dst_wrap), wrap_mask(src_wrap));
    if (tail) zc_copy_tail<<<1, 16, 0, stream>>>(reinterpret_cast<char*>(dst) + nv * 16, reinterpret_cast<const char*>(src) + nv * 16, tail);
    CK(cudaGetLastError());
}

void memcpy_async(int64_t dst, int64_t src, int64_t nbytes) {
    CK(cudaMemcpyAsync(reinterpret_cast<void*>(dst), reinterpret_cast<const void*>(src), nbytes, cudaMemcpyDefault,
                       at::cuda::getCurrentCUDAStream()));
}

// Copy-engine copy in `chunk`-byte pieces; a side with wrap != 0 cycles through a ring of `wrap` bytes
// (piece at offset o goes to/from o % wrap). Mirrors bench/routes.py ring_chunks(), which the tests check against.
void memcpy_ring(int64_t dst, int64_t src, int64_t nbytes, int64_t chunk, int64_t dst_wrap, int64_t src_wrap) {
    TORCH_CHECK(chunk > 0, "memcpy_ring: chunk > 0");
    TORCH_CHECK(dst_wrap % chunk == 0 && src_wrap % chunk == 0, "memcpy_ring: ring size must be a multiple of chunk");
    auto stream = at::cuda::getCurrentCUDAStream();
    for (int64_t o = 0; o < nbytes; o += chunk) {
        int64_t d = dst + (dst_wrap ? o % dst_wrap : o), s = src + (src_wrap ? o % src_wrap : o);
        CK(cudaMemcpyAsync(reinterpret_cast<void*>(d), reinterpret_cast<const void*>(s), std::min(chunk, nbytes - o),
                           cudaMemcpyDefault, stream));
    }
}

int64_t host_device_ptr(int64_t host_ptr) {
    void* d = nullptr;
    CK(cudaHostGetDevicePointer(&d, reinterpret_cast<void*>(host_ptr), 0));
    return reinterpret_cast<int64_t>(d);
}
"""


def _load(verbose=False):
    from torch.utils.cpp_extension import load_inline

    if not os.environ.get("TORCH_CUDA_ARCH_LIST") and torch.cuda.is_available():
        # build only for the GPUs present (sm_75 on 2080 Ti and 1650 Super): one arch, faster cold build
        major, minor = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    return load_inline(name="paia_bench_kernels", cpp_sources=CPP, cuda_sources=CUDA,
                       functions=["add_", "zc_copy", "memcpy_async", "memcpy_ring", "host_device_ptr"],
                       extra_cuda_cflags=["-O3"], verbose=verbose)


def ext():
    """The compiled extension (builds or loads from TORCH_EXTENSIONS_DIR on first call in this process)."""
    global _EXT
    if _EXT is None:
        _EXT = _load()
    return _EXT


def build(rank=0, group=None):
    """Multi-rank safe build: rank 0 compiles first, everyone else loads the cached .so after a barrier."""
    import torch.distributed as dist

    if rank == 0:
        ext()
    if group is not None:
        dist.barrier(group=group)
    return ext()
