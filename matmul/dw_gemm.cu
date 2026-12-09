// dW = dY^T @ X for one Linear, fp16 in, fp32 accumulate, fp16 out.
//
// dY is [K, M] row-major (K = tokens). That storage is exactly column-major A [M, K].
// X  is [K, N] row-major, which is row-major B [K, N].
// dW is [M, N] row-major. beta == 0 skips the C load; beta == 1 adds C.
// D (and C, when beta != 0) may be a device pointer or the device pointer of mapped
// pinned host memory from cudaHostGetDevicePointer.
//
// CUTLASS 2.x device API, Turing tensor-op 16x8x8 (template used for the fused send):
//   device::Gemm<half, ColumnMajor, half, RowMajor, half, RowMajor, float,
//                 OpClassTensorOp, Sm75,
//                 GemmShape<128,128,32>, GemmShape<64,64,32>, GemmShape<16,8,8>,
//                 LinearCombination<half, 8, float, float>,
//                 GemmIdentityThreadblockSwizzle, 2>
//
// Ordering for the fused send is a host progress thread: it polls cudaEventQuery and then
// release-stores a sequence number into a shared-memory flag. The GPU never waits on host memory.
// The consumer is a CPU spin (progress_wait) with a timeout.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/numeric_types.h>
#include <cutlass/layout/matrix.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>

#include <immintrin.h>

#define CK(x) do { cudaError_t e_ = (x); TORCH_CHECK(e_ == cudaSuccess, #x " failed: ", cudaGetErrorString(e_)); } while (0)

namespace {

using Element = cutlass::half_t;

using DwGemm = cutlass::gemm::device::Gemm<
    Element, cutlass::layout::ColumnMajor,
    Element, cutlass::layout::RowMajor,
    Element, cutlass::layout::RowMajor,
    float,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm75,
    cutlass::gemm::GemmShape<128, 128, 32>,
    cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<16, 8, 8>,
    cutlass::epilogue::thread::LinearCombination<Element, 8, float, float>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    2>;

template <typename T>
T* as_ptr(int64_t p) {
    return reinterpret_cast<T*>(static_cast<uintptr_t>(p));
}

struct Publisher {
    std::thread th;
    std::atomic<bool> stop{false};
    std::atomic<int> state{0};  // 0 idle, 1 armed
    std::atomic<uint32_t> seq{0};
    std::atomic<int> last_error{0};
    cudaEvent_t ev{nullptr};
    uint32_t* flag{nullptr};
    int device{0};
};

Publisher g_pub;

void publisher_loop() {
    cudaError_t set = cudaSetDevice(g_pub.device);
    if (set != cudaSuccess) {
        g_pub.last_error.store(static_cast<int>(set), std::memory_order_release);
        return;
    }
    while (!g_pub.stop.load(std::memory_order_acquire)) {
        if (g_pub.state.load(std::memory_order_acquire) != 1) {
            _mm_pause();
            continue;
        }
        uint32_t seq = g_pub.seq.load(std::memory_order_acquire);
        cudaError_t st;
        do {
            st = cudaEventQuery(g_pub.ev);
            if (st == cudaErrorNotReady) _mm_pause();
        } while (st == cudaErrorNotReady && !g_pub.stop.load(std::memory_order_relaxed));
        if (st == cudaSuccess) {
            std::atomic_thread_fence(std::memory_order_seq_cst);
            __atomic_store_n(g_pub.flag, seq, __ATOMIC_RELEASE);
            g_pub.last_error.store(0, std::memory_order_relaxed);
        } else if (st != cudaErrorNotReady) {
            g_pub.last_error.store(static_cast<int>(st), std::memory_order_release);
        }
        g_pub.state.store(0, std::memory_order_release);
    }
}

}  // namespace

void dw_gemm(int64_t dy, int64_t x, int64_t out, int64_t c,
             int64_t M, int64_t N, int64_t K, double beta_in) {
    TORCH_CHECK(M > 0 && N > 0 && K > 0, "dw_gemm: M, N, K > 0");
    TORCH_CHECK(M <= INT32_MAX && N <= INT32_MAX && K <= INT32_MAX, "dw_gemm: dim exceeds int");
    TORCH_CHECK(M % 8 == 0 && N % 8 == 0, "dw_gemm: M and N must be multiples of 8");
    TORCH_CHECK(dy && x && out, "dw_gemm: null A, B, or D");
    TORCH_CHECK(static_cast<uintptr_t>(dy) % 16 == 0 && static_cast<uintptr_t>(x) % 16 == 0 &&
                    static_cast<uintptr_t>(out) % 16 == 0,
                "dw_gemm: A, B, D must be 16-byte aligned");
    float beta = static_cast<float>(beta_in);
    Element const* Cptr = nullptr;
    if (beta != 0.f) {
        TORCH_CHECK(c, "dw_gemm: beta != 0 requires C");
        TORCH_CHECK(static_cast<uintptr_t>(c) % 16 == 0, "dw_gemm: C must be 16-byte aligned");
        Cptr = as_ptr<Element const>(c);
    }
    int m = static_cast<int>(M), n = static_cast<int>(N), k = static_cast<int>(K);
    typename DwGemm::Arguments args(
        {m, n, k},
        {as_ptr<Element const>(dy), m},   // column-major A, lda = M
        {as_ptr<Element const>(x), n},    // row-major B, ldb = N
        {Cptr, n},
        {as_ptr<Element>(out), n},
        {1.f, beta});
    DwGemm gemm;
    cutlass::Status status = DwGemm::can_implement(args);
    TORCH_CHECK(status == cutlass::Status::kSuccess, "dw_gemm can_implement: ",
                cutlass::cutlassGetStatusString(status));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    status = gemm(args, nullptr, stream);
    TORCH_CHECK(status == cutlass::Status::kSuccess, "dw_gemm run: ",
                cutlass::cutlassGetStatusString(status));
}

std::tuple<torch::Tensor, int64_t> alloc_mapped(int64_t numel) {
    TORCH_CHECK(numel > 0, "alloc_mapped: numel > 0");
    void* host = nullptr;
    CK(cudaHostAlloc(&host, static_cast<size_t>(numel) * sizeof(Element),
                     cudaHostAllocMapped | cudaHostAllocPortable));
    void* dev = nullptr;
    cudaError_t err = cudaHostGetDevicePointer(&dev, host, 0);
    if (err != cudaSuccess) {
        cudaFreeHost(host);
        TORCH_CHECK(false, "cudaHostGetDevicePointer failed: ", cudaGetErrorString(err));
    }
    auto opts = torch::TensorOptions().dtype(torch::kFloat16).device(torch::kCPU);
    torch::Tensor t = torch::from_blob(host, {numel}, [](void* p) { cudaFreeHost(p); }, opts);
    return {t, static_cast<int64_t>(reinterpret_cast<uintptr_t>(dev))};
}

int64_t register_host(int64_t ptr, int64_t nbytes) {
    TORCH_CHECK(ptr && nbytes > 0, "register_host: bad pointer or size");
    void* host = as_ptr<void>(ptr);
    CK(cudaHostRegister(host, static_cast<size_t>(nbytes),
                        cudaHostRegisterMapped | cudaHostRegisterPortable));
    void* dev = nullptr;
    cudaError_t err = cudaHostGetDevicePointer(&dev, host, 0);
    if (err != cudaSuccess) {
        cudaHostUnregister(host);
        TORCH_CHECK(false, "cudaHostGetDevicePointer failed: ", cudaGetErrorString(err));
    }
    return static_cast<int64_t>(reinterpret_cast<uintptr_t>(dev));
}

void unregister_host(int64_t ptr) {
    TORCH_CHECK(ptr, "unregister_host: null");
    CK(cudaHostUnregister(as_ptr<void>(ptr)));
}

void progress_start(int64_t flag_ptr) {
    TORCH_CHECK(flag_ptr, "progress_start: null flag");
    g_pub.flag = as_ptr<uint32_t>(flag_ptr);
    CK(cudaGetDevice(&g_pub.device));
    if (!g_pub.ev) CK(cudaEventCreateWithFlags(&g_pub.ev, cudaEventDisableTiming));
    if (!g_pub.th.joinable()) {
        g_pub.stop.store(false, std::memory_order_relaxed);
        g_pub.state.store(0, std::memory_order_relaxed);
        g_pub.th = std::thread(publisher_loop);
    }
}

void progress_record(uint32_t seq) {
    TORCH_CHECK(g_pub.th.joinable() && g_pub.ev && g_pub.flag, "progress_record: call progress_start first");
    auto t0 = std::chrono::steady_clock::now();
    while (g_pub.state.load(std::memory_order_acquire) != 0) {
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t0).count();
        TORCH_CHECK(ms < 5000, "progress_record: publisher did not go idle");
        _mm_pause();
    }
    g_pub.seq.store(seq, std::memory_order_relaxed);
    CK(cudaEventRecord(g_pub.ev, at::cuda::getCurrentCUDAStream()));
    g_pub.state.store(1, std::memory_order_release);
}

int progress_wait(int64_t flag_ptr, uint32_t seq, int timeout_ms) {
    TORCH_CHECK(flag_ptr, "progress_wait: null flag");
    auto* flag = as_ptr<uint32_t>(flag_ptr);
    pybind11::gil_scoped_release rel;
    auto t0 = std::chrono::steady_clock::now();
    while (__atomic_load_n(flag, __ATOMIC_ACQUIRE) < seq) {
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t0).count();
        if (ms >= timeout_ms) return 1;
        _mm_pause();
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return 0;
}

void progress_stop() {
    if (!g_pub.th.joinable()) return;
    g_pub.stop.store(true, std::memory_order_release);
    g_pub.th.join();
    if (g_pub.ev) {
        cudaEventDestroy(g_pub.ev);
        g_pub.ev = nullptr;
    }
    g_pub.flag = nullptr;
}

int progress_last_error() { return g_pub.last_error.load(std::memory_order_acquire); }

const char* backend() { return "cutlass-3.5.1"; }

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("dw_gemm", &dw_gemm, "dW = dY^T @ X (+ beta C); D may be a mapped host device pointer");
    m.def("alloc_mapped", &alloc_mapped, "cudaHostAlloc Mapped|Portable fp16 tensor + device pointer");
    m.def("register_host", &register_host, "cudaHostRegister Mapped|Portable, return device pointer");
    m.def("unregister_host", &unregister_host);
    m.def("progress_start", &progress_start, "host thread: cudaEventQuery -> release-store flag");
    m.def("progress_record", &progress_record, "record an event on the current stream and arm the publisher");
    m.def("progress_wait", &progress_wait, "CPU spin until *flag >= seq; 1 on timeout");
    m.def("progress_stop", &progress_stop);
    m.def("progress_last_error", &progress_last_error);
    m.def("backend", &backend);
}
