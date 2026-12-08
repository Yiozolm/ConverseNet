#include "pointwise_lt.h"
#include "../core/mixed_io.h"
#include "../core/runtime.h"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <unordered_map>
#ifdef CONVERSE2D_WITH_CUDA
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cublasLt.h>
#include <cuda_runtime.h>
#endif

namespace converse2d::peripheral {
namespace {

bool cublaslt_enabled() {
    const char* v = std::getenv("CONVERSE2D_CUBLASLT");
    if (!v || !*v) return true;
    return !(v[0] == '0' && v[1] == '\0') &&
           std::strcmp(v, "false") != 0 && std::strcmp(v, "FALSE") != 0 &&
           std::strcmp(v, "off") != 0 && std::strcmp(v, "OFF") != 0 &&
           std::strcmp(v, "no") != 0 && std::strcmp(v, "NO") != 0;
}

at::Tensor fallback_linear(const at::Tensor& x, const at::Tensor& w,
                           const c10::optional<at::Tensor>& bias, bool fuse_gelu) {
    at::Tensor y = at::linear(x, w, bias);
    if (fuse_gelu) return at::gelu(y);
    return y;
}

at::Tensor fallback_mm(const at::Tensor& a, const at::Tensor& b,
                       const c10::optional<at::Tensor>& bias, bool fuse_gelu) {
    at::Tensor y = at::mm(a, b);
    if (bias.has_value() && bias->defined()) y.add_(*bias);
    if (fuse_gelu) return at::gelu(y);
    return y;
}

at::Tensor fallback_wgrad(const at::Tensor& dy, const at::Tensor& x,
                          const at::Tensor* acc) {
    const at::Tensor dy_f = (dy.scalar_type() == at::kFloat) ? dy : dy.to(at::kFloat);
    const at::Tensor x_f = (x.scalar_type() == at::kFloat) ? x : x.to(at::kFloat);
    if (acc && acc->defined()) {
        return acc->addmm_(dy_f.t(), x_f);
    }
    return at::mm(dy_f.t(), x_f);
}

#ifdef CONVERSE2D_WITH_CUDA

bool plain_lt_tensor(const at::Tensor& t) {
    if (!t.is_cuda() || t.layout() != c10::kStrided || !t.is_contiguous() ||
        t.is_neg() || t.is_conj()) {
        return false;
    }
    const auto st = t.scalar_type();
    if (st == at::kFloat) return true;
    if (!converse2d::runtime::mixed_io()) return false;
    const int cc = converse2d::device_sm_cc(t.get_device());
    if (st == at::kHalf) return cc >= 75;
    if (st == at::kBFloat16) return cc >= 80;
    return false;
}

cudaDataType_t to_cuda_dtype(at::ScalarType st) {
    switch (st) {
        case at::kFloat: return CUDA_R_32F;
        case at::kHalf: return CUDA_R_16F;
        case at::kBFloat16: return CUDA_R_16BF;
        default: TORCH_CHECK(false, "Unsupported dtype in pointwise_lt");
    }
}

struct GemmKey {
    int dev;
    int in_dt;
    int out_dt;
    int op_kind; // 0: linear(TN), 1: mm(NN), 2: wgrad(NT)
    int64_t M;
    int64_t N;
    int64_t K;
    uint8_t has_bias;
    uint8_t fuse_gelu;
    uint8_t beta_nonzero;

    bool operator==(const GemmKey& o) const {
        return dev == o.dev && in_dt == o.in_dt && out_dt == o.out_dt &&
               op_kind == o.op_kind && M == o.M && N == o.N && K == o.K &&
               has_bias == o.has_bias && fuse_gelu == o.fuse_gelu &&
               beta_nonzero == o.beta_nonzero;
    }
};

struct GemmKeyHash {
    size_t operator()(const GemmKey& k) const noexcept {
        size_t h = std::hash<int>{}(k.dev);
        auto mix = [&](size_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
        mix(size_t(k.in_dt));
        mix(size_t(k.out_dt));
        mix(size_t(k.op_kind));
        mix(std::hash<int64_t>{}(k.M));
        mix(std::hash<int64_t>{}(k.N));
        mix(std::hash<int64_t>{}(k.K));
        mix(size_t(k.has_bias) | (size_t(k.fuse_gelu) << 1) | (size_t(k.beta_nonzero) << 2));
        return h;
    }
};

struct CachedAlgo {
    cublasLtMatmulAlgo_t algo{};
    size_t workspace_size = 0;
    bool valid = false;
};

struct LtCache {
    std::mutex mu;
    std::unordered_map<GemmKey, CachedAlgo, GemmKeyHash> map;
};

LtCache& lt_cache() {
    static LtCache cache;
    return cache;
}

struct ScopedMatmulDesc {
    cublasLtMatmulDesc_t desc = nullptr;
    ~ScopedMatmulDesc() { if (desc) cublasLtMatmulDescDestroy(desc); }
};
struct ScopedMatrixLayout {
    cublasLtMatrixLayout_t layout = nullptr;
    ~ScopedMatrixLayout() { if (layout) cublasLtMatrixLayoutDestroy(layout); }
};
struct ScopedPref {
    cublasLtMatmulPreference_t pref = nullptr;
    ~ScopedPref() { if (pref) cublasLtMatmulPreferenceDestroy(pref); }
};

bool run_lt_gemm(
    const GemmKey& key,
    cublasOperation_t opA, cublasOperation_t opB,
    const void* A_ptr, cudaDataType_t A_dt, int64_t A_rows, int64_t A_cols, int64_t A_ld,
    const void* B_ptr, cudaDataType_t B_dt, int64_t B_rows, int64_t B_cols, int64_t B_ld,
    void* C_ptr, void* D_ptr, cudaDataType_t D_dt, int64_t D_rows, int64_t D_cols, int64_t D_ld,
    const void* bias_ptr, cudaDataType_t bias_dt,
    float alpha, float beta,
    const at::TensorOptions& byte_opts, const at::TensorOptions& out_opts) {
    cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(key.dev).stream();

    ScopedMatmulDesc opDesc;
    if (cublasLtMatmulDescCreate(&opDesc.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }
    if (cublasLtMatmulDescSetAttribute(opDesc.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(opDesc.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_DEFAULT;
    if (bias_ptr && key.fuse_gelu) epilogue = CUBLASLT_EPILOGUE_GELU_BIAS;
    else if (bias_ptr) epilogue = CUBLASLT_EPILOGUE_BIAS;
    else if (key.fuse_gelu) epilogue = CUBLASLT_EPILOGUE_GELU;
    if (epilogue != CUBLASLT_EPILOGUE_DEFAULT) {
        if (cublasLtMatmulDescSetAttribute(opDesc.desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
    }
    if (bias_ptr) {
        if (cublasLtMatmulDescSetAttribute(opDesc.desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr)) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
    }

    ScopedMatrixLayout Adesc, Bdesc, Ddesc;
    if (cublasLtMatrixLayoutCreate(&Adesc.layout, A_dt, uint64_t(A_rows), uint64_t(A_cols), A_ld) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&Bdesc.layout, B_dt, uint64_t(B_rows), uint64_t(B_cols), B_ld) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&Ddesc.layout, D_dt, uint64_t(D_rows), uint64_t(D_cols), D_ld) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }

    CachedAlgo chosen;
    {
        auto& cache = lt_cache();
        std::lock_guard<std::mutex> lk(cache.mu);
        auto it = cache.map.find(key);
        if (it != cache.map.end()) {
            chosen = it->second;
        }
    }

    if (!chosen.valid) {
        constexpr size_t kMaxWorkspace = 4u * 1024u * 1024u;
        ScopedPref pref;
        if (cublasLtMatmulPreferenceCreate(&pref.pref) != CUBLAS_STATUS_SUCCESS) return false;
        if (cublasLtMatmulPreferenceSetAttribute(
                pref.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &kMaxWorkspace, sizeof(kMaxWorkspace)) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
        // Exclude INPLACE atomic split-K reductions to guarantee bitwise determinism.
        uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_NONE |
                            CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE |
                            CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE;
        (void)cublasLtMatmulPreferenceSetAttribute(
            pref.pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask, sizeof(red_mask));

        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        const bool capturing =
            (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
             cap_status != cudaStreamCaptureStatusNone);

        constexpr int kMaxCandidates = 16;
        cublasLtMatmulHeuristicResult_t results[kMaxCandidates];
        int returned = 0;
        const int req = capturing ? 1 : kMaxCandidates;
        cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
            handle, opDesc.desc, Adesc.layout, Bdesc.layout, Ddesc.layout, Ddesc.layout,
            pref.pref, req, results, &returned);
        if (hs != CUBLAS_STATUS_SUCCESS || returned <= 0) {
            return false;
        }

        if (capturing) {
            chosen.algo = results[0].algo;
            chosen.workspace_size = results[0].workspaceSize;
            chosen.valid = true;
        } else {
            at::Tensor bench_out = (beta != 0.0f)
                ? at::zeros({D_cols, D_rows}, out_opts)
                : at::empty({D_cols, D_rows}, out_opts);
            at::Tensor ws_buf = at::empty({static_cast<int64_t>(kMaxWorkspace)}, byte_opts);
            void* bench_ptr = bench_out.data_ptr();
            void* ws_ptr = ws_buf.data_ptr();

            cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
            bool events_ok = (cudaEventCreate(&ev_start) == cudaSuccess &&
                              cudaEventCreate(&ev_stop) == cudaSuccess);
            float best_ms = std::numeric_limits<float>::infinity();
            int best_idx = -1;
            const int probe_limit = std::min(returned, 10);

            for (int i = 0; i < probe_limit; ++i) {
                if (results[i].state != CUBLAS_STATUS_SUCCESS) continue;
                const size_t ws_sz = results[i].workspaceSize;
                if (ws_sz > kMaxWorkspace) continue;
                void* cur_ws = (ws_sz > 0) ? ws_ptr : nullptr;
                // Warmup + validity check
                cublasStatus_t st = cublasLtMatmul(
                    handle, opDesc.desc, &alpha, A_ptr, Adesc.layout, B_ptr, Bdesc.layout,
                    &beta, bench_ptr, Ddesc.layout, bench_ptr, Ddesc.layout,
                    &results[i].algo, cur_ws, ws_sz, stream);
                if (st != CUBLAS_STATUS_SUCCESS) continue;
                if (!events_ok) {
                    best_idx = i;
                    break;
                }
                if (cudaEventRecord(ev_start, stream) != cudaSuccess) continue;
                bool ok = true;
                for (int it = 0; it < 3; ++it) {
                    if (cublasLtMatmul(
                            handle, opDesc.desc, &alpha, A_ptr, Adesc.layout, B_ptr, Bdesc.layout,
                            &beta, bench_ptr, Ddesc.layout, bench_ptr, Ddesc.layout,
                            &results[i].algo, cur_ws, ws_sz, stream) != CUBLAS_STATUS_SUCCESS) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) continue;
                if (cudaEventRecord(ev_stop, stream) != cudaSuccess ||
                    cudaEventSynchronize(ev_stop) != cudaSuccess) {
                    continue;
                }
                float ms = 0.f;
                if (cudaEventElapsedTime(&ms, ev_start, ev_stop) == cudaSuccess && ms < best_ms) {
                    best_ms = ms;
                    best_idx = i;
                }
            }
            if (ev_start) cudaEventDestroy(ev_start);
            if (ev_stop) cudaEventDestroy(ev_stop);

            if (best_idx < 0) return false;
            chosen.algo = results[best_idx].algo;
            chosen.workspace_size = results[best_idx].workspaceSize;
            chosen.valid = true;

            auto& cache = lt_cache();
            std::lock_guard<std::mutex> lk(cache.mu);
            cache.map[key] = chosen;
        }
    }

    at::Tensor ws;
    void* ws_ptr = nullptr;
    if (chosen.workspace_size > 0) {
        ws = at::empty({static_cast<int64_t>(chosen.workspace_size)}, byte_opts);
        ws_ptr = ws.data_ptr();
    }
    const cublasStatus_t status = cublasLtMatmul(
        handle, opDesc.desc, &alpha, A_ptr, Adesc.layout, B_ptr, Bdesc.layout,
        &beta, C_ptr, Ddesc.layout, D_ptr, Ddesc.layout,
        &chosen.algo, ws_ptr, chosen.workspace_size, stream);
    return status == CUBLAS_STATUS_SUCCESS;
}
#endif

} // namespace

at::Tensor pointwise_lt_linear(
    const at::Tensor& x, const at::Tensor& w,
    const c10::optional<at::Tensor>& bias, bool fuse_gelu) {
    TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.size(1) == w.size(1),
                "pointwise_lt_linear expects x[M,K] and w[N,K]");
#ifdef CONVERSE2D_WITH_CUDA
    const bool has_bias = bias.has_value() && bias->defined();
    if (cublaslt_enabled() && plain_lt_tensor(x) && plain_lt_tensor(w) &&
        x.scalar_type() == w.scalar_type() && x.device() == w.device() &&
        x.size(0) > 0 && w.size(0) > 0 && x.size(1) > 0 &&
        (!has_bias || (plain_lt_tensor(*bias) && bias->dim() == 1 &&
                       bias->size(0) == w.size(0) &&
                       bias->scalar_type() == x.scalar_type() &&
                       bias->device() == x.device()))) {
        c10::cuda::CUDAGuard guard(x.device());
        const int64_t M = x.size(0), K = x.size(1), N = w.size(0);
        auto out = at::empty({M, N}, x.options());
        const cudaDataType_t dt = to_cuda_dtype(x.scalar_type());
        const GemmKey key{
            int(x.get_device()), int(x.scalar_type()), int(x.scalar_type()),
            0, M, N, K, uint8_t(has_bias ? 1 : 0), uint8_t(fuse_gelu ? 1 : 0), 0u
        };
        const auto byte_opts = x.options().dtype(at::kByte);
        if (run_lt_gemm(
                key, CUBLAS_OP_T, CUBLAS_OP_N,
                w.const_data_ptr(), dt, K, N, K,
                x.const_data_ptr(), dt, K, M, K,
                out.data_ptr(), out.data_ptr(), dt, N, M, N,
                has_bias ? bias->const_data_ptr() : nullptr, dt,
                1.0f, 0.0f, byte_opts, x.options())) {
            return out;
        }
    }
#endif
    return fallback_linear(x, w, bias, fuse_gelu);
}

at::Tensor pointwise_lt_mm(
    const at::Tensor& a, const at::Tensor& b,
    const c10::optional<at::Tensor>& bias, bool fuse_gelu) {
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && a.size(1) == b.size(0),
                "pointwise_lt_mm expects a[M,K] and b[K,N]");
#ifdef CONVERSE2D_WITH_CUDA
    const bool has_bias = bias.has_value() && bias->defined();
    if (cublaslt_enabled() && plain_lt_tensor(a) && plain_lt_tensor(b) &&
        a.scalar_type() == b.scalar_type() && a.device() == b.device() &&
        a.size(0) > 0 && b.size(1) > 0 && a.size(1) > 0 &&
        (!has_bias || (plain_lt_tensor(*bias) && bias->dim() == 1 &&
                       bias->size(0) == b.size(1) &&
                       bias->scalar_type() == a.scalar_type() &&
                       bias->device() == a.device()))) {
        c10::cuda::CUDAGuard guard(a.device());
        const int64_t M = a.size(0), K = a.size(1), N = b.size(1);
        auto out = at::empty({M, N}, a.options());
        const cudaDataType_t dt = to_cuda_dtype(a.scalar_type());
        const GemmKey key{
            int(a.get_device()), int(a.scalar_type()), int(a.scalar_type()),
            1, M, N, K, uint8_t(has_bias ? 1 : 0), uint8_t(fuse_gelu ? 1 : 0), 0u
        };
        const auto byte_opts = a.options().dtype(at::kByte);
        if (run_lt_gemm(
                key, CUBLAS_OP_N, CUBLAS_OP_N,
                b.const_data_ptr(), dt, N, K, N,
                a.const_data_ptr(), dt, K, M, K,
                out.data_ptr(), out.data_ptr(), dt, N, M, N,
                has_bias ? bias->const_data_ptr() : nullptr, dt,
                1.0f, 0.0f, byte_opts, a.options())) {
            return out;
        }
    }
#endif
    return fallback_mm(a, b, bias, fuse_gelu);
}

at::Tensor pointwise_lt_wgrad(const at::Tensor& dy, const at::Tensor& x) {
    TORCH_CHECK(dy.dim() == 2 && x.dim() == 2 && dy.size(0) == x.size(0),
                "pointwise_lt_wgrad expects dy[M,N] and x[M,K]");
#ifdef CONVERSE2D_WITH_CUDA
    if (cublaslt_enabled() && plain_lt_tensor(dy) && plain_lt_tensor(x) &&
        dy.scalar_type() == x.scalar_type() && dy.device() == x.device() &&
        dy.size(0) > 0 && dy.size(1) > 0 && x.size(1) > 0) {
        c10::cuda::CUDAGuard guard(dy.device());
        const int64_t M = dy.size(0), N = dy.size(1), K = x.size(1);
        const auto fp32_opts = dy.options().dtype(at::kFloat);
        at::Tensor out = at::empty({N, K}, fp32_opts);
        const cudaDataType_t in_dt = to_cuda_dtype(dy.scalar_type());
        const GemmKey key{
            int(dy.get_device()), int(dy.scalar_type()), int(at::kFloat),
            2, M, N, K, 0u, 0u, 0u
        };
        const auto byte_opts = dy.options().dtype(at::kByte);
        if (run_lt_gemm(
                key, CUBLAS_OP_N, CUBLAS_OP_T,
                x.const_data_ptr(), in_dt, K, M, K,
                dy.const_data_ptr(), in_dt, N, M, N,
                out.data_ptr(), out.data_ptr(), CUDA_R_32F, K, N, K,
                nullptr, CUDA_R_32F,
                1.0f, 0.0f, byte_opts, fp32_opts)) {
            return out;
        }
    }
#endif
    return fallback_wgrad(dy, x, nullptr);
}

void pointwise_lt_wgrad_acc(const at::Tensor& dy, const at::Tensor& x, at::Tensor acc) {
    TORCH_CHECK(dy.dim() == 2 && x.dim() == 2 && acc.dim() == 2 &&
                dy.size(0) == x.size(0) && acc.size(0) == dy.size(1) && acc.size(1) == x.size(1),
                "pointwise_lt_wgrad_acc expects dy[M,N], x[M,K], acc[N,K]");
#ifdef CONVERSE2D_WITH_CUDA
    if (cublaslt_enabled() && plain_lt_tensor(dy) && plain_lt_tensor(x) &&
        plain_lt_tensor(acc) && acc.scalar_type() == at::kFloat &&
        dy.scalar_type() == x.scalar_type() &&
        dy.device() == x.device() && acc.device() == dy.device() &&
        dy.size(0) > 0 && dy.size(1) > 0 && x.size(1) > 0) {
        c10::cuda::CUDAGuard guard(dy.device());
        const int64_t M = dy.size(0), N = dy.size(1), K = x.size(1);
        const auto fp32_opts = dy.options().dtype(at::kFloat);
        const cudaDataType_t in_dt = to_cuda_dtype(dy.scalar_type());
        const GemmKey key{
            int(dy.get_device()), int(dy.scalar_type()), int(at::kFloat),
            2, M, N, K, 0u, 0u, 1u
        };
        const auto byte_opts = dy.options().dtype(at::kByte);
        if (run_lt_gemm(
                key, CUBLAS_OP_N, CUBLAS_OP_T,
                x.const_data_ptr(), in_dt, K, M, K,
                dy.const_data_ptr(), in_dt, N, M, N,
                acc.data_ptr(), acc.data_ptr(), CUDA_R_32F, K, N, K,
                nullptr, CUDA_R_32F,
                1.0f, 1.0f, byte_opts, fp32_opts)) {
            return;
        }
    }
#endif
    (void)fallback_wgrad(dy, x, &acc);
}

} // namespace converse2d::peripheral
