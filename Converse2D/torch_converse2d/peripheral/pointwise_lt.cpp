#include "pointwise_lt.h"
#include "../runtime/mixed_io.h"
#include "../runtime/runtime.h"
#include <ATen/Context.h>
#include <ATen/core/grad_mode.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <list>
#include <mutex>
#include <unordered_map>
#include <utility>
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
    // Timing-based cuBLASLt autotuning is non-deterministic across runs; fall
    // back to ATen's deterministic GEMM contract when deterministic mode is on.
    if (at::globalContext().deterministicAlgorithms()) return false;
    const char* v = std::getenv("CONVERSE2D_CUBLASLT");
    if (!v || !*v) return true;
    return !(v[0] == '0' && v[1] == '\0') &&
           std::strcmp(v, "false") != 0 && std::strcmp(v, "FALSE") != 0 &&
           std::strcmp(v, "off") != 0 && std::strcmp(v, "OFF") != 0 &&
           std::strcmp(v, "no") != 0 && std::strcmp(v, "NO") != 0;
}

at::Tensor fallback_linear(const at::Tensor& x, const at::Tensor& w,
                           const c10::optional<at::Tensor>& bias, bool fuse_gelu) {
    const at::NoTF32Guard strict_fp32;
    at::Tensor y = at::linear(x, w, bias);
    if (fuse_gelu) return at::gelu(y);
    return y;
}

at::Tensor fallback_mm(const at::Tensor& a, const at::Tensor& b,
                       const c10::optional<at::Tensor>& bias, bool fuse_gelu) {
    const at::NoTF32Guard strict_fp32;
    at::Tensor y = at::mm(a, b);
    if (bias.has_value() && bias->defined()) y.add_(*bias);
    if (fuse_gelu) return at::gelu(y);
    return y;
}

at::Tensor fallback_wgrad(const at::Tensor& dy, const at::Tensor& x,
                          const at::Tensor* acc) {
    const at::NoTF32Guard strict_fp32;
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
    bool use_aten = false;
};

constexpr size_t kMaxLtCacheEntries = 512;

struct LtCache {
    using Entry = std::pair<GemmKey, CachedAlgo>;
    std::mutex mu;
    std::list<Entry> lru;
    std::unordered_map<GemmKey, std::list<Entry>::iterator, GemmKeyHash> map;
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

void* lt_workspace(size_t bytes, bool capturing, const at::TensorOptions& opts,
                   at::Tensor& temporary) {
    if (bytes == 0) return nullptr;
    // A captured graph can replay concurrently with work on its capture stream.
    // Keep its scratch in the graph allocator's pool.
    if (!capturing && bytes <= at::cuda::getCUDABlasLtWorkspaceSize()) {
        return at::cuda::getCUDABlasLtWorkspace();
    }
    temporary = at::empty({static_cast<int64_t>(bytes)}, opts);
    return temporary.data_ptr();
}

bool run_lt_gemm(
    const GemmKey& key,
    cublasOperation_t opA, cublasOperation_t opB,
    const void* A_ptr, cudaDataType_t A_dt, int64_t A_rows, int64_t A_cols, int64_t A_ld,
    const void* B_ptr, cudaDataType_t B_dt, int64_t B_rows, int64_t B_cols, int64_t B_ld,
    void* C_ptr, void* D_ptr, cudaDataType_t D_dt, int64_t D_rows, int64_t D_cols, int64_t D_ld,
    const void* bias_ptr, cudaDataType_t bias_dt,
    float alpha, float beta,
    const at::TensorOptions& byte_opts, const at::TensorOptions& out_opts,
    const at::Tensor* aten_a = nullptr, const at::Tensor* aten_b = nullptr,
    const at::Tensor* aten_bias = nullptr) {
    CachedAlgo chosen;
    {
        auto& cache = lt_cache();
        std::lock_guard<std::mutex> lk(cache.mu);
        auto it = cache.map.find(key);
        if (it != cache.map.end()) {
            cache.lru.splice(cache.lru.begin(), cache.lru, it->second);
            chosen = it->second->second;
        }
    }
    if (chosen.use_aten) return false;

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
        if (cublasLtMatmulDescSetAttribute(opDesc.desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(opDesc.desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_dt, sizeof(bias_dt)) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
    }

    ScopedMatrixLayout Adesc, Bdesc, Ddesc;
    if (cublasLtMatrixLayoutCreate(&Adesc.layout, A_dt, uint64_t(A_rows), uint64_t(A_cols), A_ld) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&Bdesc.layout, B_dt, uint64_t(B_rows), uint64_t(B_cols), B_ld) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&Ddesc.layout, D_dt, uint64_t(D_rows), uint64_t(D_cols), D_ld) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing = (!chosen.valid || chosen.workspace_size > 0) &&
        cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone;

    if (!chosen.valid) {
        const int cc = converse2d::device_sm_cc(key.dev);
        const size_t max_workspace = (cc >= 90 ? 32u : cc >= 80 ? 8u : 4u) * 1024u * 1024u;
        ScopedPref pref;
        if (cublasLtMatmulPreferenceCreate(&pref.pref) != CUBLAS_STATUS_SUCCESS) return false;
        if (cublasLtMatmulPreferenceSetAttribute(
                pref.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_workspace, sizeof(max_workspace)) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
        // Exclude INPLACE atomic split-K reductions to guarantee bitwise determinism.
        uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_NONE |
                            CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE |
                            CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE;
        if (cublasLtMatmulPreferenceSetAttribute(
                pref.pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask, sizeof(red_mask)) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }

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
            if (results[0].state != CUBLAS_STATUS_SUCCESS || results[0].workspaceSize > max_workspace)
                return false;
            chosen.algo = results[0].algo;
            chosen.workspace_size = results[0].workspaceSize;
            chosen.valid = true;
        } else {
            at::Tensor bench_out = (beta != 0.0f)
                ? at::zeros({D_cols, D_rows}, out_opts)
                : at::empty({D_cols, D_rows}, out_opts);
            const int probe_limit = std::min(returned, 12);
            const bool is_wgrad = (key.op_kind == 2);
            // A faster wgrad can change accumulation error by widening the
            // reduction partition. Keep at least the heuristic's split count.
            int32_t min_split_k = 0;
            if (is_wgrad && (results[0].state != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatmulAlgoConfigGetAttribute(
                    &results[0].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &min_split_k,
                    sizeof(min_split_k), nullptr) != CUBLAS_STATUS_SUCCESS)) {
                return false;
            }
            bool eligible[kMaxCandidates]{};
            size_t bench_bytes = 0;
            for (int i = 0; i < probe_limit; ++i) {
                if (results[i].state != CUBLAS_STATUS_SUCCESS || results[i].workspaceSize > max_workspace)
                    continue;
                if (min_split_k > 1) {
                    int32_t split_k = 0;
                    if (cublasLtMatmulAlgoConfigGetAttribute(
                            &results[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split_k,
                            sizeof(split_k), nullptr) != CUBLAS_STATUS_SUCCESS || split_k < min_split_k) {
                        continue;
                    }
                }
                eligible[i] = true;
                bench_bytes = std::max(bench_bytes, results[i].workspaceSize);
            }
            at::Tensor ws_buf;
            void* bench_ptr = bench_out.data_ptr();
            void* ws_ptr = lt_workspace(bench_bytes, false, byte_opts, ws_buf);

            cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
            const bool events_ok = (cudaEventCreate(&ev_start) == cudaSuccess &&
                                    cudaEventCreate(&ev_stop) == cudaSuccess);
            const auto measure = [&](const auto& launch) {
                const float failed = std::numeric_limits<float>::infinity();
                if (cudaEventRecord(ev_start, stream) != cudaSuccess) return failed;
                for (int it = 0; it < 7; ++it) {
                    if (!launch()) return failed;
                }
                float ms = 0.f;
                if (cudaEventRecord(ev_stop, stream) != cudaSuccess ||
                    cudaEventSynchronize(ev_stop) != cudaSuccess ||
                    cudaEventElapsedTime(&ms, ev_start, ev_stop) != cudaSuccess) {
                    return failed;
                }
                return ms;
            };
            const auto launch_candidate = [&](int i) {
                const size_t bytes = results[i].workspaceSize;
                return cublasLtMatmul(
                    handle, opDesc.desc, &alpha, A_ptr, Adesc.layout, B_ptr, Bdesc.layout,
                    &beta, bench_ptr, Ddesc.layout, bench_ptr, Ddesc.layout,
                    &results[i].algo, bytes ? ws_ptr : nullptr, bytes, stream) == CUBLAS_STATUS_SUCCESS;
            };
            float best_ms = std::numeric_limits<float>::infinity();
            int best_idx = -1;

            for (int i = 0; i < probe_limit; ++i) {
                if (!eligible[i] || !launch_candidate(i)) continue;
                if (!events_ok) {
                    best_idx = i;
                    break;
                }
                const float ms = measure([&] { return launch_candidate(i); });
                if (ms < best_ms) {
                    best_ms = ms;
                    best_idx = i;
                }
            }
            // Empirically compare the winning cuBLASLt kernel against the zero-cast
            // ATen fallback (covers Ampere FP32 BIAS epilogue regressions, Turing
            // GELU_BIAS epilogue fallbacks, and Hopper tall FP32 wgrad split-K).
            if (events_ok && best_idx >= 0 && aten_a && aten_b &&
                (!is_wgrad || A_dt == CUDA_R_32F)) {
                const at::NoGradGuard no_grad;
                const at::NoTF32Guard strict_fp32;
                at::Tensor bench_gelu;
                if (key.fuse_gelu) bench_gelu = at::empty_like(bench_out);
                const auto launch_aten = [&] {
                    if (key.op_kind == 0) {
                        const auto wt = aten_b->t();
                        if (aten_bias) {
                            at::addmm_out(bench_out, *aten_bias, *aten_a, wt);
                        } else {
                            at::mm_out(bench_out, *aten_a, wt);
                        }
                        if (key.fuse_gelu) at::gelu_out(bench_gelu, bench_out);
                    } else if (key.op_kind == 1) {
                        at::mm_out(bench_out, *aten_a, *aten_b);
                        if (aten_bias) bench_out.add_(*aten_bias);
                        if (key.fuse_gelu) at::gelu_out(bench_gelu, bench_out);
                    } else {
                        const auto dy_t = aten_a->t();
                        if (beta == 0.0f) {
                            at::mm_out(bench_out, dy_t, *aten_b);
                        } else {
                            bench_out.addmm_(dy_t, *aten_b);
                        }
                    }
                    return true;
                };
                launch_aten();
                const float aten_ms = measure(launch_aten);
                const float lt_ms = measure([&] { return launch_candidate(best_idx); });
                chosen.use_aten = aten_ms <= lt_ms * 1.02f &&
                                  aten_ms < std::numeric_limits<float>::infinity();
            }
            if (ev_start) cudaEventDestroy(ev_start);
            if (ev_stop) cudaEventDestroy(ev_stop);

            if (best_idx < 0) return false;
            chosen.algo = results[best_idx].algo;
            chosen.workspace_size = results[best_idx].workspaceSize;
            chosen.valid = true;

            auto& cache = lt_cache();
            std::lock_guard<std::mutex> lk(cache.mu);
            auto it = cache.map.find(key);
            if (it != cache.map.end()) {
                cache.lru.splice(cache.lru.begin(), cache.lru, it->second);
                chosen = it->second->second;
            } else {
                cache.lru.emplace_front(key, chosen);
                cache.map.emplace(key, cache.lru.begin());
                while (cache.lru.size() > kMaxLtCacheEntries) {
                    cache.map.erase(cache.lru.back().first);
                    cache.lru.pop_back();
                }
            }
            if (chosen.use_aten) return false;
        }
    }

    at::Tensor ws;
    void* ws_ptr = lt_workspace(chosen.workspace_size, capturing, byte_opts, ws);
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
                1.0f, 0.0f, byte_opts, x.options(),
                &x, &w, has_bias ? &(*bias) : nullptr)) {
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
                1.0f, 0.0f, byte_opts, a.options(),
                &a, &b, has_bias ? &(*bias) : nullptr)) {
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
                1.0f, 0.0f, byte_opts, fp32_opts, &dy, &x)) {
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
                1.0f, 1.0f, byte_opts, fp32_opts, &dy, &x)) {
            return;
        }
    }
#endif
    (void)fallback_wgrad(dy, x, &acc);
}

void clear_pointwise_lt_cache() {
#ifdef CONVERSE2D_WITH_CUDA
    auto& cache = lt_cache();
    std::lock_guard<std::mutex> lk(cache.mu);
    cache.map.clear();
    cache.lru.clear();
#endif
}

} // namespace converse2d::peripheral
