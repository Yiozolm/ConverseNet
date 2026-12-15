#include "polyphase_inference.h"

#ifdef CONVERSE2D_WITH_CUDA
#include "cost_model.h"
#include "cufftdx_infer.h"
#include "../core/cache.h"
#include "../core/cufftdx_row_tma.h"
#include "../core/runtime.h"

#include <ATen/autocast_mode.h>
#include <ATen/core/grad_mode.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <limits>
#include <list>
#include <mutex>
#include <string>

namespace converse2d::inference {
namespace {

using at::Tensor;
using converse2d::cache::Snapshot;
using converse2d::cache::fixed_parameter;
using converse2d::cache::graph_cache_active;
using converse2d::cache::retain_graph_resource;

// kForm1MaxErrBound (1e-6) and hr_fallback_numerically_safe live in cost_model.h
// so inference and training share identical condition-aware numerical safety gates.
constexpr size_t kPolyCacheMaxBytes = 128 * 1024 * 1024;
constexpr size_t kPolyCacheMaxEntries = 64;

enum class PolyMode { Auto, Off, Form1, Form1Hot, Form2b };

PolyMode query_poly_mode() {
    const char *env = std::getenv("CONVERSE2D_POLYPHASE");
    if (!env || !env[0]) return PolyMode::Auto;
    std::string s(env);
    for (char &ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (s == "0" || s == "off" || s == "false" || s == "none") return PolyMode::Off;
    if (s == "form1_hot" || s == "f1_hot" || s == "hot") return PolyMode::Form1Hot;
    if (s == "form1" || s == "f1") return PolyMode::Form1;
    if (s == "form2b" || s == "f2b") return PolyMode::Form2b;
    return PolyMode::Auto;
}

int query_poly_chunk_override() {
    const char *env = std::getenv("CONVERSE2D_POLYPHASE_CHUNK");
    if (!env || !env[0]) return 0;
    const int v = std::atoi(env);
    return v > 0 ? v : 0;
}

struct PolyTransferEntry {
    Tensor weight, bias, G;
    Snapshot weight_state, bias_state;
    double eps;
    int64_t H, W, scale, stream;
    bool inference;
    float max_err_bound;
    size_t bytes;
};

std::mutex g_poly_mutex;
std::list<PolyTransferEntry> g_poly_cache;
size_t g_poly_cache_bytes = 0;

int choose_l2_chunk(int planes, int64_t bytes_per_plane, int dev) {
    int l2_bytes = 0;
    cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev);
    if (l2_bytes <= 0 || bytes_per_plane <= 0) return planes;
    const int64_t budget = static_cast<int64_t>(l2_bytes) / 2;
    const int chunk = static_cast<int>(std::max<int64_t>(1, budget / bytes_per_plane));
    return std::min(planes, std::max(chunk, 8));
}

bool lookup_cached_transfer(
    const Tensor &weight, const Tensor &bias, double eps,
    int64_t H, int64_t W, int64_t scale, int64_t stream_id, bool inference,
    Tensor &G_out, float &err_bound_out) {
    std::lock_guard<std::mutex> lock(g_poly_mutex);
    for (auto it = g_poly_cache.begin(); it != g_poly_cache.end();) {
        if (it->weight.is_same(weight) && it->bias.is_same(bias)) {
            if (!it->weight_state.matches(weight) || !it->bias_state.matches(bias)) {
                g_poly_cache_bytes -= it->bytes;
                it = g_poly_cache.erase(it);
                continue;
            }
            if (it->eps == eps && it->H == H && it->W == W && it->scale == scale &&
                it->stream == stream_id && it->inference == inference &&
                (!it->G.defined() || it->G.device() == weight.device())) {
                g_poly_cache.splice(g_poly_cache.begin(), g_poly_cache, it);
                G_out = it->G;
                err_bound_out = it->max_err_bound;
                if (graph_cache_active && G_out.defined()) retain_graph_resource(G_out);
                return true;
            }
        }
        ++it;
    }
    return false;
}

void admit_cached_transfer(
    const Tensor &weight, const Tensor &bias, const Snapshot &ws, const Snapshot &bs,
    double eps, int64_t H, int64_t W, int64_t scale, int64_t stream_id, bool inference,
    const Tensor &G, float max_err_bound) {
    const size_t bytes = (G.defined() ? G.nbytes() : 0) + weight.nbytes() + bias.nbytes();
    if (bytes > kPolyCacheMaxBytes) return;
    std::lock_guard<std::mutex> lock(g_poly_mutex);
    if (!ws.matches(weight) || !bs.matches(bias)) return;
    for (const auto &e : g_poly_cache) {
        if (e.weight.is_same(weight) && e.bias.is_same(bias) &&
            e.eps == eps && e.H == H && e.W == W && e.scale == scale &&
            e.stream == stream_id && e.inference == inference &&
            e.weight_state.matches(weight) && e.bias_state.matches(bias)) {
            return;
        }
    }
    while (!g_poly_cache.empty() &&
           (g_poly_cache_bytes + bytes > kPolyCacheMaxBytes ||
            g_poly_cache.size() >= kPolyCacheMaxEntries)) {
        g_poly_cache_bytes -= g_poly_cache.back().bytes;
        g_poly_cache.pop_back();
    }
    g_poly_cache_bytes += bytes;
    g_poly_cache.push_front(PolyTransferEntry{
        weight, bias, G, ws, bs, eps, H, W, scale, stream_id, inference, max_err_bound, bytes});
}

Tensor run_form1_hot(
    const Tensor &y, const Tensor &w, const Tensor &G,
    int B, int C, int H, int W, int kb, int kc, int kh, int kw, int scale,
    int dev, cudaStream_t stream, int chunk_override = 0) {
    const int WH = W / 2 + 1;
    const int planes = B * C;
    auto out = at::empty({B, C, static_cast<int64_t>(H) * scale, static_cast<int64_t>(W) * scale},
                         y.options());
    const int64_t bpp = static_cast<int64_t>(H) * WH * 8 + static_cast<int64_t>(H) * W * 4;
    const int env_ch = query_poly_chunk_override();
    const int req_ch = env_ch > 0 ? env_ch : chunk_override;
    const int chunk = req_ch > 0
        ? std::clamp(req_ch, 1, planes)
        : choose_l2_chunk(planes, bpp, dev);
    auto spec = at::empty({chunk, H, WH}, y.options().dtype(at::kComplexFloat));
    auto z = at::empty({chunk, H, W}, y.options());
    for (int off = 0; off < planes; off += chunk) {
        const int cnt = std::min(chunk, planes - off);
        const float *y_ptr = y.data_ptr<float>() + static_cast<size_t>(off) * H * W;
        C10_CUDA_CHECK(polyphase_detail::launch_row_r2c(
            y_ptr, reinterpret_cast<float2 *>(spec.data_ptr()), cnt, H, W, stream));
        C10_CUDA_CHECK(polyphase_detail::launch_col_form1_hot(
            reinterpret_cast<float2 *>(spec.data_ptr()),
            reinterpret_cast<const float2 *>(G.data_ptr()),
            cnt, off, C, H, W, kb, stream));
        C10_CUDA_CHECK(polyphase_detail::launch_row_c2r(
            reinterpret_cast<const float2 *>(spec.data_ptr()),
            z.data_ptr<float>(), cnt, H, W, stream));
        C10_CUDA_CHECK(polyphase_detail::launch_spatial_reconstruct(
            y.data_ptr<float>(), z.data_ptr<float>(), w.data_ptr<float>(),
            out.data_ptr<float>(), cnt, off, C, H, W, kb, kc, kh, kw, scale, stream));
    }
    return out;
}

Tensor run_form1_cold(
    const Tensor &y, const Tensor &w, const Tensor &b, double eps,
    int B, int C, int H, int W, int kb, int kc, int kh, int kw, int scale,
    int dev, cudaStream_t stream) {
    const int WH = W / 2 + 1;
    const int planes = B * C;
    auto out = at::empty({B, C, static_cast<int64_t>(H) * scale, static_cast<int64_t>(W) * scale},
                         y.options());
    const int64_t bpp = static_cast<int64_t>(H) * WH * 8 + static_cast<int64_t>(H) * W * 4;
    const int chunk = choose_l2_chunk(planes, bpp, dev);
    auto spec = at::empty({chunk, H, WH}, y.options().dtype(at::kComplexFloat));
    auto z = at::empty({chunk, H, W}, y.options());
    for (int off = 0; off < planes; off += chunk) {
        const int cnt = std::min(chunk, planes - off);
        const float *y_ptr = y.data_ptr<float>() + static_cast<size_t>(off) * H * W;
        C10_CUDA_CHECK(polyphase_detail::launch_row_r2c(
            y_ptr, reinterpret_cast<float2 *>(spec.data_ptr()), cnt, H, W, stream));
        C10_CUDA_CHECK(polyphase_detail::launch_col_form1_cold(
            reinterpret_cast<float2 *>(spec.data_ptr()),
            w.data_ptr<float>(), b.data_ptr<float>(), eps,
            cnt, off, C, H, W, kb, kc, kh, kw, scale, stream));
        C10_CUDA_CHECK(polyphase_detail::launch_row_c2r(
            reinterpret_cast<const float2 *>(spec.data_ptr()),
            z.data_ptr<float>(), cnt, H, W, stream));
        C10_CUDA_CHECK(polyphase_detail::launch_spatial_reconstruct(
            y.data_ptr<float>(), z.data_ptr<float>(), w.data_ptr<float>(),
            out.data_ptr<float>(), cnt, off, C, H, W, kb, kc, kh, kw, scale, stream));
    }
    return out;
}

Tensor run_form2b_cold(
    const Tensor &y, const Tensor &w, const Tensor &b, double eps,
    int B, int C, int H, int W, int kb, int kc, int kh, int kw, int scale,
    int dev, cudaStream_t stream, int chunk_override = 0) {
    const int WH = W / 2 + 1;
    const int planes = B * C;
    const int s2 = scale * scale;
    auto out = at::empty({B, C, static_cast<int64_t>(H) * scale, static_cast<int64_t>(W) * scale},
                         y.options());
    const int64_t bpp = static_cast<int64_t>(H) * WH * 8 * (1 + s2);
    const int env_ch = query_poly_chunk_override();
    const int req_ch = env_ch > 0 ? env_ch : chunk_override;
    const int chunk = req_ch > 0
        ? std::clamp(req_ch, 1, planes)
        : choose_l2_chunk(planes, bpp, dev);
    auto in_spec = at::empty({chunk, H, WH}, y.options().dtype(at::kComplexFloat));
    auto phase_spec = at::empty({chunk, H, s2, WH}, y.options().dtype(at::kComplexFloat));
    const size_t hr_plane_stride = static_cast<size_t>(H) * scale * static_cast<size_t>(W) * scale;

    for (int off = 0; off < planes; off += chunk) {
        const int cnt = std::min(chunk, planes - off);
        const float *y_ptr = y.data_ptr<float>() + static_cast<size_t>(off) * H * W;
        float *out_ptr = out.data_ptr<float>() + static_cast<size_t>(off) * hr_plane_stride;
        C10_CUDA_CHECK(polyphase_detail::launch_row_r2c(
            y_ptr, reinterpret_cast<float2 *>(in_spec.data_ptr()), cnt, H, W, stream));
        C10_CUDA_CHECK(polyphase_detail::launch_col_form2b_cold(
            reinterpret_cast<const float2 *>(in_spec.data_ptr()),
            reinterpret_cast<float2 *>(phase_spec.data_ptr()),
            w.data_ptr<float>(), b.data_ptr<float>(), eps,
            cnt, off, C, H, W, kb, kc, kh, kw, scale, stream));
        C10_CUDA_CHECK(polyphase_detail::launch_row_c2r_form2b(
            reinterpret_cast<const float2 *>(phase_spec.data_ptr()),
            y_ptr, out_ptr, cnt, H, W, scale, stream));
    }
    return out;
}

} // namespace

void clear_polyphase_cache() {
    std::lock_guard<std::mutex> lock(g_poly_mutex);
    g_poly_cache.clear();
    g_poly_cache_bytes = 0;
}

void clear_polyphase_graph_bypasses() {
    std::lock_guard<std::mutex> lock(g_poly_mutex);
    for (auto it = g_poly_cache.begin(); it != g_poly_cache.end();) {
        if (!it->G.defined()) {
            g_poly_cache_bytes -= it->bytes;
            it = g_poly_cache.erase(it);
        } else {
            ++it;
        }
    }
}

Tensor polyphase_pointwise_cuda(const Tensor &x, const Tensor &weight,
                                const Tensor &bias, int64_t scale, double eps) {
    TORCH_CHECK(scale >= 2 && scale <= 4, "Path A1 requires scale in {2, 3, 4}");
    TORCH_CHECK(std::isfinite(eps) &&
                    eps >= static_cast<double>(std::numeric_limits<float>::min()) &&
                    eps <= static_cast<double>(std::numeric_limits<float>::max()),
                "Path A1 requires finite normal-range FP32 eps");
    const int64_t B = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
    const int64_t kb = weight.size(0), kc = weight.size(1);
    const int64_t kh = weight.size(2), kw = weight.size(3);
    TORCH_CHECK(kh >= 1 && kh <= 2 && kw >= 1 && kw <= 2, "Path A1 requires kh, kw in {1, 2}");
    TORCH_CHECK(x.numel() <= INT64_MAX / (scale * scale) &&
                    H <= INT64_MAX / scale && W <= INT64_MAX / scale,
                "output dimensions overflow");

    // Caller verified !differentiable; guard so frozen GradMode inputs stay inference-only.
    at::NoGradGuard no_grad;
    c10::cuda::CUDAGuard guard(x.device());
    auto stream = c10::cuda::getCurrentCUDAStream(x.get_device());
    auto y = x.resolve_neg().contiguous();
    auto w = weight.resolve_neg().contiguous();
    auto b = bias.resolve_neg().contiguous();
    auto out = at::empty({B, C, H * scale, W * scale}, y.options());
    C10_CUDA_CHECK(polyphase_detail::launch_local(
        y.data_ptr<float>(), w.data_ptr<float>(), b.data_ptr<float>(),
        static_cast<float>(eps), out.data_ptr<float>(),
        B, C, H, W, kb, kc, static_cast<int>(kh), static_cast<int>(kw),
        static_cast<int>(scale), stream));
    return out;
}

Tensor polyphase_nearest(const Tensor &x, const Tensor &weight,
                         const Tensor &bias, int64_t scale, double eps) {
    const PolyMode mode = query_poly_mode();
    if (mode == PolyMode::Off) return Tensor();
    if (!x.is_cuda() || x.scalar_type() != at::kFloat ||
        weight.scalar_type() != at::kFloat || bias.scalar_type() != at::kFloat)
        return Tensor();
    if (scale < 2 || scale > 4) return Tensor();
    if (x.layout() != c10::kStrided || weight.layout() != c10::kStrided ||
        bias.layout() != c10::kStrided || at::autocast::is_autocast_enabled(at::kCUDA))
        return Tensor();
    if (converse2d::runtime::path() == converse2d::runtime::Path::Legacy)
        return Tensor();

    const int64_t B = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
    const int64_t kb = weight.size(0), kc = weight.size(1);
    const int64_t kh = weight.size(2), kw = weight.size(3);

    // Path A1: Pointwise FFT-free path whenever kh <= 2 && kw <= 2.
    // Preserves frozen GradMode inference contract (caller already verified !differentiable).
    if (kh <= 2 && kw <= 2 &&
        eps >= static_cast<double>(std::numeric_limits<float>::min()) &&
        eps <= static_cast<double>(std::numeric_limits<float>::max())) {
        return polyphase_pointwise_cuda(x, weight, bias, scale, eps);
    }

    // Path A2 & Path B/C keep the existing frozen GradMode FFT fallback contract.
    if (at::GradMode::is_enabled())
        return Tensor();

    c10::cuda::CUDAGuard guard(x.device());
    const int dev = x.get_device();
    auto stream = c10::cuda::getCurrentCUDAStream(dev);

    // Path A2: Generalized FFT-free local spatial path whenever kh <= scale && kw <= scale.
    // Compensated FP32 pair arithmetic requires normal-range positive eps.
    if (kh <= scale && kw <= scale &&
        eps >= static_cast<double>(std::numeric_limits<float>::min()) &&
        eps <= static_cast<double>(std::numeric_limits<float>::max()) &&
        B * C <= 65535) {
        auto y = x.resolve_neg().contiguous();
        auto w = weight.resolve_neg().contiguous();
        auto b = bias.resolve_neg().contiguous();
        auto out = at::empty({B, C, H * scale, W * scale}, y.options());
        C10_CUDA_CHECK(polyphase_detail::launch_local(
            y.data_ptr<float>(), w.data_ptr<float>(), b.data_ptr<float>(),
            static_cast<float>(eps), out.data_ptr<float>(),
            B, C, H, W, kb, kc, static_cast<int>(kh), static_cast<int>(kw),
            static_cast<int>(scale), stream));
        return out;
    }

    // Path B / C: Low-resolution polyphase cuFFTDx for kh, kw <= 7 and compiled LR (H, W).
    if (kh > 7 || kw > 7 || !polyphase_detail::dx_supported(static_cast<int>(H), static_cast<int>(W)))
        return Tensor();
    if (B * C > 65535) return Tensor();

    auto y = x.resolve_neg().contiguous();
    auto w = weight.resolve_neg().contiguous();
    auto b = bias.resolve_neg().contiguous();

    const int Bi = static_cast<int>(B), Ci = static_cast<int>(C);
    const int Hi = static_cast<int>(H), Wi = static_cast<int>(W);
    const int kbi = static_cast<int>(kb), kci = static_cast<int>(kc);
    const int khi = static_cast<int>(kh), kwi = static_cast<int>(kw);
    const int si = static_cast<int>(scale);

    // Explicit debug/ablation overrides
    if (mode == PolyMode::Form2b) {
        return run_form2b_cold(y, w, b, eps, Bi, Ci, Hi, Wi, kbi, kci, khi, kwi, si, dev, stream);
    }
    if (mode == PolyMode::Form1) {
        return run_form1_cold(y, w, b, eps, Bi, Ci, Hi, Wi, kbi, kci, khi, kwi, si, dev, stream);
    }
    if (mode == PolyMode::Form1Hot && fixed_parameter(weight) && fixed_parameter(bias)) {
        const int64_t sid = stream.id();
        const bool infer_mode = c10::InferenceMode::is_enabled();
        Tensor G_cached;
        float cached_err = 0.0f;
        if (!lookup_cached_transfer(weight, bias, eps, H, W, scale, sid, infer_mode, G_cached, cached_err)) {
            const Snapshot ws(weight), bs(bias);
            const int WH = Wi / 2 + 1;
            G_cached = at::empty({kb, C, H, WH}, y.options().dtype(at::kComplexFloat));
            auto err_t = at::zeros({1}, y.options().dtype(at::kFloat));
            C10_CUDA_CHECK(polyphase_detail::launch_build_transfer(
                w.data_ptr<float>(), b.data_ptr<float>(), eps,
                reinterpret_cast<float2 *>(G_cached.data_ptr()), err_t.data_ptr<float>(),
                Bi, Ci, Hi, Wi, kbi, kci, khi, kwi, si, stream));
            const float eb = err_t.item<float>();
            admit_cached_transfer(weight, bias, ws, bs, eps, H, W, scale, sid, infer_mode, G_cached, eb);
            if (graph_cache_active) retain_graph_resource(G_cached);
        }
        const bool cap_h = c10::cuda::currentStreamCaptureStatusMayInitCtx() !=
                           c10::cuda::CaptureStatus::None;
        const auto plan_h = plan_nearest_fp32(NearestFp32Problem{
            dev, B, C, H, W, scale, khi, kwi, false, true, false, cap_h});
        return run_form1_hot(y, w, G_cached, Bi, Ci, Hi, Wi, kbi, kci, khi, kwi, si,
                             dev, stream, static_cast<int>(plan_h.chunk));
    }

    // Unified hardware-aware semi-analytical selection via cost_model.cpp (ALL s in {2, 3, 4}):
    // Competes HR fixed_filter_alias_nearest, LR PolyForm1Hot (gated by analytical
    // condition-aware error estimator <= 1e-6), and LR PolyForm2bCold on identical HwRates.
    const bool capturing = c10::cuda::currentStreamCaptureStatusMayInitCtx() !=
                           c10::cuda::CaptureStatus::None;
    const bool is_fixed = fixed_parameter(weight) && fixed_parameter(bias);
    const int64_t Hs = H * scale, Ws = W * scale;
    const bool alias_eligible =
        is_fixed && (scale == 2 || scale == 3) &&
        (kh == 3 || kh == 5 || kh == 7) && (kh == kw) &&
        x.is_contiguous() && !x.is_neg() && !x.is_conj() &&
        converse2d::runtime::path() == converse2d::runtime::Path::Fixed &&
        converse2d::fixed_filter::alias_groups(Hs, Ws, scale, /*nearest=*/true) > 0;
    const bool hr_row_dx = alias_eligible &&
        converse2d::row_tma::supported(dev, Hs, Ws, MixedDtype::Float32);

    auto make_problem = [&](bool allow_alias, bool allow_form1) {
        return NearestFp32Problem{
            dev, B, C, H, W, scale, khi, kwi, allow_alias, allow_form1, hr_row_dx, capturing};
    };

    if (is_fixed) {
        const int64_t sid = stream.id();
        const bool infer_mode = c10::InferenceMode::is_enabled();
        Tensor G_cached;
        float cached_err_bound = 0.0f;
        if (lookup_cached_transfer(weight, bias, eps, H, W, scale, sid, infer_mode,
                                   G_cached, cached_err_bound)) {
            if (!G_cached.defined()) {
                if (graph_cache_active && alias_eligible)
                    return Tensor();
            } else {
                const bool form1_safe = cached_err_bound <= kForm1MaxErrBound;
                const bool alias_safe = alias_eligible && (form1_safe || hr_fallback_numerically_safe(cached_err_bound, eps));
                const auto plan = plan_nearest_fp32(make_problem(alias_safe, form1_safe));
                if (plan.path == NearestFp32Path::AliasNearest)
                    return Tensor();
                if (plan.path == NearestFp32Path::PolyForm1Hot && form1_safe) {
                    return run_form1_hot(y, w, G_cached, Bi, Ci, Hi, Wi, kbi, kci, khi, kwi, si,
                                         dev, stream, static_cast<int>(plan.chunk));
                }
                return run_form2b_cold(y, w, b, eps, Bi, Ci, Hi, Wi, kbi, kci, khi, kwi, si,
                                       dev, stream, static_cast<int>(plan.chunk));
            }
        }
        if (!capturing) {
            const auto plan = plan_nearest_fp32(make_problem(alias_eligible, /*allow_form1=*/true));
            if (plan.path == NearestFp32Path::AliasNearest) {
                if (graph_cache_active) {
                    const Snapshot ws(weight), bs(bias);
                    admit_cached_transfer(weight, bias, ws, bs, eps, H, W, scale, sid, infer_mode, Tensor(), -1.0f);
                }
                return Tensor();
            }
            if (plan.path == NearestFp32Path::PolyForm2bCold) {
                return run_form2b_cold(y, w, b, eps, Bi, Ci, Hi, Wi, kbi, kci, khi, kwi, si,
                                       dev, stream, static_cast<int>(plan.chunk));
            }
            const Snapshot ws(weight), bs(bias);
            const int WH = Wi / 2 + 1;
            auto G = at::empty({kb, C, H, WH}, y.options().dtype(at::kComplexFloat));
            auto err_bound_t = at::zeros({1}, y.options().dtype(at::kFloat));
            C10_CUDA_CHECK(polyphase_detail::launch_build_transfer(
                w.data_ptr<float>(), b.data_ptr<float>(), eps,
                reinterpret_cast<float2 *>(G.data_ptr()), err_bound_t.data_ptr<float>(),
                Bi, Ci, Hi, Wi, kbi, kci, khi, kwi, si, stream));
            const float err_bound = err_bound_t.item<float>();
            admit_cached_transfer(weight, bias, ws, bs, eps, H, W, scale, sid, infer_mode, G, err_bound);
            if (graph_cache_active) retain_graph_resource(G);
            if (err_bound <= kForm1MaxErrBound) {
                return run_form1_hot(y, w, G, Bi, Ci, Hi, Wi, kbi, kci, khi, kwi, si,
                                     dev, stream, static_cast<int>(plan.chunk));
            }
            const bool alias_safe = alias_eligible && hr_fallback_numerically_safe(err_bound, eps);
            const auto fallback_plan = plan_nearest_fp32(make_problem(alias_safe, /*allow_form1=*/false));
            if (fallback_plan.path == NearestFp32Path::AliasNearest)
                return Tensor();
            return run_form2b_cold(y, w, b, eps, Bi, Ci, Hi, Wi, kbi, kci, khi, kwi, si,
                                   dev, stream, static_cast<int>(fallback_plan.chunk));
        }
    }

    // Dynamic kernel or cold uncached Graph capture: 0-cache, 0-sync Form 2b Cold
    const auto plan = plan_nearest_fp32(make_problem(/*allow_alias=*/false, /*allow_form1=*/false));
    return run_form2b_cold(y, w, b, eps, Bi, Ci, Hi, Wi, kbi, kci, khi, kwi, si,
                           dev, stream, static_cast<int>(plan.chunk));
}

} // namespace converse2d::inference

#else  // !CONVERSE2D_WITH_CUDA

namespace converse2d::inference {
void clear_polyphase_cache() {}
void clear_polyphase_graph_bypasses() {}
at::Tensor polyphase_nearest(const at::Tensor &, const at::Tensor &,
                             const at::Tensor &, int64_t, double) {
    return at::Tensor();
}
} // namespace converse2d::inference

#endif // CONVERSE2D_WITH_CUDA
