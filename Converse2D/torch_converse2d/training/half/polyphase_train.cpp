#include "polyphase_train.h"

#ifdef CONVERSE2D_WITH_CUDA
#include "../../core/common.h"
#include "../../core/runtime.h"
#include "../../inference/cost_model.h"
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/autograd/autograd.h>
#include <torch/csrc/autograd/custom_function.h>

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <string>

namespace converse2d::half_training {
namespace {

using at::Tensor;
using converse2d::inference::NearestTrainFallback;
using converse2d::inference::NearestTrainPlan;
using converse2d::inference::NearestTrainProblem;
using converse2d::inference::PolyTrainRecompute;

// Unified condition-aware FP32 error gates (kForm1MaxErrBound = 1e-6,
// hr_fallback_numerically_safe) are shared with inference in cost_model.h.
using converse2d::inference::hr_fallback_numerically_safe;
using converse2d::inference::kForm1MaxErrBound;
constexpr size_t kNumFwdInputs = 14;

enum class PolyTrainMode : int64_t {
    Auto = 0,
    Off = 1,
    Force = 2,
    ForceForm1 = 3,
    ForceForm2b = 4,
};

std::string lower_env(const char *name) {
    const char *env = std::getenv(name);
    if (!env || !env[0]) return {};
    std::string s(env);
    for (char &ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

PolyTrainMode query_poly_train_mode() {
    const std::string s = lower_env("CONVERSE2D_POLYPHASE_TRAIN");
    if (s.empty()) return PolyTrainMode::Auto;
    if (s == "0" || s == "off" || s == "false" || s == "none") return PolyTrainMode::Off;
    if (s == "form1" || s == "f1") return PolyTrainMode::ForceForm1;
    if (s == "form2b" || s == "f2b") return PolyTrainMode::ForceForm2b;
    if (s == "1" || s == "force" || s == "on" || s == "true") return PolyTrainMode::Force;
    return PolyTrainMode::Auto;
}

// Returns -1 for auto (use cost_model recommendation), else castable to PolyTrainRecompute.
int query_recompute_override() {
    const std::string s = lower_env("CONVERSE2D_POLYPHASE_TRAIN_RECOMPUTE");
    if (s.empty() || s == "auto") return -1;
    if (s == "0" || s == "off" || s == "false" || s == "none" || s == "save")
        return static_cast<int>(PolyTrainRecompute::SaveAll);
    if (s == "2" || s == "all" || s == "zero")
        return static_cast<int>(PolyTrainRecompute::RecomputeAll);
    if (s == "1" || s == "on" || s == "true" || s == "yz")
        return static_cast<int>(PolyTrainRecompute::RecomputeYZ);
    return -1;
}

int query_chunk_override(const char *name) {
    const char *env = std::getenv(name);
    if (!env || !env[0]) return 0;
    const int v = std::atoi(env);
    return v > 0 ? v : 0;
}

int balance_chunk(int planes, int max_chunk) {
    const int cap = std::clamp(max_chunk, 1, std::max(1, planes));
    const int nchunks = (planes + cap - 1) / cap;
    return (planes + nchunks - 1) / nchunks;
}

int choose_form2b_chunk(int planes, int64_t bytes_per_plane, int s2, int dev,
                        const char *env_name = nullptr) {
    const int max_grid = std::max(1, 65535 / std::max(1, s2));
    if (env_name) {
        const int ov = query_chunk_override(env_name);
        if (ov > 0)
            return std::clamp(ov, 1, std::min(planes, max_grid));
    }
    int l2_bytes = 0;
    cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev);
    if (l2_bytes <= 0 || bytes_per_plane <= 0)
        return balance_chunk(planes, max_grid);
    const int64_t budget = std::max<int64_t>(static_cast<int64_t>(l2_bytes) / 2, 16ll << 20);
    const int chunk = static_cast<int>(std::max<int64_t>(1, budget / bytes_per_plane));
    return balance_chunk(planes, std::min(max_grid, chunk));
}

int64_t align_even(int64_t n) { return (n + 1) & ~int64_t{1}; }

// Differentiable reference for higher-order autograd (create_graph=True).
Tensor nearest_half_reference(const Tensor &x, const Tensor &weight,
                              const Tensor &bias, int64_t scale, double eps) {
    const int64_t H = x.size(2), W = x.size(3);
    const int64_t Hs = H * scale, Ws = W * scale;
    const int64_t kh = weight.size(2), kw = weight.size(3);
    auto w64 = weight.to(at::kDouble);
    auto padded = at::constant_pad_nd(w64, {0, Ws - kw, 0, Hs - kh}, 0.0);
    auto rolled = at::roll(padded, {-(kh / 2), -(kw / 2)}, {-2, -1});
    auto k = at::fft_rfft2(rolled).to(at::kComplexFloat);
    auto y = at::fft_rfft2(x);
    auto p = at::fft_rfft2(at::upsample_nearest2d(x, {Hs, Ws}));
    auto lam = (at::sigmoid(bias.to(at::kDouble) - 9.0) + eps).to(x.scalar_type());
    auto fy = converse2d::detail::full_spectrum(y, W);
    auto fp = converse2d::detail::full_spectrum(p, Ws);
    auto fk = converse2d::detail::full_spectrum(k, Ws);
    auto power = at::real(fk).square() + at::imag(fk).square();
    auto q = (fy - converse2d::detail::alias_mean(fk * fp, scale)) /
             (converse2d::detail::alias_mean(power, scale) + lam);
    auto fz = (fp + fk.conj() * q.repeat({1, 1, scale, scale})).slice(-1, 0, Ws / 2 + 1);
    return at::fft_irfft2(fz, at::IntArrayRef({Hs, Ws}));
}

class PolyphaseNearestTrain
    : public torch::autograd::Function<PolyphaseNearestTrain> {
  public:
    static Tensor forward(torch::autograd::AutogradContext *ctx,
                          Tensor x, Tensor weight, Tensor bias,
                          int64_t scale, double eps, bool dx_train,
                          int64_t mode_int, int64_t recompute_int,
                          int64_t chunk_fwd_hint, int64_t chunk_bwd_hint,
                          int64_t chunk_f2b_fwd_hint, int64_t chunk_f2b_bwd_hint,
                          Tensor prebuilt_num, Tensor prebuilt_dhat) {
        c10::cuda::CUDAGuard guard(x.device());
        const int dev = x.get_device();
        auto stream = c10::cuda::getCurrentCUDAStream(dev).stream();
        const auto mode = static_cast<PolyTrainMode>(mode_int);
        const auto rec = static_cast<PolyTrainRecompute>(recompute_int);

        auto y = x.resolve_neg().contiguous();
        auto w = weight.resolve_neg().contiguous();
        auto b = bias.resolve_neg().contiguous();

        const int B = static_cast<int>(y.size(0));
        const int C = static_cast<int>(y.size(1));
        const int H = static_cast<int>(y.size(2));
        const int W = static_cast<int>(y.size(3));
        const int kb = static_cast<int>(w.size(0));
        const int kc = static_cast<int>(w.size(1));
        const int kh = static_cast<int>(w.size(2));
        const int kw = static_cast<int>(w.size(3));
        const int WH = W / 2 + 1;
        const size_t plane_sz = static_cast<size_t>(H) * WH;
        const int planes = B * C;
        const int s = static_cast<int>(scale);
        const int s2 = s * s;

        const bool use_dx = dx_train && poly_train_detail::dx_train_supported(H, W);
        const bool capturing = c10::cuda::currentStreamCaptureStatusMayInitCtx() !=
                               c10::cuda::CaptureStatus::None;
        const bool need_k_fwd = weight.requires_grad();
        const bool need_kb_fwd = need_k_fwd || bias.requires_grad();
        const bool save_y = (rec == PolyTrainRecompute::SaveAll) && need_kb_fwd;
        const bool save_z = (rec == PolyTrainRecompute::SaveAll) && need_k_fwd;
        const bool save_nd = (rec != PolyTrainRecompute::RecomputeAll);

        bool use_form2b = (mode == PolyTrainMode::ForceForm2b) || capturing;
        Tensor num, dhat;
        if (!use_form2b) {
            if (prebuilt_num.defined() && prebuilt_num.numel() > 0 &&
                prebuilt_dhat.defined() && prebuilt_dhat.numel() > 0) {
                num = prebuilt_num;
                dhat = prebuilt_dhat;
            } else {
                num = at::empty({kb, kc, use_dx ? WH : H, use_dx ? H : WH}, y.options().dtype(at::kComplexFloat));
                dhat = at::empty({kb, kc, use_dx ? WH : H, use_dx ? H : WH}, y.options());
                if (mode == PolyTrainMode::ForceForm1) {
                    C10_CUDA_CHECK(poly_train_detail::launch_build_num_den(
                        w.data_ptr<float>(), b.data_ptr<float>(), eps,
                        reinterpret_cast<float2 *>(num.data_ptr()), dhat.data_ptr<float>(), nullptr,
                        C, H, W, kb, kc, kh, kw, s, use_dx, stream));
                } else {
                    auto err_t = at::zeros({1}, y.options());
                    C10_CUDA_CHECK(poly_train_detail::launch_build_num_den(
                        w.data_ptr<float>(), b.data_ptr<float>(), eps,
                        reinterpret_cast<float2 *>(num.data_ptr()), dhat.data_ptr<float>(),
                        err_t.data_ptr<float>(),
                        C, H, W, kb, kc, kh, kw, s, use_dx, stream));
                    const float err_est = err_t.item<float>();
                    if (!std::isfinite(err_est) || err_est > kForm1MaxErrBound) {
                        use_form2b = true;
                        num = Tensor();
                        dhat = Tensor();
                    }
                }
            }
        }

        Tensor Y_spec;
        Tensor z;
        auto out = at::empty(
            {B, C, static_cast<int64_t>(H) * scale, static_cast<int64_t>(W) * scale},
            y.options());

        if (use_form2b) {
            const int max_grid = std::max(1, 65535 / std::max(1, s2));
            const int f2b_ov_f = query_chunk_override("CONVERSE2D_POLYPHASE_TRAIN_CHUNK_FWD");
            if (use_dx) {
                const int64_t bpp = static_cast<int64_t>(H) * WH * 8 * ((save_y ? 1 : 2) + 2 * s2) +
                                    static_cast<int64_t>(H) * W * 4 * s2;
                const int req = f2b_ov_f > 0 ? f2b_ov_f : static_cast<int>(chunk_f2b_fwd_hint);
                const int chunk = req > 0
                    ? std::clamp(req, 1, std::min(planes, max_grid))
                    : choose_form2b_chunk(planes, bpp, s2, dev);
                if (save_y)
                    Y_spec = at::empty({B, C, WH, H}, y.options().dtype(at::kComplexFloat));
                auto Y_chunk = save_y ? Tensor() : at::empty({chunk, WH, H}, y.options().dtype(at::kComplexFloat));
                auto phase_col = at::empty({chunk, s2, WH, H}, y.options().dtype(at::kComplexFloat));
                auto phase_row = at::empty({chunk, s2, H, WH}, y.options().dtype(at::kComplexFloat));
                auto phase_sp = at::empty({chunk, s2, H, W}, y.options());
                for (int off = 0; off < planes; off += chunk) {
                    const int cnt = std::min(chunk, planes - off);
                    const float *y_ptr = y.data_ptr<float>() + static_cast<size_t>(off) * H * W;
                    float2 *Y_ptr = save_y
                        ? (reinterpret_cast<float2 *>(Y_spec.data_ptr()) + static_cast<size_t>(off) * plane_sz)
                        : reinterpret_cast<float2 *>(Y_chunk.data_ptr());
                    // Reuse phase_row's first `cnt` planes as temporary row-R2C buffer (dead until col_fft_inv).
                    auto *y_row_ptr = reinterpret_cast<float2 *>(phase_row.data_ptr());
                    C10_CUDA_CHECK(poly_train_detail::launch_row_r2c(
                        y_ptr, y_row_ptr, cnt, H, W, stream));
                    C10_CUDA_CHECK(poly_train_detail::launch_col_fft_fwd(
                        y_row_ptr, Y_ptr, cnt, H, W, stream));
                    C10_CUDA_CHECK(poly_train_detail::launch_form2b_fwd_spectral(
                        Y_ptr, w.data_ptr<float>(), b.data_ptr<float>(), eps,
                        reinterpret_cast<float2 *>(phase_col.data_ptr()),
                        cnt, off, C, H, W, kb, kc, kh, kw, s, /*col_major=*/true, stream));
                    C10_CUDA_CHECK(poly_train_detail::launch_col_fft_inv(
                        reinterpret_cast<const float2 *>(phase_col.data_ptr()),
                        reinterpret_cast<float2 *>(phase_row.data_ptr()),
                        cnt * s2, H, W, stream));
                    C10_CUDA_CHECK(poly_train_detail::launch_row_c2r(
                        reinterpret_cast<const float2 *>(phase_row.data_ptr()),
                        phase_sp.data_ptr<float>(), cnt * s2, H, W, stream));
                    C10_CUDA_CHECK(poly_train_detail::launch_form2b_interleave_add(
                        y.data_ptr<float>(), phase_sp.data_ptr<float>(), out.data_ptr<float>(),
                        cnt, off, H, W, s, stream));
                }
            } else {
                const int64_t bpp = static_cast<int64_t>(H) * WH * 8 * (s2 + (save_y ? 0 : 1)) +
                                    static_cast<int64_t>(H) * W * 4 * s2;
                const int req = f2b_ov_f > 0 ? f2b_ov_f : static_cast<int>(chunk_f2b_fwd_hint);
                const int chunk = req > 0
                    ? std::clamp(req, 1, std::min(planes, max_grid))
                    : choose_form2b_chunk(planes, bpp, s2, dev);
                if (save_y)
                    Y_spec = converse2d::runtime::own_rfft2(y);
                auto y_flat = save_y ? Tensor() : y.view({planes, 1, H, W});
                for (int off = 0; off < planes; off += chunk) {
                    const int cnt = std::min(chunk, planes - off);
                    Tensor Y_chunk = save_y
                        ? Tensor()
                        : converse2d::runtime::own_rfft2(y_flat.narrow(0, off, cnt));
                    const float2 *Y_ptr = save_y
                        ? (reinterpret_cast<const float2 *>(Y_spec.data_ptr()) + static_cast<size_t>(off) * plane_sz)
                        : reinterpret_cast<const float2 *>(Y_chunk.data_ptr());
                    auto phase_spec = at::empty({cnt, s2, H, WH}, y.options().dtype(at::kComplexFloat));
                    C10_CUDA_CHECK(poly_train_detail::launch_form2b_fwd_spectral(
                        Y_ptr, w.data_ptr<float>(), b.data_ptr<float>(), eps,
                        reinterpret_cast<float2 *>(phase_spec.data_ptr()),
                        cnt, off, C, H, W, kb, kc, kh, kw, s, /*col_major=*/false, stream));
                    auto phase_sp = converse2d::runtime::direct_irfft2_unscaled(phase_spec, W);
                    C10_CUDA_CHECK(poly_train_detail::launch_form2b_interleave_add(
                        y.data_ptr<float>(), phase_sp.data_ptr<float>(), out.data_ptr<float>(),
                        cnt, off, H, W, s, stream));
                }
            }
            // Save original (x, weight, bias) to preserve autograd graph and in-place version counters.
            ctx->save_for_backward({x, weight, bias, Tensor(), save_y ? Y_spec : Tensor(), Tensor(), Tensor()});
        } else {
            if (use_dx) {
                const int ov_f = query_chunk_override("CONVERSE2D_POLYPHASE_TRAIN_CHUNK_FWD");
                const int chunk = ov_f > 0
                    ? std::clamp(ov_f, 1, planes)
                    : std::clamp<int>(
                        static_cast<int>(chunk_fwd_hint > 0 ? chunk_fwd_hint : planes), 1, planes);
                if (save_y)
                    Y_spec = at::empty({B, C, WH, H}, y.options().dtype(at::kComplexFloat));
                if (save_z)
                    z = at::empty({B, C, H, W}, y.options());
                auto spec = at::empty({chunk, H, WH}, y.options().dtype(at::kComplexFloat));
                auto z_chunk = save_z ? Tensor() : at::empty({chunk, H, W}, y.options());
                for (int off = 0; off < planes; off += chunk) {
                    const int cnt = std::min(chunk, planes - off);
                    const float *y_ptr = y.data_ptr<float>() + static_cast<size_t>(off) * H * W;
                    float2 *Y_ptr = save_y
                        ? (reinterpret_cast<float2 *>(Y_spec.data_ptr()) + static_cast<size_t>(off) * plane_sz)
                        : nullptr;
                    float *z_ptr = save_z
                        ? (z.data_ptr<float>() + static_cast<size_t>(off) * H * W)
                        : z_chunk.data_ptr<float>();
                    C10_CUDA_CHECK(poly_train_detail::launch_row_r2c(
                        y_ptr, reinterpret_cast<float2 *>(spec.data_ptr()), cnt, H, W, stream));
                    C10_CUDA_CHECK(poly_train_detail::launch_col_train_fwd(
                        reinterpret_cast<float2 *>(spec.data_ptr()), Y_ptr,
                        reinterpret_cast<const float2 *>(num.data_ptr()),
                        dhat.data_ptr<float>(), b.data_ptr<float>(), eps,
                        cnt, off, C, H, W, kb, kc, stream));
                    C10_CUDA_CHECK(poly_train_detail::launch_row_c2r(
                        reinterpret_cast<const float2 *>(spec.data_ptr()), z_ptr, cnt, H, W, stream));
                    C10_CUDA_CHECK(poly_train_detail::launch_spatial_reconstruct(
                        y.data_ptr<float>(), z_ptr, w.data_ptr<float>(), out.data_ptr<float>(),
                        cnt, off, C, H, W, kb, kc, kh, kw, s, stream));
                }
            } else {
                Y_spec = converse2d::runtime::own_rfft2(y);
                auto Z_spec = at::empty_like(Y_spec);
                C10_CUDA_CHECK(poly_train_detail::launch_fwd_spectral_solve(
                    reinterpret_cast<const float2 *>(Y_spec.data_ptr()),
                    reinterpret_cast<const float2 *>(num.data_ptr()),
                    dhat.data_ptr<float>(), b.data_ptr<float>(), eps,
                    reinterpret_cast<float2 *>(Z_spec.data_ptr()),
                    B, C, H, W, kb, kc, stream));
                if (!save_y)
                    Y_spec = Tensor();
                z = converse2d::runtime::direct_irfft2_unscaled(Z_spec, W);
                Z_spec = Tensor();
                C10_CUDA_CHECK(poly_train_detail::launch_spatial_reconstruct(
                    y.data_ptr<float>(), z.data_ptr<float>(), w.data_ptr<float>(), out.data_ptr<float>(),
                    planes, 0, C, H, W, kb, kc, kh, kw, s, stream));
            }
            // Save original (x, weight, bias) to preserve autograd graph and in-place version counters.
            ctx->save_for_backward({
                x, weight, bias,
                save_z ? z : Tensor(),
                save_y ? Y_spec : Tensor(),
                save_nd ? num : Tensor(),
                save_nd ? dhat : Tensor(),
            });
        }

        ctx->saved_data["scale"] = scale;
        ctx->saved_data["eps"] = eps;
        ctx->saved_data["dx_train"] = use_dx;
        ctx->saved_data["use_form2b"] = use_form2b;
        ctx->saved_data["chunk_bwd"] = chunk_bwd_hint;
        ctx->saved_data["chunk_f2b_bwd"] = chunk_f2b_bwd_hint;
        return out;
    }

    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext *ctx,
        torch::autograd::variable_list incoming) {
        const auto saved = ctx->get_saved_variables();
        const Tensor &x = saved[0], &weight = saved[1], &bias = saved[2];
        const int64_t scale = ctx->saved_data["scale"].toInt();
        const double eps = ctx->saved_data["eps"].toDouble();
        const bool use_dx = ctx->saved_data["dx_train"].toBool();
        const bool use_form2b = ctx->saved_data["use_form2b"].toBool();
        const int64_t chunk_bwd_hint = ctx->saved_data["chunk_bwd"].toInt();
        const int64_t chunk_f2b_bwd_hint = ctx->saved_data["chunk_f2b_bwd"].toInt();

        c10::cuda::CUDAGuard guard(x.device());
        torch::autograd::variable_list result(kNumFwdInputs);

        if (at::GradMode::is_enabled()) {
            std::vector<Tensor> proxy = {x.view_as(x), weight.view_as(weight), bias.view_as(bias)};
            std::vector<Tensor> req;
            for (int i = 0; i < 3; ++i)
                if (ctx->needs_input_grad(i))
                    req.push_back(proxy[i]);
            if (!req.empty()) {
                auto ref = nearest_half_reference(proxy[0], proxy[1], proxy[2], scale, eps);
                auto grads = torch::autograd::grad({ref}, req, {incoming[0]}, true, true, true);
                int j = 0;
                for (int i = 0; i < 3; ++i)
                    if (ctx->needs_input_grad(i))
                        result[i] = grads[j++];
            }
            return result;
        }

        const bool need_y = ctx->needs_input_grad(0);
        const bool need_k = ctx->needs_input_grad(1);
        const bool need_b = ctx->needs_input_grad(2);
        const bool need_kb = need_k || need_b;
        if (!(need_y || need_kb))
            return result;

        const int dev = x.get_device();
        auto stream = c10::cuda::getCurrentCUDAStream(dev).stream();
        auto g = incoming[0].resolve_neg().contiguous();
        auto w = weight.resolve_neg().contiguous();
        auto b = bias.resolve_neg().contiguous();

        const int B = static_cast<int>(x.size(0));
        const int C = static_cast<int>(x.size(1));
        const int H = static_cast<int>(x.size(2));
        const int W = static_cast<int>(x.size(3));
        const int kb = static_cast<int>(w.size(0));
        const int kc = static_cast<int>(w.size(1));
        const int kh = static_cast<int>(w.size(2));
        const int kw = static_cast<int>(w.size(3));
        const int WH = W / 2 + 1;
        const size_t plane_sz = static_cast<size_t>(H) * WH;
        const int planes = B * C;
        const int s = static_cast<int>(scale);
        const int s2 = s * s;

        // Consolidate all FP64/complex128 reduction accumulators into one 16-byte-aligned zero allocation.
        const int n_p = (s == 4) ? 2 : ((s == 3) ? 3 : 4);
        const int64_t n_dlam = need_b ? align_even(C) : 0;
        const int64_t n_np = need_k ? (static_cast<int64_t>(kb) * kc * WH * 8) : 0;
        const int64_t n_qdp = need_k ? (static_cast<int64_t>(kb) * kc * WH * 8) : 0;
        const int64_t n_t1 = need_k
            ? (use_form2b
                ? (static_cast<int64_t>(kb) * kc * WH * s2 * n_p * 2)
                : align_even(static_cast<int64_t>(kb) * kc * kh * kw))
            : 0;
        const int64_t total_acc = n_dlam + n_np + n_qdp + n_t1;
        Tensor acc_buf = total_acc > 0 ? at::zeros({total_acc}, w.options().dtype(at::kDouble)) : Tensor();
        double *acc_ptr = total_acc > 0 ? acc_buf.data_ptr<double>() : nullptr;
        double *dlam_ptr = need_b ? acc_ptr : nullptr;
        double2 *np_ptr = need_k ? reinterpret_cast<double2 *>(acc_ptr + n_dlam) : nullptr;
        double2 *qdp_ptr = need_k ? reinterpret_cast<double2 *>(acc_ptr + n_dlam + n_np) : nullptr;
        double *t1_ptr = (need_k && !use_form2b) ? (acc_ptr + n_dlam + n_np + n_qdp) : nullptr;
        double2 *t1_p_ptr = (need_k && use_form2b)
            ? reinterpret_cast<double2 *>(acc_ptr + n_dlam + n_np + n_qdp) : nullptr;

        // `dy` stores the nearest-neighbor skip sum first and accumulates irfft(dY) in-place.
        Tensor dy = need_y ? at::empty({B, C, H, W}, w.options()) : Tensor();
        Tensor dk = need_k ? at::empty({kb, kc, kh, kw}, w.options()) : Tensor();
        Tensor db = need_b ? at::empty({1, C, 1, 1}, b.options()) : Tensor();

        const Tensor &saved_z = saved[3];
        const Tensor &saved_Y = saved[4];

        if (use_form2b) {
            const bool has_saved_y = saved_Y.defined();
            const bool recomp_y = need_kb && !has_saved_y;
            Tensor y_contig = recomp_y ? x.resolve_neg().contiguous() : Tensor();
            const int max_grid = std::max(1, 65535 / std::max(1, s2));
            const int f2b_ov_b = query_chunk_override("CONVERSE2D_POLYPHASE_TRAIN_CHUNK_BWD");

            if (use_dx) {
                const int64_t bpp = static_cast<int64_t>(H) * WH * 8 * (2 * s2 + (need_y ? 2 : 0) + (recomp_y ? 1 : 0)) +
                                    static_cast<int64_t>(H) * W * 4 * s2 +
                                    (need_k ? static_cast<int64_t>(H) * WH * 16 : 0);
                const int req = f2b_ov_b > 0 ? f2b_ov_b : static_cast<int>(chunk_f2b_bwd_hint);
                const int chunk = req > 0
                    ? std::clamp(req, 1, std::min(planes, max_grid))
                    : choose_form2b_chunk(planes, bpp, s2, dev);
                auto g_phases = at::empty({chunk, s2, H, W}, w.options());
                auto g_row_spec = at::empty({chunk, s2, H, WH}, w.options().dtype(at::kComplexFloat));
                auto G_col_spec = at::empty({chunk, s2, WH, H}, w.options().dtype(at::kComplexFloat));
                auto Y_chunk = recomp_y ? at::empty({chunk, WH, H}, w.options().dtype(at::kComplexFloat)) : Tensor();
                auto dY_col = need_y ? at::empty({chunk, WH, H}, w.options().dtype(at::kComplexFloat)) : Tensor();
                auto dY_row = need_y ? at::empty({chunk, H, WH}, w.options().dtype(at::kComplexFloat)) : Tensor();
                auto Z_buf = need_k ? at::empty({chunk, WH, H}, w.options().dtype(at::kComplexDouble)) : Tensor();
                for (int off = 0; off < planes; off += chunk) {
                    const int cnt = std::min(chunk, planes - off);
                    const float2 *Y_ptr = nullptr;
                    if (need_kb) {
                        if (recomp_y) {
                            const float *y_ptr = y_contig.data_ptr<float>() + static_cast<size_t>(off) * H * W;
                            auto *tmp_row = reinterpret_cast<float2 *>(g_row_spec.data_ptr());
                            C10_CUDA_CHECK(poly_train_detail::launch_row_r2c(
                                y_ptr, tmp_row, cnt, H, W, stream));
                            C10_CUDA_CHECK(poly_train_detail::launch_col_fft_fwd(
                                tmp_row, reinterpret_cast<float2 *>(Y_chunk.data_ptr()),
                                cnt, H, W, stream));
                            Y_ptr = reinterpret_cast<const float2 *>(Y_chunk.data_ptr());
                        } else {
                            Y_ptr = reinterpret_cast<const float2 *>(saved_Y.data_ptr()) +
                                    static_cast<size_t>(off) * plane_sz;
                        }
                    }
                    C10_CUDA_CHECK(poly_train_detail::launch_form2b_deinterleave_g(
                        g.data_ptr<float>(), g_phases.data_ptr<float>(),
                        need_y ? dy.data_ptr<float>() : nullptr,
                        cnt, off, H, W, s, need_y, stream));
                    C10_CUDA_CHECK(poly_train_detail::launch_row_r2c(
                        g_phases.data_ptr<float>(),
                        reinterpret_cast<float2 *>(g_row_spec.data_ptr()),
                        cnt * s2, H, W, stream));
                    C10_CUDA_CHECK(poly_train_detail::launch_col_fft_fwd(
                        reinterpret_cast<const float2 *>(g_row_spec.data_ptr()),
                        reinterpret_cast<float2 *>(G_col_spec.data_ptr()),
                        cnt * s2, H, W, stream));
                    C10_CUDA_CHECK(poly_train_detail::launch_form2b_bwd_spectral(
                        reinterpret_cast<const float2 *>(G_col_spec.data_ptr()), Y_ptr,
                        w.data_ptr<float>(), b.data_ptr<float>(), eps,
                        need_y ? reinterpret_cast<float2 *>(dY_col.data_ptr()) : nullptr,
                        need_k ? reinterpret_cast<double2 *>(Z_buf.data_ptr()) : nullptr,
                        dlam_ptr, np_ptr, qdp_ptr,
                        cnt, off, C, H, W, kb, kc, kh, kw, s,
                        /*col_major=*/true, need_y, need_k, need_b, stream));
                    if (need_k) {
                        C10_CUDA_CHECK(poly_train_detail::launch_form2b_bwd_t1(
                            reinterpret_cast<const float2 *>(G_col_spec.data_ptr()),
                            reinterpret_cast<const double2 *>(Z_buf.data_ptr()),
                            t1_p_ptr, cnt, off, C, H, W, kb, kc, s, /*col_major=*/true, stream));
                    }
                    if (need_y) {
                        C10_CUDA_CHECK(poly_train_detail::launch_col_fft_inv(
                            reinterpret_cast<const float2 *>(dY_col.data_ptr()),
                            reinterpret_cast<float2 *>(dY_row.data_ptr()),
                            cnt, H, W, stream));
                        float *dy_ptr = dy.data_ptr<float>() + static_cast<size_t>(off) * H * W;
                        C10_CUDA_CHECK(poly_train_detail::launch_row_c2r_add_inplace(
                            reinterpret_cast<const float2 *>(dY_row.data_ptr()),
                            dy_ptr, cnt, H, W, stream));
                    }
                }
            } else {
                const int64_t bpp = static_cast<int64_t>(H) * WH * 8 * (s2 + (need_y ? 1 : 0) + (recomp_y ? 1 : 0)) +
                                    static_cast<int64_t>(H) * W * 4 * s2 +
                                    (need_k ? static_cast<int64_t>(H) * WH * 16 : 0);
                const int req = f2b_ov_b > 0 ? f2b_ov_b : static_cast<int>(chunk_f2b_bwd_hint);
                const int chunk = req > 0
                    ? std::clamp(req, 1, std::min(planes, max_grid))
                    : choose_form2b_chunk(planes, bpp, s2, dev);
                auto dy_flat = need_y ? dy.view({planes, H, W}) : Tensor();
                auto y_flat = recomp_y ? y_contig.view({planes, 1, H, W}) : Tensor();
                for (int off = 0; off < planes; off += chunk) {
                    const int cnt = std::min(chunk, planes - off);
                    Tensor Y_chunk;
                    const float2 *Y_ptr = nullptr;
                    if (need_kb) {
                        if (recomp_y) {
                            Y_chunk = converse2d::runtime::own_rfft2(y_flat.narrow(0, off, cnt));
                            Y_ptr = reinterpret_cast<const float2 *>(Y_chunk.data_ptr());
                        } else {
                            Y_ptr = reinterpret_cast<const float2 *>(saved_Y.data_ptr()) +
                                    static_cast<size_t>(off) * plane_sz;
                        }
                    }
                    auto g_phases = at::empty({cnt, s2, H, W}, w.options());
                    C10_CUDA_CHECK(poly_train_detail::launch_form2b_deinterleave_g(
                        g.data_ptr<float>(), g_phases.data_ptr<float>(),
                        need_y ? dy.data_ptr<float>() : nullptr,
                        cnt, off, H, W, s, need_y, stream));
                    auto G_spec = converse2d::runtime::own_rfft2(g_phases);
                    g_phases = Tensor();
                    auto dY_spec = need_y ? at::empty({cnt, 1, H, WH}, w.options().dtype(at::kComplexFloat)) : Tensor();
                    auto Z_buf = need_k ? at::empty({cnt, H, WH}, w.options().dtype(at::kComplexDouble)) : Tensor();
                    C10_CUDA_CHECK(poly_train_detail::launch_form2b_bwd_spectral(
                        reinterpret_cast<const float2 *>(G_spec.data_ptr()), Y_ptr,
                        w.data_ptr<float>(), b.data_ptr<float>(), eps,
                        need_y ? reinterpret_cast<float2 *>(dY_spec.data_ptr()) : nullptr,
                        need_k ? reinterpret_cast<double2 *>(Z_buf.data_ptr()) : nullptr,
                        dlam_ptr, np_ptr, qdp_ptr,
                        cnt, off, C, H, W, kb, kc, kh, kw, s,
                        /*col_major=*/false, need_y, need_k, need_b, stream));
                    if (need_k) {
                        C10_CUDA_CHECK(poly_train_detail::launch_form2b_bwd_t1(
                            reinterpret_cast<const float2 *>(G_spec.data_ptr()),
                            reinterpret_cast<const double2 *>(Z_buf.data_ptr()),
                            t1_p_ptr, cnt, off, C, H, W, kb, kc, s, /*col_major=*/false, stream));
                    }
                    if (need_y) {
                        auto dy_solve = converse2d::runtime::direct_irfft2_unscaled(dY_spec, W).view({cnt, H, W});
                        dy_flat.narrow(0, off, cnt).add_(dy_solve);
                    }
                }
            }

            if (need_kb) {
                C10_CUDA_CHECK(poly_train_detail::launch_finalize_grads(
                    w.data_ptr<float>(), b.data_ptr<float>(),
                    nullptr, t1_p_ptr, dlam_ptr, np_ptr, qdp_ptr,
                    need_k ? dk.data_ptr<float>() : nullptr,
                    need_b ? db.data_ptr<float>() : nullptr,
                    C, H, W, kb, kc, kh, kw, s, need_k, need_b, stream));
            }
        } else {
            Tensor num = saved[5];
            Tensor dhat = saved[6];
            if (!num.defined() || !dhat.defined()) {
                num = at::empty({kb, kc, use_dx ? WH : H, use_dx ? H : WH}, w.options().dtype(at::kComplexFloat));
                dhat = at::empty({kb, kc, use_dx ? WH : H, use_dx ? H : WH}, w.options());
                C10_CUDA_CHECK(poly_train_detail::launch_build_num_den(
                    w.data_ptr<float>(), b.data_ptr<float>(), eps,
                    reinterpret_cast<float2 *>(num.data_ptr()), dhat.data_ptr<float>(), nullptr,
                    C, H, W, kb, kc, kh, kw, s, use_dx, stream));
            }

            const bool has_saved_y = saved_Y.defined();
            const bool has_saved_z = saved_z.defined();
            const bool need_recomp_y = need_kb && !has_saved_y;
            const bool need_recomp_z = need_k && !has_saved_z;

            if (use_dx) {
                const bool need_recomp_fwd = need_recomp_y || need_recomp_z;
                Tensor y_contig = need_recomp_fwd ? x.resolve_neg().contiguous() : Tensor();
                const int ov_b = query_chunk_override("CONVERSE2D_POLYPHASE_TRAIN_CHUNK_BWD");
                const int chunk = ov_b > 0
                    ? std::clamp(ov_b, 1, planes)
                    : std::clamp<int>(
                        static_cast<int>(chunk_bwd_hint > 0 ? chunk_bwd_hint : planes), 1, planes);
                auto spec = at::empty({chunk, H, WH}, w.options().dtype(at::kComplexFloat));
                auto dz_chunk = at::empty({chunk, H, W}, w.options());
                auto Y_chunk = need_recomp_y ? at::empty({chunk, WH, H}, w.options().dtype(at::kComplexFloat)) : Tensor();
                auto z_chunk = need_recomp_z ? at::empty({chunk, H, W}, w.options()) : Tensor();

                for (int off = 0; off < planes; off += chunk) {
                    const int cnt = std::min(chunk, planes - off);
                    if (need_recomp_fwd) {
                        const float *y_ptr = y_contig.data_ptr<float>() + static_cast<size_t>(off) * H * W;
                        C10_CUDA_CHECK(poly_train_detail::launch_row_r2c(
                            y_ptr, reinterpret_cast<float2 *>(spec.data_ptr()), cnt, H, W, stream));
                        C10_CUDA_CHECK(poly_train_detail::launch_col_train_fwd(
                            reinterpret_cast<float2 *>(spec.data_ptr()),
                            need_recomp_y ? reinterpret_cast<float2 *>(Y_chunk.data_ptr()) : nullptr,
                            reinterpret_cast<const float2 *>(num.data_ptr()),
                            dhat.data_ptr<float>(), b.data_ptr<float>(), eps,
                            cnt, off, C, H, W, kb, kc, stream));
                        if (need_recomp_z) {
                            C10_CUDA_CHECK(poly_train_detail::launch_row_c2r(
                                reinterpret_cast<const float2 *>(spec.data_ptr()),
                                z_chunk.data_ptr<float>(), cnt, H, W, stream));
                        }
                    }
                    const float *z_ptr = !need_k
                        ? nullptr
                        : (has_saved_z
                            ? (saved_z.data_ptr<float>() + static_cast<size_t>(off) * H * W)
                            : z_chunk.data_ptr<float>());
                    C10_CUDA_CHECK(poly_train_detail::launch_spatial_backward_fused(
                        g.data_ptr<float>(), z_ptr, w.data_ptr<float>(),
                        need_y ? dy.data_ptr<float>() : nullptr,
                        dz_chunk.data_ptr<float>(), t1_ptr,
                        cnt, off, C, H, W, kb, kc, kh, kw, s, need_y, need_k, stream));
                    C10_CUDA_CHECK(poly_train_detail::launch_row_r2c(
                        dz_chunk.data_ptr<float>(), reinterpret_cast<float2 *>(spec.data_ptr()),
                        cnt, H, W, stream));
                    const float2 *Y_ptr = !need_kb
                        ? nullptr
                        : (has_saved_y
                            ? (reinterpret_cast<const float2 *>(saved_Y.data_ptr()) + static_cast<size_t>(off) * plane_sz)
                            : reinterpret_cast<const float2 *>(Y_chunk.data_ptr()));
                    C10_CUDA_CHECK(poly_train_detail::launch_col_train_bwd(
                        reinterpret_cast<float2 *>(spec.data_ptr()), Y_ptr,
                        reinterpret_cast<const float2 *>(num.data_ptr()),
                        dhat.data_ptr<float>(), b.data_ptr<float>(), eps,
                        dlam_ptr, np_ptr, qdp_ptr,
                        cnt, off, C, H, W, kb, kc, s,
                        need_y, need_k, need_b, stream));
                    if (need_y) {
                        float *dy_ptr = dy.data_ptr<float>() + static_cast<size_t>(off) * H * W;
                        C10_CUDA_CHECK(poly_train_detail::launch_row_c2r_add_inplace(
                            reinterpret_cast<const float2 *>(spec.data_ptr()),
                            dy_ptr, cnt, H, W, stream));
                    }
                }
            } else {
                Tensor Y_work = saved_Y;
                Tensor z_work = saved_z;
                if (need_kb && !Y_work.defined()) {
                    auto y_contig = x.resolve_neg().contiguous();
                    Y_work = converse2d::runtime::own_rfft2(y_contig);
                }
                if (need_k && !z_work.defined()) {
                    auto Z_spec = at::empty_like(Y_work);
                    C10_CUDA_CHECK(poly_train_detail::launch_fwd_spectral_solve(
                        reinterpret_cast<const float2 *>(Y_work.data_ptr()),
                        reinterpret_cast<const float2 *>(num.data_ptr()),
                        dhat.data_ptr<float>(), b.data_ptr<float>(), eps,
                        reinterpret_cast<float2 *>(Z_spec.data_ptr()),
                        B, C, H, W, kb, kc, stream));
                    z_work = converse2d::runtime::direct_irfft2_unscaled(Z_spec, W);
                }
                auto dz = at::empty({B, C, H, W}, w.options());
                C10_CUDA_CHECK(poly_train_detail::launch_spatial_backward_fused(
                    g.data_ptr<float>(), need_k ? z_work.data_ptr<float>() : nullptr, w.data_ptr<float>(),
                    need_y ? dy.data_ptr<float>() : nullptr,
                    dz.data_ptr<float>(), t1_ptr,
                    planes, 0, C, H, W, kb, kc, kh, kw, s, need_y, need_k, stream));
                if (!has_saved_z)
                    z_work = Tensor();
                auto dZ = converse2d::runtime::own_rfft2(dz);
                dz = Tensor();
                auto dY = need_y ? at::empty_like(dZ) : Tensor();
                C10_CUDA_CHECK(poly_train_detail::launch_spectral_backward_fused(
                    reinterpret_cast<const float2 *>(dZ.data_ptr()),
                    need_kb ? reinterpret_cast<const float2 *>(Y_work.data_ptr()) : nullptr,
                    reinterpret_cast<const float2 *>(num.data_ptr()),
                    dhat.data_ptr<float>(), b.data_ptr<float>(), eps,
                    need_y ? reinterpret_cast<float2 *>(dY.data_ptr()) : nullptr,
                    dlam_ptr, np_ptr, qdp_ptr,
                    B, C, H, W, kb, kc, s, need_y, need_k, need_b, stream));
                if (!has_saved_y)
                    Y_work = Tensor();
                dZ = Tensor();
                if (need_y) {
                    auto dy_solve = converse2d::runtime::direct_irfft2_unscaled(dY, W);
                    dy.add_(dy_solve);
                }
            }

            if (need_kb) {
                C10_CUDA_CHECK(poly_train_detail::launch_finalize_grads(
                    w.data_ptr<float>(), b.data_ptr<float>(),
                    t1_ptr, nullptr, dlam_ptr, np_ptr, qdp_ptr,
                    need_k ? dk.data_ptr<float>() : nullptr,
                    need_b ? db.data_ptr<float>() : nullptr,
                    C, H, W, kb, kc, kh, kw, s, need_k, need_b, stream));
            }
        }

        if (need_y) result[0] = dy;
        if (need_k) result[1] = dk;
        if (need_b) result[2] = db;
        return result;
    }
};

} // namespace

at::Tensor polyphase_nearest_train(at::Tensor x, at::Tensor weight,
                                   at::Tensor bias, int64_t scale,
                                   double eps, bool dx_train,
                                   bool alias_eligible, bool safe_spatial,
                                   int64_t alias_groups,
                                   int *chosen_fallback_out) {
    if (chosen_fallback_out)
        *chosen_fallback_out = -1;
    if (!x.is_cuda() || x.scalar_type() != at::kFloat ||
        weight.scalar_type() != at::kFloat || bias.scalar_type() != at::kFloat)
        return Tensor();
    const int64_t B = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
    const int64_t kb = weight.size(0), kc = weight.size(1);
    const int64_t kh = weight.size(2), kw = weight.size(3);
    if (scale < 2 || scale > 4 || kh < 1 || kw < 1 || kh > 7 || kw > 7 ||
        H < 4 || W < 4 || B * C > 65535 || H > INT32_MAX / scale || W > INT32_MAX / scale)
        return Tensor();

    const PolyTrainMode mode = query_poly_train_mode();
    if (mode == PolyTrainMode::Off)
        return Tensor();
    int alias_env_ov = -1;
    if (const char *alias_env = std::getenv("CONVERSE2D_ALIAS_COLUMN_TRAIN")) {
        if (alias_env[0] == '0' && alias_env[1] == '\0') alias_env_ov = 0;
        else if (alias_env[0] == '1' && alias_env[1] == '\0') alias_env_ov = 1;
    }
    if (mode == PolyTrainMode::Auto && alias_env_ov >= 0)
        return Tensor();

    const int dev = x.get_device();
    const bool use_dx = dx_train && poly_train_detail::dx_train_supported(
        static_cast<int>(H), static_cast<int>(W));
    const bool capturing = c10::cuda::currentStreamCaptureStatusMayInitCtx() !=
                           c10::cuda::CaptureStatus::None;
    const bool need_kb = weight.requires_grad() || bias.requires_grad();
    const NearestTrainPlan plan = converse2d::inference::plan_nearest_train(NearestTrainProblem{
        dev, B, C, H, W, scale, kb, kc, static_cast<int>(kh), static_cast<int>(kw),
        use_dx, capturing, need_kb,
        alias_eligible, safe_spatial, alias_env_ov == 1, alias_env_ov == 0, alias_groups});

    if (mode == PolyTrainMode::Auto && !plan.use_polyphase) {
        if (chosen_fallback_out)
            *chosen_fallback_out = static_cast<int>(plan.fallback_path);
        return Tensor();
    }

    const int rec_ov = query_recompute_override();
    const int64_t rec_int = (rec_ov >= 0 && rec_ov <= 2)
        ? static_cast<int64_t>(rec_ov)
        : static_cast<int64_t>(plan.recompute);
    const int64_t cf_hint = plan.chunk_fwd_by_rec[rec_int];
    const int64_t cb_hint = plan.chunk_bwd_by_rec[rec_int];

    // Two-stage risk-aware selection in Auto eager mode:
    //   Stage 1 (above): O(1) cached cost model confirms Form 1 (incl. gate sync) beats fallback.
    //   Stage 2 (here): build (num, dhat) once and evaluate err_est <= kForm1MaxErrBound (1e-6).
    //     - If admitted, pass prebuilt (num, dhat) straight into Form 1 (zero duplicate work).
    //     - If rejected, choose argmin remaining cost between Form 2b and the best fallback
    //       ONLY when hr_fallback_numerically_safe(err_hr) holds (direct df64-HR
    //       DFT-rounding bound <= 1e-5; also rejects non-finite / negative values).
    if (mode == PolyTrainMode::Auto && !capturing) {
        c10::cuda::CUDAGuard guard(x.device());
        auto stream = c10::cuda::getCurrentCUDAStream(dev).stream();
        Tensor num, dhat;
        float err_est = 0.0f;
        float err_hr = 0.0f;
        {
            at::NoGradGuard no_grad;
            auto w = weight.resolve_neg().contiguous();
            auto b = bias.resolve_neg().contiguous();
            const int64_t WH = W / 2 + 1;
            num = at::empty({kb, kc, use_dx ? WH : H, use_dx ? H : WH}, x.options().dtype(at::kComplexFloat));
            dhat = at::empty({kb, kc, use_dx ? WH : H, use_dx ? H : WH}, x.options());
            auto err_t = at::zeros({2}, x.options());
            float *ep = err_t.data_ptr<float>();
            C10_CUDA_CHECK(poly_train_detail::launch_build_num_den(
                w.data_ptr<float>(), b.data_ptr<float>(), eps,
                reinterpret_cast<float2 *>(num.data_ptr()), dhat.data_ptr<float>(),
                ep,
                static_cast<int>(C), static_cast<int>(H), static_cast<int>(W),
                static_cast<int>(kb), static_cast<int>(kc),
                static_cast<int>(kh), static_cast<int>(kw),
                static_cast<int>(scale), use_dx, stream, ep + 1));
            auto err_cpu = err_t.cpu();
            const float *ec = err_cpu.const_data_ptr<float>();
            err_est = ec[0];
            err_hr = ec[1];
        }
        if (std::isfinite(err_est) && err_est <= kForm1MaxErrBound) {
            return PolyphaseNearestTrain::apply(
                x, weight, bias, scale, eps, dx_train,
                static_cast<int64_t>(PolyTrainMode::Auto), rec_int,
                cf_hint, cb_hint, plan.chunk_f2b_fwd, plan.chunk_f2b_bwd,
                num, dhat);
        }
        num = Tensor();
        dhat = Tensor();
        const bool hr_fb = (plan.fallback_path == NearestTrainFallback::AliasNearest ||
                            plan.fallback_path == NearestTrainFallback::SpatialNearest);
        if (hr_fb && hr_fallback_numerically_safe(err_hr) && plan.fallback_us < plan.poly_f2b_us) {
            if (chosen_fallback_out)
                *chosen_fallback_out = static_cast<int>(plan.fallback_path);
            return Tensor();
        }
        auto empty_t = at::empty({0}, x.options());
        return PolyphaseNearestTrain::apply(
            x, weight, bias, scale, eps, dx_train,
            static_cast<int64_t>(PolyTrainMode::ForceForm2b), rec_int,
            cf_hint, cb_hint, plan.chunk_f2b_fwd, plan.chunk_f2b_bwd,
            empty_t, empty_t);
    }

    auto empty_t = at::empty({0}, x.options());
    return PolyphaseNearestTrain::apply(
        x, weight, bias, scale, eps, dx_train,
        static_cast<int64_t>(mode), rec_int,
        cf_hint, cb_hint, plan.chunk_f2b_fwd, plan.chunk_f2b_bwd,
        empty_t, empty_t);
}

} // namespace converse2d::half_training
#endif
