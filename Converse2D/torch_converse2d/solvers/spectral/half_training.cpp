#include "half_training.h"
#include "../polyphase/polyphase_train.h"

#ifdef CONVERSE2D_WITH_CUDA
#include "../../math/common.h"
#include "../../runtime/config.h"
#include "../../runtime/mixed_io.h"
#include "../../math/otf_df64.h"
#include "../../runtime/runtime.h"
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <torch/csrc/autograd/autograd.h>
#include <torch/csrc/autograd/custom_function.h>

namespace converse2d::half_training {
namespace {

using at::Tensor;

bool prefer_alias_column_train(int64_t Hs, int64_t Ws) {
    if (const int ov = converse2d::config::alias_column_train_override(); ov >= 0)
        return ov != 0;
    return Hs * (Ws / 2 + 1) * static_cast<int64_t>(sizeof(float2)) > 96 * 1024;
}

const char *pad_mode_name(int64_t pad_mode) {
    switch (pad_mode) {
    case 0:
        return "circular";
    case 1:
        return "replicate";
    case 2:
        return "reflect";
    default:
        return "constant";
    }
}

Tensor apply_aten_pad2d(const Tensor &x, int64_t pad, int64_t pad_mode) {
    if (pad <= 0)
        return x;
    if (pad_mode == 3)
        return at::pad(x, {pad, pad, pad, pad}, "constant", 0.0);
    return at::pad(x, {pad, pad, pad, pad}, pad_mode_name(pad_mode));
}

Tensor psf_reference(const Tensor &weight, int64_t hs, int64_t ws) {
    const int64_t kh = weight.size(2), kw = weight.size(3);
    auto w64 = weight.to(at::kDouble);
    auto padded = at::constant_pad_nd(w64, {0, ws - kw, 0, hs - kh}, 0.0);
    auto rolled = at::roll(padded, {-(kh / 2), -(kw / 2)}, {-2, -1});
    auto k64 = at::fft_rfft2(rolled);
    return weight.scalar_type() == at::kDouble ? k64 : k64.to(at::kComplexFloat);
}

Tensor half_solve_reference(const Tensor &y, const Tensor &p, const Tensor &k,
                            const Tensor &l, int64_t /*H*/, int64_t W,
                            int64_t s) {
    const int64_t Ws = W * s;
    auto fy = (s == 1) ? y : converse2d::detail::full_spectrum(y, W);
    auto fp = (s == 1) ? p : converse2d::detail::full_spectrum(p, Ws);
    auto fk = (s == 1) ? k : converse2d::detail::full_spectrum(k, Ws);
    auto power = at::real(fk).square() + at::imag(fk).square();
    auto q = (fy - converse2d::detail::alias_mean(fk * fp, s)) /
             (converse2d::detail::alias_mean(power, s) + l);
    auto fz = fp + fk.conj() * (s == 1 ? q : q.repeat({1, 1, s, s}));
    return (s == 1) ? fz : fz.slice(-1, 0, Ws / 2 + 1);
}

} // namespace

at::Tensor spatial_half_reference(const at::Tensor &x, const at::Tensor &prior,
                                  const at::Tensor &weight, const at::Tensor &bias,
                                  int64_t scale, double eps, bool same_prior,
                                  bool nearest) {
    const int64_t H = x.size(2), W = x.size(3);
    const int64_t Hs = H * scale, Ws = W * scale;
    auto k = psf_reference(weight, Hs, Ws);
    auto y = at::fft_rfft2(x);
    auto p = same_prior
        ? y
        : at::fft_rfft2(nearest ? at::upsample_nearest2d(x, {Hs, Ws}) : prior);
    auto lam = (at::sigmoid(bias.to(at::kDouble) - 9.0) + eps).to(x.scalar_type());
    auto z = half_solve_reference(y, p, k, lam, H, W, scale);
    return at::fft_irfft2(z, at::IntArrayRef({Hs, Ws}));
}

namespace {

Tensor padded_s1_reference(const Tensor &x, const Tensor &weight,
                           const Tensor &bias, int64_t pad, int64_t pad_mode,
                           double eps) {
    const bool low = x.scalar_type() != at::kFloat && x.scalar_type() != at::kDouble;
    auto xf = low ? x.to(at::kFloat) : x;
    auto xp = apply_aten_pad2d(xf, pad, pad_mode);
    const int64_t H = xp.size(2), W = xp.size(3);
    auto out = spatial_half_reference(xp, xp, weight, bias, 1, eps, true, false);
    auto cropped = pad > 0 ? out.slice(-2, pad, H - pad).slice(-1, pad, W - pad) : out;
    return low ? cropped.to(x.scalar_type()) : cropped;
}

static MixedDtype tensor_mixed_dtype(at::ScalarType st) {
    if (st == at::kHalf)
        return MixedDtype::Float16;
    if (st == at::kBFloat16)
        return MixedDtype::BFloat16;
    return MixedDtype::Float32;
}

torch::autograd::variable_list padded_s1_reference_vjp(
    torch::autograd::AutogradContext *ctx, const Tensor &x, const Tensor &weight,
    const Tensor &bias, const Tensor &incoming, int64_t pad, int64_t pad_mode,
    double eps, bool create_graph) {
    at::AutoGradMode enable_grad(true);
    std::vector<Tensor> proxy = {x.view_as(x), weight.view_as(weight), bias.view_as(bias)};
    std::vector<Tensor> req;
    for (int i = 0; i < 3; ++i)
        if (ctx->needs_input_grad(i))
            req.push_back(proxy[i]);
    torch::autograd::variable_list result(6);
    if (!req.empty()) {
        auto out = padded_s1_reference(proxy[0], proxy[1], proxy[2], pad, pad_mode, eps);
        auto grads = torch::autograd::grad({out}, req, {incoming}, create_graph, create_graph, true);
        int j = 0;
        for (int i = 0; i < 3; ++i)
            if (ctx->needs_input_grad(i))
                result[i] = grads[j++];
    }
    return result;
}

class SeparablePSF : public torch::autograd::Function<SeparablePSF> {
  public:
    static Tensor forward(torch::autograd::AutogradContext *ctx, Tensor weight,
                          int64_t hs, int64_t ws) {
        ctx->save_for_backward({weight});
        ctx->saved_data["hs"] = hs;
        ctx->saved_data["ws"] = ws;
        return separable_psf_rfft2_forward(weight, hs, ws);
    }

    static torch::autograd::variable_list
    backward(torch::autograd::AutogradContext *ctx,
             torch::autograd::variable_list incoming) {
        torch::autograd::variable_list result(3);
        if (!ctx->needs_input_grad(0))
            return result;
        auto saved = ctx->get_saved_variables();
        const auto &w = saved[0];
        const int64_t hs = ctx->saved_data["hs"].toInt();
        const int64_t ws = ctx->saved_data["ws"].toInt();
        c10::cuda::CUDAGuard guard(w.device());
        if (at::GradMode::is_enabled()) {
            auto proxy = w.view_as(w);
            auto grads = torch::autograd::grad(
                {psf_reference(proxy, hs, ws)}, {proxy}, {incoming[0]}, true,
                true, true);
            result[0] = grads[0];
            return result;
        }
        result[0] = separable_psf_rfft2_backward(incoming[0], w.size(2),
                                                 w.size(3), hs, ws, false);
        return result;
    }
};

class HalfSolve : public torch::autograd::Function<HalfSolve> {
  public:
    static Tensor forward(torch::autograd::AutogradContext *ctx, Tensor y,
                          Tensor p, Tensor k, Tensor l, int64_t H, int64_t W,
                          int64_t s) {
        const bool shared = (s == 1) && y.is_same(p);
        auto out = half_spectral_forward_cuda(y, p, k, l, H, W, s, shared);
        ctx->save_for_backward(
            {y, shared ? Tensor() : p, k, l, out[1], out[2]});
        ctx->saved_data["H"] = H;
        ctx->saved_data["W"] = W;
        ctx->saved_data["s"] = s;
        ctx->saved_data["shared"] = shared;
        return out[0];
    }

    static torch::autograd::variable_list
    backward(torch::autograd::AutogradContext *ctx,
             torch::autograd::variable_list incoming) {
        auto a = ctx->get_saved_variables();
        const int64_t H = ctx->saved_data["H"].toInt();
        const int64_t W = ctx->saved_data["W"].toInt();
        const int64_t s = ctx->saved_data["s"].toInt();
        const bool shared = ctx->saved_data["shared"].toBool();
        c10::cuda::CUDAGuard guard(a[0].device());
        torch::autograd::variable_list result(7);

        if (at::GradMode::is_enabled()) {
            if (shared) {
                auto y = a[0].view_as(a[0]), k = a[2].view_as(a[2]),
                     l = a[3].view_as(a[3]);
                std::vector<Tensor> proxy = {y, k, l}, req;
                std::vector<int> slot = {0, 2, 3};
                for (int j = 0; j < 3; ++j)
                    if (ctx->needs_input_grad(slot[j]))
                        req.push_back(proxy[j]);
                if (!req.empty()) {
                    auto grads = torch::autograd::grad(
                        {half_solve_reference(y, y, k, l, H, W, s)}, req,
                        {incoming[0]}, true, true, true);
                    int j = 0;
                    for (int idx : slot)
                        if (ctx->needs_input_grad(idx))
                            result[idx] = grads[j++];
                }
                return result;
            }
            std::vector<Tensor> proxy, req;
            for (int i = 0; i < 4; ++i) {
                proxy.push_back(a[i].view_as(a[i]));
                if (ctx->needs_input_grad(i))
                    req.push_back(proxy.back());
            }
            if (!req.empty()) {
                auto z = half_solve_reference(proxy[0], proxy[1], proxy[2],
                                              proxy[3], H, W, s);
                auto grads = torch::autograd::grad({z}, req, {incoming[0]},
                                                   true, true, true);
                int j = 0;
                for (int i = 0; i < 4; ++i)
                    if (ctx->needs_input_grad(i))
                        result[i] = grads[j++];
            }
            return result;
        }

        const bool need_y = ctx->needs_input_grad(0);
        const bool need_p = ctx->needs_input_grad(1);
        const bool need_k = ctx->needs_input_grad(2);
        const bool need_l = ctx->needs_input_grad(3);
        auto grads = half_spectral_backward_cuda(
            incoming[0], a[0], shared ? a[0] : a[1], a[2], a[4], a[5], H, W, s,
            shared, need_y, need_p, need_k, need_l);
        result[0] = grads[0];
        result[1] = grads[1];
        result[2] = grads[2];
        result[3] = grads[3];
        return result;
    }
};

struct TrainOtfPrep {
    DxTrainTapPrep prep;
    Tensor fb_exact;
    Tensor saved_flag;
    const int *flag_ptr = nullptr;
};

TrainOtfPrep prepare_train_taps_and_otf(
    const Tensor &weight, const Tensor &bias, int64_t H, int64_t W,
    int64_t C, double eps, int64_t nearest_scale, bool pre_verified,
    int64_t alias_scale, bool transpose_uv = false) {
    const int8_t ov = converse2d::config::internal_diagnostic::otf_precision_override();
    const bool check = (ov < 0) && !pre_verified &&
                       weight.size(2) * weight.size(3) <= converse2d::otf::kMaxDf64Taps &&
                       H <= converse2d::otf::kMaxDf64Dim && W <= converse2d::otf::kMaxDf64Dim;
    TrainOtfPrep out;
    out.prep = dx_train_prepare_taps(weight, bias, H, W, C, eps, nearest_scale, check, alias_scale);
    if (ov == 1 || ov == 2) {
        out.fb_exact = converse2d::otf::build_otf_and_lam(
            weight, Tensor(), H, W, 0, 0.0, /*force_fp64=*/ov == 2, transpose_uv).first;
        out.flag_ptr = nullptr;
    } else if (out.prep.needs_df64.defined()) {
        out.fb_exact = converse2d::otf::build_otf_df64_if(weight, H, W, out.prep.needs_df64, transpose_uv);
        out.saved_flag = out.prep.needs_df64;
        out.flag_ptr = out.saved_flag.const_data_ptr<int>();
    }
    return out;
}

std::pair<Tensor, Tensor> rebuild_train_bwd_otf(
    const Tensor &weight, int64_t H, int64_t W, const Tensor &saved_flag,
    bool transpose_uv = false) {
    const int8_t ov = converse2d::config::internal_diagnostic::otf_precision_override();
    if (ov == 0)
        return {Tensor(), Tensor()};
    if (ov == 1 || ov == 2) {
        auto fb = converse2d::otf::build_otf_and_lam(
            weight, Tensor(), H, W, 0, 0.0, /*force_fp64=*/ov == 2, transpose_uv).first;
        return {fb, Tensor()};
    }
    if (saved_flag.defined()) {
        auto fb = converse2d::otf::build_otf_df64_if(weight, H, W, saved_flag, transpose_uv);
        return {fb, saved_flag};
    }
    return {Tensor(), Tensor()};
}

// Tier H2a: 1-pass single-CTA SMEM cuFFTDx training (covers <= 128x128 + all 4 pad modes).
class ZSplitS1Train : public torch::autograd::Function<ZSplitS1Train> {
  public:
    static Tensor forward(torch::autograd::AutogradContext *ctx, Tensor x,
                          Tensor weight, Tensor bias, int64_t pad,
                          int64_t pad_mode, double eps) {
        const int64_t B = x.size(0), C = x.size(1);
        const int64_t H0 = x.size(2), W0 = x.size(3);
        const int64_t H = H0 + 2 * pad, W = W0 + 2 * pad;
        const int64_t KC = weight.size(1);
        const int kh = static_cast<int>(weight.size(2));
        const bool batch_kernels = weight.size(0) == B && B > 1;
        const int dev = x.get_device();
        auto stream = c10::cuda::getCurrentCUDAStream(dev).stream();

        auto tp = prepare_train_taps_and_otf(weight, bias, H, W, C, eps, 1, false, 1, /*transpose_uv=*/true);
        auto out = at::empty_like(x);
        const DxS1TrainOtf otf{
            tp.fb_exact.defined() ? tp.fb_exact.const_data_ptr() : nullptr,
            tp.flag_ptr,
            KC,
        };
        C10_CUDA_CHECK(launch_dx_s1_train_forward_mixed(
            x.const_data_ptr(), tp.prep.tab.data_ptr(), tp.prep.twid.data_ptr(),
            tp.prep.lam.data_ptr<float>(), out.data_ptr(), B, C, H0, W0,
            pad, static_cast<int>(pad_mode), kh,
            tensor_mixed_dtype(x.scalar_type()), batch_kernels, stream, dev, otf));

        ctx->save_for_backward(
            {x, weight, bias, tp.prep.tab, tp.prep.twid, tp.prep.lam, tp.saved_flag, tp.fb_exact});
        ctx->saved_data["pad"] = pad;
        ctx->saved_data["pad_mode"] = pad_mode;
        ctx->saved_data["eps"] = eps;
        return out;
    }

    static torch::autograd::variable_list
    backward(torch::autograd::AutogradContext *ctx,
             torch::autograd::variable_list incoming) {
        auto a = ctx->get_saved_variables();
        const Tensor &x = a[0], &weight = a[1], &bias = a[2];
        const Tensor &tab = a[3], &twid = a[4], &lam = a[5];
        const Tensor saved_flag = a.size() > 6 ? a[6] : Tensor();
        const Tensor saved_fb = a.size() > 7 ? a[7] : Tensor();
        const int64_t pad = ctx->saved_data["pad"].toInt();
        const int64_t pad_mode = ctx->saved_data["pad_mode"].toInt();
        const double eps = ctx->saved_data["eps"].toDouble();
        const int dev = x.get_device();
        c10::cuda::CUDAGuard guard(x.device());
        torch::autograd::variable_list result(6);

        if (at::GradMode::is_enabled())
            return padded_s1_reference_vjp(ctx, x, weight, bias, incoming[0],
                                            pad, pad_mode, eps, true);

        const bool need_x = ctx->needs_input_grad(0);
        const bool need_k = ctx->needs_input_grad(1);
        const bool need_b = ctx->needs_input_grad(2);
        if (!(need_x || need_k || need_b))
            return result;

        auto g = (incoming[0].is_contiguous() && !incoming[0].is_neg() &&
                  !incoming[0].is_conj())
                     ? incoming[0]
                     : incoming[0].resolve_neg().contiguous();

        const int64_t B = x.size(0), C = x.size(1);
        const int64_t H0 = x.size(2), W0 = x.size(3);
        const int64_t H = H0 + 2 * pad, W = W0 + 2 * pad;
        const int64_t KB = weight.size(0), KC = weight.size(1);
        const int64_t kh = weight.size(2), kw = weight.size(3);
        const bool batch_kernels = KB == B && B > 1;
        const bool dual_smem =
            dx_s1_train_bwd_smem(H, W, true) + 1024 <= max_optin_smem_bytes(dev);

        auto y_scratch =
            (!dual_smem && (need_k || need_b))
                ? at::empty({B * C, H, W / 2 + 1},
                            x.options().dtype(at::kComplexFloat))
                : Tensor();
        auto grad_x = need_x ? at::empty_like(x) : Tensor();
        auto grad_tab_partials =
            need_k ? at::empty({B * C, W / 2 + 1, kh},
                               x.options().dtype(at::kComplexFloat))
                   : Tensor();
        auto grad_lam_partials =
            need_b ? at::empty({B, C}, x.options().dtype(at::kDouble))
                   : Tensor();

        auto [fb_exact, flag_t] = saved_fb.defined()
            ? std::make_pair(saved_fb, saved_flag)
            : rebuild_train_bwd_otf(weight, H, W, saved_flag, /*transpose_uv=*/true);
        const DxS1TrainOtf otf{
            fb_exact.defined() ? fb_exact.const_data_ptr() : nullptr,
            flag_t.defined() ? flag_t.const_data_ptr<int>() : nullptr,
            KC,
        };
        auto stream = c10::cuda::getCurrentCUDAStream(dev).stream();
        C10_CUDA_CHECK(launch_dx_s1_train_backward_mixed(
            x.const_data_ptr(), g.const_data_ptr(), tab.data_ptr(),
            twid.data_ptr(), lam.data_ptr<float>(),
            y_scratch.defined() ? y_scratch.data_ptr() : nullptr,
            grad_x.defined() ? grad_x.data_ptr() : nullptr,
            grad_tab_partials.defined() ? grad_tab_partials.data_ptr() : nullptr,
            grad_lam_partials.defined() ? grad_lam_partials.data_ptr<double>()
                                        : nullptr,
            B, C, H0, W0, pad, static_cast<int>(pad_mode),
            static_cast<int>(kh), tensor_mixed_dtype(x.scalar_type()),
            batch_kernels, dual_smem, need_x, need_k, need_b, stream, dev, otf));

        result[0] = grad_x;
        if (need_k || need_b) {
            auto [gw, gb] = dx_train_finalize_taps_and_bias(
                grad_tab_partials, grad_lam_partials, bias, B, C, KB, KC, kh,
                kw, H, W, need_k, need_b);
            result[1] = gw;
            result[2] = gb;
        }
        return result;
    }
};

Tensor column_input(const Tensor &x, int64_t pad) {
    auto contiguous = x.resolve_neg().contiguous();
    if (pad == 0 && reinterpret_cast<uintptr_t>(contiguous.const_data_ptr()) % alignof(double))
        return contiguous.clone();
    return contiguous;
}

class ColumnS1Train : public torch::autograd::Function<ColumnS1Train> {
  public:
    static torch::autograd::variable_list forward(
        torch::autograd::AutogradContext *ctx, Tensor x, Tensor weight,
        Tensor bias, int64_t pad, int64_t pad_mode, double eps) {
        const int64_t B = x.size(0), C = x.size(1);
        const int64_t H = x.size(2) + 2 * pad, W = x.size(3) + 2 * pad;
        const int kh = static_cast<int>(weight.size(2));
        const int dev = x.get_device();
        const auto stream = c10::cuda::getCurrentCUDAStream(dev).stream();
        const auto configured = configure_dx_col_s1_train(H, kh, false, false, stream, dev);
        if (configured == cudaErrorStreamCaptureUnsupported)
            return {};
        C10_CUDA_CHECK(configured);

        const DxColPadding padding = {static_cast<unsigned>(x.size(2)),
                                      static_cast<unsigned>(x.size(3)),
                                      static_cast<unsigned>(pad), static_cast<int>(pad_mode)};
        const auto pad_cb = [=](const float *in, float *out, int64_t count, cudaStream_t s) {
            C10_CUDA_CHECK(launch_dx_col_pad2d(in, out, count, padding, s));
        };
        const auto crop_cb = [=](const float *in, float *out, int64_t count, cudaStream_t s) {
            C10_CUDA_CHECK(launch_dx_col_crop2d(in, out, count, padding, s));
        };
        const int64_t KC = weight.size(1);
        const bool batch_kernels = weight.size(0) == B && B > 1;
        TrainOtfPrep tp;
        const auto col_cb = [&](void *z, int64_t count, int64_t first, bool use_pdl, cudaStream_t s) {
            if (first == 0)
                tp = prepare_train_taps_and_otf(weight, bias, H, W, C, eps, 1, false, 1, /*transpose_uv=*/true);
            C10_CUDA_CHECK(launch_dx_col_s1_train_forward(
                {z, nullptr, tp.prep.tab.const_data_ptr(), tp.prep.twid.const_data_ptr(),
                 tp.prep.lam.const_data_ptr<float>(), nullptr, nullptr,
                 count, first, C, H, W, batch_kernels, false,
                 KC, tp.fb_exact.defined() ? tp.fb_exact.const_data_ptr() : nullptr,
                 tp.flag_ptr}, kh, s, dev, use_pdl));
        };
        auto out = at::empty_like(x);
        const int64_t groups = dx_col_s1_train_groups(H, W);
        if (!converse2d::runtime::run_s1_row_column_forward(x, out, pad, groups, pad_cb, crop_cb, col_cb))
            return {};

        ctx->save_for_backward(
            {x, weight, bias, tp.prep.tab, tp.prep.twid, tp.prep.lam, tp.saved_flag, tp.fb_exact});
        ctx->saved_data["pad"] = pad;
        ctx->saved_data["pad_mode"] = pad_mode;
        ctx->saved_data["eps"] = eps;
        return {out};
    }

    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext *ctx, torch::autograd::variable_list incoming) {
        const auto a = ctx->get_saved_variables();
        const auto &x = a[0], &weight = a[1], &bias = a[2];
        const auto &tab = a[3], &twid = a[4], &lam = a[5];
        const Tensor saved_flag = a.size() > 6 ? a[6] : Tensor();
        const Tensor saved_fb = a.size() > 7 ? a[7] : Tensor();
        const int64_t pad = ctx->saved_data["pad"].toInt();
        const int64_t pad_mode = ctx->saved_data["pad_mode"].toInt();
        const double eps = ctx->saved_data["eps"].toDouble();
        const int dev = x.get_device();
        c10::cuda::CUDAGuard guard(dev);
        const auto reference_vjp = [&](bool create_graph) {
            return padded_s1_reference_vjp(ctx, x, weight, bias, incoming[0],
                                            pad, pad_mode, eps, create_graph);
        };
        if (at::GradMode::is_enabled())
            return reference_vjp(true);

        const bool need_x = ctx->needs_input_grad(0), need_k = ctx->needs_input_grad(1);
        const bool need_b = ctx->needs_input_grad(2);
        torch::autograd::variable_list result(6);
        if (!(need_x || need_k || need_b))
            return result;

        // A PyTorch autograd worker can hit a cached cuFFT plan before its
        // CUDA context has been made current.
        C10_CUDA_CHECK(cudaSetDevice(dev));
        const int64_t B = x.size(0), C = x.size(1);
        const int64_t H = x.size(2) + 2 * pad, W = x.size(3) + 2 * pad;
        const int64_t KB = weight.size(0), KC = weight.size(1);
        const int kh = static_cast<int>(weight.size(2));
        const int64_t groups = dx_col_s1_train_groups(H, W);
        const bool dual = dx_col_s1_train_dual_smem(H, dev);
        const auto stream = c10::cuda::getCurrentCUDAStream(dev).stream();
        const auto configured = configure_dx_col_s1_train(H, kh, true, dual, stream, dev);
        if (configured == cudaErrorStreamCaptureUnsupported)
            return reference_vjp(false);
        C10_CUDA_CHECK(configured);

        auto g = column_input(incoming[0], pad);
        auto gx = need_x ? at::empty_like(x) : Tensor();
        auto gt = need_k ? at::empty({B * C, W / 2 + 1, kh},
                                     x.options().dtype(at::kComplexFloat)) : Tensor();
        auto gd = need_b ? at::empty({B * groups, C},
                                     x.options().dtype(at::kDouble)) : Tensor();
        const DxColPadding padding = {static_cast<unsigned>(x.size(2)),
                                      static_cast<unsigned>(x.size(3)),
                                      static_cast<unsigned>(pad), static_cast<int>(pad_mode)};
        const auto pad_cb = [=](const float *in, float *out, int64_t count, cudaStream_t s) {
            C10_CUDA_CHECK(launch_dx_col_pad2d(in, out, count, padding, s));
        };
        const auto zero_embed_cb = [=](const float *in, float *out, int64_t count, cudaStream_t s) {
            C10_CUDA_CHECK(launch_dx_col_zero_embed2d(in, out, count, padding, s));
        };
        const auto fold_cb = [=](const float *in, float *out, int64_t count, cudaStream_t s) {
            C10_CUDA_CHECK(launch_dx_col_fold_pad2d(in, out, count, padding, s));
        };
        Tensor fb_exact, flag_t;
        bool built_otf = false;
        const auto col_cb = [&](void *u, void *y, int64_t count, int64_t first, bool use_pdl, cudaStream_t s) {
            if (!built_otf) {
                if (saved_fb.defined()) {
                    fb_exact = saved_fb;
                    flag_t = saved_flag;
                } else {
                    std::tie(fb_exact, flag_t) = rebuild_train_bwd_otf(weight, H, W, saved_flag, /*transpose_uv=*/true);
                }
                built_otf = true;
            }
            C10_CUDA_CHECK(launch_dx_col_s1_train_backward(
                {u, y, tab.const_data_ptr(), twid.const_data_ptr(), lam.const_data_ptr<float>(),
                 need_k ? gt.data_ptr() : nullptr, need_b ? gd.data_ptr<double>() : nullptr,
                 count, first, C, H, W, KB == B && B > 1, need_x,
                 KC, fb_exact.defined() ? fb_exact.const_data_ptr() : nullptr,
                 flag_t.defined() ? flag_t.const_data_ptr<int>() : nullptr},
                kh, dual, s, dev, use_pdl));
        };
        if (!converse2d::runtime::run_s1_row_column_backward(x, g, gx, pad, groups, need_k || need_b,
                                                              pad_cb, zero_embed_cb, fold_cb, col_cb))
            return reference_vjp(false);

        result[0] = gx;
        if (need_k || need_b) {
            auto [gw, gb] = dx_train_finalize_taps_and_bias(
                gt, gd, bias, B, C, KB, KC, kh, weight.size(3), H, W, need_k, need_b);
            result[1] = gw;
            result[2] = gb;
        }
        return result;
    }
};

// Unfused tap-space fallback for shared-prior shapes.
class TapsS1SharedTrain : public torch::autograd::Function<TapsS1SharedTrain> {
  public:
    static Tensor forward(torch::autograd::AutogradContext *ctx, Tensor x,
                          Tensor weight, Tensor bias, double eps) {
        const int64_t B = x.size(0), C = x.size(1);
        const int64_t H = x.size(2), W = x.size(3);
        const int64_t KB = weight.size(0), KC = weight.size(1);
        const int kh = static_cast<int>(weight.size(2));

        auto tp = prepare_train_taps_and_otf(weight, bias, H, W, C, eps, 1, false, 1);
        auto z = converse2d::runtime::own_rfft2(x);
        s1_shared_taps_forward_inplace_cuda(
            z, tp.prep.tab, tp.prep.twid, tp.prep.lam, B, C, KB, H, W, kh, KC,
            tp.fb_exact, tp.saved_flag);
        auto out = converse2d::runtime::direct_irfft2_unscaled(z, W);
        const int64_t n_hw = H * W;
        if ((n_hw & (n_hw - 1)) != 0)
            out.mul_(1.0 / static_cast<double>(n_hw));

        ctx->save_for_backward(
            {x, weight, bias, tp.prep.tab, tp.prep.twid, tp.prep.lam, tp.saved_flag, tp.fb_exact});
        ctx->saved_data["eps"] = eps;
        return out;
    }

    static torch::autograd::variable_list
    backward(torch::autograd::AutogradContext *ctx,
             torch::autograd::variable_list incoming) {
        auto a = ctx->get_saved_variables();
        const Tensor &x = a[0], &weight = a[1], &bias = a[2];
        const Tensor &tab = a[3], &twid = a[4], &lam = a[5];
        const Tensor saved_flag = a.size() > 6 ? a[6] : Tensor();
        const Tensor saved_fb = a.size() > 7 ? a[7] : Tensor();
        const double eps = ctx->saved_data["eps"].toDouble();
        c10::cuda::CUDAGuard guard(x.device());
        torch::autograd::variable_list result(4);

        if (at::GradMode::is_enabled()) {
            std::vector<Tensor> proxy = {x.view_as(x), weight.view_as(weight),
                                         bias.view_as(bias)};
            std::vector<Tensor> req;
            for (int i = 0; i < 3; ++i)
                if (ctx->needs_input_grad(i))
                    req.push_back(proxy[i]);
            if (!req.empty()) {
                auto z = spatial_half_reference(proxy[0], proxy[0], proxy[1],
                                                proxy[2], 1, eps, true, false);
                auto grads = torch::autograd::grad({z}, req, {incoming[0]},
                                                   true, true, true);
                int j = 0;
                for (int i = 0; i < 3; ++i)
                    if (ctx->needs_input_grad(i))
                        result[i] = grads[j++];
            }
            return result;
        }

        const bool need_x = ctx->needs_input_grad(0);
        const bool need_k = ctx->needs_input_grad(1);
        const bool need_b = ctx->needs_input_grad(2);
        if (!(need_x || need_k || need_b))
            return result;

        const int64_t B = x.size(0), C = x.size(1);
        const int64_t H = x.size(2), W = x.size(3);
        const int64_t KB = weight.size(0), KC = weight.size(1);
        const int64_t kh = weight.size(2), kw = weight.size(3);

        auto [fb_exact, flag_t] = saved_fb.defined()
            ? std::make_pair(saved_fb, saved_flag)
            : rebuild_train_bwd_otf(weight, H, W, saved_flag);
        auto u_spec = converse2d::runtime::own_rfft2(incoming[0]);
        auto y_spec = (need_k || need_b)
            ? converse2d::runtime::own_rfft2(x)
            : Tensor();
        auto [grad_tab, grad_lam] = s1_shared_taps_backward_inplace_cuda(
            u_spec, y_spec, tab, twid, lam, B, C, KB, H, W,
            static_cast<int>(kh), need_x, need_k, need_b, KC, fb_exact, flag_t);

        if (need_x)
            result[0] = converse2d::runtime::direct_irfft2_unscaled(u_spec, W);
        if (need_k || need_b) {
            auto [gw, gb] = dx_train_finalize_taps_and_bias(
                grad_tab, grad_lam, bias, KB, C, KB, KC, kh, kw, H, W,
                need_k, need_b);
            result[1] = gw;
            result[2] = gb;
        }
        return result;
    }
};

// Tier H1+: Unified single-node FP32 spatial half-spectrum training
// (zero D2D clone, folded 1/(Hs*Ws), plane-looping s=1/2/3 & implicit nearest prior).
// Split into 3-tensor (self/nearest) and 4-tensor (independent prior) autograd
// wrappers so every Tensor argument to Function::apply is defined and non-aliased.
// Only caller inputs survive forward. The tap tables and row spectra are
// rebuilt on the backward stream for the requested gradient mask.
torch::autograd::variable_list alias_forward(
    torch::autograd::AutogradContext *ctx, const Tensor &x, const Tensor &prior,
    const Tensor &weight, const Tensor &bias, int64_t scale, double eps,
    bool pre_verified = false) {
    const bool nearest = !prior.defined();
    const int dev = x.get_device();
    const int64_t B = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
    const int64_t Hs = H * scale, Ws = W * scale;
    const int kh = static_cast<int>(weight.size(2));
    const auto stream = c10::cuda::getCurrentCUDAStream(dev).stream();
    const auto configured = configure_dx_col_alias_train(Hs, scale, kh, nearest, false, stream, dev);
    if (configured == cudaErrorStreamCaptureUnsupported)
        return {};
    C10_CUDA_CHECK(configured);

    const int64_t KC = weight.size(1);
    if (!pre_verified &&
        (weight.size(2) * weight.size(3) > converse2d::otf::kMaxDf64Taps ||
         Hs > converse2d::otf::kMaxDf64Dim || Ws > converse2d::otf::kMaxDf64Dim))
        return {};
    TrainOtfPrep tp;
    const auto column = [&](void *z, const void *fy, int64_t count, int64_t first, cudaStream_t s) {
        if (first == 0) {
            tp = prepare_train_taps_and_otf(
                weight, bias, Hs, Ws, C, eps,
                /*nearest_scale=*/nearest ? scale : 1,
                /*pre_verified=*/pre_verified,
                /*alias_scale=*/scale);
        }
        C10_CUDA_CHECK(launch_dx_col_alias_train(
            {z, nullptr, fy, nullptr, tp.prep.tab.const_data_ptr(), tp.prep.twid.const_data_ptr(),
             nearest ? tp.prep.uz.const_data_ptr() : nullptr, tp.prep.lam.const_data_ptr<float>(),
             nullptr, nullptr, count, first, C, H, W, scale,
             weight.size(0) == B && B > 1, false,
             KC, tp.fb_exact.defined() ? tp.fb_exact.const_data_ptr() : nullptr,
             tp.flag_ptr},
            kh, false, s));
    };
    auto out = at::empty({B, C, Hs, Ws}, x.options());
    if (!converse2d::runtime::run_alias_row_column_forward(
            column_input(x, 0), nearest ? Tensor() : column_input(prior, 0), out,
            dx_col_alias_train_groups(Hs, W, scale), column))
        return {};
    if (nearest)
        ctx->save_for_backward({x, weight, bias, tp.saved_flag});
    else
        ctx->save_for_backward({x, prior, weight, bias, tp.saved_flag});
    ctx->saved_data["scale"] = scale;
    ctx->saved_data["eps"] = eps;
    return {out};
}

template <bool Nearest>
torch::autograd::variable_list alias_backward(
    torch::autograd::AutogradContext *ctx, const Tensor &incoming) {
    const auto a = ctx->get_saved_variables();
    constexpr int wi = Nearest ? 1 : 2, bi = wi + 1;
    const Tensor &x = a[0], &weight = a[wi], &bias = a[bi];
    const Tensor prior = Nearest ? Tensor() : a[1];
    const int64_t scale = ctx->saved_data["scale"].toInt();
    const double eps = ctx->saved_data["eps"].toDouble();
    const int dev = x.get_device();
    c10::cuda::CUDAGuard guard(x.device());
    constexpr size_t n_inputs = Nearest ? 3 : 4;
    constexpr size_t n_extra = Nearest ? 3 : 2;
    const auto reference_vjp = [&](bool create_graph) {
        at::AutoGradMode enable_grad(true);
        torch::autograd::variable_list result(n_inputs + n_extra);
        std::vector<Tensor> proxy, requested;
        for (size_t i = 0; i < n_inputs; ++i) {
            proxy.push_back(a[i].view_as(a[i]));
            if (ctx->needs_input_grad(i))
                requested.push_back(proxy.back());
        }
        if (!requested.empty()) {
            auto out = spatial_half_reference(proxy[0], proxy[Nearest ? 0 : 1],
                                              proxy[wi], proxy[bi], scale, eps, false, Nearest);
            auto grads = torch::autograd::grad({out}, requested, {incoming},
                                               create_graph, create_graph, true);
            size_t j = 0;
            for (size_t i = 0; i < n_inputs; ++i)
                if (ctx->needs_input_grad(i))
                    result[i] = grads[j++];
        }
        return result;
    };
    if (at::GradMode::is_enabled())
        return reference_vjp(true);

    const bool need_x = ctx->needs_input_grad(0);
    const bool need_p = !Nearest && ctx->needs_input_grad(1);
    const bool need_k = ctx->needs_input_grad(wi), need_b = ctx->needs_input_grad(bi);
    const bool need_kb = need_k || need_b;
    torch::autograd::variable_list result(n_inputs + n_extra);
    if (!(need_x || need_p || need_kb))
        return result;

    C10_CUDA_CHECK(cudaSetDevice(dev));
    const int64_t B = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
    const int64_t Hs = H * scale, Ws = W * scale;
    const int64_t KB = weight.size(0), KC = weight.size(1), kw = weight.size(3);
    const int kh = static_cast<int>(weight.size(2));
    const int64_t groups = dx_col_alias_train_groups(Hs, W, scale);
    const auto stream = c10::cuda::getCurrentCUDAStream(dev).stream();
    const auto configured = configure_dx_col_alias_train(Hs, scale, kh, Nearest, true, stream, dev);
    if (configured == cudaErrorStreamCaptureUnsupported)
        return reference_vjp(false);
    C10_CUDA_CHECK(configured);

    auto gx = need_x ? at::empty(x.sizes(), x.options()) : Tensor();
    auto gp = need_p ? at::empty(prior.sizes(), prior.options()) : Tensor();
    auto gt = need_k ? at::empty({B * C, Ws / 2 + 1, kh},
                                 x.options().dtype(at::kComplexFloat)) : Tensor();
    auto gd = need_b ? at::empty({B * groups, C},
                                 x.options().dtype(at::kDouble)) : Tensor();
    constexpr size_t flag_idx = Nearest ? 3 : 4;
    const Tensor saved_flag = a.size() > flag_idx ? a[flag_idx] : Tensor();
    DxTrainTapPrep prep;
    Tensor fb_exact, flag_t;
    const auto column = [&](void *u, const void *p, const void *fy, void *gy,
                            int64_t count, int64_t first, cudaStream_t s) {
        if (first == 0) {
            prep = dx_train_prepare_taps(weight, bias, Hs, Ws, C, eps, Nearest ? scale : 1, false);
            std::tie(fb_exact, flag_t) = rebuild_train_bwd_otf(weight, Hs, Ws, saved_flag);
        }
        C10_CUDA_CHECK(launch_dx_col_alias_train(
            {u, p, fy, gy, prep.tab.const_data_ptr(), prep.twid.const_data_ptr(),
             Nearest ? prep.uz.const_data_ptr() : nullptr, prep.lam.const_data_ptr<float>(),
             need_k ? gt.data_ptr() : nullptr, need_b ? gd.data_ptr<double>() : nullptr,
             count, first, C, H, W, scale, KB == B && B > 1, need_p,
             KC, fb_exact.defined() ? fb_exact.const_data_ptr() : nullptr,
             flag_t.defined() ? flag_t.const_data_ptr<int>() : nullptr},
            kh, true, s));
    };
    if (!converse2d::runtime::run_alias_row_column_backward(
            need_kb ? column_input(x, 0) : x,
            !Nearest && need_kb ? column_input(prior, 0) : Tensor(),
            column_input(incoming, 0), gx, gp, groups, need_kb, column))
        return reference_vjp(false);

    result[0] = gx;
    if constexpr (!Nearest)
        result[1] = gp;
    if (need_kb) {
        auto [gw, gb] = dx_train_finalize_taps_and_bias(
            gt, gd, bias, B, C, KB, KC, kh, kw, Hs, Ws, need_k, need_b);
        result[wi] = gw;
        result[bi] = gb;
    }
    return result;
}

class AliasNearestTrain : public torch::autograd::Function<AliasNearestTrain> {
  public:
    static torch::autograd::variable_list forward(
        torch::autograd::AutogradContext *ctx, Tensor x, Tensor weight,
        Tensor bias, int64_t scale, double eps, bool pre_verified) {
        return alias_forward(ctx, x, Tensor(), weight, bias, scale, eps, pre_verified);
    }

    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext *ctx, torch::autograd::variable_list incoming) {
        return alias_backward<true>(ctx, incoming[0]);
    }
};

class AliasIndepTrain : public torch::autograd::Function<AliasIndepTrain> {
  public:
    static torch::autograd::variable_list forward(
        torch::autograd::AutogradContext *ctx, Tensor x, Tensor prior, Tensor weight,
        Tensor bias, int64_t scale, double eps) {
        return alias_forward(ctx, x, prior, weight, bias, scale, eps);
    }

    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext *ctx, torch::autograd::variable_list incoming) {
        return alias_backward<false>(ctx, incoming[0]);
    }
};

class SpatialSelfOrNearestTrain
    : public torch::autograd::Function<SpatialSelfOrNearestTrain> {
  public:
    static Tensor forward(torch::autograd::AutogradContext *ctx, Tensor x,
                          Tensor weight, Tensor bias, int64_t scale, double eps,
                          bool nearest) {
        const int dev = x.get_device();
        const int64_t C = x.size(1), H = x.size(2), W = x.size(3);
        const int64_t Hs = H * scale, Ws = W * scale;
        const int64_t kh = weight.size(2), kw = weight.size(3);
        const bool same_prior = !nearest;

        auto [k, lam] = separable_psf_and_lam_forward(
            weight, bias, Hs, Ws, C, eps, nearest ? scale : 1);
        auto y = converse2d::runtime::own_rfft2(x);
        PsfGeometry geom = nearest
            ? get_psf_geometry(dev, Hs, Ws, kh, kw, scale)
            : PsfGeometry{};
        auto [z_scaled, q, d] = spatial_spectral_forward_cuda(
            y, nearest ? Tensor() : y, k, lam, geom.twid, geom.uz, H, W, scale,
            same_prior, nearest);
        auto out = converse2d::runtime::direct_irfft2_unscaled(z_scaled, Ws);
        const int64_t n_hr = Hs * Ws;
        if ((n_hr & (n_hr - 1)) != 0)
            out.mul_(1.0 / static_cast<double>(n_hr));

        ctx->save_for_backward(
            {x, weight, bias, y, k, q, d, geom.twid, geom.uz});
        ctx->saved_data["scale"] = scale;
        ctx->saved_data["eps"] = eps;
        ctx->saved_data["nearest"] = nearest;
        return out;
    }

    static torch::autograd::variable_list
    backward(torch::autograd::AutogradContext *ctx,
             torch::autograd::variable_list incoming) {
        auto a = ctx->get_saved_variables();
        const Tensor &x = a[0], &weight = a[1], &bias = a[2];
        const Tensor &y = a[3], &k = a[4], &q = a[5], &d = a[6];
        const Tensor &twid = a[7], &uz = a[8];
        const int64_t scale = ctx->saved_data["scale"].toInt();
        const double eps = ctx->saved_data["eps"].toDouble();
        const bool nearest = ctx->saved_data["nearest"].toBool();
        const bool same_prior = !nearest;
        c10::cuda::CUDAGuard guard(x.device());
        torch::autograd::variable_list result(6);

        if (at::GradMode::is_enabled()) {
            std::vector<Tensor> proxy = {x.view_as(x), weight.view_as(weight),
                                         bias.view_as(bias)};
            std::vector<Tensor> req;
            for (int i = 0; i < 3; ++i)
                if (ctx->needs_input_grad(i))
                    req.push_back(proxy[i]);
            if (!req.empty()) {
                auto z = spatial_half_reference(proxy[0], proxy[0], proxy[1],
                                                proxy[2], scale, eps,
                                                same_prior, nearest);
                auto grads = torch::autograd::grad({z}, req, {incoming[0]},
                                                   true, true, true);
                int j = 0;
                for (int i = 0; i < 3; ++i)
                    if (ctx->needs_input_grad(i))
                        result[i] = grads[j++];
            }
            return result;
        }

        const bool need_x = ctx->needs_input_grad(0);
        const bool need_k = ctx->needs_input_grad(1);
        const bool need_b = ctx->needs_input_grad(2);
        if (!(need_x || need_k || need_b))
            return result;

        const int64_t C = x.size(1), H = x.size(2), W = x.size(3);
        const int64_t Hs = H * scale, Ws = W * scale;
        const int64_t kh = weight.size(2), kw = weight.size(3);

        auto u_grad = converse2d::runtime::own_rfft2(incoming[0]);
        auto [gy_tilde, gp_tilde, gk_full, gd_partials] =
            spatial_spectral_backward_cuda(
                u_grad, y, nearest ? Tensor() : y, k, q, d, twid, uz, H, W,
                scale, same_prior, nearest, need_x, /*need_p=*/false,
                need_k, need_b);
        (void)gp_tilde;

        if (need_x && gy_tilde.defined())
            result[0] = converse2d::runtime::direct_irfft2_unscaled(gy_tilde, W);
        if (need_k || need_b) {
            auto [gw, gb] = separable_psf_and_bias_backward(
                gk_full, gd_partials, bias, kh, kw, Hs, Ws, C,
                need_k, need_b, /*full_scale_gk=*/true);
            result[1] = gw;
            result[2] = gb;
        }
        return result;
    }
};

class SpatialIndepTrain : public torch::autograd::Function<SpatialIndepTrain> {
  public:
    static Tensor forward(torch::autograd::AutogradContext *ctx, Tensor x,
                          Tensor prior, Tensor weight, Tensor bias,
                          int64_t scale, double eps) {
        const int64_t C = x.size(1), H = x.size(2), W = x.size(3);
        const int64_t Hs = H * scale, Ws = W * scale;

        auto [k, lam] = separable_psf_and_lam_forward(weight, bias, Hs, Ws, C, eps);
        auto y = converse2d::runtime::own_rfft2(x);
        auto p = converse2d::runtime::own_rfft2(prior);
        auto [z_scaled, q, d] = spatial_spectral_forward_cuda(
            y, p, k, lam, Tensor(), Tensor(), H, W, scale,
            /*same_prior=*/false, /*nearest=*/false);
        auto out = converse2d::runtime::direct_irfft2_unscaled(z_scaled, Ws);
        const int64_t n_hr = Hs * Ws;
        if ((n_hr & (n_hr - 1)) != 0)
            out.mul_(1.0 / static_cast<double>(n_hr));

        ctx->save_for_backward(
            {x, prior, weight, bias, scale == 1 ? y : Tensor(), p, k, q, d});
        ctx->saved_data["scale"] = scale;
        ctx->saved_data["eps"] = eps;
        return out;
    }

    static torch::autograd::variable_list
    backward(torch::autograd::AutogradContext *ctx,
             torch::autograd::variable_list incoming) {
        auto a = ctx->get_saved_variables();
        const Tensor &x = a[0], &prior = a[1], &weight = a[2], &bias = a[3];
        const Tensor &y = a[4], &p = a[5], &k = a[6], &q = a[7], &d = a[8];
        const int64_t scale = ctx->saved_data["scale"].toInt();
        const double eps = ctx->saved_data["eps"].toDouble();
        c10::cuda::CUDAGuard guard(x.device());
        torch::autograd::variable_list result(6);

        if (at::GradMode::is_enabled()) {
            std::vector<Tensor> proxy = {x.view_as(x), prior.view_as(prior),
                                         weight.view_as(weight),
                                         bias.view_as(bias)};
            std::vector<Tensor> req;
            for (int i = 0; i < 4; ++i)
                if (ctx->needs_input_grad(i))
                    req.push_back(proxy[i]);
            if (!req.empty()) {
                auto z = spatial_half_reference(proxy[0], proxy[1], proxy[2],
                                                proxy[3], scale, eps, false,
                                                false);
                auto grads = torch::autograd::grad({z}, req, {incoming[0]},
                                                   true, true, true);
                int j = 0;
                for (int i = 0; i < 4; ++i)
                    if (ctx->needs_input_grad(i))
                        result[i] = grads[j++];
            }
            return result;
        }

        const bool need_x = ctx->needs_input_grad(0);
        const bool need_p = ctx->needs_input_grad(1);
        const bool need_k = ctx->needs_input_grad(2);
        const bool need_b = ctx->needs_input_grad(3);
        if (!(need_x || need_p || need_k || need_b))
            return result;

        const int64_t C = x.size(1), H = x.size(2), W = x.size(3);
        const int64_t Hs = H * scale, Ws = W * scale;
        const int64_t kh = weight.size(2), kw = weight.size(3);

        auto u_grad = converse2d::runtime::own_rfft2(incoming[0]);
        auto [gy_tilde, gp_tilde, gk_full, gd_partials] =
            spatial_spectral_backward_cuda(
                u_grad, y, p, k, q, d, Tensor(), Tensor(), H, W, scale,
                /*same_prior=*/false, /*nearest=*/false,
                need_x, need_p, need_k, need_b);

        if (need_x && gy_tilde.defined())
            result[0] = converse2d::runtime::direct_irfft2_unscaled(gy_tilde, W);
        if (need_p && gp_tilde.defined())
            result[1] = converse2d::runtime::direct_irfft2_unscaled(gp_tilde, Ws);
        if (need_k || need_b) {
            auto [gw, gb] = separable_psf_and_bias_backward(
                gk_full, gd_partials, bias, kh, kw, Hs, Ws, C,
                need_k, need_b, /*full_scale_gk=*/true);
            result[2] = gw;
            result[3] = gb;
        }
        return result;
    }
};

// Memory-saving 16-bit activation boundary for non-ZSplit training shapes
// (e.g., s in {2, 3} DataNet or >128x128 ColumnS1Train): saves only 16-bit x
// (and 16-bit prior when independent) in Autograd, executes the exact FP32
// H1/H2 solver in transient L2/scratch memory, and returns FP32 weight/bias grads.
class MixedSpatialFallbackTrain
    : public torch::autograd::Function<MixedSpatialFallbackTrain> {
  public:
    // mode: 0 = spatial(same_prior), 1 = spatial(indep), 2 = nearest_spatial, 3 = padded_s1
    static Tensor forward(torch::autograd::AutogradContext *ctx, Tensor x,
                          Tensor prior, Tensor weight, Tensor bias,
                          int64_t scale, int64_t pad, int64_t pad_mode,
                          double eps, bool dx_train, int64_t mode) {
        c10::cuda::CUDAGuard guard(x.device());
        const auto low_dt = x.scalar_type();
        Tensor out32;
        {
            at::NoGradGuard no_grad;
            auto xf = x.to(at::kFloat);
            if (mode == 3) {
                out32 = padded_s1(xf, weight, bias, pad, pad_mode, eps, dx_train);
            } else if (mode == 2) {
                out32 = nearest_spatial(xf, weight, bias, scale, eps, dx_train);
            } else if (mode == 0) {
                out32 = spatial(xf, xf, weight, bias, scale, eps, dx_train);
            } else {
                auto pf = prior.to(at::kFloat);
                out32 = spatial(xf, pf, weight, bias, scale, eps, dx_train);
            }
        }
        if (mode == 1)
            ctx->save_for_backward({x, prior, weight, bias});
        else
            ctx->save_for_backward({x, weight, bias});
        ctx->saved_data["scale"] = scale;
        ctx->saved_data["pad"] = pad;
        ctx->saved_data["pad_mode"] = pad_mode;
        ctx->saved_data["eps"] = eps;
        ctx->saved_data["dx_train"] = dx_train;
        ctx->saved_data["mode"] = mode;
        return out32.to(low_dt);
    }

    static torch::autograd::variable_list
    backward(torch::autograd::AutogradContext *ctx,
             torch::autograd::variable_list incoming) {
        torch::autograd::variable_list result(10);
        const int64_t mode = ctx->saved_data["mode"].toInt();
        const bool need_x = ctx->needs_input_grad(0);
        const bool need_p = (mode == 1) && ctx->needs_input_grad(1);
        const bool need_w = ctx->needs_input_grad(2);
        const bool need_b = ctx->needs_input_grad(3);
        if (!(need_x || need_p || need_w || need_b))
            return result;
        auto saved = ctx->get_saved_variables();
        const int64_t scale = ctx->saved_data["scale"].toInt();
        const int64_t pad = ctx->saved_data["pad"].toInt();
        const int64_t pad_mode = ctx->saved_data["pad_mode"].toInt();
        const double eps = ctx->saved_data["eps"].toDouble();
        const bool dx_train = ctx->saved_data["dx_train"].toBool();
        const Tensor &x = saved[0];
        const Tensor &prior = mode == 1 ? saved[1] : Tensor();
        const Tensor &weight = mode == 1 ? saved[2] : saved[1];
        const Tensor &bias = mode == 1 ? saved[3] : saved[2];
        const auto low_dt = x.scalar_type();
        const bool create_graph = at::GradMode::is_enabled();
        c10::cuda::CUDAGuard guard(x.device());

        if (create_graph) {
            const std::vector<Tensor> proxy = {
                x.view_as(x), mode == 1 ? prior.view_as(prior) : Tensor(),
                weight.view_as(weight), bias.view_as(bias)};
            const bool needs_grad[] = {need_x, need_p, need_w, need_b};
            std::vector<Tensor> req;
            for (int i = 0; i < 4; ++i)
                if (needs_grad[i])
                    req.push_back(proxy[i]);

            Tensor out;
            if (mode == 3) {
                out = padded_s1_reference(proxy[0], proxy[2], proxy[3], pad,
                                          pad_mode, eps);
            } else {
                auto xf = proxy[0].to(at::kFloat);
                auto pf = mode == 1 ? proxy[1].to(at::kFloat) : xf;
                out = spatial_half_reference(xf, pf, proxy[2], proxy[3], scale,
                                             eps, /*same_prior=*/mode == 0,
                                             /*nearest=*/mode == 2).to(low_dt);
            }
            auto grads = torch::autograd::grad({out}, req, {incoming[0]}, true,
                                               true, true);
            size_t idx = 0;
            for (int i = 0; i < 4; ++i)
                if (needs_grad[i])
                    result[i] = grads[idx++];
            return result;
        }

        at::AutoGradMode enable_grad(true);
        auto xf = x.detach().to(at::kFloat).set_requires_grad(need_x);
        auto pf = mode == 1 ? prior.detach().to(at::kFloat).set_requires_grad(need_p) : xf;
        auto wf = weight.detach().set_requires_grad(need_w);
        auto bf = bias.detach().set_requires_grad(need_b);
        auto gf = incoming[0].to(at::kFloat);

        Tensor out32;
        if (mode == 3)
            out32 = padded_s1(xf, wf, bf, pad, pad_mode, eps, dx_train);
        else if (mode == 2)
            out32 = nearest_spatial(xf, wf, bf, scale, eps, dx_train);
        else
            out32 = spatial(xf, pf, wf, bf, scale, eps, dx_train);

        std::vector<Tensor> leaves;
        if (xf.requires_grad()) leaves.push_back(xf);
        if (mode == 1 && pf.requires_grad()) leaves.push_back(pf);
        if (wf.requires_grad()) leaves.push_back(wf);
        if (bf.requires_grad()) leaves.push_back(bf);
        auto grads = torch::autograd::grad({out32}, leaves, {gf}, false, false);
        size_t idx = 0;
        Tensor g_xf = xf.requires_grad() ? grads[idx++] : Tensor();
        Tensor g_pf = (mode == 1 && pf.requires_grad()) ? grads[idx++] : Tensor();
        Tensor g_wf = wf.requires_grad() ? grads[idx++] : Tensor();
        Tensor g_bf = bf.requires_grad() ? grads[idx++] : Tensor();
        if (need_x)
            result[0] = g_xf.to(low_dt);
        if (need_p)
            result[1] = g_pf.to(low_dt);
        if (need_w) result[2] = g_wf;
        if (need_b) result[3] = g_bf;
        return result;
    }
};

} // namespace

at::Tensor spectral(at::Tensor y, at::Tensor p, at::Tensor k,
                    at::Tensor lambda, int64_t H, int64_t W, int64_t scale) {
    TORCH_CHECK(y.is_cuda() && p.is_cuda() && k.is_cuda() && lambda.is_cuda(),
                "half-spectrum training requires CUDA tensors");
    TORCH_CHECK(y.dim() == 4 && p.dim() == 4 && k.dim() == 4 && lambda.dim() == 4,
                "half-spectrum training expects 4D tensors");
    TORCH_CHECK(scale >= 1 && H > 0 && W > 0, "invalid scale or spatial size");
    const int64_t B = y.size(0), C = y.size(1), Hs = H * scale, Ws = W * scale;
    TORCH_CHECK(y.sizes() == at::IntArrayRef({B, C, H, W / 2 + 1}),
                "y must be (B, C, H, W//2 + 1)");
    TORCH_CHECK(p.sizes() == at::IntArrayRef({B, C, Hs, Ws / 2 + 1}),
                "p must be (B, C, H*s, W*s//2 + 1)");
    TORCH_CHECK((k.size(0) == 1 || k.size(0) == B) &&
                    (k.size(1) == 1 || k.size(1) == C) && k.size(2) == Hs &&
                    k.size(3) == Ws / 2 + 1,
                "k must be (1|B, 1|C, H*s, W*s//2 + 1)");
    TORCH_CHECK(lambda.sizes() == at::IntArrayRef({1, C, 1, 1}),
                "regularizer must be (1, C, 1, 1)");
    TORCH_CHECK((y.scalar_type() == at::kComplexFloat &&
                 p.scalar_type() == at::kComplexFloat &&
                 k.scalar_type() == at::kComplexFloat &&
                 lambda.scalar_type() == at::kFloat) ||
                    (y.scalar_type() == at::kComplexDouble &&
                     p.scalar_type() == at::kComplexDouble &&
                     k.scalar_type() == at::kComplexDouble &&
                     lambda.scalar_type() == at::kDouble),
                "half-spectrum training supports complex64/float32 or complex128/float64");
    c10::cuda::CUDAGuard guard(y.device());
    return HalfSolve::apply(y, p, k, lambda, H, W, scale);
}

at::Tensor spatial(at::Tensor x, at::Tensor prior, at::Tensor weight,
                   at::Tensor bias, int64_t scale, double eps, bool dx_train) {
    const bool same_prior = x.is_same(prior);
    const int64_t B = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
    const int64_t kh = weight.size(2), KB = weight.size(0);
    const int dev = x.get_device();
    c10::cuda::CUDAGuard guard(dev);

    const bool df64_s1_ok =
        weight.size(2) * weight.size(3) <= converse2d::otf::kMaxDf64Taps &&
        H <= converse2d::otf::kMaxDf64Dim && W <= converse2d::otf::kMaxDf64Dim;
    if (dx_train && scale == 1 && same_prior && df64_s1_ok) {
        if (dx_s1_train_supported(H, W, kh, dev)) {
            auto xc = (x.is_contiguous() && !x.is_neg() && !x.is_conj())
                          ? x
                          : x.resolve_neg().contiguous();
            return ZSplitS1Train::apply(xc, weight, bias, int64_t{0}, int64_t{0}, eps);
        }
        if (x.scalar_type() == at::kFloat) {
            if (dx_col_s1_train_supported(H, W, 0, 0, kh, dev)) {
                auto xc = column_input(x, 0);
                auto out = ColumnS1Train::apply(xc, weight, bias, int64_t{0}, int64_t{0}, eps);
                if (!out.empty())
                    return out.front();
            }
            if ((kh == 3 || kh == 5 || kh == 7) && KB * C <= 65535) {
                return TapsS1SharedTrain::apply(x, weight, bias, eps);
            }
        }
    }
    if (x.scalar_type() != at::kFloat) {
        auto dummy_or_prior = same_prior ? at::empty({0}, x.options()) : prior;
        return MixedSpatialFallbackTrain::apply(
            x, dummy_or_prior, weight, bias, scale, int64_t{0}, int64_t{0}, eps, dx_train,
            same_prior ? int64_t{0} : int64_t{1});
    }

    const int64_t lr_plane = H * (W / 2 + 1);
    const bool safe_fast = (scale >= 1 && scale <= 3) &&
                           lr_plane <= INT32_MAX - 256 &&
                           H <= INT32_MAX / scale && W <= INT32_MAX / scale &&
                           KB * C <= 65535 && B <= INT32_MAX;
    if (safe_fast) {
        if (same_prior) {
            return SpatialSelfOrNearestTrain::apply(x, weight, bias, scale, eps,
                                                    /*nearest=*/false);
        }
        const int64_t Hs = H * scale, Ws = W * scale;
        const bool prefer_alias_col = prefer_alias_column_train(Hs, Ws);
        if (dx_train && (scale == 2 || scale == 3) &&
            prefer_alias_col &&
            dx_col_alias_train_supported(Hs, Ws, scale, kh, false, dev)) {
            auto out = AliasIndepTrain::apply(x, prior, weight, bias, scale, eps);
            if (!out.empty())
                return out.front();
        }
        return SpatialIndepTrain::apply(x, prior, weight, bias, scale, eps);
    }

    const int64_t Hs = H * scale, Ws = W * scale;
    auto k = SeparablePSF::apply(weight, Hs, Ws);
    auto y = at::fft_rfft2(x);
    auto p = same_prior ? y : at::fft_rfft2(prior);
    auto lam =
        (at::sigmoid(bias.to(at::kDouble) - 9.0) + eps).to(x.scalar_type());
    auto z = HalfSolve::apply(y, p, k, lam, H, W, scale);
    return at::fft_irfft2(z, at::IntArrayRef({Hs, Ws}));
}

at::Tensor nearest_spatial(at::Tensor x, at::Tensor weight, at::Tensor bias,
                           int64_t scale, double eps, bool dx_train) {
    if (scale == 1)
        return spatial(x, x, weight, bias, 1, eps, dx_train);
    if (x.scalar_type() != at::kFloat) {
        return MixedSpatialFallbackTrain::apply(
            x, at::empty({0}, x.options()), weight, bias, scale, int64_t{0},
            int64_t{0}, eps, dx_train, int64_t{2});
    }
    const int64_t B = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
    const int64_t KB = weight.size(0);
    const int dev = x.get_device();
    c10::cuda::CUDAGuard guard(x.device());
    const bool safe_spatial = safe_nearest_spatial_shape(B, C, H, W, scale, KB);
    const int64_t Hs = H * scale, Ws = W * scale;
    const bool alias_supported = safe_spatial && dx_train &&
                                 weight.size(2) * weight.size(3) <= converse2d::otf::kMaxDf64Taps &&
                                 dx_col_alias_train_supported(Hs, Ws, scale, weight.size(2),
                                                              true, dev);
    const int64_t alias_groups = alias_supported
        ? dx_col_alias_train_groups(Hs, W, scale) : 0;
    int chosen_fb = -1;
    bool alias_pre_verified = false;
    if (auto poly_out = polyphase_nearest_train(x, weight, bias, scale, eps, dx_train,
                                                alias_supported, safe_spatial,
                                                alias_groups, &chosen_fb, &alias_pre_verified);
        poly_out.defined()) {
        return poly_out;
    }
    if (safe_spatial) {
        const bool use_alias = alias_supported &&
                               (chosen_fb >= 0 ? (chosen_fb == 0)
                                               : prefer_alias_column_train(Hs, Ws));
        if (use_alias) {
            auto out = AliasNearestTrain::apply(x, weight, bias, scale, eps, alias_pre_verified);
            if (!out.empty())
                return out.front();
        }
        return SpatialSelfOrNearestTrain::apply(x, weight, bias, scale, eps,
                                                /*nearest=*/true);
    }
    auto prior = at::upsample_nearest2d(x, {H * scale, W * scale});
    return spatial(x, prior, weight, bias, scale, eps, dx_train);
}

at::Tensor padded_s1(at::Tensor x, at::Tensor weight, at::Tensor bias,
                     int64_t padding, int64_t pad_mode, double eps,
                     bool dx_train) {
    const int64_t H0 = x.size(2), W0 = x.size(3);
    const int64_t H = H0 + 2 * padding, W = W0 + 2 * padding;
    const int64_t kh = weight.size(2);
    const bool df64_pad_ok =
        weight.size(2) * weight.size(3) <= converse2d::otf::kMaxDf64Taps &&
        H <= converse2d::otf::kMaxDf64Dim && W <= converse2d::otf::kMaxDf64Dim;
    if (dx_train && df64_pad_ok) {
        const int dev = x.get_device();
        c10::cuda::CUDAGuard guard(dev);
        if (dx_s1_train_supported(H, W, kh, dev))
            return ZSplitS1Train::apply(x.resolve_neg().contiguous(), weight, bias,
                                         padding, pad_mode, eps);
        if (x.scalar_type() == at::kFloat &&
            dx_col_s1_train_supported(H, W0, padding, static_cast<int>(pad_mode), kh, dev)) {
            auto out = ColumnS1Train::apply(column_input(x, padding), weight, bias,
                                            padding, pad_mode, eps);
            if (!out.empty())
                return out.front();
        }
    }
    if (x.scalar_type() != at::kFloat) {
        return MixedSpatialFallbackTrain::apply(
            x, at::empty({0}, x.options()), weight, bias, int64_t{1}, padding,
            pad_mode, eps, dx_train, int64_t{3});
    }
    auto xp = apply_aten_pad2d(x, padding, pad_mode);
    const bool use_taps = dx_train && df64_pad_ok &&
                          (kh == 3 || kh == 5 || kh == 7) &&
                          weight.size(0) * x.size(1) <= 65535;
    auto out = use_taps ? TapsS1SharedTrain::apply(xp, weight, bias, eps)
                        : spatial(xp, xp, weight, bias, 1, eps, false);
    return padding > 0
        ? out.slice(-2, padding, H - padding).slice(-1, padding, W - padding)
        : out;
}

at::Tensor circular_s1(at::Tensor x, at::Tensor weight, at::Tensor bias,
                       int64_t padding, double eps, bool dx_train) {
    return padded_s1(x, weight, bias, padding, /*pad_mode=*/0, eps, dx_train);
}

} // namespace converse2d::half_training
#endif
