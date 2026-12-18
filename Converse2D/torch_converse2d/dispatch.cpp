#include "dispatch.h"
#include "runtime/config.h"
#include "runtime/mixed_io.h"
#include "runtime/runtime.h"
#include "solvers/spectral/cufftdx_inference.h"
#include "solvers/polyphase/polyphase_inference.h"
#include "solvers/spectral/spectral_inference.h"
#include "reference/cpu_reference.h"
#include "solvers/spectral/half_training.h"
#include "solvers/legacy_full/full_training.h"
#include <ATen/ATen.h>
#include <ATen/autocast_mode.h>
#include <ATen/core/grad_mode.h>
#include <climits>
#include <cmath>
#include <limits>
using at::Tensor;
#ifdef CONVERSE2D_WITH_CUDA
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif
static void check_problem(const Tensor &x, const Tensor &weight, const Tensor &bias,
                          int64_t scale, double eps, const std::string &variant) {
    TORCH_CHECK(variant == "v7", "FP32 release supports only variant v7");
    TORCH_CHECK(scale >= 1 && std::isfinite(eps) && eps > 0,
                "scale >= 1 and finite eps > 0 required");
    TORCH_CHECK(x.dim() == 4 && x.numel() > 0, "x must be nonempty (B,C,H,W)");
    auto B = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
    TORCH_CHECK(H <= INT64_MAX / scale && W <= INT64_MAX / scale,
                "output size overflow");
    const int64_t Hs = H * scale, Ws = W * scale;
    TORCH_CHECK(weight.dim() == 4 &&
                    (weight.size(0) == 1 || weight.size(0) == B) &&
                    (weight.size(1) == 1 || weight.size(1) == C) &&
                    weight.size(2) > 0 && weight.size(3) > 0 &&
                    weight.size(2) <= Hs && weight.size(3) <= Ws,
                "weight must be (1|B,1|C,kh,kw) and kernel must fit output");
    TORCH_CHECK(bias.sizes() == at::IntArrayRef({1, C, 1, 1}),
                "bias must be (1,C,1,1)");
    if (x.scalar_type() == at::kFloat) {
        for (const auto &t : {weight, bias}) {
            TORCH_CHECK(t.device() == x.device() &&
                            t.scalar_type() == at::kFloat,
                        "all tensors must have the same device and dtype");
        }
    } else if (converse2d::runtime::mixed_io()) {
        TORCH_CHECK(x.scalar_type() == at::kHalf ||
                        x.scalar_type() == at::kBFloat16,
                    "Converse2D mixed I/O requires FP32, FP16, or BF16 activation");
#ifdef CONVERSE2D_WITH_CUDA
        if (x.is_cuda()) {
            const auto mdt = x.scalar_type() == at::kHalf
                                 ? converse2d::MixedDtype::Float16
                                 : converse2d::MixedDtype::BFloat16;
            const int cc = converse2d::device_sm_cc(x.get_device());
            TORCH_CHECK(converse2d::sm_supports_mixed_dtype(cc, mdt),
                        "Converse2D ",
                        (mdt == converse2d::MixedDtype::BFloat16 ? "BF16" : "FP16"),
                        " mixed precision requires Compute Capability >= ",
                        (mdt == converse2d::MixedDtype::BFloat16 ? "8.0 (sm_80+)" : "7.5 (sm_75+)"),
                        ", got sm_", cc);
        }
#endif
        for (const auto &t : {weight, bias}) {
            TORCH_CHECK(t.device() == x.device() && t.scalar_type() == at::kFloat,
                        "weight and bias must remain FP32 on the same device");
        }
    } else {
        TORCH_CHECK(false, "Converse2D requires FP32 tensors");
    }
}

static Tensor converse2d_forward_impl(Tensor x, Tensor x0, Tensor weight, Tensor bias,
                                      int64_t scale, double eps,
                                      const std::string &variant,
                                      bool allow_fixed_alias = true) {
    check_problem(x, weight, bias, scale, eps, variant);
    auto B = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
    const int64_t Hs = H * scale, Ws = W * scale;
    TORCH_CHECK(x0.sizes() == at::IntArrayRef({B, C, Hs, Ws}),
                "x0 must be (B,C,H*scale,W*scale)");
    TORCH_CHECK(x0.device() == x.device() && x0.scalar_type() == x.scalar_type(),
                "all tensors must have the same device and dtype");
#ifdef CONVERSE2D_WITH_CUDA
    c10::cuda::OptionalCUDAGuard device_guard;
    if (x.is_cuda())
        device_guard.set_index(x.get_device());
#endif
#ifdef CONVERSE2D_WITH_CUDA
    // Preserve the FP32 autograd graph before changing layout.
    if (x.is_cuda() && at::GradMode::is_enabled() &&
        (x.requires_grad() || x0.requires_grad() || weight.requires_grad() ||
         bias.requires_grad())) {
        const auto tp = converse2d::runtime::training_path();
        if (tp != converse2d::runtime::TrainingPath::Full) {
            return converse2d::half_training::spatial(
                x, x0, weight, bias, scale, eps,
                tp == converse2d::runtime::TrainingPath::Half);
        }
        if (x.scalar_type() != at::kFloat) {
            auto x32 = x.to(at::kFloat);
            auto x032 = x.is_same(x0) ? x32 : x0.to(at::kFloat);
            return converse2d::full_training::spatial(
                       x32, x032, weight, bias, scale, eps)
                .to(x.scalar_type());
        }
        return converse2d::full_training::spatial(x, x0, weight, bias, scale,
                                                  eps);
    }
#endif
    const bool training = at::GradMode::is_enabled() &&
                          (x.requires_grad() || x0.requires_grad() ||
                           weight.requires_grad() || bias.requires_grad());
    const bool same_prior = x.is_same(x0);
    auto source = weight;
    x = x.resolve_neg().contiguous();
    x0 = same_prior ? x : x0.resolve_neg().contiguous();
    bias = bias.contiguous();
    const bool real_fft = !training; // CPU training uses full spectra too.
#ifdef CONVERSE2D_WITH_CUDA
    namespace inference = converse2d::inference;
    namespace rt = converse2d::runtime;
    // Route B: unify no_grad, inference_mode, and frozen GradMode on CUDA when
    // Path != Legacy, while preserving Path::Legacy and CPU behavior verbatim.
    const auto path = (x.is_cuda() && !training) ? rt::path() : rt::Path::Legacy;
    at::AutoGradMode grad_guard(
        at::GradMode::is_enabled() &&
        !(x.is_cuda() && !training && path != rt::Path::Legacy));
    if (path == rt::Path::Fixed && real_fft) {
        if (same_prior && scale == 1) {
            auto out = inference::fixed_filter(x, weight, bias, eps);
            if (out.defined())
                return out;
        } else if (allow_fixed_alias && (scale == 2 || scale == 3)) {
            auto out = inference::fixed_filter_alias(x, x0, weight, bias, scale, eps);
            if (out.defined())
                return out;
        }
    }
    if (x.scalar_type() != at::kFloat) {
        auto x32 = x.to(at::kFloat);
        auto x032 = same_prior ? x32 : x0.to(at::kFloat);
        return converse2d_forward_impl(x32, x032, weight, bias, scale, eps, variant, allow_fixed_alias)
            .to(x.scalar_type());
    }
    // Folded pipeline (exact v4.0.0 bytes):
    //   - s=1 forms |FB|^2 in its correction instead of reading cached power;
    //   - s in {2, 3} fuses alias_correction + apply_correction in registers
    //     (no Q tensor materialized);
    //   - both invert through an own probe-admitted C2R plan (no ATen input
    //     copy) and fold 1/N on power-of-two HR planes (exact scaling).
    const bool pipeline_s1 = path != rt::Path::Legacy && scale == 1;
    const bool pipeline_sx =
        path != rt::Path::Legacy && real_fft && (scale == 2 || scale == 3);
    const bool pipeline = pipeline_s1 || pipeline_sx;
    const int64_t plane = Hs * Ws;
    const bool fold = pipeline && (plane & (plane - 1)) == 0;
    const bool compensated =
        x.is_cuda() && !at::GradMode::is_enabled() && real_fft &&
        path != rt::Path::Legacy &&
        converse2d::config::internal_diagnostic::otf_precision_override() != 0 &&
        eps >= std::numeric_limits<float>::min() &&
        eps <= std::numeric_limits<float>::max();
#else
    const bool pipeline_s1 = false, pipeline_sx = false, pipeline = false, fold = false;
    const bool compensated = false;
    if (x.scalar_type() != at::kFloat) {
        auto x32 = x.to(at::kFloat);
        auto x032 = same_prior ? x32 : x0.to(at::kFloat);
        return converse2d_forward_impl(x32, x032, weight, bias, scale, eps, variant, allow_fixed_alias)
            .to(x.scalar_type());
    }
#endif
    auto lambda = compensated ? bias.resolve_neg().contiguous()
                              : (at::sigmoid(bias - 9.0) + eps);
    auto spectra = spectrum(source, weight, Hs, Ws, scale, real_fft,
                            !pipeline_s1 && !compensated);
    auto fb = spectra.first, invw = spectra.second;
    auto fy = real_fft ? at::fft_rfft2(x) : at::fft_fft2(x);
    auto fx0 =
        same_prior ? fy : (real_fft ? at::fft_rfft2(x0) : at::fft_fft2(x0));
    Tensor fx;
#ifdef CONVERSE2D_WITH_CUDA
    if (x.is_cuda() && !at::GradMode::is_enabled()) {
        const double output_scale =
            fold ? 1.0 / (static_cast<double>(Hs) * static_cast<double>(Ws)) : 0.0;
        fx = converse_spectral_cuda(fy, fx0, fb, invw, lambda, H, W, scale,
                                    real_fft, output_scale, pipeline_sx,
                                    compensated, eps);
        if (pipeline) { // fx is this call's own spectrum; the inverse consumes it
            auto out = rt::irfft2_unnormalized(fx, Hs, Ws);
            return fold ? out
                        : out.mul_(1.0 / (static_cast<double>(Hs) * static_cast<double>(Ws)));
        }
    } else
#endif
    {
        fx = converse2d::reference::spectral(fy, fx0, fb, invw, lambda, W, Ws,
                                             scale, real_fft);
    }
    auto out = real_fft ? at::fft_irfft2(fx, at::IntArrayRef({Hs, Ws}))
                        : at::real(at::fft_ifft2(fx));
    return out;
}

Tensor converse2d_forward(Tensor x, Tensor x0, Tensor weight, Tensor bias,
                          int64_t scale, double eps,
                          const std::string &variant) {
    return converse2d_forward_impl(std::move(x), std::move(x0), std::move(weight),
                                   std::move(bias), scale, eps, variant);
}

// Explicit nearest-prior API for s in {2, 3} with odd kh in {3, 5, 7}:
// avoids materializing upsample_nearest2d(x) and its HR row R2C on CUDA.
Tensor converse2d_nearest_forward(Tensor x, Tensor weight, Tensor bias,
                                  int64_t scale, double eps,
                                  const std::string &variant) {
    check_problem(x, weight, bias, scale, eps, variant);
#ifdef CONVERSE2D_WITH_CUDA
    const bool differentiable = at::GradMode::is_enabled() &&
        (x.requires_grad() || weight.requires_grad() || bias.requires_grad());
    if (differentiable && x.is_cuda() && (scale == 2 || scale == 3 || scale == 4)) {
        const auto tp = converse2d::runtime::training_path();
        if (tp != converse2d::runtime::TrainingPath::Full) {
            return converse2d::half_training::nearest_spatial(
                x, weight, bias, scale, eps,
                tp == converse2d::runtime::TrainingPath::Half);
        }
    }
    // Explicit nearest-prior CUDA calls with all-frozen inputs share the safe
    // inference semantics (matching no_grad / inference_mode) for scale >= 2,
    // leaving s=1 and ordinary forward(x, x0) contracts unchanged.
    at::AutoGradMode grad_guard(
        at::GradMode::is_enabled() &&
        !(x.is_cuda() && !differentiable &&
          (scale >= 2 || converse2d::runtime::path() != converse2d::runtime::Path::Legacy)));
    if (x.is_cuda() && !differentiable &&
        x.scalar_type() == at::kFloat && (scale == 2 || scale == 3 || scale == 4)) {
        auto out = converse2d::inference::polyphase_nearest(x, weight, bias, scale, eps);
        if (out.defined())
            return out;
    }
    const auto kh = weight.size(2);
    if (x.is_cuda() && !differentiable && !at::GradMode::is_enabled() &&
        converse2d::runtime::path() == converse2d::runtime::Path::Fixed &&
        x.layout() == c10::kStrided && weight.layout() == c10::kStrided &&
        bias.layout() == c10::kStrided &&
        !at::autocast::is_autocast_enabled(at::kCUDA) &&
        (scale == 2 || scale == 3) && (kh == 3 || kh == 5 || kh == 7)) {
        c10::cuda::CUDAGuard device_guard(x.device());
        auto out = converse2d::inference::fixed_filter_alias_nearest(
            x.resolve_neg().contiguous(), weight, bias, scale, eps);
        if (out.defined())
            return out;
    }
#endif
    auto prior = at::upsample_nearest2d(
        x, at::IntArrayRef({scale * x.size(2), scale * x.size(3)}));
    return converse2d_forward_impl(x, prior, weight, bias, scale, eps, variant,
                                   /*allow_fixed_alias=*/false);
}

// An explicit nearest-prior API: ordinary forward(x, x0, ...) never guesses
// prior provenance or changes its arithmetic. CPU and every differentiable
// GradMode call retain the existing full operator and its autograd graph.
Tensor converse2d_nearest_k2_s2(Tensor x, Tensor weight, Tensor bias,
                               double eps, const std::string& variant) {
    TORCH_CHECK(variant == "v7", "FP32 release supports only variant v7");
    TORCH_CHECK(std::isfinite(eps) && eps > 0, "eps must be finite and positive");
    TORCH_CHECK(x.scalar_type() == at::kFloat && weight.scalar_type() == at::kFloat &&
                    bias.scalar_type() == at::kFloat,
                "Converse2D requires FP32 tensors");
    TORCH_CHECK(x.layout() == c10::kStrided && weight.layout() == c10::kStrided &&
                    bias.layout() == c10::kStrided, "strided tensors required");
    TORCH_CHECK(x.device() == weight.device() && x.device() == bias.device(), "device mismatch");
    TORCH_CHECK(x.dim() == 4 && x.numel() > 0, "x must be nonempty (B,C,H,W)");
    const auto B = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
    TORCH_CHECK(x.numel() <= INT64_MAX / 4 && H <= INT64_MAX / 2 && W <= INT64_MAX / 2,
                "output size overflow");
    TORCH_CHECK(weight.dim() == 4 && weight.size(2) == 2 && weight.size(3) == 2 &&
                    (weight.size(0) == 1 || weight.size(0) == B) &&
                    (weight.size(1) == 1 || weight.size(1) == C),
                "explicit nearest k2/s2 requires weight (1|B,1|C,2,2)");
    TORCH_CHECK(bias.sizes() == at::IntArrayRef({1, C, 1, 1}), "bias must be (1,C,1,1)");
    const bool differentiable = at::GradMode::is_enabled() &&
        (x.requires_grad() || weight.requires_grad() || bias.requires_grad());
#ifdef CONVERSE2D_WITH_CUDA
    // Two-component FP32 arithmetic requires a finite nonzero regularizer.
    // Preserve the original ATen behavior for eps outside normal FP32 range.
    if (x.is_cuda() && !differentiable && eps >= std::numeric_limits<float>::min()
            && eps <= std::numeric_limits<float>::max()) {
        TORCH_CHECK(!at::autocast::is_autocast_enabled(at::kCUDA), "autocast must be disabled");
        // Compatibility entry sharing the unified Polyphase Path A1 <2, 2, 2> implementation.
        return converse2d::inference::polyphase_pointwise_cuda(x, weight, bias, 2, eps);
    }
#endif
    auto prior = at::upsample_nearest2d(x, at::IntArrayRef({2 * H, 2 * W}));
    return converse2d_forward(x, prior, weight, bias, 2, eps, variant);
}

Tensor converse2d_inference_padded_s1(Tensor x, Tensor weight, Tensor bias,
                                      int64_t padding,
                                      const std::string &padding_mode,
                                      double eps) {
    check_problem(x, weight, bias, 1, eps, "v7");
    int pad_mode = -1;
    if (padding_mode == "circular")
        pad_mode = 0;
    else if (padding_mode == "replicate")
        pad_mode = 1;
    else if (padding_mode == "reflect")
        pad_mode = 2;
    else if (padding_mode == "constant")
        pad_mode = 3;
    TORCH_CHECK(pad_mode >= 0,
                "padding_mode must be circular, replicate, reflect, or constant");
    const int64_t h = x.size(2), w = x.size(3);
    if (pad_mode == 2) {
        TORCH_CHECK(padding >= 0 && padding < h && padding < w,
                    "reflect padding must be strictly less than input dimensions");
    } else {
        TORCH_CHECK(padding >= 0 && padding <= h && padding <= w,
                    "padding must not exceed input dimensions");
    }
#ifdef CONVERSE2D_WITH_CUDA
    const bool differentiable = at::GradMode::is_enabled() &&
        (x.requires_grad() || weight.requires_grad() || bias.requires_grad());
    at::AutoGradMode grad_guard(
        at::GradMode::is_enabled() &&
        !(x.is_cuda() && !differentiable &&
          converse2d::runtime::path() != converse2d::runtime::Path::Legacy));
    if (!differentiable && !at::GradMode::is_enabled() && x.is_cuda() &&
        converse2d::runtime::path() == converse2d::runtime::Path::Fixed) {
        c10::cuda::CUDAGuard device_guard(x.device());
        auto out = converse2d::inference::fixed_filter_padded_s1(
            x.resolve_neg().contiguous(), weight, bias.contiguous(),
            padding, pad_mode, eps);
        if (out.defined())
            return out;
    }
#endif
    auto xp = padding > 0
        ? (pad_mode == 3 ? at::pad(x, {padding, padding, padding, padding}, "constant", 0.0)
                         : at::pad(x, {padding, padding, padding, padding}, padding_mode))
        : x;
    auto out = converse2d_forward(xp, xp, weight, bias, 1, eps, "v7");
    return padding > 0
        ? out.slice(-2, padding, padding + h).slice(-1, padding, padding + w).contiguous()
        : out;
}

#ifdef CONVERSE2D_WITH_CUDA
static bool valid_mixed_training_input(const Tensor &x) {
    if (x.scalar_type() == at::kFloat)
        return true;
    if (!converse2d::runtime::mixed_io() || !x.is_cuda())
        return false;
    const int cc = converse2d::device_sm_cc(x.get_device());
    if (x.scalar_type() == at::kHalf)
        return converse2d::sm_supports_mixed_dtype(cc, converse2d::MixedDtype::Float16);
    if (x.scalar_type() == at::kBFloat16)
        return converse2d::sm_supports_mixed_dtype(cc, converse2d::MixedDtype::BFloat16);
    return false;
}

Tensor converse2d_training_circular_s1(Tensor x, Tensor weight, Tensor bias,
                                       int64_t padding, double eps) {
    TORCH_CHECK(x.is_cuda() && valid_mixed_training_input(x) && x.dim() == 4 &&
                    x.numel() > 0,
                "circular s1 training requires nonempty CUDA FP32 (or SM-supported mixed) NCHW input");
    TORCH_CHECK(x.is_contiguous() && !x.is_neg() && !x.is_conj(),
                "circular s1 input must be contiguous without lazy flags");
    const int64_t b = x.size(0), c = x.size(1), h = x.size(2), w = x.size(3);
    const auto tp = converse2d::runtime::training_path();
    const bool allow_zero = tp == converse2d::runtime::TrainingPath::Half;
    TORCH_CHECK((padding > 0 || (padding == 0 && allow_zero)) && padding <= h &&
                    padding <= w,
                "positive circular padding must not exceed the input dimensions");
    TORCH_CHECK(std::isfinite(eps) && eps > 0, "finite eps > 0 required");
    for (const auto &t : {weight, bias})
        TORCH_CHECK(t.device() == x.device() && t.scalar_type() == at::kFloat,
                    "all tensors must have the same device and FP32 dtype");
    TORCH_CHECK(weight.dim() == 4 &&
                    (weight.size(0) == 1 || weight.size(0) == b) &&
                    (weight.size(1) == 1 || weight.size(1) == c) &&
                    weight.size(2) > 0 && weight.size(3) > 0 &&
                    weight.size(2) <= h + 2 * padding &&
                    weight.size(3) <= w + 2 * padding,
                "weight shape/kernel size invalid");
    TORCH_CHECK(bias.sizes() == at::IntArrayRef({1, c, 1, 1}),
                "bias must be (1,C,1,1)");
    TORCH_CHECK(at::GradMode::is_enabled() &&
                    (x.requires_grad() || weight.requires_grad() ||
                     bias.requires_grad()),
                "circular s1 entry is for differentiable training only");
    c10::cuda::CUDAGuard guard(x.device());
    if (tp != converse2d::runtime::TrainingPath::Full) {
        return converse2d::half_training::circular_s1(
            x, weight, bias, padding, eps,
            tp == converse2d::runtime::TrainingPath::Half);
    }
    if (x.scalar_type() != at::kFloat) {
        return converse2d::full_training::circular_s1_full(
                   x.to(at::kFloat), weight, bias, padding, eps)
            .to(x.scalar_type());
    }
    return converse2d::full_training::circular_s1_full(x, weight, bias, padding,
                                                       eps);
}

Tensor converse2d_training_padded_s1(Tensor x, Tensor weight, Tensor bias,
                                     int64_t padding,
                                     const std::string &padding_mode,
                                     double eps) {
    if (padding_mode == "circular")
        return converse2d_training_circular_s1(x, weight, bias, padding, eps);
    int64_t pad_mode = -1;
    if (padding_mode == "replicate")
        pad_mode = 1;
    else if (padding_mode == "reflect")
        pad_mode = 2;
    else if (padding_mode == "constant")
        pad_mode = 3;
    TORCH_CHECK(pad_mode >= 1,
                "padding_mode must be circular, replicate, reflect, or constant");
    TORCH_CHECK(x.is_cuda() && valid_mixed_training_input(x) && x.dim() == 4 &&
                    x.numel() > 0,
                "padded s1 training requires nonempty CUDA FP32 (or SM-supported mixed) NCHW input");
    const int64_t b = x.size(0), c = x.size(1), h = x.size(2), w = x.size(3);
    const auto tp = converse2d::runtime::training_path();
    const bool valid_min_pad =
        padding > 0 || (padding == 0 && tp == converse2d::runtime::TrainingPath::Half);
    if (pad_mode == 2) {
        TORCH_CHECK(valid_min_pad && padding < h && padding < w,
                    "reflect padding must be strictly less than input dimensions");
    } else {
        TORCH_CHECK(valid_min_pad && padding <= h && padding <= w,
                    "positive padding must not exceed the input dimensions");
    }
    TORCH_CHECK(std::isfinite(eps) && eps > 0, "finite eps > 0 required");
    for (const auto &t : {weight, bias})
        TORCH_CHECK(t.device() == x.device() && t.scalar_type() == at::kFloat,
                    "all tensors must have the same device and FP32 dtype");
    TORCH_CHECK(weight.dim() == 4 &&
                    (weight.size(0) == 1 || weight.size(0) == b) &&
                    (weight.size(1) == 1 || weight.size(1) == c) &&
                    weight.size(2) > 0 && weight.size(3) > 0 &&
                    weight.size(2) <= h + 2 * padding &&
                    weight.size(3) <= w + 2 * padding,
                "weight shape/kernel size invalid");
    TORCH_CHECK(bias.sizes() == at::IntArrayRef({1, c, 1, 1}),
                "bias must be (1,C,1,1)");
    TORCH_CHECK(at::GradMode::is_enabled() &&
                    (x.requires_grad() || weight.requires_grad() ||
                     bias.requires_grad()),
                "padded s1 entry is for differentiable training only");
    c10::cuda::CUDAGuard guard(x.device());
    if (tp != converse2d::runtime::TrainingPath::Full) {
        return converse2d::half_training::padded_s1(
            x, weight, bias, padding, pad_mode, eps,
            tp == converse2d::runtime::TrainingPath::Half);
    }
    if (x.scalar_type() != at::kFloat) {
        return converse2d::full_training::padded_s1_full(
                   x.to(at::kFloat), weight, bias, padding, pad_mode, padding_mode, eps)
            .to(x.scalar_type());
    }
    return converse2d::full_training::padded_s1_full(
        x, weight, bias, padding, pad_mode, padding_mode, eps);
}
#endif
