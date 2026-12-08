#include "layernorm.h"
#include "../core/mixed_io.h"
#include "../core/runtime.h"
#include <ATen/core/grad_mode.h>
#include <climits>
#include <cmath>
#ifdef CONVERSE2D_WITH_CUDA
#include <c10/cuda/CUDAGuard.h>
#endif

namespace converse2d::peripheral {
namespace {
at::Tensor reference(const at::Tensor& input, const at::Tensor& weight,
                     const at::Tensor& bias, double eps) {
    const auto mean = at::mean(input, {1}, true);
    const auto variance = at::mean(at::pow(input - mean, 2), {1}, true);
    // Keep the two original subtractions as separate autograd operations.
    const auto normalized = (input - mean) / at::sqrt(variance + eps);
    return weight.unsqueeze(1).unsqueeze(2) * normalized + bias.unsqueeze(1).unsqueeze(2);
}

bool allowed_ln_io_dtype(const at::Device& dev, at::ScalarType st) {
    if (st == at::kFloat) return true;
    if (!converse2d::runtime::mixed_io()) return false;
#ifdef CONVERSE2D_WITH_CUDA
    if (dev.is_cuda()) {
        const int cc = converse2d::device_sm_cc(dev.index());
        if (st == at::kHalf) return cc >= 75;
        if (st == at::kBFloat16) return cc >= 80;
    }
#endif
    return false;
}

void check_contract(const at::Tensor& input, const at::Tensor& weight,
                    const at::Tensor& bias, double eps) {
    TORCH_CHECK(allowed_ln_io_dtype(input.device(), input.scalar_type()) &&
                weight.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "channel LayerNorm requires FP32 weight/bias and SM-supported activation dtype");
    TORCH_CHECK(input.dim() == 4 && weight.dim() == 1 && bias.dim() == 1 &&
                weight.numel() == input.size(1) && bias.sizes() == weight.sizes(), "expected NCHW and channel vectors");
    TORCH_CHECK(input.device() == weight.device() && input.device() == bias.device(), "device mismatch");
    TORCH_CHECK(std::isfinite(eps) && eps > 0, "eps must be finite and positive");
}

#ifdef CONVERSE2D_WITH_CUDA
bool plain_cuda(const at::Tensor& t) {
    return t.is_cuda() && t.layout() == c10::kStrided && t.is_contiguous() &&
           !t.is_neg() && !t.is_conj() && t.scalar_type() == at::kFloat;
}

bool plain_mixed_cuda(const at::Tensor& t) {
    return t.is_cuda() && t.layout() == c10::kStrided && t.is_contiguous() &&
           !t.is_neg() && !t.is_conj() && allowed_ln_io_dtype(t.device(), t.scalar_type());
}

// Shared CUDA domain of the fused inference forward, the training forward
// with statistics and the fused backward.
bool fused_domain(const at::Tensor& input, const at::Tensor& weight, const at::Tensor& bias) {
    // These specializations only need ATen reduction strides 1, 4 and 8.
    const auto channels = input.size(1);
    return plain_mixed_cuda(input) && plain_cuda(weight) && plain_cuda(bias) &&
        (channels == 32 || channels == 48 || channels == 64 || channels == 96 ||
         channels == 128 || channels == 192) && input.size(2) * input.size(3) > 1 &&
        input.numel() > 0 && input.numel() <= INT_MAX / int64_t(sizeof(float));
}
#endif
} // namespace

at::Tensor channel_layernorm(const at::Tensor& input, const at::Tensor& weight,
                             const at::Tensor& bias, double eps) {
    check_contract(input, weight, bias, eps);
#ifdef CONVERSE2D_WITH_CUDA
    if (!at::GradMode::is_enabled() && fused_domain(input, weight, bias)) {
        c10::cuda::CUDAGuard guard(input.device());
        return channel_layernorm_cuda(input, weight, bias, eps);
    }
#endif
    if (input.scalar_type() != at::kFloat)
        return reference(input.to(at::kFloat), weight, bias, eps).to(input.scalar_type());
    return reference(input, weight, bias, eps);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> channel_layernorm_forward_stats(
    const at::Tensor& input, const at::Tensor& weight, const at::Tensor& bias, double eps) {
    check_contract(input, weight, bias, eps);
#ifdef CONVERSE2D_WITH_CUDA
    TORCH_CHECK(fused_domain(input, weight, bias),
                "channel LayerNorm training statistics require contiguous CUDA FP32 NCHW with 32, 48, 64, 96, 128 or 192 channels");
    c10::cuda::CUDAGuard guard(input.device());
    at::Tensor mean, denominator;
    auto output = channel_layernorm_cuda(input, weight, bias, eps, &mean, &denominator, false);
    return {output, mean, denominator};
#else
    TORCH_CHECK(false, "channel LayerNorm training statistics require the CUDA build");
#endif
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> channel_layernorm_backward(
    const at::Tensor& grad_output, const at::Tensor& input, const at::Tensor& mean,
    const at::Tensor& denominator, const at::Tensor& weight,
    bool needs_input, bool needs_weight, bool needs_bias) {
#ifdef CONVERSE2D_WITH_CUDA
    TORCH_CHECK(fused_domain(input, weight, weight) && plain_cuda(grad_output) &&
                plain_cuda(mean) && plain_cuda(denominator) &&
                grad_output.sizes() == input.sizes() &&
                mean.numel() == input.size(0) * input.size(2) * input.size(3) &&
                denominator.sizes() == mean.sizes() &&
                grad_output.device() == input.device() && mean.device() == input.device() &&
                denominator.device() == input.device() && weight.device() == input.device(),
                "channel LayerNorm backward requires the tensors produced by its forward");
    if (!needs_input && !needs_weight && !needs_bias) return {};
    c10::cuda::CUDAGuard guard(input.device());
    return channel_layernorm_backward_cuda(grad_output, input, mean, denominator, weight,
                                           needs_input, needs_weight, needs_bias, false, nullptr);
#else
    TORCH_CHECK(false, "channel LayerNorm backward requires the CUDA build");
#endif
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> channel_layernorm_nhwc_forward_stats(
    const at::Tensor& input, const at::Tensor& weight, const at::Tensor& bias, double eps,
    c10::optional<at::ScalarType> out_dtype) {
    check_contract(input, weight, bias, eps);
#ifdef CONVERSE2D_WITH_CUDA
    const auto target_dt = out_dtype.value_or(input.scalar_type());
    const bool combo_ok = allowed_ln_io_dtype(input.device(), target_dt) &&
        (target_dt == input.scalar_type() ||
         (input.scalar_type() == at::kFloat && (target_dt == at::kHalf || target_dt == at::kBFloat16)));
    TORCH_CHECK(fused_domain(input, weight, bias) && combo_ok,
                "channel LayerNorm NHWC forward requires contiguous CUDA NCHW with 32, 48, 64, 96, 128 or 192 channels");
    c10::cuda::CUDAGuard guard(input.device());
    at::Tensor mean, denominator;
    auto output = channel_layernorm_cuda(input, weight, bias, eps, &mean, &denominator, true, target_dt);
    return {output, mean, denominator};
#else
    TORCH_CHECK(false, "channel LayerNorm NHWC forward requires the CUDA build");
#endif
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> channel_layernorm_nhwc_backward(
    const at::Tensor& grad_nhwc, const at::Tensor& input, const at::Tensor& mean,
    const at::Tensor& denominator, const at::Tensor& weight,
    const c10::optional<at::Tensor>& residual_grad,
    bool needs_input, bool needs_weight, bool needs_bias) {
#ifdef CONVERSE2D_WITH_CUDA
    const int64_t pixels = input.size(0) * input.size(2) * input.size(3);
    const bool grad_dt_ok = grad_nhwc.scalar_type() == input.scalar_type() ||
        (input.scalar_type() == at::kFloat &&
         (grad_nhwc.scalar_type() == at::kHalf || grad_nhwc.scalar_type() == at::kBFloat16));
    TORCH_CHECK(fused_domain(input, weight, weight) && plain_mixed_cuda(grad_nhwc) &&
                grad_dt_ok && plain_cuda(mean) && plain_cuda(denominator) &&
                grad_nhwc.dim() == 2 && grad_nhwc.size(0) == pixels && grad_nhwc.size(1) == input.size(1) &&
                mean.numel() == pixels && denominator.sizes() == mean.sizes() &&
                grad_nhwc.device() == input.device() && mean.device() == input.device() &&
                denominator.device() == input.device() && weight.device() == input.device(),
                "channel LayerNorm NHWC backward requires [pixels, C] grad and forward stats");
    const at::Tensor* res_ptr = nullptr;
    if (residual_grad.has_value() && residual_grad->defined()) {
        TORCH_CHECK(plain_mixed_cuda(*residual_grad) &&
                    residual_grad->scalar_type() == input.scalar_type() &&
                    residual_grad->sizes() == input.sizes() &&
                    residual_grad->device() == input.device(),
                    "channel LayerNorm NHWC backward residual_grad must match input NCHW tensor");
        res_ptr = &residual_grad.value();
    }
    if (!needs_input && !needs_weight && !needs_bias) return {};
    c10::cuda::CUDAGuard guard(input.device());
    return channel_layernorm_backward_cuda(grad_nhwc, input, mean, denominator, weight,
                                           needs_input, needs_weight, needs_bias, true, res_ptr);
#else
    TORCH_CHECK(false, "channel LayerNorm NHWC backward requires the CUDA build");
#endif
}

std::tuple<at::Tensor, at::Tensor> channel_layernorm_nhwc_backward_into(
    const at::Tensor& grad_nhwc, const at::Tensor& input, const at::Tensor& mean,
    const at::Tensor& denominator, const at::Tensor& weight,
    const c10::optional<at::Tensor>& residual_grad,
    const c10::optional<at::Tensor>& out_dx,
    bool needs_input, bool needs_weight, bool needs_bias) {
#ifdef CONVERSE2D_WITH_CUDA
    const int64_t pixels = input.size(0) * input.size(2) * input.size(3);
    const bool grad_dt_ok = grad_nhwc.scalar_type() == input.scalar_type() ||
        (input.scalar_type() == at::kFloat &&
         (grad_nhwc.scalar_type() == at::kHalf || grad_nhwc.scalar_type() == at::kBFloat16));
    TORCH_CHECK(fused_domain(input, weight, weight) && plain_mixed_cuda(grad_nhwc) &&
                grad_dt_ok && plain_cuda(mean) && plain_cuda(denominator) &&
                grad_nhwc.dim() == 2 && grad_nhwc.size(0) == pixels && grad_nhwc.size(1) == input.size(1) &&
                mean.numel() == pixels && denominator.sizes() == mean.sizes() &&
                grad_nhwc.device() == input.device() && mean.device() == input.device() &&
                denominator.device() == input.device() && weight.device() == input.device(),
                "channel LayerNorm NHWC backward_into requires [pixels, C] grad and forward stats");
    const at::Tensor* res_ptr = nullptr;
    if (residual_grad.has_value() && residual_grad->defined()) {
        TORCH_CHECK(plain_mixed_cuda(*residual_grad) &&
                    residual_grad->scalar_type() == input.scalar_type() &&
                    residual_grad->sizes() == input.sizes() &&
                    residual_grad->device() == input.device(),
                    "channel LayerNorm NHWC backward_into residual_grad must match input NCHW tensor");
        res_ptr = &residual_grad.value();
    }
    at::Tensor dx_buf;
    at::Tensor* dx_ptr = nullptr;
    if (needs_input) {
        TORCH_CHECK(out_dx.has_value() && out_dx->defined() && plain_mixed_cuda(*out_dx) &&
                    out_dx->scalar_type() == input.scalar_type() &&
                    out_dx->sizes() == input.sizes() && out_dx->device() == input.device(),
                    "channel LayerNorm NHWC backward_into requires matching contiguous CUDA out_dx");
        dx_buf = *out_dx;
        dx_ptr = &dx_buf;
    }
    if (!needs_input && !needs_weight && !needs_bias) return {};
    c10::cuda::CUDAGuard guard(input.device());
    auto [dx, dw, db] = channel_layernorm_backward_cuda(
        grad_nhwc, input, mean, denominator, weight,
        needs_input, needs_weight, needs_bias, true, res_ptr, dx_ptr);
    (void)dx;
    return {dw, db};
#else
    TORCH_CHECK(false, "channel LayerNorm NHWC backward_into requires the CUDA build");
#endif
}

at::Tensor layout_nchw_to_nhwc(const at::Tensor& x_nchw) {
#ifdef CONVERSE2D_WITH_CUDA
    TORCH_CHECK(plain_mixed_cuda(x_nchw) && x_nchw.dim() == 4,
                "layout_nchw_to_nhwc requires contiguous 4D CUDA tensor");
    c10::cuda::CUDAGuard guard(x_nchw.device());
    return layout_nchw_to_nhwc_cuda(x_nchw);
#else
    TORCH_CHECK(false, "layout_nchw_to_nhwc requires the CUDA build");
#endif
}

at::Tensor layout_nhwc_to_nchw(const at::Tensor& x_nhwc, int64_t B, int64_t H, int64_t W) {
#ifdef CONVERSE2D_WITH_CUDA
    TORCH_CHECK(plain_mixed_cuda(x_nhwc) && x_nhwc.dim() == 2 && B > 0 && H > 0 && W > 0 &&
                x_nhwc.size(0) == B * H * W,
                "layout_nhwc_to_nchw requires contiguous [B*H*W, C] CUDA tensor");
    c10::cuda::CUDAGuard guard(x_nhwc.device());
    return layout_nhwc_to_nchw_cuda(x_nhwc, B, H, W);
#else
    TORCH_CHECK(false, "layout_nhwc_to_nchw requires the CUDA build");
#endif
}

namespace {
#ifdef CONVERSE2D_WITH_CUDA
bool supported_pure_nhwc_channels(int64_t c) {
    return c == 32 || c == 48 || c == 64 || c == 96 || c == 128 || c == 192;
}
bool vec4_aligned(const at::Tensor& t) {
    const uintptr_t align = (t.scalar_type() == at::kFloat) ? 16u : 8u;
    return (reinterpret_cast<uintptr_t>(t.const_data_ptr()) & (align - 1u)) == 0u;
}
#endif
} // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor> channel_layernorm_pure_nhwc_forward_stats(
    const at::Tensor& x_nhwc, const at::Tensor& weight, const at::Tensor& bias, double eps,
    c10::optional<at::ScalarType> out_dtype, bool return_stats) {
#ifdef CONVERSE2D_WITH_CUDA
    const auto target_dt = out_dtype.value_or(x_nhwc.scalar_type());
    const bool combo_ok = allowed_ln_io_dtype(x_nhwc.device(), target_dt) &&
        (target_dt == x_nhwc.scalar_type() ||
         (x_nhwc.scalar_type() == at::kFloat && (target_dt == at::kHalf || target_dt == at::kBFloat16)));
    TORCH_CHECK(plain_mixed_cuda(x_nhwc) && vec4_aligned(x_nhwc) &&
                plain_cuda(weight) && plain_cuda(bias) &&
                combo_ok && x_nhwc.dim() == 2 && supported_pure_nhwc_channels(x_nhwc.size(1)) &&
                weight.dim() == 1 && bias.dim() == 1 &&
                weight.numel() == x_nhwc.size(1) && bias.numel() == x_nhwc.size(1) &&
                x_nhwc.device() == weight.device() && x_nhwc.device() == bias.device() &&
                std::isfinite(eps) && eps > 0,
                "channel_layernorm_pure_nhwc_forward_stats invalid inputs");
    c10::cuda::CUDAGuard guard(x_nhwc.device());
    return channel_layernorm_pure_nhwc_forward_cuda(x_nhwc, weight, bias, eps, target_dt, return_stats);
#else
    TORCH_CHECK(false, "channel_layernorm_pure_nhwc_forward_stats requires the CUDA build");
#endif
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> channel_layernorm_pure_nhwc_backward(
    const at::Tensor& grad_nhwc, const at::Tensor& x_nhwc, const at::Tensor& mean,
    const at::Tensor& denominator, const at::Tensor& weight,
    const c10::optional<at::Tensor>& residual_grad_nhwc,
    bool needs_input, bool needs_weight, bool needs_bias) {
#ifdef CONVERSE2D_WITH_CUDA
    const int64_t pixels = x_nhwc.size(0), C = x_nhwc.size(1);
    const bool grad_dt_ok = grad_nhwc.scalar_type() == x_nhwc.scalar_type() ||
        (x_nhwc.scalar_type() == at::kFloat &&
         (grad_nhwc.scalar_type() == at::kHalf || grad_nhwc.scalar_type() == at::kBFloat16));
    TORCH_CHECK(plain_mixed_cuda(x_nhwc) && vec4_aligned(x_nhwc) &&
                plain_mixed_cuda(grad_nhwc) && vec4_aligned(grad_nhwc) && grad_dt_ok &&
                plain_cuda(mean) && plain_cuda(denominator) && plain_cuda(weight) &&
                x_nhwc.dim() == 2 && grad_nhwc.sizes() == x_nhwc.sizes() &&
                supported_pure_nhwc_channels(C) && weight.numel() == C &&
                mean.numel() == pixels && denominator.numel() == pixels &&
                grad_nhwc.device() == x_nhwc.device() && mean.device() == x_nhwc.device() &&
                denominator.device() == x_nhwc.device() && weight.device() == x_nhwc.device(),
                "channel_layernorm_pure_nhwc_backward invalid inputs");
    const at::Tensor* res_ptr = nullptr;
    if (residual_grad_nhwc.has_value() && residual_grad_nhwc->defined()) {
        TORCH_CHECK(plain_mixed_cuda(*residual_grad_nhwc) && vec4_aligned(*residual_grad_nhwc) &&
                    residual_grad_nhwc->scalar_type() == x_nhwc.scalar_type() &&
                    residual_grad_nhwc->sizes() == x_nhwc.sizes() &&
                    residual_grad_nhwc->device() == x_nhwc.device(),
                    "residual_grad_nhwc must match x_nhwc");
        res_ptr = &residual_grad_nhwc.value();
    }
    if (!needs_input && !needs_weight && !needs_bias) return {};
    c10::cuda::CUDAGuard guard(x_nhwc.device());
    return channel_layernorm_pure_nhwc_backward_cuda(
        grad_nhwc, x_nhwc, mean, denominator, weight,
        needs_input, needs_weight, needs_bias, res_ptr, nullptr);
#else
    TORCH_CHECK(false, "channel_layernorm_pure_nhwc_backward requires the CUDA build");
#endif
}

std::tuple<at::Tensor, at::Tensor> channel_layernorm_pure_nhwc_backward_into(
    const at::Tensor& grad_nhwc, const at::Tensor& x_nhwc, const at::Tensor& mean,
    const at::Tensor& denominator, const at::Tensor& weight,
    const c10::optional<at::Tensor>& residual_grad_nhwc,
    const c10::optional<at::Tensor>& out_dx_nhwc,
    bool needs_input, bool needs_weight, bool needs_bias) {
#ifdef CONVERSE2D_WITH_CUDA
    const int64_t pixels = x_nhwc.size(0), C = x_nhwc.size(1);
    const bool grad_dt_ok = grad_nhwc.scalar_type() == x_nhwc.scalar_type() ||
        (x_nhwc.scalar_type() == at::kFloat &&
         (grad_nhwc.scalar_type() == at::kHalf || grad_nhwc.scalar_type() == at::kBFloat16));
    TORCH_CHECK(plain_mixed_cuda(x_nhwc) && vec4_aligned(x_nhwc) &&
                plain_mixed_cuda(grad_nhwc) && vec4_aligned(grad_nhwc) && grad_dt_ok &&
                plain_cuda(mean) && plain_cuda(denominator) && plain_cuda(weight) &&
                x_nhwc.dim() == 2 && grad_nhwc.sizes() == x_nhwc.sizes() &&
                supported_pure_nhwc_channels(C) && weight.numel() == C &&
                mean.numel() == pixels && denominator.numel() == pixels &&
                grad_nhwc.device() == x_nhwc.device() && mean.device() == x_nhwc.device() &&
                denominator.device() == x_nhwc.device() && weight.device() == x_nhwc.device(),
                "channel_layernorm_pure_nhwc_backward_into invalid inputs");
    const at::Tensor* res_ptr = nullptr;
    if (residual_grad_nhwc.has_value() && residual_grad_nhwc->defined()) {
        TORCH_CHECK(plain_mixed_cuda(*residual_grad_nhwc) && vec4_aligned(*residual_grad_nhwc) &&
                    residual_grad_nhwc->scalar_type() == x_nhwc.scalar_type() &&
                    residual_grad_nhwc->sizes() == x_nhwc.sizes() &&
                    residual_grad_nhwc->device() == x_nhwc.device(),
                    "residual_grad_nhwc must match x_nhwc");
        res_ptr = &residual_grad_nhwc.value();
    }
    at::Tensor dx_buf;
    at::Tensor* dx_ptr = nullptr;
    if (needs_input) {
        TORCH_CHECK(out_dx_nhwc.has_value() && out_dx_nhwc->defined() &&
                    plain_mixed_cuda(*out_dx_nhwc) && vec4_aligned(*out_dx_nhwc) &&
                    out_dx_nhwc->scalar_type() == x_nhwc.scalar_type() &&
                    out_dx_nhwc->sizes() == x_nhwc.sizes() &&
                    out_dx_nhwc->device() == x_nhwc.device(),
                    "out_dx_nhwc must match x_nhwc");
        dx_buf = *out_dx_nhwc;
        dx_ptr = &dx_buf;
    }
    if (!needs_input && !needs_weight && !needs_bias) return {};
    c10::cuda::CUDAGuard guard(x_nhwc.device());
    auto [dx, dw, db] = channel_layernorm_pure_nhwc_backward_cuda(
        grad_nhwc, x_nhwc, mean, denominator, weight,
        needs_input, needs_weight, needs_bias, res_ptr, dx_ptr);
    (void)dx;
    return {dw, db};
#else
    TORCH_CHECK(false, "channel_layernorm_pure_nhwc_backward_into requires the CUDA build");
#endif
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
alpha_residual_layernorm_pure_nhwc_forward(
    const at::Tensor& alpha, const at::Tensor& branch_nhwc, const at::Tensor& residual_nhwc,
    const at::Tensor& ln_weight, const at::Tensor& ln_bias, double eps,
    c10::optional<at::ScalarType> out_dtype, bool return_stats) {
#ifdef CONVERSE2D_WITH_CUDA
    const auto target_dt = out_dtype.value_or(branch_nhwc.scalar_type());
    const bool br_res_ok = branch_nhwc.scalar_type() == residual_nhwc.scalar_type() ||
        (residual_nhwc.scalar_type() == at::kFloat &&
         (branch_nhwc.scalar_type() == at::kHalf || branch_nhwc.scalar_type() == at::kBFloat16));
    const bool out_ok = allowed_ln_io_dtype(residual_nhwc.device(), target_dt) &&
        target_dt == branch_nhwc.scalar_type();
    TORCH_CHECK(plain_cuda(alpha) && plain_mixed_cuda(branch_nhwc) && vec4_aligned(branch_nhwc) &&
                plain_mixed_cuda(residual_nhwc) && vec4_aligned(residual_nhwc) &&
                plain_cuda(ln_weight) && plain_cuda(ln_bias) &&
                br_res_ok && out_ok && branch_nhwc.dim() == 2 &&
                residual_nhwc.sizes() == branch_nhwc.sizes() &&
                supported_pure_nhwc_channels(branch_nhwc.size(1)) &&
                alpha.numel() == branch_nhwc.size(1) &&
                ln_weight.numel() == branch_nhwc.size(1) &&
                ln_bias.numel() == branch_nhwc.size(1) &&
                alpha.device() == residual_nhwc.device() &&
                branch_nhwc.device() == residual_nhwc.device() &&
                ln_weight.device() == residual_nhwc.device() &&
                ln_bias.device() == residual_nhwc.device() &&
                std::isfinite(eps) && eps > 0,
                "alpha_residual_layernorm_pure_nhwc_forward invalid inputs");
    c10::cuda::CUDAGuard guard(residual_nhwc.device());
    return alpha_residual_layernorm_pure_nhwc_forward_cuda(
        alpha, branch_nhwc, residual_nhwc, ln_weight, ln_bias, eps, target_dt, return_stats);
#else
    TORCH_CHECK(false, "alpha_residual_layernorm_pure_nhwc_forward requires the CUDA build");
#endif
}

} // namespace converse2d::peripheral
