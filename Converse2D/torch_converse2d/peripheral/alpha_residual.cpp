#include "alpha_residual.h"
#include "../core/mixed_io.h"
#include "../core/runtime.h"
#include <ATen/ExpandUtils.h>
#include <ATen/core/grad_mode.h>
#ifdef CONVERSE2D_WITH_CUDA
#include <c10/cuda/CUDAGuard.h>
#include <torch/csrc/autograd/custom_function.h>
#endif

namespace converse2d::peripheral {
namespace {

at::Tensor reference(const at::Tensor& alpha, const at::Tensor& branch,
                     const at::Tensor& residual) {
    return at::add(at::mul(alpha, branch), residual);
}

#ifdef CONVERSE2D_WITH_CUDA
bool plain_cuda(const at::Tensor& t) {
    return t.is_cuda() && t.layout() == c10::kStrided && t.is_contiguous() &&
           !t.is_neg() && !t.is_conj() && t.scalar_type() == at::kFloat;
}

bool plain_mixed_cuda(const at::Tensor& t) {
    if (!t.is_cuda() || t.layout() != c10::kStrided || !t.is_contiguous() ||
        t.is_neg() || t.is_conj())
        return false;
    if (t.scalar_type() == at::kFloat)
        return true;
    if (!converse2d::runtime::mixed_io())
        return false;
    const int cc = converse2d::device_sm_cc(t.get_device());
    if (t.scalar_type() == at::kHalf) return cc >= 75;
    if (t.scalar_type() == at::kBFloat16) return cc >= 80;
    return false;
}

bool valid_branch_res_dtypes(at::ScalarType b_dt, at::ScalarType r_dt) {
    return b_dt == r_dt ||
           (r_dt == at::kFloat && (b_dt == at::kHalf || b_dt == at::kBFloat16));
}

bool supported(const at::Tensor& alpha, const at::Tensor& branch,
               const at::Tensor& residual) {
    if (!branch.is_cuda() || branch.layout() != c10::kStrided ||
        alpha.layout() != c10::kStrided || residual.layout() != c10::kStrided ||
        branch.dim() != 4 || alpha.dim() != 4 ||
        branch.sizes() != residual.sizes() ||
        alpha.size(0) != 1 || alpha.size(1) != branch.size(1) ||
        alpha.size(2) != 1 || alpha.size(3) != 1 ||
        !branch.is_contiguous() || !alpha.is_contiguous() ||
        alpha.is_neg() || branch.is_neg() || residual.is_neg() ||
        alpha.is_conj() || branch.is_conj() || residual.is_conj()) return false;

    // Preserve the original two-node accumulation order for direct aliases.
    // Ordinary model branches can still have a shared differentiable ancestor;
    // their VJPs retain the same ATen products and broadcast reduction below.
    if (alpha.is_alias_of(branch) || alpha.is_alias_of(residual) ||
        branch.is_alias_of(residual)) return false;
    for (const auto stride : residual.strides()) if (stride < 0) return false;
    return true;
}

class AlphaResidual : public torch::autograd::Function<AlphaResidual> {
public:
    static at::Tensor forward(torch::autograd::AutogradContext* ctx,
                              at::Tensor alpha, at::Tensor branch, at::Tensor residual,
                              bool channel_bias, bool fused_vjp) {
        // Save only operands actually needed by a derivative. In particular,
        // residual-only differentiation must not introduce extra version checks
        // for frozen alpha/branch values that the original AddBackward did not save.
        ctx->save_for_backward({branch.requires_grad() ? alpha : at::Tensor(),
                               alpha.requires_grad() ? branch : at::Tensor()});
        ctx->saved_data["alpha_shape"] = alpha.sizes().vec();
        ctx->saved_data["branch_shape"] = branch.sizes().vec();
        ctx->saved_data["residual_shape"] = residual.sizes().vec();
        ctx->saved_data["channel_bias"] = channel_bias;
        ctx->saved_data["fused_vjp"] = fused_vjp;
        ctx->set_materialize_grads(false);
        return channel_bias ? channel_affine_cuda(alpha, branch, residual)
                            : alpha_residual_cuda(alpha, branch, residual);
    }

    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext* ctx, torch::autograd::variable_list incoming) {
        const auto& g = incoming[0];
        if (!g.defined()) return {at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
        c10::cuda::CUDAGuard guard(g.device());
        const bool channel_bias = ctx->saved_data["channel_bias"].toBool();
        const bool fused_vjp = ctx->saved_data["fused_vjp"].toBool();
        // autograd.grad can request only residual even when all inputs require
        // grad. The original engine then never executes MulBackward at all.
        at::Tensor gr;
        if (ctx->needs_input_grad(2)) gr = channel_bias
            ? at::sum_to(g, ctx->saved_data["residual_shape"].toIntVector()) : g;
        const bool need_a = ctx->needs_input_grad(0);
        const bool need_b = ctx->needs_input_grad(1);
        if (!need_a && !need_b)
            return {at::Tensor(), at::Tensor(), gr, at::Tensor(), at::Tensor()};
        const auto saved = ctx->get_saved_variables();

        // Fused single-pass CUDA VJP for first-order differentiation when opted in.
        // Default _alpha_residual and higher-order graphs keep exact ATen MulBackward + sum_to.
        if (fused_vjp && !channel_bias && !at::GradMode::is_enabled() &&
            plain_cuda(g) && g.dim() == 4 &&
            (!need_b || plain_cuda(saved[0])) && (!need_a || plain_cuda(saved[1]))) {
            auto [ga, gb] = alpha_residual_backward_cuda(g, saved[0], saved[1], need_a, need_b);
            return {ga, gb, gr, at::Tensor(), at::Tensor()};
        }

        at::Tensor ga, gb;
        if (need_a)
            ga = at::sum_to(at::mul(g, saved[1]), ctx->saved_data["alpha_shape"].toIntVector());
        if (need_b)
            gb = at::sum_to(at::mul(g, saved[0]), ctx->saved_data["branch_shape"].toIntVector());
        return {ga, gb, gr, at::Tensor(), at::Tensor()};
    }
};
#endif

} // namespace

at::Tensor alpha_residual(const at::Tensor& alpha, const at::Tensor& branch,
                          const at::Tensor& residual) {
    TORCH_CHECK(alpha.scalar_type() == at::kFloat && branch.scalar_type() == at::kFloat &&
                residual.scalar_type() == at::kFloat, "alpha_residual requires FP32 tensors");
    TORCH_CHECK(alpha.device() == branch.device() && residual.device() == branch.device(),
                "alpha_residual inputs must be on the same device");
#ifdef CONVERSE2D_WITH_CUDA
    if (supported(alpha, branch, residual)) {
        c10::cuda::CUDAGuard guard(branch.device());
        if (at::GradMode::is_enabled() &&
            (alpha.requires_grad() || branch.requires_grad() || residual.requires_grad()))
            return AlphaResidual::apply(alpha, branch, residual, false, false);
        return alpha_residual_cuda(alpha, branch, residual);
    }
#endif
    return reference(alpha, branch, residual);
}

at::Tensor alpha_residual_fused(const at::Tensor& alpha, const at::Tensor& branch,
                                const at::Tensor& residual) {
    TORCH_CHECK(alpha.scalar_type() == at::kFloat && branch.scalar_type() == at::kFloat &&
                residual.scalar_type() == at::kFloat, "alpha_residual_fused requires FP32 tensors");
    TORCH_CHECK(alpha.device() == branch.device() && residual.device() == branch.device(),
                "alpha_residual_fused inputs must be on the same device");
#ifdef CONVERSE2D_WITH_CUDA
    if (supported(alpha, branch, residual)) {
        c10::cuda::CUDAGuard guard(branch.device());
        if (at::GradMode::is_enabled() &&
            (alpha.requires_grad() || branch.requires_grad() || residual.requires_grad()))
            return AlphaResidual::apply(alpha, branch, residual, false, true);
        return alpha_residual_cuda(alpha, branch, residual);
    }
#endif
    return reference(alpha, branch, residual);
}

at::Tensor alpha_residual_nhwc_forward(const at::Tensor& alpha, const at::Tensor& branch_nhwc,
                                       const at::Tensor& residual) {
#ifdef CONVERSE2D_WITH_CUDA
    const int64_t b = residual.size(0), c = residual.size(1), hw = residual.size(2) * residual.size(3);
    TORCH_CHECK(plain_cuda(alpha) && plain_mixed_cuda(branch_nhwc) && plain_mixed_cuda(residual) &&
                valid_branch_res_dtypes(branch_nhwc.scalar_type(), residual.scalar_type()) &&
                residual.dim() == 4 && branch_nhwc.dim() == 2 &&
                branch_nhwc.size(0) == b * hw && branch_nhwc.size(1) == c &&
                alpha.numel() == c && alpha.device() == residual.device() &&
                branch_nhwc.device() == residual.device(),
                "alpha_residual_nhwc_forward expects contiguous CUDA [1,C,1,1], [B*H*W,C], [B,C,H,W]");
    c10::cuda::CUDAGuard guard(residual.device());
    return alpha_residual_nhwc_forward_cuda(alpha, branch_nhwc, residual);
#else
    TORCH_CHECK(false, "alpha_residual_nhwc_forward requires the CUDA build");
#endif
}

void alpha_residual_nhwc_forward_into(const at::Tensor& alpha, const at::Tensor& branch_nhwc,
                                      const at::Tensor& residual, at::Tensor out) {
#ifdef CONVERSE2D_WITH_CUDA
    const int64_t b = residual.size(0), c = residual.size(1), hw = residual.size(2) * residual.size(3);
    TORCH_CHECK(plain_cuda(alpha) && plain_mixed_cuda(branch_nhwc) &&
                plain_mixed_cuda(residual) && plain_mixed_cuda(out) &&
                valid_branch_res_dtypes(branch_nhwc.scalar_type(), residual.scalar_type()) &&
                out.scalar_type() == residual.scalar_type() &&
                residual.dim() == 4 && branch_nhwc.dim() == 2 &&
                branch_nhwc.size(0) == b * hw && branch_nhwc.size(1) == c &&
                alpha.numel() == c && out.sizes() == residual.sizes() &&
                alpha.device() == residual.device() && branch_nhwc.device() == residual.device() &&
                out.device() == residual.device(),
                "alpha_residual_nhwc_forward_into expects contiguous CUDA matching out buffer");
    c10::cuda::CUDAGuard guard(residual.device());
    alpha_residual_nhwc_forward_cuda(alpha, branch_nhwc, residual, &out);
#else
    TORCH_CHECK(false, "alpha_residual_nhwc_forward_into requires the CUDA build");
#endif
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> alpha_residual_nhwc_backward(
    const at::Tensor& grad_output, const at::Tensor& alpha, const at::Tensor& branch_nhwc,
    bool needs_alpha, bool needs_branch, bool needs_bias) {
#ifdef CONVERSE2D_WITH_CUDA
    const int64_t b = grad_output.size(0), c = grad_output.size(1);
    const int64_t hw = grad_output.size(2) * grad_output.size(3);
    TORCH_CHECK(plain_mixed_cuda(grad_output) && plain_cuda(alpha) &&
                plain_mixed_cuda(branch_nhwc) &&
                valid_branch_res_dtypes(branch_nhwc.scalar_type(), grad_output.scalar_type()) &&
                grad_output.dim() == 4 && alpha.numel() == c &&
                alpha.device() == grad_output.device() &&
                branch_nhwc.device() == grad_output.device(),
                "alpha_residual_nhwc_backward expects contiguous CUDA NCHW grad, FP32 alpha, and branch_nhwc");
    if (needs_alpha) {
        TORCH_CHECK(branch_nhwc.dim() == 2 &&
                    branch_nhwc.size(0) == b * hw && branch_nhwc.size(1) == c,
                    "alpha_residual_nhwc_backward expects [B*H*W, C] branch_nhwc");
    }
    if (!needs_alpha && !needs_branch && !needs_bias) return {};
    c10::cuda::CUDAGuard guard(grad_output.device());
    return alpha_residual_nhwc_backward_cuda(grad_output, alpha, branch_nhwc,
                                             needs_alpha, needs_branch, needs_bias);
#else
    TORCH_CHECK(false, "alpha_residual_nhwc_backward requires the CUDA build");
#endif
}

at::Tensor alpha_residual_pure_nhwc_forward(const at::Tensor& alpha, const at::Tensor& branch_nhwc,
                                            const at::Tensor& residual_nhwc) {
#ifdef CONVERSE2D_WITH_CUDA
    TORCH_CHECK(plain_cuda(alpha) && plain_mixed_cuda(branch_nhwc) && plain_mixed_cuda(residual_nhwc) &&
                valid_branch_res_dtypes(branch_nhwc.scalar_type(), residual_nhwc.scalar_type()) &&
                branch_nhwc.dim() == 2 && residual_nhwc.sizes() == branch_nhwc.sizes() &&
                alpha.numel() == branch_nhwc.size(1) &&
                alpha.device() == residual_nhwc.device() &&
                branch_nhwc.device() == residual_nhwc.device(),
                "alpha_residual_pure_nhwc_forward expects contiguous CUDA [C], [N,C], [N,C]");
    c10::cuda::CUDAGuard guard(residual_nhwc.device());
    return alpha_residual_pure_nhwc_forward_cuda(alpha, branch_nhwc, residual_nhwc);
#else
    TORCH_CHECK(false, "alpha_residual_pure_nhwc_forward requires the CUDA build");
#endif
}

void alpha_residual_pure_nhwc_forward_into(const at::Tensor& alpha, const at::Tensor& branch_nhwc,
                                           const at::Tensor& residual_nhwc, at::Tensor out_nhwc) {
#ifdef CONVERSE2D_WITH_CUDA
    TORCH_CHECK(plain_cuda(alpha) && plain_mixed_cuda(branch_nhwc) &&
                plain_mixed_cuda(residual_nhwc) && plain_mixed_cuda(out_nhwc) &&
                valid_branch_res_dtypes(branch_nhwc.scalar_type(), residual_nhwc.scalar_type()) &&
                out_nhwc.scalar_type() == residual_nhwc.scalar_type() &&
                branch_nhwc.dim() == 2 && residual_nhwc.sizes() == branch_nhwc.sizes() &&
                out_nhwc.sizes() == residual_nhwc.sizes() &&
                alpha.numel() == branch_nhwc.size(1) &&
                alpha.device() == residual_nhwc.device() &&
                branch_nhwc.device() == residual_nhwc.device() &&
                out_nhwc.device() == residual_nhwc.device(),
                "alpha_residual_pure_nhwc_forward_into expects matching contiguous CUDA [N,C] tensors");
    c10::cuda::CUDAGuard guard(residual_nhwc.device());
    alpha_residual_pure_nhwc_forward_cuda(alpha, branch_nhwc, residual_nhwc, &out_nhwc);
#else
    TORCH_CHECK(false, "alpha_residual_pure_nhwc_forward_into requires the CUDA build");
#endif
}

void alpha_residual_pure_nhwc_to_nchw_into(const at::Tensor& alpha, const at::Tensor& branch_nhwc,
                                           const at::Tensor& residual_nhwc, at::Tensor out_nchw) {
#ifdef CONVERSE2D_WITH_CUDA
    TORCH_CHECK(out_nchw.dim() == 4, "alpha_residual_pure_nhwc_to_nchw_into expects 4D NCHW out");
    const int64_t b = out_nchw.size(0), c = out_nchw.size(1), hw = out_nchw.size(2) * out_nchw.size(3);
    TORCH_CHECK(plain_cuda(alpha) && plain_mixed_cuda(branch_nhwc) &&
                plain_mixed_cuda(residual_nhwc) && plain_mixed_cuda(out_nchw) &&
                valid_branch_res_dtypes(branch_nhwc.scalar_type(), residual_nhwc.scalar_type()) &&
                out_nchw.scalar_type() == residual_nhwc.scalar_type() &&
                branch_nhwc.dim() == 2 && residual_nhwc.sizes() == branch_nhwc.sizes() &&
                branch_nhwc.size(0) == b * hw && branch_nhwc.size(1) == c &&
                alpha.numel() == c &&
                alpha.device() == out_nchw.device() &&
                branch_nhwc.device() == out_nchw.device() &&
                residual_nhwc.device() == out_nchw.device(),
                "alpha_residual_pure_nhwc_to_nchw_into expects matching contiguous CUDA tensors");
    c10::cuda::CUDAGuard guard(out_nchw.device());
    alpha_residual_pure_nhwc_to_nchw_cuda(alpha, branch_nhwc, residual_nhwc, out_nchw);
#else
    TORCH_CHECK(false, "alpha_residual_pure_nhwc_to_nchw_into requires the CUDA build");
#endif
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> alpha_residual_pure_nhwc_backward(
    const at::Tensor& grad_nhwc, const at::Tensor& alpha, const at::Tensor& branch_nhwc,
    bool needs_alpha, bool needs_branch, bool needs_bias) {
#ifdef CONVERSE2D_WITH_CUDA
    TORCH_CHECK(grad_nhwc.dim() == 2, "alpha_residual_pure_nhwc_backward expects 2D [N,C] grad");
    const int64_t n = grad_nhwc.size(0), c = grad_nhwc.size(1);
    TORCH_CHECK(plain_mixed_cuda(grad_nhwc) && plain_cuda(alpha) &&
                plain_mixed_cuda(branch_nhwc) &&
                valid_branch_res_dtypes(branch_nhwc.scalar_type(), grad_nhwc.scalar_type()) &&
                alpha.numel() == c &&
                alpha.device() == grad_nhwc.device() &&
                branch_nhwc.device() == grad_nhwc.device(),
                "alpha_residual_pure_nhwc_backward expects contiguous CUDA [N,C] grad, FP32 alpha, branch_nhwc");
    if (needs_alpha) {
        TORCH_CHECK(branch_nhwc.dim() == 2 &&
                    branch_nhwc.size(0) == n && branch_nhwc.size(1) == c,
                    "alpha_residual_pure_nhwc_backward expects [N, C] branch_nhwc");
    }
    if (!needs_alpha && !needs_branch && !needs_bias) return {};
    c10::cuda::CUDAGuard guard(grad_nhwc.device());
    return alpha_residual_pure_nhwc_backward_cuda(grad_nhwc, alpha, branch_nhwc,
                                                  needs_alpha, needs_branch, needs_bias);
#else
    TORCH_CHECK(false, "alpha_residual_pure_nhwc_backward requires the CUDA build");
#endif
}

at::Tensor channel_affine(const at::Tensor& scale, const at::Tensor& input,
                          const at::Tensor& bias) {
    TORCH_CHECK(scale.scalar_type() == at::kFloat && input.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat, "channel_affine requires FP32 tensors");
    TORCH_CHECK(scale.device() == input.device() && bias.device() == input.device(),
                "channel_affine inputs must be on the same device");
#ifdef CONVERSE2D_WITH_CUDA
    const bool eligible = input.is_cuda() && input.layout() == c10::kStrided &&
        scale.layout() == c10::kStrided && bias.layout() == c10::kStrided &&
        input.dim() == 4 && input.is_contiguous() &&
        scale.sizes() == at::IntArrayRef({input.size(1), 1, 1}) && bias.sizes() == scale.sizes() &&
        scale.is_contiguous() && bias.is_contiguous() && !input.is_neg() && !scale.is_neg() && !bias.is_neg() &&
        !input.is_alias_of(scale) && !input.is_alias_of(bias) && !scale.is_alias_of(bias);
    if (eligible) {
        c10::cuda::CUDAGuard guard(input.device());
        if (at::GradMode::is_enabled() && (scale.requires_grad() || input.requires_grad() || bias.requires_grad()))
            return AlphaResidual::apply(scale, input, bias, true, false);
        return channel_affine_cuda(scale, input, bias);
    }
#endif
    return reference(scale, input, bias);
}

} // namespace converse2d::peripheral
