#include "full_training.h"
#ifdef CONVERSE2D_WITH_CUDA
#include "fft_callbacks.h"

#include <ATen/ATen.h>
#include <ATen/ExpandUtils.h>
#include <ATen/core/grad_mode.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/intrusive_ptr.h>
#include <climits>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <torch/csrc/autograd/autograd.h>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/csrc/autograd/function.h>
#include <torch/csrc/autograd/functions/utils.h>
#include <torch/extension.h>

// --- Inlined from full_fusion.cpp ---
namespace converse2d::full_training {
using at::Tensor;
std::vector<Tensor> full_prepare_cuda(Tensor p, Tensor k);
std::vector<Tensor> full_output_cuda(Tensor y, Tensor pm, Tensor p, Tensor k,
                                     Tensor d, int64_t s);
std::vector<Tensor> full_adjoint_output_cuda(Tensor g, Tensor k, Tensor q,
                                             int64_t s, bool need_k);
std::vector<Tensor> full_adjoint_div_cuda(Tensor t, Tensor q, Tensor d,
                                          bool need_gy, bool need_gd);
std::vector<Tensor> full_adjoint_prediction_cuda(Tensor g, Tensor p, Tensor k,
                                                 Tensor gm, int64_t s,
                                                 bool shared, bool need_p,
                                                 bool need_k);
Tensor full_adjoint_kernel_cuda(Tensor k, Tensor direct, Tensor prediction,
                                Tensor power, int64_t s);
std::vector<Tensor> full_scale1_forward_cuda(Tensor y, Tensor p, Tensor k,
                                             Tensor l);
std::vector<Tensor> full_scale1_adjoint_cuda(Tensor g, Tensor p, Tensor k,
                                             Tensor y, Tensor d, bool shared,
                                             bool need_y, bool need_p,
                                             bool need_k, bool need_l);
std::vector<Tensor> full_scale2_forward_cuda(Tensor y, Tensor p, Tensor k,
                                             Tensor l);
std::vector<Tensor> full_scale2_adjoint_cuda(Tensor g, Tensor p, Tensor k,
                                             Tensor q, Tensor d, bool need_y,
                                             bool need_p, bool need_k,
                                             bool need_l);
std::vector<Tensor> full_scale3_forward_cuda(Tensor y, Tensor p, Tensor k,
                                             Tensor l);
std::vector<Tensor> full_scale3_adjoint_cuda(Tensor g, Tensor p, Tensor k,
                                             Tensor q, Tensor d, bool need_y,
                                             bool need_p, bool need_k,
                                             bool need_l);

bool scale2_fusion_eligible(const Tensor &y, const Tensor &p, int64_t s) {
    // A non-reduced contiguous W dimension keeps all four aliases within one
    // ATen reduction thread. Very large iterators can split reductions.
    return s == 2 && y.size(3) > 1 && p.numel() <= INT32_MAX / p.element_size();
}

bool scale3_fusion_eligible(const Tensor &y, const Tensor &p, int64_t s) {
    // Match the single-thread, four-accumulator ATen alias reduction domain.
    // W==1 and byte offsets requiring iterator splitting retain the generic
    // reduction; the contiguous CUDA preparation is bounded by p.numel().
    return s == 3 && y.size(3) > 1 && p.numel() <= INT32_MAX / p.element_size();
}

bool scale1_batch_fusion_eligible(const Tensor &y, const Tensor &p,
                                  const Tensor &k, bool need_y, bool need_p,
                                  bool need_k) {
    // All reductions then have B2/B4 inputs per output, a non-reduced fastest
    // axis, and no 64-bit TensorIterator splitting. No channel reduction moves.
    return need_k && (need_y || need_p) && (y.size(0) == 2 || y.size(0) == 4) &&
           k.size(0) == 1 && k.size(1) == y.size(1) && y.size(3) > 1 &&
           p.numel() <= INT32_MAX / p.element_size();
}

Tensor aliases(Tensor t, int64_t s, bool mean) {
    if (s == 1)
        return t;
    auto v =
        t.reshape({t.size(0), t.size(1), s, t.size(2) / s, s, t.size(3) / s});
    return mean ? v.mean({2, 4}) : v.sum({2, 4});
}
Tensor reference(Tensor y, Tensor p, Tensor k, Tensor l, int64_t s) {
    auto power = at::real(k).square() + at::imag(k).square();
    auto q = (y - aliases(k * p, s, true)) / (aliases(power, s, true) + l);
    return p + k.conj() * (s == 1 ? q : q.repeat({1, 1, s, s}));
}

class FullSolve : public torch::autograd::Function<FullSolve> {
  public:
    static Tensor forward(torch::autograd::AutogradContext *ctx, Tensor y,
                          Tensor p, Tensor k, Tensor l, int64_t s) {
        ensure_product_pattern();
        if (s == 1) {
            auto out = full_scale1_forward_cuda(y, p, k, l);
            ctx->save_for_backward({y, p, k, l, out[1], out[2]});
            ctx->saved_data["s"] = s;
            ctx->saved_data["shared"] = y.is_same(p);
            return out[0];
        }
        if (scale2_fusion_eligible(y, p, s)) {
            auto out = full_scale2_forward_cuda(y, p, k, l);
            ctx->save_for_backward({y, p, k, l, out[1], out[2]});
            ctx->saved_data["s"] = s;
            ctx->saved_data["shared"] = false;
            return out[0];
        }
        if (scale3_fusion_eligible(y, p, s)) {
            auto out = full_scale3_forward_cuda(y, p, k, l);
            ctx->save_for_backward({y, p, k, l, out[1], out[2]});
            ctx->saved_data["s"] = s;
            ctx->saved_data["shared"] = false;
            return out[0];
        }
        auto prepared = full_prepare_cuda(p, k);
        auto pm = aliases(prepared[0], s, true),
             km = aliases(prepared[1], s, true);
        auto d = km + l;
        auto out = full_output_cuda(y, pm, p, k, d, s);
        ctx->save_for_backward({y, p, k, l, out[1], d});
        ctx->saved_data["s"] = s;
        ctx->saved_data["shared"] = s == 1 && y.is_same(p);
        return out[0];
    }
    static torch::autograd::variable_list
    backward(torch::autograd::AutogradContext *ctx,
             torch::autograd::variable_list incoming) {
        auto a = ctx->get_saved_variables();
        const auto s = ctx->saved_data["s"].toInt();
        const bool shared = ctx->saved_data["shared"].toBool();
        c10::cuda::CUDAGuard guard(a[0].device());
        ensure_product_pattern();
        torch::autograd::variable_list result(5);
        if (at::GradMode::is_enabled()) {
            if (shared) {
                auto x = a[0].view_as(a[0]), k = a[2].view_as(a[2]),
                     l = a[3].view_as(a[3]);
                std::vector<Tensor> proxy = {x, k, l}, req;
                std::vector<int> slot = {0, 2, 3};
                for (int j = 0; j < 3; ++j)
                    if (ctx->needs_input_grad(slot[j]))
                        req.push_back(proxy[j]);
                auto values =
                    torch::autograd::grad({reference(x, x, k, l, s)}, req,
                                          {incoming[0]}, true, true, true);
                int j = 0;
                for (int i : slot)
                    if (ctx->needs_input_grad(i))
                        result[i] = values[j++];
                return result;
            }
            std::vector<Tensor> proxy, req;
            for (int i = 0; i < 4; ++i) {
                proxy.push_back(a[i].view_as(a[i]));
                if (ctx->needs_input_grad(i))
                    req.push_back(proxy.back());
            }
            auto z = reference(proxy[0], proxy[1], proxy[2], proxy[3], s);
            auto grads = torch::autograd::grad({z}, req, {incoming[0]}, true,
                                               true, true);
            int j = 0;
            for (int i = 0; i < 4; ++i)
                if (ctx->needs_input_grad(i))
                    result[i] = grads[j++];
            return result;
        }
        const bool need_y = ctx->needs_input_grad(0),
                   need_p = ctx->needs_input_grad(1);
        const bool need_k = ctx->needs_input_grad(2),
                   need_l = ctx->needs_input_grad(3);
        if (s == 1) {
            if (scale1_batch_fusion_eligible(a[0], a[1], a[2], need_y, need_p,
                                             need_k)) {
                auto stage = full_scale1_batch_prepare_cuda(
                    incoming[0], a[1], a[2], a[0], a[5], need_y && !shared,
                    need_p || (shared && need_y));
                auto gd = at::sum_to(at::real(stage.gd), a[5].sizes());
                if (need_l)
                    result[3] = at::sum_to(gd, a[3].sizes());
                auto power = at::sum_to(
                    gd, at::IntArrayRef({a[2].size(0), a[2].size(1),
                                         a[0].size(2), a[0].size(3)}));
                result[2] = full_scale1_batch_kernel_cuda(stage, power, shared);
                if (need_y)
                    result[0] = shared ? stage.gp : stage.gy;
                if (need_p && !shared)
                    result[1] = stage.gp;
                return result;
            }
            // Keep every broadcast reduction and its input layout unchanged.
            // Only omit work whose entire gradient dependency is absent. Shared
            // inputs still accumulate y and prior contributions in the original
            // order.
            auto pointwise = full_scale1_adjoint_cuda(
                incoming[0], a[1], a[2], a[0], a[5], shared, need_y && !shared,
                need_p || (shared && need_y), need_k, need_l);
            Tensor gd;
            if (pointwise[4].defined())
                gd = at::sum_to(at::real(pointwise[4]), a[5].sizes());
            if (need_l)
                result[3] = at::sum_to(gd, a[3].sizes());
            if (need_k) {
                auto gk = pointwise[5];
                if (!gk.defined()) {
                    auto direct = at::sum_to(pointwise[2], a[2].sizes()).conj();
                    auto power = at::sum_to(
                        gd, at::IntArrayRef({a[2].size(0), a[2].size(1),
                                             a[0].size(2), a[0].size(3)}));
                    auto gkp = at::sum_to(pointwise[3], a[2].sizes());
                    gk = full_adjoint_kernel_cuda(a[2], direct, gkp, power, s);
                }
                result[2] = gk;
            }
            if (need_y)
                result[0] = shared ? pointwise[1] : pointwise[0];
            if (need_p && !shared)
                result[1] = pointwise[1];
            return result;
        }
        if (scale2_fusion_eligible(a[0], a[1], s)) {
            auto pointwise =
                full_scale2_adjoint_cuda(incoming[0], a[1], a[2], a[4], a[5],
                                         need_y, need_p, need_k, need_l);
            Tensor gd;
            if (pointwise[4].defined())
                gd = at::sum_to(at::real(pointwise[4]), a[5].sizes());
            if (need_l)
                result[3] = at::sum_to(gd, a[3].sizes());
            if (need_k) {
                auto gk = pointwise[5];
                if (!gk.defined()) {
                    auto direct = at::sum_to(pointwise[2], a[2].sizes()).conj();
                    auto power = at::sum_to(
                        gd, at::IntArrayRef({a[2].size(0), a[2].size(1),
                                             a[0].size(2), a[0].size(3)}));
                    power = power / (s * s);
                    auto gkp = at::sum_to(pointwise[3], a[2].sizes());
                    gk = full_adjoint_kernel_cuda(a[2], direct, gkp, power, s);
                }
                result[2] = gk;
            }
            if (need_y)
                result[0] = pointwise[0];
            if (need_p)
                result[1] = pointwise[1];
            return result;
        }
        if (scale3_fusion_eligible(a[0], a[1], s)) {
            auto pointwise =
                full_scale3_adjoint_cuda(incoming[0], a[1], a[2], a[4], a[5],
                                         need_y, need_p, need_k, need_l);
            Tensor gd;
            if (need_k || need_l)
                gd = at::sum_to(at::real(pointwise[4]), a[5].sizes());
            if (need_l)
                result[3] = at::sum_to(gd, a[3].sizes());
            if (need_k) {
                auto direct = at::sum_to(pointwise[2], a[2].sizes()).conj();
                auto power = at::sum_to(
                    gd, at::IntArrayRef({a[2].size(0), a[2].size(1),
                                         a[0].size(2), a[0].size(3)}));
                power = power / (s * s);
                auto gkp = at::sum_to(pointwise[3], a[2].sizes());
                result[2] =
                    full_adjoint_kernel_cuda(a[2], direct, gkp, power, s);
            }
            if (need_y)
                result[0] = pointwise[0];
            if (need_p)
                result[1] = pointwise[1];
            return result;
        }
        auto prep =
            full_adjoint_output_cuda(incoming[0], a[2], a[4], s, need_k);
        auto t = aliases(prep[0], s, false);
        auto div = full_adjoint_div_cuda(
            t, a[4], a[5], need_y || need_p || need_k, need_k || need_l);
        auto gy = div[0];
        // Preserve the real-view stride and each original broadcast reduction.
        Tensor gd;
        if (need_k || need_l)
            gd = at::sum_to(at::real(div[1]), a[5].sizes());
        if (need_l)
            result[3] = at::sum_to(gd, a[3].sizes());
        if (need_y)
            result[0] = gy;
        if (need_p || need_k) {
            auto gpmean = -gy;
            if (s > 1)
                gpmean = gpmean / (s * s);
            auto pred = full_adjoint_prediction_cuda(
                incoming[0], a[1], a[2], gpmean, s, shared, need_p, need_k);
            if (need_p)
                result[1] = pred[0];
            if (need_k) {
                auto direct = at::sum_to(prep[1], a[2].sizes()).conj();
                auto power = at::sum_to(
                    gd, at::IntArrayRef({a[2].size(0), a[2].size(1),
                                         a[0].size(2), a[0].size(3)}));
                if (s > 1)
                    power = power / (s * s);
                auto gkp = at::sum_to(pred[1], a[2].sizes());
                result[2] =
                    full_adjoint_kernel_cuda(a[2], direct, gkp, power, s);
            }
        }
        return result;
    }
};

Tensor full_spectral(Tensor y, Tensor p, Tensor k, Tensor l, int64_t s) {
    TORCH_CHECK(y.is_cuda() && y.dim() == 4 && y.numel() > 0,
                "expected nonempty CUDA spectrum");
    TORCH_CHECK(s > 0 && s <= INT64_MAX / s && y.size(2) <= INT64_MAX / s &&
                    y.size(3) <= INT64_MAX / s,
                "invalid scale");
    TORCH_CHECK(p.dim() == 4 && p.size(0) == y.size(0) &&
                    p.size(1) == y.size(1) && p.size(2) == y.size(2) * s &&
                    p.size(3) == y.size(3) * s,
                "invalid prior dimensions");
    TORCH_CHECK(k.dim() == 4 && (k.size(0) == 1 || k.size(0) == p.size(0)) &&
                    (k.size(1) == 1 || k.size(1) == p.size(1)) &&
                    k.size(2) == p.size(2) && k.size(3) == p.size(3),
                "invalid kernel dimensions");
    TORCH_CHECK(l.sizes() == at::IntArrayRef({1, y.size(1), 1, 1}),
                "invalid regularizer dimensions");
    TORCH_CHECK(y.scalar_type() == at::kComplexFloat &&
                    p.scalar_type() == y.scalar_type() &&
                    k.scalar_type() == y.scalar_type() &&
                    l.scalar_type() == at::kFloat,
                "invalid dtype");
    TORCH_CHECK(p.device() == y.device() && k.device() == y.device() &&
                    l.device() == y.device(),
                "device mismatch");
    c10::cuda::CUDAGuard guard(y.device());
    return FullSolve::apply(y, p, k, l, s);
}
} // namespace converse2d::full_training

// --- Inlined from psf_autograd.h ---
namespace converse2d::full_training {
at::Tensor psf_pad_roll_cuda(const at::Tensor& weight, int64_t h, int64_t w);
at::Tensor psf_pad_roll_backward_cuda(const at::Tensor& gradient, int64_t kh, int64_t kw);

class PSFPadRoll : public torch::autograd::Function<PSFPadRoll> {
public:
    static at::Tensor forward(torch::autograd::AutogradContext* ctx,
                              at::Tensor weight, int64_t h, int64_t w) {
        ctx->saved_data["kh"] = weight.size(2);
        ctx->saved_data["kw"] = weight.size(3);
        return psf_pad_roll_cuda(weight, h, w);
    }

    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext* ctx, torch::autograd::variable_list incoming) {
        const auto kh = ctx->saved_data["kh"].toInt();
        const auto kw = ctx->saved_data["kw"].toInt();
        const auto& g = incoming[0];
        c10::cuda::CUDAGuard guard(g.device());
        if (at::GradMode::is_enabled()) {
            // Match RollBackward's reversed dimension order, then PadBackward's
            // negative padding. constant_pad_nd clones even for a pure crop or
            // zero padding; a slice view would change the upstream layout.
            auto shifted = at::roll(g, {kw / 2, kh / 2}, {-1, -2});
            auto result = at::constant_pad_nd(shifted, {0, kw - g.size(3), 0, kh - g.size(2)}, 0);
            return {result, at::Tensor(), at::Tensor()};
        }
        return {psf_pad_roll_backward_cuda(g, kh, kw), at::Tensor(), at::Tensor()};
    }
};
} // namespace converse2d::full_training

// --- Inlined from circular_pad_autograd.h ---
namespace converse2d::full_training {
at::Tensor circular_pad_complex_cuda(const at::Tensor& input, int64_t pad);
at::Tensor circular_pad_complex_backward_cuda(
    const at::Tensor& gradient, int64_t h, int64_t w, int64_t pad);

inline at::Tensor circular_pad_complex_backward_aten(
    const at::Tensor& gradient, int64_t h, int64_t w, int64_t pad) {
    auto real = at::real(gradient);
    // Circular-pad forward copies interior, left, right, top, then bottom.
    // Its VJP therefore folds bottom, top, right, then left. The zero adds
    // reproduce the intervening full-sized slice-backward additions, including
    // signed zeros. Each ATen operation remains differentiable for higher orders.
    auto vertical = at::add(real.slice(2, pad, pad + h),
        at::constant_pad_nd(real.slice(2, pad + h, pad + h + pad), {0, 0, 0, h - pad}, 0));
    vertical = at::add(vertical,
        at::constant_pad_nd(at::add(real.slice(2, 0, pad), 0.0), {0, 0, h - pad, 0}, 0));
    auto horizontal = at::add(vertical.slice(3, pad, pad + w),
        at::constant_pad_nd(vertical.slice(3, pad + w, pad + w + pad), {0, w - pad}, 0));
    return at::add(horizontal,
        at::constant_pad_nd(at::add(vertical.slice(3, 0, pad), 0.0), {w - pad, 0}, 0));
}

class CircularPadComplex : public torch::autograd::Function<CircularPadComplex> {
public:
    static at::Tensor forward(torch::autograd::AutogradContext* ctx,
                              at::Tensor input, int64_t pad) {
        // This map is linear; backward only needs shape metadata, not input values.
        auto output = circular_pad_complex_cuda(input, pad);
        ctx->saved_data["h"] = input.size(2);
        ctx->saved_data["w"] = input.size(3);
        ctx->saved_data["pad"] = pad;
        ctx->set_materialize_grads(false);
        return output;
    }

    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext* ctx, torch::autograd::variable_list incoming) {
        const auto& gradient = incoming[0];
        if (!gradient.defined() || !ctx->needs_input_grad(0))
            return {at::Tensor(), at::Tensor()};
        const auto h = ctx->saved_data["h"].toInt();
        const auto w = ctx->saved_data["w"].toInt();
        const auto pad = ctx->saved_data["pad"].toInt();
        c10::cuda::CUDAGuard guard(gradient.device());
        if (at::GradMode::is_enabled())
            return {circular_pad_complex_backward_aten(gradient, h, w, pad), at::Tensor()};
        return {circular_pad_complex_backward_cuda(gradient, h, w, pad), at::Tensor()};
    }
};
} // namespace converse2d::full_training

// --- Inlined from real_crop_autograd.h ---
namespace converse2d::full_training {
at::Tensor real_crop_cuda_backward(
    const at::Tensor& gradient, int64_t b, int64_t c,
    int64_t h, int64_t w, int64_t pad);

inline at::Tensor real_crop_backward_aten(
    const at::Tensor& gradient, int64_t b, int64_t c,
    int64_t h, int64_t w, int64_t pad) {
    auto full = gradient;
    if (pad > 0) {
        // Undo the width slice before the height slice, as in the native graph.
        full = at::slice_backward(
            full, {b, c, h - 2 * pad, w}, 3, pad, w - pad, 1);
        full = at::slice_backward(full, {b, c, h, w}, 2, pad, h - pad, 1);
    }
    // Native real is view_as_real followed by select of the real component.
    return at::view_as_complex(at::select_backward(full, {b, c, h, w, 2}, 4, 0));
}

// This Node replaces only the linear VJP of the native view chain. It must not
// save z's values: backward has no value or version dependency on its input.
class RealCropBackward final : public torch::autograd::Node {
public:
    RealCropBackward(int64_t b, int64_t c, int64_t h, int64_t w, int64_t pad)
        : b_(b), c_(c), h_(h), w_(w), pad_(pad) {}

    std::string name() const override {
        return "RealCropBackward";
    }

    torch::autograd::variable_list apply(
        torch::autograd::variable_list&& incoming) override {
        TORCH_CHECK(incoming.size() == 1, "real/crop backward expects one gradient");
        const auto& gradient = incoming[0];
        if (!gradient.defined() || !task_should_compute_output(0))
            return {at::Tensor()};
        if (at::GradMode::is_enabled() || gradient._fw_grad(0).defined())
            return {real_crop_backward_aten(gradient, b_, c_, h_, w_, pad_)};
        c10::cuda::CUDAGuard guard(gradient.device());
        return {real_crop_cuda_backward(gradient, b_, c_, h_, w_, pad_)};
    }

private:
    const int64_t b_, c_, h_, w_, pad_;
};

template <typename NodeT, typename... Args>
auto make_autograd_node(Args&&... args) {
    if constexpr (std::is_base_of_v<c10::intrusive_ptr_target, torch::autograd::Node>) {
        return c10::make_intrusive<NodeT>(std::forward<Args>(args)...);
    } else {
        return std::make_shared<NodeT>(std::forward<Args>(args)...);
    }
}

at::Tensor real_crop(at::Tensor z, int64_t pad) {
    TORCH_CHECK(
        z.defined() && z.scalar_type() == at::kComplexFloat &&
            z.dim() == 4 && z.numel() > 0,
        "real/crop requires a nonempty 4D complex64 tensor");
    const auto h = z.size(2), w = z.size(3);
    TORCH_CHECK(
        pad >= 0 && pad <= (h - 1) / 2 && pad <= (w - 1) / 2,
        "real/crop padding must be nonnegative and leave a nonempty interior");

    // Keep the exact native metadata, including the cross-dtype ViewFunc.
    // A custom Function returning this view would instead mark it
    // IN_CUSTOM_FUNCTION and reject otherwise-valid view+inplace operations.
    auto output = at::real(z);
    if (pad > 0)
        output = output.slice(2, pad, h - pad).slice(3, pad, w - pad);

    if (!z.is_cuda() || !z.is_contiguous() || z.is_neg() || z.is_conj() ||
        z.is_inference() || c10::InferenceMode::is_enabled() ||
        !torch::autograd::compute_requires_grad(z) || z._fw_grad(0).defined())
        return output;

    auto node = make_autograd_node<RealCropBackward>(
        z.size(0), z.size(1), h, w, pad);
    node->set_next_edges(torch::autograd::collect_next_edges(z));
    // Only replace the current edge; preserve DifferentiableViewMeta and its
    // CreationMeta. A subsequent inplace rebase can then reconstruct the
    // original native view backward, which is equivalent to this linear VJP.
    torch::autograd::set_history(output, node);
    return output;
}
} // namespace converse2d::full_training

// --- Inlined from fft_callbacks_autograd.h ---
// Training FFTs through cuFFT callbacks. Forward values come from one fused
// transform; each VJP is exactly the ATen expression of the replaced graph,
// so first-order and higher-order gradients keep their original operations.
namespace converse2d::full_training {
// ATen fft_norm_mode: 0 none, 2 by_n. fft2/ifft2 use dims (-2, -1).
inline at::Tensor fft2_vjp(const at::Tensor& g) { return at::_fft_c2c(g, {2, 3}, 0, false); }
inline at::Tensor ifft2_vjp(const at::Tensor& g) { return at::_fft_c2c(g, {2, 3}, 2, true); }

// fft2(x) for real x, or fft2(circular_pad_complex(x, pad)).
class RealFFT2 : public torch::autograd::Function<RealFFT2> {
public:
    static at::Tensor forward(torch::autograd::AutogradContext* ctx, at::Tensor x, int64_t pad) {
        ctx->saved_data["h"] = x.size(2);
        ctx->saved_data["w"] = x.size(3);
        ctx->saved_data["pad"] = pad;
        ctx->set_materialize_grads(false);
        return fft_callbacks::fft2_real(x, pad);
    }

    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext* ctx, torch::autograd::variable_list incoming) {
        const auto& gradient = incoming[0];
        if (!gradient.defined() || !ctx->needs_input_grad(0))
            return {at::Tensor(), at::Tensor()};
        const auto pad = ctx->saved_data["pad"].toInt();
        c10::cuda::CUDAGuard guard(gradient.device());
        auto full = fft2_vjp(gradient);
        // Unpadded: the promote's VJP is the native real view.
        if (pad == 0)
            return {at::real(full), at::Tensor()};
        const auto h = ctx->saved_data["h"].toInt(), w = ctx->saved_data["w"].toInt();
        if (at::GradMode::is_enabled())
            return {circular_pad_complex_backward_aten(full, h, w, pad), at::Tensor()};
        return {circular_pad_complex_backward_cuda(full, h, w, pad), at::Tensor()};
    }
};

// Forward FFT of a real training input, through callbacks when available.
inline at::Tensor training_fft2(const at::Tensor& x, int64_t pad) {
    if (!x._fw_grad(0).defined() && fft_callbacks::ready_real(x, pad))
        return RealFFT2::apply(x, pad);
    return at::fft_fft2(pad ? CircularPadComplex::apply(x, pad) : x);
}

// ifft2 with ATen's 1/N normalization applied at the transform's store.
class ScaledIFFT2 : public torch::autograd::Function<ScaledIFFT2> {
public:
    static at::Tensor forward(torch::autograd::AutogradContext* ctx, at::Tensor z) {
        ctx->set_materialize_grads(false);
        return fft_callbacks::ifft2_scaled(z);
    }

    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext* ctx, torch::autograd::variable_list incoming) {
        const auto& gradient = incoming[0];
        if (!gradient.defined() || !ctx->needs_input_grad(0))
            return {at::Tensor()};
        c10::cuda::CUDAGuard guard(gradient.device());
        return {ifft2_vjp(gradient)};
    }
};

// VJP of real_crop(ifft2(solved), pad) with respect to solved. Like
// RealCropBackward it saves no values; the IFFT VJP is linear.
class RealCropIFFTBackward final : public torch::autograd::Node {
public:
    RealCropIFFTBackward(int64_t b, int64_t c, int64_t h, int64_t w, int64_t pad)
        : b_(b), c_(c), h_(h), w_(w), pad_(pad) {}

    std::string name() const override { return "RealCropIFFTBackward"; }

    torch::autograd::variable_list apply(torch::autograd::variable_list&& incoming) override {
        TORCH_CHECK(incoming.size() == 1, "real/crop IFFT backward expects one gradient");
        const auto& gradient = incoming[0];
        if (!gradient.defined() || !task_should_compute_output(0))
            return {at::Tensor()};
        c10::cuda::CUDAGuard guard(gradient.device());
        if (at::GradMode::is_enabled() || gradient._fw_grad(0).defined())
            return {ifft2_vjp(real_crop_backward_aten(gradient, b_, c_, h_, w_, pad_))};
        auto g = gradient.resolve_conj().resolve_neg();
        if (fft_callbacks::ready_crop_embed(g, c_, h_, w_, pad_))
            return {fft_callbacks::crop_embed_fft2_scaled(g, c_, h_, w_, pad_)};
        return {ifft2_vjp(real_crop_cuda_backward(gradient, b_, c_, h_, w_, pad_))};
    }

private:
    const int64_t b_, c_, h_, w_, pad_;
};

// real_crop(ifft2(solved), pad): the output keeps the native real/crop view of
// the IFFT result; its edge goes straight to solved's producer.
inline at::Tensor ifft2_real_crop(const at::Tensor& solved, int64_t pad) {
    const bool forward_ad = solved._fw_grad(0).defined();
    auto z = !forward_ad && fft_callbacks::ready_inverse(solved) ? ScaledIFFT2::apply(solved)
                                                                 : at::fft_ifft2(solved);
    if (!z.is_cuda() || !z.is_contiguous() || z.is_neg() || z.is_conj() || z.is_inference() ||
        c10::InferenceMode::is_enabled() || !torch::autograd::compute_requires_grad(solved) ||
        forward_ad || z._fw_grad(0).defined())
        return real_crop(z, pad);
    const auto h = z.size(2), w = z.size(3);
    TORCH_CHECK(pad >= 0 && pad <= (h - 1) / 2 && pad <= (w - 1) / 2,
                "real/crop padding must be nonnegative and leave a nonempty interior");
    auto output = at::real(z);
    if (pad > 0)
        output = output.slice(2, pad, h - pad).slice(3, pad, w - pad);
    auto node = make_autograd_node<RealCropIFFTBackward>(z.size(0), z.size(1), h, w, pad);
    node->set_next_edges(torch::autograd::collect_next_edges(solved));
    // Same edge replacement as real_crop: the view metadata still points at z,
    // so an in-place rebase reconstructs the native chain through z's IFFT node.
    torch::autograd::set_history(output, node);
    return output;
}
} // namespace converse2d::full_training

namespace converse2d::full_training {
// Returns the solved spectrum; pad > 0 circularly pads x, which is then also
// the prior. The x and prior FFTs may run through cuFFT callbacks.
static at::Tensor spatial_solved(at::Tensor x, at::Tensor prior, at::Tensor weight,
                                 at::Tensor bias, int64_t scale, double eps, int64_t pad) {
    TORCH_CHECK(pad == 0 || x.is_same(prior), "circular padding requires the shared prior");
    const auto h = x.size(2) + 2 * pad, w = x.size(3) + 2 * pad;
    // Node creation order fixes backward execution order, and with it the
    // accumulation order at shared ancestors: the padded spectrum is created
    // first, where the circular pad node was; the unpadded one after k.
    at::Tensor y;
    if (pad > 0)
        y = training_fft2(x, pad);
    // Independent per-call FP32 preparation preserves the original graph and
    // gradient accumulation order. The legacy half-spectrum scope is not used.
    auto psf = PSFPadRoll::apply(weight, h * scale, w * scale);
    auto k = at::fft_fft2(psf);
    if (pad == 0)
        y = training_fft2(x, 0);
    auto p = x.is_same(prior) ? y : training_fft2(prior, 0);
    auto regularizer = at::sigmoid(bias - 9.0) + eps;
    auto solved = full_spectral(y, p, k, regularizer, scale);
    // The Python final addition follows the prior spectrum's dense layout.
    // cuFFT can choose a different numerical plan for a transposed spectrum;
    // restore that layout before IFFT instead of silently changing its order.
    if (!p.is_contiguous()) {
        auto laid_out = at::empty_like(p);
        laid_out.copy_(solved);
        solved = laid_out;
    }
    return solved;
}

at::Tensor spatial(at::Tensor x, at::Tensor prior, at::Tensor weight,
                   at::Tensor bias, int64_t scale, double eps) {
    // Same native real view of ifft2(solved); see ifft2_real_crop.
    return ifft2_real_crop(spatial_solved(x, prior, weight, bias, scale, eps, 0), 0);
}

at::Tensor circular_pad_complex(at::Tensor x, int64_t padding) {
    return CircularPadComplex::apply(x, padding);
}

at::Tensor circular_s1_full(at::Tensor x, at::Tensor weight, at::Tensor bias,
                            int64_t padding, double eps) {
    // Preserve shared y/prior identity and the per-call differentiable kernel FFT.
    auto solved = spatial_solved(x, x, weight, bias, 1, eps, padding);
    // Native view metadata is preserved; only the ordinary VJP is fused.
    return ifft2_real_crop(solved, padding);
}

at::Tensor padded_s1_full(at::Tensor x, at::Tensor weight, at::Tensor bias,
                          int64_t padding, int64_t pad_mode,
                          const std::string &padding_mode, double eps) {
    const int64_t h = x.size(2), w = x.size(3);
    auto xp = pad_mode == 3
        ? at::pad(x, {padding, padding, padding, padding}, "constant", 0.0)
        : at::pad(x, {padding, padding, padding, padding}, padding_mode);
    auto out = spatial(xp, xp, weight, bias, 1, eps);
    return out.slice(-2, padding, h + padding).slice(-1, padding, w + padding);
}
} // namespace converse2d::full_training
#endif
