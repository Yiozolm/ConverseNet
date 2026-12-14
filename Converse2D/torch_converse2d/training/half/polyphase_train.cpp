#include "polyphase_train.h"

#ifdef CONVERSE2D_WITH_CUDA
#include "../../core/common.h"
#include "../../core/runtime.h"
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/autograd/autograd.h>
#include <torch/csrc/autograd/custom_function.h>

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdlib>
#include <string>

namespace converse2d::half_training {
namespace {

using at::Tensor;

enum class PolyTrainMode { Auto, Off, Force };

PolyTrainMode query_poly_train_mode() {
    const char *env = std::getenv("CONVERSE2D_POLYPHASE_TRAIN");
    if (!env || !env[0]) return PolyTrainMode::Auto;
    std::string s(env);
    for (char &ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (s == "0" || s == "off" || s == "false" || s == "none") return PolyTrainMode::Off;
    if (s == "1" || s == "force" || s == "on" || s == "true") return PolyTrainMode::Force;
    return PolyTrainMode::Auto;
}

int choose_train_l2_chunk(int planes, int64_t bytes_per_plane, int dev) {
    int l2_bytes = 0;
    cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev);
    if (l2_bytes <= 0 || bytes_per_plane <= 0) return planes;
    const int64_t budget = static_cast<int64_t>(l2_bytes) / 2;
    const int chunk = static_cast<int>(std::max<int64_t>(1, budget / bytes_per_plane));
    return std::min(planes, std::max(chunk, 8));
}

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
                          int64_t scale, double eps, bool dx_train) {
        c10::cuda::CUDAGuard guard(x.device());
        const int dev = x.get_device();
        auto stream = c10::cuda::getCurrentCUDAStream(dev).stream();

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
        const int planes = B * C;

        const bool use_dx = dx_train && poly_train_detail::dx_train_supported(H, W);
        auto num = at::empty({kb, kc, use_dx ? WH : H, use_dx ? H : WH}, y.options().dtype(at::kComplexFloat));
        auto dhat = at::empty({kb, kc, use_dx ? WH : H, use_dx ? H : WH}, y.options());
        C10_CUDA_CHECK(poly_train_detail::launch_build_num_den(
            w.data_ptr<float>(), b.data_ptr<float>(), eps,
            reinterpret_cast<float2 *>(num.data_ptr()), dhat.data_ptr<float>(), nullptr,
            C, H, W, kb, kc, kh, kw, static_cast<int>(scale), use_dx, stream));

        Tensor Y_spec;
        Tensor z;
        auto out = at::empty(
            {B, C, static_cast<int64_t>(H) * scale, static_cast<int64_t>(W) * scale},
            y.options());

        if (use_dx) {
            Y_spec = at::empty({B, C, WH, H}, y.options().dtype(at::kComplexFloat));
            z = at::empty({B, C, H, W}, y.options());
            const int64_t bpp = static_cast<int64_t>(H) * WH * 8 + static_cast<int64_t>(H) * W * 4;
            const int chunk = choose_train_l2_chunk(planes, bpp, dev);
            auto spec = at::empty({chunk, H, WH}, y.options().dtype(at::kComplexFloat));
            for (int off = 0; off < planes; off += chunk) {
                const int cnt = std::min(chunk, planes - off);
                const float *y_ptr = y.data_ptr<float>() + static_cast<size_t>(off) * H * W;
                float *z_ptr = z.data_ptr<float>() + static_cast<size_t>(off) * H * W;
                C10_CUDA_CHECK(poly_train_detail::launch_row_r2c(
                    y_ptr, reinterpret_cast<float2 *>(spec.data_ptr()), cnt, H, W, stream));
                C10_CUDA_CHECK(poly_train_detail::launch_col_train_fwd(
                    reinterpret_cast<float2 *>(spec.data_ptr()),
                    reinterpret_cast<float2 *>(Y_spec.data_ptr()),
                    reinterpret_cast<const float2 *>(num.data_ptr()),
                    dhat.data_ptr<float>(), b.data_ptr<float>(), eps,
                    cnt, off, C, H, W, kb, kc, stream));
                C10_CUDA_CHECK(poly_train_detail::launch_row_c2r(
                    reinterpret_cast<const float2 *>(spec.data_ptr()), z_ptr, cnt, H, W, stream));
                C10_CUDA_CHECK(poly_train_detail::launch_spatial_reconstruct(
                    y.data_ptr<float>(), z_ptr, w.data_ptr<float>(), out.data_ptr<float>(),
                    cnt, off, C, H, W, kb, kc, kh, kw, static_cast<int>(scale), stream));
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
            z = converse2d::runtime::direct_irfft2_unscaled(Z_spec, W);
            C10_CUDA_CHECK(poly_train_detail::launch_spatial_reconstruct(
                y.data_ptr<float>(), z.data_ptr<float>(), w.data_ptr<float>(), out.data_ptr<float>(),
                planes, 0, C, H, W, kb, kc, kh, kw, static_cast<int>(scale), stream));
        }

        ctx->save_for_backward({x, w, b, z, Y_spec, num, dhat});
        ctx->saved_data["scale"] = scale;
        ctx->saved_data["eps"] = eps;
        ctx->saved_data["dx_train"] = use_dx;
        return out;
    }

    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext *ctx,
        torch::autograd::variable_list incoming) {
        const auto saved = ctx->get_saved_variables();
        const Tensor &x = saved[0], &w = saved[1], &b = saved[2];
        const Tensor &z = saved[3], &Y_spec = saved[4], &num = saved[5], &dhat = saved[6];
        const int64_t scale = ctx->saved_data["scale"].toInt();
        const double eps = ctx->saved_data["eps"].toDouble();
        const bool use_dx = ctx->saved_data["dx_train"].toBool();

        c10::cuda::CUDAGuard guard(x.device());
        torch::autograd::variable_list result(6);

        if (at::GradMode::is_enabled()) {
            std::vector<Tensor> proxy = {x.view_as(x), w.view_as(w), b.view_as(b)};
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
        if (!(need_y || need_k || need_b))
            return result;

        const int dev = x.get_device();
        auto stream = c10::cuda::getCurrentCUDAStream(dev).stream();
        auto g = incoming[0].resolve_neg().contiguous();

        const int B = static_cast<int>(z.size(0));
        const int C = static_cast<int>(z.size(1));
        const int H = static_cast<int>(z.size(2));
        const int W = static_cast<int>(z.size(3));
        const int kb = static_cast<int>(w.size(0));
        const int kc = static_cast<int>(w.size(1));
        const int kh = static_cast<int>(w.size(2));
        const int kw = static_cast<int>(w.size(3));
        const int WH = W / 2 + 1;
        const int planes = B * C;

        auto dy_skip = need_y ? at::empty({B, C, H, W}, z.options()) : Tensor();
        auto dz = at::empty({B, C, H, W}, z.options());
        auto t1_buf = need_k ? at::zeros({kb, kc, kh, kw}, z.options().dtype(at::kDouble)) : Tensor();
        auto dlam_buf = need_b ? at::zeros({C}, z.options().dtype(at::kDouble)) : Tensor();
        auto np_buf = need_k ? at::zeros({kb, kc, WH, 4}, z.options().dtype(at::kComplexDouble)) : Tensor();
        auto qdp_buf = need_k ? at::zeros({kb, kc, WH, 4}, z.options().dtype(at::kComplexDouble)) : Tensor();

        // Stage 1: Fused spatial backward (dy_skip + dz + t1) in ONE pass over HR g.
        C10_CUDA_CHECK(poly_train_detail::launch_spatial_backward_fused(
            g.data_ptr<float>(), z.data_ptr<float>(), w.data_ptr<float>(),
            need_y ? dy_skip.data_ptr<float>() : nullptr,
            dz.data_ptr<float>(),
            need_k ? t1_buf.data_ptr<double>() : nullptr,
            B, C, H, W, kb, kc, kh, kw, static_cast<int>(scale), need_y, need_k, stream));

        Tensor dy = need_y ? at::empty({B, C, H, W}, z.options()) : Tensor();
        if (use_dx) {
            const int64_t bpp = static_cast<int64_t>(H) * WH * 8 + static_cast<int64_t>(H) * W * 4;
            const int chunk = choose_train_l2_chunk(planes, bpp, dev);
            auto spec = at::empty({chunk, H, WH}, z.options().dtype(at::kComplexFloat));
            for (int off = 0; off < planes; off += chunk) {
                const int cnt = std::min(chunk, planes - off);
                const float *dz_ptr = dz.data_ptr<float>() + static_cast<size_t>(off) * H * W;
                C10_CUDA_CHECK(poly_train_detail::launch_row_r2c(
                    dz_ptr, reinterpret_cast<float2 *>(spec.data_ptr()), cnt, H, W, stream));
                C10_CUDA_CHECK(poly_train_detail::launch_col_train_bwd(
                    reinterpret_cast<float2 *>(spec.data_ptr()),
                    reinterpret_cast<const float2 *>(Y_spec.data_ptr()),
                    reinterpret_cast<const float2 *>(num.data_ptr()),
                    dhat.data_ptr<float>(), b.data_ptr<float>(), eps,
                    need_b ? dlam_buf.data_ptr<double>() : nullptr,
                    need_k ? reinterpret_cast<double2 *>(np_buf.data_ptr()) : nullptr,
                    need_k ? reinterpret_cast<double2 *>(qdp_buf.data_ptr()) : nullptr,
                    cnt, off, C, H, W, kb, kc, static_cast<int>(scale),
                    need_y, need_k, need_b, stream));
                if (need_y) {
                    const float *skip_ptr = dy_skip.data_ptr<float>() + static_cast<size_t>(off) * H * W;
                    float *dy_ptr = dy.data_ptr<float>() + static_cast<size_t>(off) * H * W;
                    C10_CUDA_CHECK(poly_train_detail::launch_row_c2r_add(
                        reinterpret_cast<const float2 *>(spec.data_ptr()),
                        skip_ptr, dy_ptr, cnt, H, W, stream));
                }
            }
        } else {
            auto dZ = converse2d::runtime::own_rfft2(dz);
            auto dY = need_y ? at::empty_like(dZ) : Tensor();
            C10_CUDA_CHECK(poly_train_detail::launch_spectral_backward_fused(
                reinterpret_cast<const float2 *>(dZ.data_ptr()),
                reinterpret_cast<const float2 *>(Y_spec.data_ptr()),
                reinterpret_cast<const float2 *>(num.data_ptr()),
                dhat.data_ptr<float>(), b.data_ptr<float>(), eps,
                need_y ? reinterpret_cast<float2 *>(dY.data_ptr()) : nullptr,
                need_b ? dlam_buf.data_ptr<double>() : nullptr,
                need_k ? reinterpret_cast<double2 *>(np_buf.data_ptr()) : nullptr,
                need_k ? reinterpret_cast<double2 *>(qdp_buf.data_ptr()) : nullptr,
                B, C, H, W, kb, kc, static_cast<int>(scale), need_y, need_k, need_b, stream));
            if (need_y) {
                auto dy_solve = converse2d::runtime::direct_irfft2_unscaled(dY, W);
                dy = dy_skip + dy_solve;
            }
        }

        Tensor dk = need_k ? at::empty({kb, kc, kh, kw}, w.options()) : Tensor();
        Tensor db = need_b ? at::empty({1, C, 1, 1}, b.options()) : Tensor();
        if (need_k || need_b) {
            C10_CUDA_CHECK(poly_train_detail::launch_finalize_grads(
                w.data_ptr<float>(), b.data_ptr<float>(),
                need_k ? t1_buf.data_ptr<double>() : nullptr,
                need_b ? dlam_buf.data_ptr<double>() : nullptr,
                need_k ? reinterpret_cast<const double2 *>(np_buf.data_ptr()) : nullptr,
                need_k ? reinterpret_cast<const double2 *>(qdp_buf.data_ptr()) : nullptr,
                need_k ? dk.data_ptr<float>() : nullptr,
                need_b ? db.data_ptr<float>() : nullptr,
                C, H, W, kb, kc, kh, kw, static_cast<int>(scale), need_k, need_b, stream));
        }

        if (need_y) result[0] = dy;
        if (need_k) result[1] = dk;
        if (need_b) result[2] = db;
        return result;
    }
};

} // namespace

bool should_use_polyphase_train(int64_t H, int64_t W, int64_t scale,
                                int64_t kh, int64_t kw, bool dx_train) {
    if (scale < 2 || scale > 4 || kh < 1 || kw < 1 || kh > 7 || kw > 7)
        return false;
    const PolyTrainMode mode = query_poly_train_mode();
    if (mode == PolyTrainMode::Off)
        return false;
    if (mode == PolyTrainMode::Force)
        return true;
    // Respect explicit alias-column override in Auto mode.
    if (const char *alias_env = std::getenv("CONVERSE2D_ALIAS_COLUMN_TRAIN")) {
        if ((alias_env[0] == '0' || alias_env[0] == '1') && alias_env[1] == '\0')
            return false;
    }
    // Auto policy (strictly faster on all architectures, zero regressions):
    //   - s == 4: always use Polyphase (5.5x-11.1x faster than HR half, -82% VRAM).
    //   - s == 3: use Polyphase when cuFFTDx LR is compiled and >= 64x64 (1.02x-1.56x faster than half).
    //   - s == 2: keep fused AliasNearestTrain for odd square kernels; use Polyphase for even/rect
    //             kernels not supported by AliasNearestTrain (or when CONVERSE2D_POLYPHASE_TRAIN=1).
    if (scale == 4)
        return true;
    if (scale == 3)
        return dx_train && poly_train_detail::dx_train_supported(static_cast<int>(H), static_cast<int>(W)) &&
               H * W >= 64 * 64;
    // scale == 2: even/rectangular kernels not eligible for odd-tap AliasNearestTrain
    const bool odd_sq = (kh == kw) && (kh == 3 || kh == 5 || kh == 7);
    return dx_train && !odd_sq &&
           poly_train_detail::dx_train_supported(static_cast<int>(H), static_cast<int>(W));
}

at::Tensor polyphase_nearest_train(at::Tensor x, at::Tensor weight,
                                   at::Tensor bias, int64_t scale,
                                   double eps, bool dx_train) {
    if (!x.is_cuda() || x.scalar_type() != at::kFloat ||
        weight.scalar_type() != at::kFloat || bias.scalar_type() != at::kFloat)
        return Tensor();
    const int64_t B = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
    const int64_t kh = weight.size(2), kw = weight.size(3);
    if (H < 4 || W < 4 || B * C > 65535 || H > INT32_MAX / scale || W > INT32_MAX / scale)
        return Tensor();
    if (!should_use_polyphase_train(H, W, scale, kh, kw, dx_train))
        return Tensor();
    return PolyphaseNearestTrain::apply(x, weight, bias, scale, eps, dx_train);
}

} // namespace converse2d::half_training
#endif
