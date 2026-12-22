// Transfer function of the s=1 fixed filter with FP32 device arithmetic only
// (no FP64). For the rolled, zero-padded kh x kw PSF,
//   FB(u, v) = sum_a R[a, u] S[kb, c, a, v],
//   R[a, u] = exp(-2 pi i u (a - kh/2) / H),
//   S[kb, c, a, v] = sum_b w[kb, c, a, b] exp(-2 pi i v (b - kw/2) / W),
// a direct sum over the taps instead of an FFT of the mostly-zero padded PSF,
// and G = (lambda + conj FB) / (|FB|^2 + lambda) / (H W), evaluated as
// (1 + (Re FB - |FB|^2 - i Im FB) / (|FB|^2 + lambda)) / (H W), the form of
// the v4.0.0 correction. G amplifies FB's error by 1 / (|FB|^2 + lambda), so
// twiddles, sums and G itself are computed in two-component FP32 (about 44
// significant bits) and only G is rounded to FP32: its error is then one
// rounding instead of the FP32 rounding of FB.
#include "cufftdx_inference.h"
#include "../../math/compensated_math.cuh"
#include "../../math/fp32_math.cuh"
#include "../../math/otf_df64.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

namespace {
using Pair = converse2d::math::Df64;
using Complex = converse2d::math::Df64Complex;
__device__ __forceinline__ Pair add(Pair a, Pair b) { return converse2d::math::df_add(a, b); }
__device__ __forceinline__ Pair neg(Pair a) { return converse2d::math::df_neg(a); }
__device__ __forceinline__ Pair mul(Pair a, Pair b) { return converse2d::math::df_mul(a, b); }
__device__ __forceinline__ float rounded(Pair a) { return converse2d::math::df_round(a); }
__device__ __forceinline__ Complex multiply_add(Complex a, Complex b, Complex c) {
    return converse2d::math::df_cmul_add(a, b, c);
}
__device__ __forceinline__ Complex unpack(float4 a) { return converse2d::math::df_unpack(a); }
__device__ __forceinline__ Complex twiddle(long long m, long long n) {
    return converse2d::math::df_twiddle_neg(m, n);
}

// G^T[kbc, v, u]: u fastest, so stores are coalesced.
__global__ void transfer(const float4 *__restrict__ r, const float4 *__restrict__ s,
                         const float *__restrict__ lambda, float2 *__restrict__ gt,
                         long long total, long long channels, long long kh,
                         long long H, long long half, float scale) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total)
        return;
    const long long u = i % H, rest = i / H;
    const long long v = rest % half, kbc = rest / half;
    const float4 *column = s + kbc * kh * half + v;
    Complex fb{{0.f, 0.f}, {0.f, 0.f}};
    for (long long a = 0; a < kh; ++a)
        fb = multiply_add(unpack(r[a * H + u]), unpack(column[a * half]), fb);
    const Pair power = add(mul(fb.re, fb.re), mul(fb.im, fb.im));
    const Pair denominator = converse2d::math::df_add_f(lambda[kbc % channels], power);
    const Complex q = converse2d::math::df_div_pair(
        add(fb.re, neg(power)), neg(fb.im), denominator);
    const Pair real = converse2d::math::df_add_f(1.f, q.re);
    gt[i] = make_float2(
        rounded(converse2d::math::df_mul_f(real, scale)),
        rounded(converse2d::math::df_mul_f(q.im, scale)));
}

// Separable tap tables for on-chip H(u, v) recomputation (odd kh in {3, 5, 7},
// arbitrary kw), computed in two-component FP32 (no device FP64):
//   S_a(v) = sum_{b=0..kw-1} w[a, b] exp(-2 pi i v (b - kw/2) / W),
//   tab[kbc, v] = {S_c, A_1, D_1, ..., A_c, D_c}, c = kh / 2,
//   A_k = S_{c-k} + S_{c+k},  D_k = (Im(S_{c-k} - S_{c+k}), Re(S_{c+k} - S_{c-k})),
//   twid[u] = exp(-2 pi i u / H).
// Evaluated directly by center row and symmetric row pairs (center - k, center + k)
// so horizontal twiddles are shared per pair without a thread-local S_a[7] array.
__global__ void tap_tables_kernel(const float *__restrict__ weight,
                                  float2 *__restrict__ tab,
                                  float2 *__restrict__ twid,
                                  float2 *__restrict__ uz,
                                  long long nearest_scale,
                                  long long total,
                                  long long channels, long long kernel_channels,
                                  long long kh, long long kw, long long H,
                                  long long W, long long half) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < H) {
        const Complex t = twiddle(i, H);
        twid[i] = make_float2(rounded(t.re), rounded(t.im));
    }
    if (uz && i < half) {
        Complex sum{{1.f, 0.f}, {0.f, 0.f}};
        for (long long r = 1; r < nearest_scale; ++r) {
            const Complex t = twiddle((i * r) % W, W);
            sum = {add(sum.re, t.re), add(sum.im, t.im)};
        }
        uz[i] = make_float2(rounded(sum.re), rounded(sum.im));
    }
    if (i >= total)
        return;
    const long long v = i % half, kbc = i / half;
    const long long c = kbc % channels, kb = kbc / channels;
    const long long center = kh / 2;
    const long long k_base = (kb * kernel_channels + (kernel_channels == 1 ? 0 : c)) * kh;
    float2 *out = tab + i * kh;
    const long long cw = kw / 2;
    for (long long k = 0; k <= center; ++k) {
        const float *row_lo = weight + (k_base + (center - k)) * kw;
        const float *row_hi = weight + (k_base + (center + k)) * kw;
        Complex sum_lo{{row_lo[cw], 0.f}, {0.f, 0.f}};
        Complex sum_hi{{k > 0 ? row_hi[cw] : 0.f, 0.f}, {0.f, 0.f}};
        for (long long j = 1; j <= cw; ++j) {
            const bool has_plus = (cw + j < kw);
            const Complex tw = twiddle((v * j) % W, W);
            const float wl_m = row_lo[cw - j];
            const float wl_p = has_plus ? row_lo[cw + j] : 0.f;
            const Pair wl_s = converse2d::math::df_two_sum(wl_p, wl_m);
            const Pair wl_d = converse2d::math::df_two_sum(wl_p, -wl_m);
            sum_lo = {add(sum_lo.re, mul(tw.re, wl_s)),
                      add(sum_lo.im, mul(tw.im, wl_d))};
            if (k > 0) {
                const float wh_m = row_hi[cw - j];
                const float wh_p = has_plus ? row_hi[cw + j] : 0.f;
                const Pair wh_s = converse2d::math::df_two_sum(wh_p, wh_m);
                const Pair wh_d = converse2d::math::df_two_sum(wh_p, -wh_m);
                sum_hi = {add(sum_hi.re, mul(tw.re, wh_s)),
                          add(sum_hi.im, mul(tw.im, wh_d))};
            }
        }
        if (k == 0) {
            out[0] = make_float2(rounded(sum_lo.re), rounded(sum_lo.im));
        } else {
            out[2 * k - 1] = make_float2(rounded(add(sum_lo.re, sum_hi.re)),
                                         rounded(add(sum_lo.im, sum_hi.im)));
            out[2 * k] = make_float2(rounded(add(sum_lo.im, neg(sum_hi.im))),
                                     rounded(add(sum_hi.re, neg(sum_lo.re))));
        }
    }
}

} // namespace

namespace converse2d::inference {
void launch_fixed_filter_tap_tables(const at::Tensor &weight, at::Tensor &tab,
                                    at::Tensor &twid, at::Tensor &uz,
                                    int64_t H, int64_t W, int64_t channels,
                                    int64_t nearest_scale) {
    const int64_t kh = weight.size(2), kw = weight.size(3), half = W / 2 + 1;
    TORCH_CHECK(kh == 3 || kh == 5 || kh == 7,
                "separable tap tables require odd kh in {3, 5, 7}");
    const int64_t total = weight.size(0) * channels * half;
    const int64_t n = total > H ? total : H;
    auto stream = c10::cuda::getCurrentCUDAStream(weight.get_device());
    tap_tables_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(
        weight.const_data_ptr<float>(), reinterpret_cast<float2 *>(tab.data_ptr()),
        reinterpret_cast<float2 *>(twid.data_ptr()),
        uz.defined() ? reinterpret_cast<float2 *>(uz.data_ptr()) : nullptr,
        nearest_scale, total, channels, weight.size(1), kh, kw, H, W, half);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_check_alias_taps_safe_cuda(const at::Tensor &tab, const at::Tensor &twid,
                                       const at::Tensor &lambda, at::Tensor &needs_df64,
                                       int64_t kb, int64_t channels,
                                       int64_t H_lr, int64_t W_lr,
                                       int64_t scale, int64_t kh) {
    auto stream = c10::cuda::getCurrentCUDAStream(tab.get_device()).stream();
    converse2d::taps_detail::launch_check_alias_taps_safe(
        reinterpret_cast<const float2 *>(tab.const_data_ptr()),
        reinterpret_cast<const float2 *>(twid.const_data_ptr()),
        lambda.defined() ? lambda.const_data_ptr<float>() : nullptr,
        needs_df64.data_ptr<int>(),
        kb, channels, channels, H_lr, W_lr, scale, kh, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor launch_fixed_filter_otf_df64(const at::Tensor &weight, int64_t H, int64_t W, bool transpose_uv) {
    return converse2d::otf::build_otf_and_lam(weight, at::Tensor(), H, W, 0, 0.0, false, transpose_uv).first;
}

void launch_fixed_filter_transfer(const at::Tensor &weight, const at::Tensor &lambda,
                                  at::Tensor &gt, int64_t H, int64_t W) {
    // weight: contiguous (KB, KC, kh, kw); lambda: contiguous (C);
    // gt: (KB, C, W/2+1, H) complex64.
    const int64_t kh = weight.size(2), half = W / 2 + 1;
    const int64_t channels = gt.size(1);
    auto stream = c10::cuda::getCurrentCUDAStream(weight.get_device());
    auto [r, s] = converse2d::otf::build_pair_tables_df64(weight, H, W, channels);
    auto blocks = [](int64_t n) { return static_cast<unsigned>((n + 255) / 256); };
    // The inverse FFT's 1/N, rounded once from its exact value (exact for a
    // power-of-two plane).
    const float scale = static_cast<float>(1.0 / (static_cast<double>(H) * W));
    transfer<<<blocks(gt.numel()), 256, 0, stream>>>(
        reinterpret_cast<const float4 *>(r.const_data_ptr<float>()),
        reinterpret_cast<const float4 *>(s.const_data_ptr<float>()),
        lambda.const_data_ptr<float>(), reinterpret_cast<float2 *>(gt.data_ptr()),
        gt.numel(), channels, kh, H, half, scale);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
} // namespace converse2d::inference
