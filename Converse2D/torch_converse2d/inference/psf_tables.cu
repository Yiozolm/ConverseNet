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
#include "../core/compensated_math.cuh"
#include "../core/fp32_math.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

namespace {
using Pair = converse2d::math::Df64;
using Complex = converse2d::math::Df64Complex;
__device__ __forceinline__ Pair two_sum(float a, float b) { return converse2d::math::df_two_sum(a, b); }
__device__ __forceinline__ Pair add(Pair a, Pair b) { return converse2d::math::df_add(a, b); }
__device__ __forceinline__ Pair neg(Pair a) { return converse2d::math::df_neg(a); }
__device__ __forceinline__ Pair mul(Pair a, Pair b) { return converse2d::math::df_mul(a, b); }
__device__ __forceinline__ Pair divide(Pair a, Pair b) { return converse2d::math::df_div(a, b); }
__device__ __forceinline__ float rounded(Pair a) { return converse2d::math::df_round(a); }
__device__ __forceinline__ Complex multiply_add(Complex a, Complex b, Complex c) {
    return converse2d::math::df_cmul_add(a, b, c);
}
__device__ __forceinline__ float4 pack(Complex a) { return converse2d::math::df_pack(a); }
__device__ __forceinline__ Complex unpack(float4 a) { return converse2d::math::df_unpack(a); }
__device__ __forceinline__ Complex twiddle(long long m, long long n) {
    return converse2d::math::df_twiddle_neg(m, n);
}

__global__ void row_twiddles(float4 *__restrict__ r, long long kh, long long H) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= kh * H)
        return;
    const long long a = i / H, u = i - a * H;
    const long long m = (u * (a - kh / 2)) % H;
    r[i] = pack(twiddle(m < 0 ? m + H : m, H));
}

__global__ void column_sums(const float *__restrict__ weight, float4 *__restrict__ s,
                            long long total, long long channels,
                            long long kernel_channels, long long kh, long long kw,
                            long long W, long long half) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total)
        return;
    const long long v = i % half, rest = i / half;
    const long long a = rest % kh, kbc = rest / kh;
    const long long c = kbc % channels, kb = kbc / channels;
    const float *row =
        weight + ((kb * kernel_channels + (kernel_channels == 1 ? 0 : c)) * kh + a) * kw;
    Complex sum{{0.f, 0.f}, {0.f, 0.f}};
    for (long long b = 0; b < kw; ++b) {
        const long long m = (v * (b - kw / 2)) % W;
        sum = multiply_add({{row[b], 0.f}, {0.f, 0.f}}, twiddle(m < 0 ? m + W : m, W), sum);
    }
    s[i] = pack(sum);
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
    const Pair denominator = add(power, Pair{lambda[kbc % channels], 0.f});
    const Pair real = add(Pair{1.f, 0.f}, divide(add(fb.re, neg(power)), denominator));
    const Pair imag = neg(divide(fb.im, denominator));
    const Pair factor{scale, 0.f};
    gt[i] = make_float2(rounded(mul(real, factor)), rounded(mul(imag, factor)));
}

__device__ __forceinline__ void store_split_complex(
    Pair re, Pair im, float2 *hi_dst, float2 *lo_dst, long long idx) {
    const Pair sr = two_sum(re.hi, re.lo);
    const Pair si = two_sum(im.hi, im.lo);
    hi_dst[idx] = make_float2(sr.hi, si.hi);
    if (lo_dst)
        lo_dst[idx] = make_float2(sr.lo, si.lo);
}

// Separable tap tables for on-chip H(u, v) recomputation (odd kh in {3, 5, 7},
// arbitrary kw), computed in two-component FP32 (no device FP64):
//   S_a(v) = sum_{b=0..kw-1} w[a, b] exp(-2 pi i v (b - kw/2) / W),
//   tab[kbc, v] = {S_c, A_1, D_1, ..., A_c, D_c}, c = kh / 2,
//   A_k = S_{c-k} + S_{c+k},  D_k = (Im(S_{c-k} - S_{c+k}), Re(S_{c+k} - S_{c-k})),
//   twid[u] = exp(-2 pi i u / H).
// When tab_lo / twid_lo are non-null, writes exact IEEE-754 low-half residuals
// for adaptive ~48-bit cancellation refinement in eval_taps_df64_stream.
__global__ void tap_tables_kernel(const float *__restrict__ weight,
                                  float2 *__restrict__ tab,
                                  float2 *__restrict__ twid,
                                  float2 *__restrict__ uz,
                                  float2 *__restrict__ tab_lo,
                                  float2 *__restrict__ twid_lo,
                                  long long nearest_scale,
                                  long long total,
                                  long long channels, long long kernel_channels,
                                  long long kh, long long kw, long long H,
                                  long long W, long long half) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < H) {
        const Complex t = twiddle(i, H);
        store_split_complex(t.re, t.im, twid, twid_lo, i);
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
    Complex sa[7];
    for (long long a = 0; a < kh; ++a) {
        const float *row =
            weight + ((kb * kernel_channels + (kernel_channels == 1 ? 0 : c)) * kh + a) * kw;
        Complex sum{{0.f, 0.f}, {0.f, 0.f}};
        for (long long b = 0; b < kw; ++b) {
            const long long m = (v * (b - kw / 2)) % W;
            sum = multiply_add({{row[b], 0.f}, {0.f, 0.f}},
                               twiddle(m < 0 ? m + W : m, W), sum);
        }
        sa[a] = sum;
    }
    float2 *out = tab + i * kh;
    float2 *out_lo = tab_lo ? (tab_lo + i * kh) : nullptr;
    store_split_complex(sa[center].re, sa[center].im, out, out_lo, 0);
    for (long long k = 1; k <= center; ++k) {
        const long long lo = center - k, hi = center + k;
        const Pair ar = add(sa[lo].re, sa[hi].re);
        const Pair ai = add(sa[lo].im, sa[hi].im);
        const Pair dr = add(sa[lo].im, neg(sa[hi].im));
        const Pair di = add(sa[hi].re, neg(sa[lo].re));
        store_split_complex(ar, ai, out, out_lo, 2 * k - 1);
        store_split_complex(dr, di, out, out_lo, 2 * k);
    }
}

// Coalesced half-spectrum OTF[kbc, u, v] = round_f32(sum_a R[a, u] S[kbc, a, v])
// in pure-FP32 two-component arithmetic (zero FP64 instructions).
__global__ void otf_from_pair_kernel(const float4 *__restrict__ r,
                                     const float4 *__restrict__ s,
                                     float2 *__restrict__ fb_out,
                                     long long total, long long kh,
                                     long long H, long long half) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total)
        return;
    const long long v = i % half, rest = i / half;
    const long long u = rest % H, kbc = rest / H;
    const float4 *column = s + kbc * kh * half + v;
    Complex fb{{0.f, 0.f}, {0.f, 0.f}};
    for (long long a = 0; a < kh; ++a)
        fb = multiply_add(unpack(r[a * H + u]), unpack(column[a * half]), fb);
    fb_out[i] = make_float2(rounded(fb.re), rounded(fb.im));
}
} // namespace

namespace converse2d::inference {
void launch_fixed_filter_tap_tables(const at::Tensor &weight, at::Tensor &tab,
                                    at::Tensor &twid, at::Tensor &uz,
                                    int64_t H, int64_t W, int64_t channels,
                                    int64_t nearest_scale,
                                    at::Tensor *tab_lo, at::Tensor *twid_lo) {
    const int64_t kh = weight.size(2), kw = weight.size(3), half = W / 2 + 1;
    TORCH_CHECK(kh == 3 || kh == 5 || kh == 7,
                "separable tap tables require odd kh in {3, 5, 7}");
    const int64_t total = weight.size(0) * channels * half;
    const int64_t n = total > H ? total : H;
    auto stream = c10::cuda::getCurrentCUDAStream(weight.get_device());
    float2 *tab_lo_p = (tab_lo && tab_lo->defined())
        ? reinterpret_cast<float2 *>(tab_lo->data_ptr()) : nullptr;
    float2 *twid_lo_p = (twid_lo && twid_lo->defined())
        ? reinterpret_cast<float2 *>(twid_lo->data_ptr()) : nullptr;
    tap_tables_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(
        weight.const_data_ptr<float>(), reinterpret_cast<float2 *>(tab.data_ptr()),
        reinterpret_cast<float2 *>(twid.data_ptr()),
        uz.defined() ? reinterpret_cast<float2 *>(uz.data_ptr()) : nullptr,
        tab_lo_p, twid_lo_p,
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

at::Tensor launch_fixed_filter_otf_df64(const at::Tensor &weight, int64_t H, int64_t W) {
    const int64_t kb = weight.size(0), kc = weight.size(1);
    const int64_t kh = weight.size(2), kw = weight.size(3), half = W / 2 + 1;
    const int64_t planes = kb * kc;
    auto source = weight.resolve_conj().resolve_neg().contiguous();
    auto stream = c10::cuda::getCurrentCUDAStream(source.get_device());
    auto options = source.options();
    auto r = at::empty({kh, H, 4}, options);
    auto s = at::empty({planes, kh, half, 4}, options);
    auto fb = at::empty({kb, kc, H, half}, options.dtype(at::kComplexFloat));
    auto blocks = [](int64_t n) { return static_cast<unsigned>((n + 255) / 256); };
    row_twiddles<<<blocks(kh * H), 256, 0, stream>>>(
        reinterpret_cast<float4 *>(r.data_ptr<float>()), kh, H);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const int64_t sums = planes * kh * half;
    column_sums<<<blocks(sums), 256, 0, stream>>>(
        source.const_data_ptr<float>(), reinterpret_cast<float4 *>(s.data_ptr<float>()),
        sums, kc, kc, kh, kw, W, half);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    otf_from_pair_kernel<<<blocks(fb.numel()), 256, 0, stream>>>(
        reinterpret_cast<const float4 *>(r.const_data_ptr<float>()),
        reinterpret_cast<const float4 *>(s.const_data_ptr<float>()),
        reinterpret_cast<float2 *>(fb.data_ptr()), fb.numel(), kh, H, half);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return fb;
}

void launch_fixed_filter_transfer(const at::Tensor &weight, const at::Tensor &lambda,
                                  at::Tensor &gt, int64_t H, int64_t W) {
    // weight: contiguous (KB, KC, kh, kw); lambda: contiguous (C);
    // gt: (KB, C, W/2+1, H) complex64.
    const int64_t kh = weight.size(2), kw = weight.size(3), half = W / 2 + 1;
    const int64_t channels = gt.size(1), planes = gt.size(0) * channels;
    auto stream = c10::cuda::getCurrentCUDAStream(weight.get_device());
    auto options = weight.options(); // two-component complex: 4 floats
    auto r = at::empty({kh, H, 4}, options);
    auto s = at::empty({planes, kh, half, 4}, options);
    auto blocks = [](int64_t n) { return static_cast<unsigned>((n + 255) / 256); };
    row_twiddles<<<blocks(kh * H), 256, 0, stream>>>(
        reinterpret_cast<float4 *>(r.data_ptr<float>()), kh, H);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const int64_t sums = planes * kh * half;
    column_sums<<<blocks(sums), 256, 0, stream>>>(
        weight.const_data_ptr<float>(), reinterpret_cast<float4 *>(s.data_ptr<float>()),
        sums, channels, weight.size(1), kh, kw, W, half);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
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
