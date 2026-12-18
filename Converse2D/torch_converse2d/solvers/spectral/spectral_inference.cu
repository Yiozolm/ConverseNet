#include "spectral_inference.h"
#include "../../math/common.h"
#include "../../math/fp32_math.cuh"

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/complex.h>
#include <climits>
#include <cmath>

// --- Core FP32 complex helpers (formerly inference/detail/math.cuh) ---
namespace converse2d::inference_detail {
// Match the separate square + add in the ATen power spectrum. In particular,
// do not silently contract these three operations into a fused multiply-add.
template <typename T> __device__ T squared_norm(c10::complex<T> z);
template <> __device__ inline float squared_norm(c10::complex<float> z) {
    return __fadd_rn(__fmul_rn(z.real(), z.real()),
                     __fmul_rn(z.imag(), z.imag()));
}

template <typename T> __device__ c10::complex<T> conjugate(c10::complex<T> z) {
    return {z.real(), -z.imag()};
}

// A separately rounded product (never contracted into a preceding add).
template <typename T> __device__ T scale_rn(T value, T scale);
template <> __device__ inline float scale_rn(float value, float scale) {
    return __fmul_rn(value, scale);
}

template <typename T, bool HALF, typename I>
__device__ c10::complex<T> read_frequency(const c10::complex<T> *data,
                                          I channel, I h, I w, I height,
                                          I width) {
    const I stored_w = HALF ? width / 2 + 1 : width;
    bool mirror = HALF && w > width / 2;
    if (mirror) {
        h = (height - h) % height;
        w = width - w;
    }
    auto value = data[(channel * height + h) * stored_w + w];
    return mirror ? conjugate(value) : value;
}

} // namespace converse2d::inference_detail

// --- Generic alias kernels (formerly inference/detail/alias_kernels.cuh) ---
namespace converse2d::inference_detail {
template <typename T, bool HALF, int SCALE, typename I, bool INLINE_POWER>
__global__ void alias_correction(const c10::complex<T> *fy,
                                 const c10::complex<T> *fx0,
                                 const c10::complex<T> *fb, const T *invw,
                                 const T *lambda, c10::complex<T> *q, I total,
                                 I C, I H, I W, I dynamic_scale, I KB, I KC) {
    const I s = SCALE ? SCALE : dynamic_scale;
    const I i = I(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total)
        return;
    const I stored_w = HALF ? W / 2 + 1 : W;
    const I w = i % stored_w, h = (i / stored_w) % H;
    const I bc = i / (H * stored_w), c = bc % C;
    const I kc = (KB == 1 ? 0 : bc / C) * KC + (KC == 1 ? 0 : c);
    c10::complex<T> sum(0, 0);
    T power_sum = 0;
#pragma unroll
    for (I di = 0; di < s; ++di) {
#pragma unroll
        for (I dj = 0; dj < s; ++dj) {
            const auto hh = h + di * H, ww = w + dj * W;
            const auto filter =
                read_frequency<T, HALF>(fb, kc, hh, ww, H * s, W * s);
            sum +=
                filter * read_frequency<T, HALF>(fx0, bc, hh, ww, H * s, W * s);
            if constexpr (INLINE_POWER)
                power_sum += squared_norm(filter);
        }
    }
    // No float literal: double inputs retain double precision, including s=3.
    const T power = INLINE_POWER ? power_sum / (T(s) * T(s))
                                 : invw[(kc * H + h) * stored_w + w];
    q[i] = (fy[i] - sum / (T(s) * T(s))) / (power + lambda[c]);
}

template <typename T, bool HALF, typename I>
__global__ void apply_correction(const c10::complex<T> *fx0,
                                 const c10::complex<T> *fb,
                                 const c10::complex<T> *q, c10::complex<T> *out,
                                 I total, I C, I H, I W, I s, I KB, I KC) {
    const I i = I(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total)
        return;
    const I Hs = H * s, Ws = W * s, stored_w = HALF ? Ws / 2 + 1 : Ws;
    const I w = i % stored_w, h = (i / stored_w) % Hs;
    const I bc = i / (Hs * stored_w), c = bc % C;
    const I kc = (KB == 1 ? 0 : bc / C) * KC + (KC == 1 ? 0 : c);
    auto correction = read_frequency<T, HALF>(q, bc, h % H, w % W, H, W);
    out[i] = fx0[i] + conjugate(fb[(kc * Hs + h) * stored_w + w]) * correction;
}

template <int SCALE, typename T, bool HALF, typename I,
          bool INLINE_POWER = false>
void launch_scaled(const at::Tensor &y, const at::Tensor &prior,
                   const at::Tensor &kernel, const at::Tensor &denom,
                   const at::Tensor &lambda, at::Tensor &q, at::Tensor &out,
                   int64_t h, int64_t w, int64_t scale, cudaStream_t stream) {
    using z = c10::complex<T>;
    constexpr int threads = 256;
    const I nq = I(q.numel()), n = I(prior.numel()), C = I(prior.size(1));
    const I H = I(h), W = I(w), s = I(scale);
    const I KB = I(kernel.size(0)), KC = I(kernel.size(1));
    const auto blocks_q = (q.numel() + threads - 1) / threads;
    const T *power = INLINE_POWER ? nullptr : denom.data_ptr<T>();
    alias_correction<T, HALF, SCALE, I, INLINE_POWER>
        <<<blocks_q, threads, 0, stream>>>(
            y.data_ptr<z>(), prior.data_ptr<z>(), kernel.data_ptr<z>(), power,
            lambda.data_ptr<T>(), q.data_ptr<z>(), nq, C, H, W, s, KB, KC);
    apply_correction<T, HALF, I>
        <<<(prior.numel() + threads - 1) / threads, threads, 0, stream>>>(
            prior.data_ptr<z>(), kernel.data_ptr<z>(), q.data_ptr<z>(),
            out.data_ptr<z>(), n, C, H, W, s, KB, KC);
}

} // namespace converse2d::inference_detail

// --- One-pass fused alias & separable-tap kernels (formerly inference/detail/alias_fused.cuh) ---
// One-pass half-spectrum alias solve for s in {2, 3}. The legacy path runs
// alias_correction (reads s^2 aliased FX0/FB per LR frequency, writes Q) and
// apply_correction (re-reads the same FX0/FB plus Q, writes out). Here one
// thread owns one stored LR frequency (h, w), keeps its s^2 FX0/FB values in
// registers, forms Q with the exact same arithmetic, and writes every stored
// HR output that depends on Q (direct columns ww <= Ws/2, plus conjugate
// mirrored columns when 0 < 2w < W). Every stored HR output is written once
// with identical roundings, so the result is bitwise equal to the legacy path
// without materializing Q.
namespace converse2d::inference_detail {
// Explicit FMA pairing matching alias_correction (filter * prior) and
// apply_correction (prior + conj(filter) * q) so fusing the two kernels does
// not flip which product of Im(f * x) nvcc contracts into FMA.
template <typename T>
__device__ __forceinline__ c10::complex<T>
cmul_alias(c10::complex<T> f, c10::complex<T> x) {
    return f * x;
}
template <>
__device__ __forceinline__ c10::complex<float>
cmul_alias<float>(c10::complex<float> f, c10::complex<float> x) {
    const float re = __fmaf_rn(f.real(), x.real(), -__fmul_rn(f.imag(), x.imag()));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1000
    // nvcc 13 compiles alias_correction's Im(f * x) on sm_80 as fma(f.re, x.im, f.im * x.re).
    const float im = __fmaf_rn(f.real(), x.imag(), __fmul_rn(f.imag(), x.real()));
#else
    // nvcc 13 compiles alias_correction's Im(f * x) on sm_120 as fma(f.im, x.re, f.re * x.im).
    const float im = __fmaf_rn(f.imag(), x.real(), __fmul_rn(f.real(), x.imag()));
#endif
    return {re, im};
}

template <typename T>
__device__ __forceinline__ c10::complex<T>
cadd_conj_mul_alias(c10::complex<T> prior, c10::complex<T> f, c10::complex<T> q) {
    return prior + conjugate(f) * q;
}
template <>
__device__ __forceinline__ c10::complex<float>
cadd_conj_mul_alias<float>(c10::complex<float> prior, c10::complex<float> f,
                           c10::complex<float> q) {
    const float cr = __fmaf_rn(f.real(), q.real(), __fmul_rn(f.imag(), q.imag()));
    const float ci = __fmaf_rn(f.real(), q.imag(), -__fmul_rn(f.imag(), q.real()));
    return {__fadd_rn(prior.real(), cr), __fadd_rn(prior.imag(), ci)};
}

template <typename T, int SCALE, typename I, bool INLINE_POWER, bool SCALED>
__global__ void alias_solve_fused(const c10::complex<T> *fy,
                                  const c10::complex<T> *fx0,
                                  const c10::complex<T> *fb, const T *invw,
                                  const T *lambda, c10::complex<T> *out,
                                  I total, I C, I H, I W, I KB, I KC,
                                  T output_scale) {
    static_assert(SCALE == 2 || SCALE == 3, "compile-time scale required");
    using z = c10::complex<T>;
    constexpr I s = SCALE;
    const I i = I(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total)
        return;
    const I stored_w = W / 2 + 1;
    const I w = i % stored_w, h = (i / stored_w) % H;
    const I bc = i / (H * stored_w), c = bc % C;
    const I kc = (KB == 1 ? 0 : bc / C) * KC + (KC == 1 ? 0 : c);
    const I Hs = H * s, Ws = W * s, hr_w = Ws / 2 + 1;
    z x0v[s * s], fbv[s * s];
    z sum(0, 0);
    T power_sum = 0;
#pragma unroll
    for (I di = 0; di < s; ++di) {
#pragma unroll
        for (I dj = 0; dj < s; ++dj) {
            const I hh = h + di * H, ww = w + dj * W;
            fbv[di * s + dj] = read_frequency<T, true>(fb, kc, hh, ww, Hs, Ws);
            x0v[di * s + dj] = read_frequency<T, true>(fx0, bc, hh, ww, Hs, Ws);
            const z prod = cmul_alias<T>(fbv[di * s + dj], x0v[di * s + dj]);
            sum = z(sum.real() + prod.real(), sum.imag() + prod.imag());
            if constexpr (INLINE_POWER)
                power_sum += squared_norm(fbv[di * s + dj]);
        }
    }
    const T power = INLINE_POWER ? power_sum / (T(s) * T(s))
                                 : invw[(kc * H + h) * stored_w + w];
    const z q = (fy[i] - sum / (T(s) * T(s))) / (power + lambda[c]);
    const bool mirror_owner = w > 0 && 2 * w < W;
#pragma unroll
    for (I di = 0; di < s; ++di) {
#pragma unroll
        for (I dj = 0; dj < s; ++dj) {
            const I hh = h + di * H, ww = w + dj * W;
            z prior, filter, correction, value;
            I index;
            if (ww <= Ws / 2) {
                prior = x0v[di * s + dj];
                filter = fbv[di * s + dj];
                correction = q;
                index = (bc * Hs + hh) * hr_w + ww;
            } else if (mirror_owner) {
                prior = conjugate(x0v[di * s + dj]);
                filter = conjugate(fbv[di * s + dj]);
                correction = conjugate(q);
                index = (bc * Hs + (Hs - hh) % Hs) * hr_w + (Ws - ww);
            } else {
                continue;
            }
            value = cadd_conj_mul_alias<T>(prior, filter, correction);
            if constexpr (SCALED)
                value = z(scale_rn(value.real(), output_scale),
                          scale_rn(value.imag(), output_scale));
            out[index] = value;
        }
    }
}

template <int SCALE, typename T, typename I, bool INLINE_POWER, bool SCALED>
void launch_alias_fused_typed(const at::Tensor &y, const at::Tensor &prior,
                              const at::Tensor &kernel, const at::Tensor &denom,
                              const at::Tensor &lambda, at::Tensor &out,
                              int64_t h, int64_t w, T output_scale,
                              cudaStream_t stream) {
    using z = c10::complex<T>;
    constexpr int threads = 256;
    const I total = I(y.numel()), C = I(prior.size(1));
    const I KB = I(kernel.size(0)), KC = I(kernel.size(1));
    const auto blocks = (y.numel() + threads - 1) / threads;
    const T *power = INLINE_POWER ? nullptr : denom.data_ptr<T>();
    alias_solve_fused<T, SCALE, I, INLINE_POWER, SCALED>
        <<<blocks, threads, 0, stream>>>(
            y.data_ptr<z>(), prior.data_ptr<z>(), kernel.data_ptr<z>(), power,
            lambda.data_ptr<T>(), out.data_ptr<z>(), total, C, I(h), I(w), KB,
            KC, output_scale);
}

template <int SCALE, typename T, typename I>
void launch_alias_fused_dispatch(const at::Tensor &y, const at::Tensor &prior,
                                 const at::Tensor &kernel, const at::Tensor &denom,
                                 const at::Tensor &lambda, at::Tensor &out,
                                 int64_t h, int64_t w, T output_scale,
                                 bool scaled, cudaStream_t stream) {
    if (!denom.defined()) {
        if (scaled)
            launch_alias_fused_typed<SCALE, T, I, true, true>(
                y, prior, kernel, denom, lambda, out, h, w, output_scale, stream);
        else
            launch_alias_fused_typed<SCALE, T, I, true, false>(
                y, prior, kernel, denom, lambda, out, h, w, output_scale, stream);
    } else {
        if (scaled)
            launch_alias_fused_typed<SCALE, T, I, false, true>(
                y, prior, kernel, denom, lambda, out, h, w, output_scale, stream);
        else
            launch_alias_fused_typed<SCALE, T, I, false, false>(
                y, prior, kernel, denom, lambda, out, h, w, output_scale, stream);
    }
}

// Separable-tap 1-pass s=2/3 half-spectrum solve for prime/Bluestein heights
// not covered by cuFFTDx AliasColumn: evaluates FB from separable tap tables on
// chip, eliminating HR OTF preparation, FB/invw DRAM traffic, Q, and trailing 1/N.
template <int SCALE, int KH, typename I, bool NEAREST>
__device__ __forceinline__ void alias_solve_taps_body(
        const c10::complex<float> *__restrict__ fy,
        const c10::complex<float> *__restrict__ fx0,
        const float2 *__restrict__ tab,
        const float2 *__restrict__ twid,
        const float2 *__restrict__ uz,
        const float *__restrict__ lambda,
        c10::complex<float> *__restrict__ out,
        I total, I C, I H, I W, bool batch_kernels,
        float output_scale,
        const float2 *__restrict__ fb_exact,
        const int *__restrict__ needs_df64,
        I kc) {
    using z = c10::complex<float>;
    constexpr I s = SCALE;
    const I i = I(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total)
        return;
    const I stored_w = W / 2 + 1;
    const I w = i % stored_w, h = (i / stored_w) % H;
    const I bc = i / (H * stored_w), c = bc % C;
    const I gplane = batch_kernels ? bc : c;
    const I eff_kc = kc > 0 ? kc : C;
    const I fb_plane = (batch_kernels ? (bc / C) : I(0)) * eff_kc + (eff_kc == 1 ? I(0) : c);
    const bool use_fb = (fb_exact != nullptr) && (needs_df64 == nullptr || __ldg(needs_df64) != 0);
    const I Hs = H * s, Ws = W * s, Ws_half = Ws / 2, hr_w = Ws_half + 1;
    const z fyi = fy[i];
    z x0v[s * s];
    float2 fbv[s * s];
    float sum_r = 0.f, sum_i = 0.f, power_sum = 0.f;
#pragma unroll
    for (I di = 0; di < s; ++di) {
        const I hh = h + di * H;
        const float2 tw = __ldg(&twid[hh]);
#pragma unroll
        for (I dj = 0; dj < s; ++dj) {
            const I ww = w + dj * W;
            const bool mirrored_col = ww > Ws_half;
            const I v_stored = mirrored_col ? (Ws - ww) : ww;
            float2 fb;
            if (__builtin_expect(use_fb, 0)) {
                const I u_m = mirrored_col ? (hh == 0 ? 0 : Hs - hh) : hh;
                fb = __ldg(&fb_exact[(static_cast<size_t>(fb_plane) * Hs + u_m) * hr_w + v_stored]);
                if (mirrored_col)
                    fb.y = -fb.y;
            } else {
                const size_t col = static_cast<size_t>(gplane) * hr_w + v_stored;
                float2 ctab[KH];
                float2 sc = __ldg(&tab[col * KH]);
                if (mirrored_col)
                    sc.y = -sc.y;
                ctab[0] = sc;
#pragma unroll
                for (int k = 1; k <= KH / 2; ++k) {
                    float2 ak = __ldg(&tab[col * KH + 2 * k - 1]);
                    float2 dk = __ldg(&tab[col * KH + 2 * k]);
                    if (mirrored_col) {
                        ak.y = -ak.y;
                        dk.x = -dk.x;
                    }
                    ctab[2 * k - 1] = ak;
                    ctab[2 * k] = dk;
                }
                fb = converse2d::taps_detail::eval_taps<KH>(ctab, tw);
            }
            const z x0 = [&] {
                if constexpr (NEAREST) {
                    const auto u = converse2d::taps_detail::nearest_repeat_factor<SCALE>(tw);
                    const auto v = converse2d::taps_detail::nearest_horizontal_factor(uz, v_stored, mirrored_col);
                    return fyi * z(u.x * v.x - u.y * v.y, u.x * v.y + u.y * v.x);
                } else {
                    return read_frequency<float, true>(fx0, bc, hh, ww, Hs, Ws);
                }
            }();
            x0v[di * s + dj] = x0;
            fbv[di * s + dj] = fb;
            sum_r = fmaf(fb.x, x0.real(), fmaf(-fb.y, x0.imag(), sum_r));
            sum_i = fmaf(fb.x, x0.imag(), fmaf(fb.y, x0.real(), sum_i));
            power_sum = fmaf(fb.x, fb.x, fmaf(fb.y, fb.y, power_sum));
        }
    }
    constexpr float s2 = static_cast<float>(s * s);
    const float den = power_sum / s2 + __ldg(&lambda[c]);
    const float qr = (fyi.real() - sum_r / s2) / den;
    const float qi = (fyi.imag() - sum_i / s2) / den;
    const bool mirror_owner = w > 0 && 2 * w < W;
#pragma unroll
    for (I di = 0; di < s; ++di) {
        const I hh = h + di * H;
#pragma unroll
        for (I dj = 0; dj < s; ++dj) {
            const I ww = w + dj * W;
            const z x0 = x0v[di * s + dj];
            const float2 fb = fbv[di * s + dj];
            if (ww <= Ws_half) {
                const float vr = x0.real() + fmaf(fb.x, qr, fb.y * qi);
                const float vi = x0.imag() + fmaf(fb.x, qi, -fb.y * qr);
                out[(bc * Hs + hh) * hr_w + ww] =
                    z(vr * output_scale, vi * output_scale);
            } else if (mirror_owner) {
                const float vr = x0.real() + fmaf(fb.x, qr, fb.y * qi);
                const float vi = -x0.imag() - fmaf(fb.x, qi, -fb.y * qr);
                const I index = (bc * Hs + (Hs - hh) % Hs) * hr_w + (Ws - ww);
                out[index] = z(vr * output_scale, vi * output_scale);
            }
        }
    }
}

template <int SCALE, int KH, typename I>
__global__ void alias_solve_fused_taps(const c10::complex<float> *fy,
                                       const c10::complex<float> *fx0,
                                       const float2 *tab, const float2 *twid,
                                       const float *lambda, c10::complex<float> *out,
                                       I total, I C, I H, I W, bool batch_kernels,
                                       float output_scale,
                                       const float2 *fb_exact, const int *needs_df64, I kc) {
    alias_solve_taps_body<SCALE, KH, I, false>(fy, fx0, tab, twid, nullptr, lambda,
        out, total, C, H, W, batch_kernels, output_scale, fb_exact, needs_df64, kc);
}

template <int SCALE, int KH, typename I>
__global__ void alias_nearest_solve_fused_taps(const c10::complex<float> *fy,
                                               const float2 *tab, const float2 *twid,
                                               const float2 *uz,
                                               const float *lambda,
                                               c10::complex<float> *out, I total, I C,
                                               I H, I W, bool batch_kernels,
                                               float output_scale,
                                               const float2 *fb_exact, const int *needs_df64, I kc) {
    alias_solve_taps_body<SCALE, KH, I, true>(fy, nullptr, tab, twid, uz, lambda,
        out, total, C, H, W, batch_kernels, output_scale, fb_exact, needs_df64, kc);
}

template <int SCALE, int KH, typename I>
void launch_alias_fused_taps_typed(const at::Tensor &y, const at::Tensor &prior,
                                   const at::Tensor &tab, const at::Tensor &twid,
                                   const at::Tensor &uz,
                                   const at::Tensor &lambda, at::Tensor &out,
                                   int64_t h, int64_t w, bool batch_kernels,
                                   float output_scale, cudaStream_t stream,
                                   const float2 *fb_exact, const int *needs_df64,
                                   int64_t kc) {
    using z = c10::complex<float>;
    constexpr int threads = 256;
    const I total = I(y.numel()), C = I(y.size(1));
    const auto blocks = (y.numel() + threads - 1) / threads;
    if (uz.defined()) {
        alias_nearest_solve_fused_taps<SCALE, KH, I><<<blocks, threads, 0, stream>>>(
            y.data_ptr<z>(), static_cast<const float2 *>(tab.const_data_ptr()),
            static_cast<const float2 *>(twid.const_data_ptr()),
            static_cast<const float2 *>(uz.const_data_ptr()),
            lambda.const_data_ptr<float>(), out.data_ptr<z>(), total, C, I(h), I(w),
            batch_kernels, output_scale, fb_exact, needs_df64, I(kc));
        return;
    }
    alias_solve_fused_taps<SCALE, KH, I><<<blocks, threads, 0, stream>>>(
        y.data_ptr<z>(), prior.data_ptr<z>(),
        static_cast<const float2 *>(tab.const_data_ptr()),
        static_cast<const float2 *>(twid.const_data_ptr()),
        lambda.const_data_ptr<float>(), out.data_ptr<z>(), total, C, I(h), I(w),
        batch_kernels, output_scale, fb_exact, needs_df64, I(kc));
}
} // namespace converse2d::inference_detail

using namespace converse2d::inference_detail;

// --- PSF pad/roll preparation (formerly inference_prepare.cu) ---
template <typename T, typename I>
__global__ void prepare_psf(const T *weight, T *otf, I total, I H, I W, I kh,
                            I kw) {
    const I i = I(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total)
        return;
    const I w = (i % W + kw / 2) % W;
    const I h = ((i / W) % H + kh / 2) % H;
    otf[i] = h < kh && w < kw ? weight[(i / (H * W) * kh + h) * kw + w] : T(0);
}

at::Tensor converse_psf_cuda(const at::Tensor &weight, int64_t h, int64_t w) {
    // Contiguous views can still carry lazy value metadata. Raw device loads
    // must see the same values as ATen pad/roll, including negative views.
    auto source = weight.resolve_conj().resolve_neg().contiguous();
    auto out =
        at::empty({weight.size(0), weight.size(1), h, w}, weight.options());
    const auto n = out.numel(), kh = weight.size(2), kw = weight.size(3);
    auto stream = c10::cuda::getCurrentCUDAStream(weight.get_device());
    CONVERSE_DISPATCH_FP32(weight.scalar_type(), "converse_psf", [&] {
        if (n <= INT_MAX - 256 && h <= INT_MAX / 2 && w <= INT_MAX / 2) {
            prepare_psf<scalar_t, int><<<(n + 255) / 256, 256, 0, stream>>>(
                source.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), int(n),
                int(h), int(w), int(kh), int(kw));
        } else {
            prepare_psf<scalar_t, int64_t><<<(n + 255) / 256, 256, 0, stream>>>(
                source.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), n, h, w,
                kh, kw);
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// --- Scale-1 spectral solve (formerly inference_scale1.cu) ---
namespace {
// SCALED stores the corrected spectrum times output_scale, the inverse FFT's
// 1/N, for an unnormalized inverse. The correction arithmetic is unchanged;
// for a power-of-two N the scaling commutes exactly with the inverse FFT.
template <typename T, bool SCALED>
__global__ void
correction_scale_one(const c10::complex<T> *fy, const c10::complex<T> *fx0,
                     const c10::complex<T> *fb, const T *invw, const T *lambda,
                     c10::complex<T> *out, int64_t total, int64_t pixels,
                     int64_t channels, int64_t kernel_batches,
                     int64_t kernel_channels, T output_scale) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total)
        return;
    const int64_t bc = i / pixels, c = bc % channels;
    const int64_t kc =
        (kernel_batches == 1 ? 0 : bc / channels) * kernel_channels +
        (kernel_channels == 1 ? 0 : c);
    const int64_t p = kc * pixels + i % pixels;
    const auto filter = fb[p];
    const T power = invw ? invw[p] : squared_norm(filter);
    const auto value =
        fx0[i] + conjugate(filter) *
                     ((fy[i] - filter * fx0[i]) / (power + lambda[c]));
    if constexpr (SCALED)
        out[i] = {scale_rn(value.real(), output_scale),
                  scale_rn(value.imag(), output_scale)};
    else
        out[i] = value;
}

} // namespace
void launch_inference_scale1(const at::Tensor &y, const at::Tensor &prior,
                             const at::Tensor &kernel, const at::Tensor &denom,
                             const at::Tensor &lambda, at::Tensor &q,
                             at::Tensor &out, int64_t H, int64_t W, int64_t s,
                             bool half, double output_scale,
                             cudaStream_t stream) {
    const int64_t n = prior.numel(), C = prior.size(1);
    constexpr int threads = 256;
    CONVERSE_DISPATCH_FP32(lambda.scalar_type(), "converse_spectral", [&] {
        using z = c10::complex<scalar_t>;
        auto function = output_scale != 0.0
                            ? correction_scale_one<scalar_t, true>
                            : correction_scale_one<scalar_t, false>;
        function<<<(n + threads - 1) / threads, threads, 0, stream>>>(
            y.data_ptr<z>(), prior.data_ptr<z>(), kernel.data_ptr<z>(),
            denom.defined() ? denom.data_ptr<scalar_t>() : nullptr,
            lambda.data_ptr<scalar_t>(), out.data_ptr<z>(), n,
            n / (prior.size(0) * C), C, kernel.size(0), kernel.size(1),
            static_cast<scalar_t>(output_scale));
    });
}

// --- Scale-2 / Scale-3 spectral solve (unified template) ---
template <int S>
void launch_inference_scale_s(const at::Tensor &y, const at::Tensor &prior,
                              const at::Tensor &kernel, const at::Tensor &denom,
                              const at::Tensor &lambda, at::Tensor &q,
                              at::Tensor &out, int64_t H, int64_t W, int64_t s,
                              bool half, double output_scale, bool fuse_alias,
                              cudaStream_t stream) {
    const int64_t n = prior.numel();
    constexpr int threads = 256;
    CONVERSE_DISPATCH_FP32(lambda.scalar_type(), "converse_spectral", [&] {
        const bool small =
            n <= INT_MAX - threads && H * s <= INT_MAX && W * s <= INT_MAX;
        if (half && fuse_alias) {
            const auto factor = static_cast<scalar_t>(output_scale);
            const bool scaled = output_scale != 0.0;
            if (small)
                launch_alias_fused_dispatch<S, scalar_t, int>(
                    y, prior, kernel, denom, lambda, out, H, W, factor, scaled,
                    stream);
            else
                launch_alias_fused_dispatch<S, scalar_t, int64_t>(
                    y, prior, kernel, denom, lambda, out, H, W, factor, scaled,
                    stream);
            return;
        }
        if (half) {
            if (!denom.defined()) {
                if (small)
                    launch_scaled<S, scalar_t, true, int, true>(
                        y, prior, kernel, denom, lambda, q, out, H, W, s,
                        stream);
                else
                    launch_scaled<S, scalar_t, true, int64_t, true>(
                        y, prior, kernel, denom, lambda, q, out, H, W, s,
                        stream);
            } else {
                if (small)
                    launch_scaled<S, scalar_t, true, int>(y, prior, kernel,
                                                          denom, lambda, q, out,
                                                          H, W, s, stream);
                else
                    launch_scaled<S, scalar_t, true, int64_t>(
                        y, prior, kernel, denom, lambda, q, out, H, W, s,
                        stream);
            }
        } else {
            if (small)
                launch_scaled<S, scalar_t, false, int>(
                    y, prior, kernel, denom, lambda, q, out, H, W, s, stream);
            else
                launch_scaled<S, scalar_t, false, int64_t>(
                    y, prior, kernel, denom, lambda, q, out, H, W, s, stream);
        }
    });
}

void launch_inference_scale2(const at::Tensor &y, const at::Tensor &prior,
                             const at::Tensor &kernel, const at::Tensor &denom,
                             const at::Tensor &lambda, at::Tensor &q,
                             at::Tensor &out, int64_t H, int64_t W, int64_t s,
                             bool half, double output_scale, bool fuse_alias,
                             cudaStream_t stream) {
    launch_inference_scale_s<2>(y, prior, kernel, denom, lambda, q, out, H, W,
                                s, half, output_scale, fuse_alias, stream);
}

void launch_inference_scale3(const at::Tensor &y, const at::Tensor &prior,
                             const at::Tensor &kernel, const at::Tensor &denom,
                             const at::Tensor &lambda, at::Tensor &q,
                             at::Tensor &out, int64_t H, int64_t W, int64_t s,
                             bool half, double output_scale, bool fuse_alias,
                             cudaStream_t stream) {
    launch_inference_scale_s<3>(y, prior, kernel, denom, lambda, q, out, H, W,
                                s, half, output_scale, fuse_alias, stream);
}

// --- Generic scale spectral solve (formerly inference_generic.cu) ---
void launch_inference_generic(const at::Tensor &y, const at::Tensor &prior,
                              const at::Tensor &kernel, const at::Tensor &denom,
                              const at::Tensor &lambda, at::Tensor &q,
                              at::Tensor &out, int64_t H, int64_t W, int64_t s,
                              bool half, cudaStream_t stream) {
    const int64_t n = prior.numel();
    constexpr int threads = 256;
    CONVERSE_DISPATCH_FP32(lambda.scalar_type(), "converse_spectral", [&] {
        const bool small =
            n <= INT_MAX - threads && H * s <= INT_MAX && W * s <= INT_MAX;
        if (half) {
            if (!denom.defined()) {
                if (small)
                    launch_scaled<0, scalar_t, true, int, true>(
                        y, prior, kernel, denom, lambda, q, out, H, W, s,
                        stream);
                else
                    launch_scaled<0, scalar_t, true, int64_t, true>(
                        y, prior, kernel, denom, lambda, q, out, H, W, s,
                        stream);
            } else {
                if (small)
                    launch_scaled<0, scalar_t, true, int>(y, prior, kernel,
                                                          denom, lambda, q, out,
                                                          H, W, s, stream);
                else
                    launch_scaled<0, scalar_t, true, int64_t>(
                        y, prior, kernel, denom, lambda, q, out, H, W, s,
                        stream);
            }
        } else {
            if (small)
                launch_scaled<0, scalar_t, false, int>(
                    y, prior, kernel, denom, lambda, q, out, H, W, s, stream);
            else
                launch_scaled<0, scalar_t, false, int64_t>(
                    y, prior, kernel, denom, lambda, q, out, H, W, s, stream);
        }
    });
}

// --- Separable-tap alias fallback launcher (formerly inference_alias_taps.cu) ---
namespace {
template <int SCALE, int KH>
void dispatch_taps_index(const at::Tensor &y, const at::Tensor &prior,
                         const at::Tensor &tab, const at::Tensor &twid,
                         const at::Tensor &uz, const at::Tensor &lambda,
                         at::Tensor &out, int64_t H, int64_t W,
                         bool batch_kernels, float output_scale,
                         cudaStream_t stream,
                         const float2 *fb_exact, const int *needs_df64,
                         int64_t kc) {
    constexpr int threads = 256;
    const bool small = out.numel() <= INT_MAX - threads &&
                       H * SCALE <= INT_MAX && W * SCALE <= INT_MAX;
    if (small)
        launch_alias_fused_taps_typed<SCALE, KH, int>(
            y, prior, tab, twid, uz, lambda, out, H, W, batch_kernels,
            output_scale, stream, fb_exact, needs_df64, kc);
    else
        launch_alias_fused_taps_typed<SCALE, KH, int64_t>(
            y, prior, tab, twid, uz, lambda, out, H, W, batch_kernels,
            output_scale, stream, fb_exact, needs_df64, kc);
}

template <int SCALE>
void dispatch_taps_kh(const at::Tensor &y, const at::Tensor &prior,
                      const at::Tensor &tab, const at::Tensor &twid,
                      const at::Tensor &uz, const at::Tensor &lambda,
                      at::Tensor &out, int64_t H, int64_t W,
                      bool batch_kernels, int64_t kh, float output_scale,
                      cudaStream_t stream,
                      const float2 *fb_exact, const int *needs_df64,
                      int64_t kc) {
    switch (kh) {
    case 3:
        dispatch_taps_index<SCALE, 3>(y, prior, tab, twid, uz, lambda, out, H, W,
                                      batch_kernels, output_scale, stream, fb_exact, needs_df64, kc);
        break;
    case 5:
        dispatch_taps_index<SCALE, 5>(y, prior, tab, twid, uz, lambda, out, H, W,
                                      batch_kernels, output_scale, stream, fb_exact, needs_df64, kc);
        break;
    case 7:
        dispatch_taps_index<SCALE, 7>(y, prior, tab, twid, uz, lambda, out, H, W,
                                      batch_kernels, output_scale, stream, fb_exact, needs_df64, kc);
        break;
    default:
        TORCH_CHECK(false, "unsupported kh for alias_fused_taps");
    }
}
} // namespace

bool launch_inference_alias_fused_taps(const at::Tensor &y,
                                       const at::Tensor &prior,
                                       const at::Tensor &tab,
                                       const at::Tensor &twid,
                                       const at::Tensor &uz,
                                       const at::Tensor &lambda,
                                       at::Tensor &out, int64_t H, int64_t W,
                                       int64_t s, bool batch_kernels,
                                       int64_t kh, double output_scale,
                                       cudaStream_t stream,
                                       const at::Tensor &fb_exact,
                                       const at::Tensor &needs_df64,
                                       int64_t kc) {
    if ((s != 2 && s != 3) || (kh != 3 && kh != 5 && kh != 7))
        return false;
    TORCH_CHECK(std::isfinite(output_scale) && output_scale >= 0.0,
                "output_scale must be finite and non-negative");
    const float scale_f =
        output_scale == 0.0 ? 1.0f : static_cast<float>(output_scale);
    const float2 *fb_ptr = fb_exact.defined() ? static_cast<const float2 *>(fb_exact.const_data_ptr()) : nullptr;
    const int *flag_ptr = needs_df64.defined() ? needs_df64.const_data_ptr<int>() : nullptr;
    if (s == 2)
        dispatch_taps_kh<2>(y, prior, tab, twid, uz, lambda, out, H, W,
                            batch_kernels, kh, scale_f, stream, fb_ptr, flag_ptr, kc);
    else
        dispatch_taps_kh<3>(y, prior, tab, twid, uz, lambda, out, H, W,
                            batch_kernels, kh, scale_f, stream, fb_ptr, flag_ptr, kc);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return true;
}

// --- Pure-FP32 compensated (df64) Folded spectral solve (Option M1) ---
// Reuses math/compensated_math.cuh (zero FP64 device instructions). Computes
// lambda = sigmoid(bias - 9) + eps, inline |FB|^2 / s^2, Q, and fx0 + conj(FB)*Q
// in ~48-bit df64 without intermediate FP32 rounding of invw or Q.
namespace converse2d::inference_detail {

__global__ void build_lambda_df64_kernel(const float *__restrict__ bias,
                                         float eps_hi, float eps_lo,
                                         float2 *__restrict__ lam_df,
                                         int64_t C) {
    const int64_t c = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= C)
        return;
    const float2 sig = converse2d::math::sigmoid_m9_df64(bias[c]);
    const converse2d::math::Df64 sum =
        converse2d::math::df_add({sig.x, sig.y}, {eps_hi, eps_lo});
    lam_df[c] = make_float2(sum.hi, sum.lo);
}

__device__ __forceinline__ converse2d::math::Df64
df_squared_norm_f(c10::complex<float> z) {
    const auto rr = converse2d::math::df_two_prod(z.real(), z.real());
    const auto ii = converse2d::math::df_two_prod(z.imag(), z.imag());
    if (!isfinite(rr.hi) || !isfinite(ii.hi))
        return {__fadd_rn(rr.hi, ii.hi), 0.f};
    return converse2d::math::df_add(rr, ii);
}

__device__ __forceinline__ converse2d::math::Df64
df_div_safe(converse2d::math::Df64 a, converse2d::math::Df64 b) {
    if (!isfinite(b.hi) || !isfinite(b.lo) || b.hi == 0.f)
        return {__fdiv_rn(a.hi, b.hi), 0.f};
    const auto q = converse2d::math::df_div(a, b);
    return (isfinite(q.hi) && isfinite(q.lo))
               ? q
               : converse2d::math::Df64{__fdiv_rn(a.hi, b.hi), 0.f};
}

__device__ __forceinline__ converse2d::math::Df64Complex
df_cmul_ff(c10::complex<float> a, c10::complex<float> b) {
    return {
        converse2d::math::df_sub(
            converse2d::math::df_two_prod(a.real(), b.real()),
            converse2d::math::df_two_prod(a.imag(), b.imag())),
        converse2d::math::df_add(
            converse2d::math::df_two_prod(a.real(), b.imag()),
            converse2d::math::df_two_prod(a.imag(), b.real())),
    };
}

__device__ __forceinline__ c10::complex<float>
df_apply_conj_mul(c10::complex<float> prior, c10::complex<float> filter,
                  converse2d::math::Df64Complex q) {
    using namespace converse2d::math;
    const Df64 fr{filter.real(), 0.f};
    const Df64 fi{filter.imag(), 0.f};
    const Df64 cr = df_add(df_mul(fr, q.re), df_mul(fi, q.im));
    const Df64 ci = df_sub(df_mul(fr, q.im), df_mul(fi, q.re));
    const Df64 out_r = df_add(Df64{prior.real(), 0.f}, cr);
    const Df64 out_i = df_add(Df64{prior.imag(), 0.f}, ci);
    return {df_round(out_r), df_round(out_i)};
}

template <typename I>
__device__ __forceinline__ converse2d::math::Df64Complex
read_frequency_df64(const float4 *data, I channel, I h, I w, I height,
                    I width) {
    const I stored_w = width / 2 + 1;
    const bool mirror = w > width / 2;
    if (mirror) {
        h = (height - h) % height;
        w = width - w;
    }
    auto value = converse2d::math::df_unpack(
        data[(channel * height + h) * stored_w + w]);
    if (mirror)
        value.im = converse2d::math::df_neg(value.im);
    return value;
}

template <bool SCALED>
__global__ void correction_scale_one_df64(
    const c10::complex<float> *__restrict__ fy,
    const c10::complex<float> *__restrict__ fx0,
    const c10::complex<float> *__restrict__ fb,
    const float2 *__restrict__ lam_df,
    c10::complex<float> *__restrict__ out,
    int64_t total, int64_t pixels, int64_t channels,
    int64_t kernel_batches, int64_t kernel_channels, float output_scale) {
    using namespace converse2d::math;
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total)
        return;
    const int64_t bc = i / pixels, c = bc % channels;
    const int64_t kc =
        (kernel_batches == 1 ? 0 : bc / channels) * kernel_channels +
        (kernel_channels == 1 ? 0 : c);
    const int64_t p = kc * pixels + i % pixels;
    const auto filter = fb[p];
    const auto y = fy[i];
    const auto prior = fx0[i];
    const float2 lam2 = __ldg(&lam_df[c]);
    const Df64 den = df_add(df_squared_norm_f(filter), Df64{lam2.x, lam2.y});
    const Df64Complex prod = df_cmul_ff(filter, prior);
    const Df64 nr = df_sub(Df64{y.real(), 0.f}, prod.re);
    const Df64 ni = df_sub(Df64{y.imag(), 0.f}, prod.im);
    const Df64Complex q{df_div_safe(nr, den), df_div_safe(ni, den)};
    auto value = df_apply_conj_mul(prior, filter, q);
    if constexpr (SCALED)
        value = {scale_rn(value.real(), output_scale),
                 scale_rn(value.imag(), output_scale)};
    out[i] = value;
}

template <int SCALE, typename I, bool SCALED>
__global__ void alias_solve_fused_df64(
    const c10::complex<float> *__restrict__ fy,
    const c10::complex<float> *__restrict__ fx0,
    const c10::complex<float> *__restrict__ fb,
    const float2 *__restrict__ lam_df,
    c10::complex<float> *__restrict__ out,
    I total, I C, I H, I W, I KB, I KC,
    float inv_s2_hi, float inv_s2_lo, float output_scale) {
    static_assert(SCALE == 2 || SCALE == 3, "compile-time scale required");
    using namespace converse2d::math;
    using z = c10::complex<float>;
    constexpr I s = SCALE;
    const I i = I(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total)
        return;
    const I stored_w = W / 2 + 1;
    const I w = i % stored_w, h = (i / stored_w) % H;
    const I bc = i / (H * stored_w), c = bc % C;
    const I kc = (KB == 1 ? 0 : bc / C) * KC + (KC == 1 ? 0 : c);
    const I Hs = H * s, Ws = W * s, hr_w = Ws / 2 + 1;
    z x0v[s * s], fbv[s * s];
    Df64Complex sum{{0.f, 0.f}, {0.f, 0.f}};
    Df64 power_sum{0.f, 0.f};
#pragma unroll
    for (I di = 0; di < s; ++di) {
#pragma unroll
        for (I dj = 0; dj < s; ++dj) {
            const I hh = h + di * H, ww = w + dj * W;
            const z f = read_frequency<float, true>(fb, kc, hh, ww, Hs, Ws);
            const z p0 = read_frequency<float, true>(fx0, bc, hh, ww, Hs, Ws);
            fbv[di * s + dj] = f;
            x0v[di * s + dj] = p0;
            const Df64Complex prod = df_cmul_ff(f, p0);
            sum.re = df_add(sum.re, prod.re);
            sum.im = df_add(sum.im, prod.im);
            power_sum = df_add(power_sum, df_squared_norm_f(f));
        }
    }
    const Df64 inv_s2{inv_s2_hi, inv_s2_lo};
    const float2 lam2 = __ldg(&lam_df[c]);
    const Df64 den = df_add(df_mul(power_sum, inv_s2), Df64{lam2.x, lam2.y});
    const z fyi = fy[i];
    const Df64 nr = df_sub(Df64{fyi.real(), 0.f}, df_mul(sum.re, inv_s2));
    const Df64 ni = df_sub(Df64{fyi.imag(), 0.f}, df_mul(sum.im, inv_s2));
    const Df64Complex q{df_div_safe(nr, den), df_div_safe(ni, den)};
    const Df64Complex q_conj{q.re, df_neg(q.im)};
    const bool mirror_owner = w > 0 && 2 * w < W;
#pragma unroll
    for (I di = 0; di < s; ++di) {
#pragma unroll
        for (I dj = 0; dj < s; ++dj) {
            const I hh = h + di * H, ww = w + dj * W;
            z prior, filter;
            Df64Complex correction;
            I index;
            if (ww <= Ws / 2) {
                prior = x0v[di * s + dj];
                filter = fbv[di * s + dj];
                correction = q;
                index = (bc * Hs + hh) * hr_w + ww;
            } else if (mirror_owner) {
                prior = conjugate(x0v[di * s + dj]);
                filter = conjugate(fbv[di * s + dj]);
                correction = q_conj;
                index = (bc * Hs + (Hs - hh) % Hs) * hr_w + (Ws - ww);
            } else {
                continue;
            }
            z value = df_apply_conj_mul(prior, filter, correction);
            if constexpr (SCALED)
                value = {scale_rn(value.real(), output_scale),
                         scale_rn(value.imag(), output_scale)};
            out[index] = value;
        }
    }
}

template <int SCALE, typename I>
__global__ void alias_correction_df64(
    const c10::complex<float> *__restrict__ fy,
    const c10::complex<float> *__restrict__ fx0,
    const c10::complex<float> *__restrict__ fb,
    const float2 *__restrict__ lam_df,
    float4 *__restrict__ q_out,
    I total, I C, I H, I W, I dynamic_scale, I KB, I KC,
    float inv_s2_hi, float inv_s2_lo) {
    using namespace converse2d::math;
    const I s = SCALE ? SCALE : dynamic_scale;
    const I i = I(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total)
        return;
    const I stored_w = W / 2 + 1;
    const I w = i % stored_w, h = (i / stored_w) % H;
    const I bc = i / (H * stored_w), c = bc % C;
    const I kc = (KB == 1 ? 0 : bc / C) * KC + (KC == 1 ? 0 : c);
    Df64Complex sum{{0.f, 0.f}, {0.f, 0.f}};
    Df64 power_sum{0.f, 0.f};
    for (I di = 0; di < s; ++di) {
        for (I dj = 0; dj < s; ++dj) {
            const I hh = h + di * H, ww = w + dj * W;
            const auto filter =
                read_frequency<float, true>(fb, kc, hh, ww, H * s, W * s);
            const auto prior =
                read_frequency<float, true>(fx0, bc, hh, ww, H * s, W * s);
            const Df64Complex prod = df_cmul_ff(filter, prior);
            sum.re = df_add(sum.re, prod.re);
            sum.im = df_add(sum.im, prod.im);
            power_sum = df_add(power_sum, df_squared_norm_f(filter));
        }
    }
    const Df64 inv_s2{inv_s2_hi, inv_s2_lo};
    const float2 lam2 = __ldg(&lam_df[c]);
    const Df64 den = df_add(df_mul(power_sum, inv_s2), Df64{lam2.x, lam2.y});
    const auto fyi = fy[i];
    const Df64 nr = df_sub(Df64{fyi.real(), 0.f}, df_mul(sum.re, inv_s2));
    const Df64 ni = df_sub(Df64{fyi.imag(), 0.f}, df_mul(sum.im, inv_s2));
    q_out[i] = df_pack(Df64Complex{df_div_safe(nr, den), df_div_safe(ni, den)});
}

template <typename I>
__global__ void apply_correction_df64(
    const c10::complex<float> *__restrict__ fx0,
    const c10::complex<float> *__restrict__ fb,
    const float4 *__restrict__ q_df,
    c10::complex<float> *__restrict__ out,
    I total, I C, I H, I W, I s, I KB, I KC) {
    const I i = I(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total)
        return;
    const I Hs = H * s, Ws = W * s, stored_w = Ws / 2 + 1;
    const I w = i % stored_w, h = (i / stored_w) % Hs;
    const I bc = i / (Hs * stored_w), c = bc % C;
    const I kc = (KB == 1 ? 0 : bc / C) * KC + (KC == 1 ? 0 : c);
    const auto correction =
        read_frequency_df64<I>(q_df, bc, h % H, w % W, H, W);
    out[i] = df_apply_conj_mul(
        fx0[i], fb[(kc * Hs + h) * stored_w + w], correction);
}

template <int SCALE, typename I>
void launch_alias_fused_df64_dispatch(
    const at::Tensor &y, const at::Tensor &prior, const at::Tensor &kernel,
    const float2 *lam_df, at::Tensor &out, int64_t h, int64_t w,
    float inv_s2_hi, float inv_s2_lo, float output_scale, bool scaled,
    cudaStream_t stream) {
    using z = c10::complex<float>;
    constexpr int threads = 256;
    const I total = I(y.numel()), C = I(prior.size(1));
    const I KB = I(kernel.size(0)), KC = I(kernel.size(1));
    const auto blocks = (y.numel() + threads - 1) / threads;
    if (scaled) {
        alias_solve_fused_df64<SCALE, I, true><<<blocks, threads, 0, stream>>>(
            y.data_ptr<z>(), prior.data_ptr<z>(), kernel.data_ptr<z>(),
            lam_df, out.data_ptr<z>(), total, C, I(h), I(w), KB, KC,
            inv_s2_hi, inv_s2_lo, output_scale);
    } else {
        alias_solve_fused_df64<SCALE, I, false><<<blocks, threads, 0, stream>>>(
            y.data_ptr<z>(), prior.data_ptr<z>(), kernel.data_ptr<z>(),
            lam_df, out.data_ptr<z>(), total, C, I(h), I(w), KB, KC,
            inv_s2_hi, inv_s2_lo, output_scale);
    }
}

template <int SCALE, typename I>
void launch_scaled_df64(const at::Tensor &y, const at::Tensor &prior,
                        const at::Tensor &kernel, const float2 *lam_df,
                        at::Tensor &q_df, at::Tensor &out, int64_t h, int64_t w,
                        int64_t scale, float inv_s2_hi, float inv_s2_lo,
                        cudaStream_t stream) {
    using z = c10::complex<float>;
    constexpr int threads = 256;
    const I nq = I(y.numel()), n = I(prior.numel()), C = I(prior.size(1));
    const I H = I(h), W = I(w), s = I(scale);
    const I KB = I(kernel.size(0)), KC = I(kernel.size(1));
    auto *q_ptr = reinterpret_cast<float4 *>(q_df.data_ptr<float>());
    alias_correction_df64<SCALE, I>
        <<<(y.numel() + threads - 1) / threads, threads, 0, stream>>>(
            y.data_ptr<z>(), prior.data_ptr<z>(), kernel.data_ptr<z>(),
            lam_df, q_ptr, nq, C, H, W, s, KB, KC, inv_s2_hi, inv_s2_lo);
    apply_correction_df64<I>
        <<<(prior.numel() + threads - 1) / threads, threads, 0, stream>>>(
            prior.data_ptr<z>(), kernel.data_ptr<z>(), q_ptr,
            out.data_ptr<z>(), n, C, H, W, s, KB, KC);
}

void launch_compensated_spectral(const at::Tensor &y, const at::Tensor &prior,
                                 const at::Tensor &kernel,
                                 const at::Tensor &bias, at::Tensor &out,
                                 int64_t H, int64_t W, int64_t s,
                                 double output_scale, bool fused_sx,
                                 double eps, cudaStream_t stream) {
    using z = c10::complex<float>;
    constexpr int threads = 256;
    const int64_t n = prior.numel(), C = prior.size(1);
    auto bias_c = bias.resolve_neg().contiguous();
    auto lam_df_t = at::empty({C, 2}, bias_c.options().dtype(at::kFloat));
    auto *lam_df = reinterpret_cast<float2 *>(lam_df_t.data_ptr<float>());
    const float eps_hi = static_cast<float>(eps);
    const float eps_lo = static_cast<float>(eps - static_cast<double>(eps_hi));
    build_lambda_df64_kernel<<<(C + threads - 1) / threads, threads, 0, stream>>>(
        bias_c.const_data_ptr<float>(), eps_hi, eps_lo, lam_df, C);
    if (s == 1) {
        const float factor = static_cast<float>(output_scale);
        auto fn = output_scale != 0.0 ? correction_scale_one_df64<true>
                                      : correction_scale_one_df64<false>;
        fn<<<(n + threads - 1) / threads, threads, 0, stream>>>(
            y.data_ptr<z>(), prior.data_ptr<z>(), kernel.data_ptr<z>(),
            lam_df, out.data_ptr<z>(), n, n / (prior.size(0) * C), C,
            kernel.size(0), kernel.size(1), factor);
        return;
    }
    const double inv_s2_d = 1.0 / (static_cast<double>(s) * static_cast<double>(s));
    const float inv_s2_hi = static_cast<float>(inv_s2_d);
    const float inv_s2_lo =
        static_cast<float>(inv_s2_d - static_cast<double>(inv_s2_hi));
    const bool small =
        n <= INT_MAX - threads && H * s <= INT_MAX && W * s <= INT_MAX;
    if (fused_sx) {
        const float factor = static_cast<float>(output_scale);
        const bool scaled = output_scale != 0.0;
        if (s == 2) {
            if (small)
                launch_alias_fused_df64_dispatch<2, int>(
                    y, prior, kernel, lam_df, out, H, W, inv_s2_hi, inv_s2_lo,
                    factor, scaled, stream);
            else
                launch_alias_fused_df64_dispatch<2, int64_t>(
                    y, prior, kernel, lam_df, out, H, W, inv_s2_hi, inv_s2_lo,
                    factor, scaled, stream);
        } else {
            if (small)
                launch_alias_fused_df64_dispatch<3, int>(
                    y, prior, kernel, lam_df, out, H, W, inv_s2_hi, inv_s2_lo,
                    factor, scaled, stream);
            else
                launch_alias_fused_df64_dispatch<3, int64_t>(
                    y, prior, kernel, lam_df, out, H, W, inv_s2_hi, inv_s2_lo,
                    factor, scaled, stream);
        }
        return;
    }
    auto q_df = at::empty({y.size(0), y.size(1), y.size(2), y.size(3), 4},
                          bias_c.options().dtype(at::kFloat));
    if (s == 2) {
        if (small)
            launch_scaled_df64<2, int>(y, prior, kernel, lam_df, q_df, out,
                                       H, W, s, inv_s2_hi, inv_s2_lo, stream);
        else
            launch_scaled_df64<2, int64_t>(y, prior, kernel, lam_df, q_df, out,
                                           H, W, s, inv_s2_hi, inv_s2_lo, stream);
    } else if (s == 3) {
        if (small)
            launch_scaled_df64<3, int>(y, prior, kernel, lam_df, q_df, out,
                                       H, W, s, inv_s2_hi, inv_s2_lo, stream);
        else
            launch_scaled_df64<3, int64_t>(y, prior, kernel, lam_df, q_df, out,
                                           H, W, s, inv_s2_hi, inv_s2_lo, stream);
    } else {
        if (small)
            launch_scaled_df64<0, int>(y, prior, kernel, lam_df, q_df, out,
                                       H, W, s, inv_s2_hi, inv_s2_lo, stream);
        else
            launch_scaled_df64<0, int64_t>(y, prior, kernel, lam_df, q_df, out,
                                           H, W, s, inv_s2_hi, inv_s2_lo, stream);
    }
}

} // namespace converse2d::inference_detail

// --- Spectral dispatcher (formerly inference_dispatch.cu) ---
at::Tensor converse_spectral_cuda(const at::Tensor &fy, const at::Tensor &fx0,
                                  const at::Tensor &fb, const at::Tensor &invw,
                                  const at::Tensor &lambda, int64_t H,
                                  int64_t W, int64_t s, bool half,
                                  double output_scale, bool fuse_alias,
                                  bool compensated, double eps) {
    const bool fused_sx = fuse_alias && half && (s == 2 || s == 3);
    TORCH_CHECK(std::isfinite(output_scale) && output_scale >= 0.0,
                "output_scale must be finite and non-negative");
    TORCH_CHECK(output_scale == 0.0 || s == 1 || fused_sx,
                "output_scale requires s=1 or fused s in {2, 3}");
    TORCH_CHECK(!compensated || (half && lambda.scalar_type() == at::kFloat),
                "compensated spectral solve requires FP32 half-spectrum");
    // FFT output stride is not assumed: PyTorch may return transposed FFT
    // storage.
    auto y = fy.contiguous();
    auto prior = fy.is_same(fx0) ? y : fx0.contiguous();
    auto kernel = fb.contiguous();
    auto out = at::empty(prior.sizes(), prior.options());
    auto stream = c10::cuda::getCurrentCUDAStream(prior.get_device());
    if (compensated) {
        launch_compensated_spectral(y, prior, kernel, lambda, out, H, W, s,
                                    output_scale, fused_sx, eps, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return out;
    }
    auto denom = invw.defined() ? invw.contiguous() : at::Tensor();
    auto q = (s == 1 || fused_sx) ? at::Tensor() : at::empty(y.sizes(), y.options());
    if (s == 1)
        launch_inference_scale1(y, prior, kernel, denom, lambda, q, out, H, W,
                                s, half, output_scale, stream);
    else if (s == 2)
        launch_inference_scale2(y, prior, kernel, denom, lambda, q, out, H, W,
                                s, half, output_scale, fused_sx, stream);
    else if (s == 3)
        launch_inference_scale3(y, prior, kernel, denom, lambda, q, out, H, W,
                                s, half, output_scale, fused_sx, stream);
    else
        launch_inference_generic(y, prior, kernel, denom, lambda, q, out, H, W,
                                 s, half, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
