#pragma once
#include "math.cuh"
#include "taps_eval.cuh"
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
        float output_scale) {
    using z = c10::complex<float>;
    constexpr I s = SCALE;
    const I i = I(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total)
        return;
    const I stored_w = W / 2 + 1;
    const I w = i % stored_w, h = (i / stored_w) % H;
    const I bc = i / (H * stored_w), c = bc % C;
    const I gplane = batch_kernels ? bc : c;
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
            const float2 fb = converse2d::taps_detail::eval_taps<KH>(ctab, tw);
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
                                       float output_scale) {
    alias_solve_taps_body<SCALE, KH, I, false>(fy, fx0, tab, twid, nullptr, lambda,
        out, total, C, H, W, batch_kernels, output_scale);
}

template <int SCALE, int KH, typename I>
__global__ void alias_nearest_solve_fused_taps(const c10::complex<float> *fy,
                                               const float2 *tab, const float2 *twid,
                                               const float2 *uz, const float *lambda,
                                               c10::complex<float> *out, I total, I C,
                                               I H, I W, bool batch_kernels,
                                               float output_scale) {
    alias_solve_taps_body<SCALE, KH, I, true>(fy, nullptr, tab, twid, uz, lambda,
        out, total, C, H, W, batch_kernels, output_scale);
}

template <int SCALE, int KH, typename I>
void launch_alias_fused_taps_typed(const at::Tensor &y, const at::Tensor &prior,
                                   const at::Tensor &tab, const at::Tensor &twid,
                                   const at::Tensor &uz,
                                   const at::Tensor &lambda, at::Tensor &out,
                                   int64_t h, int64_t w, bool batch_kernels,
                                   float output_scale, cudaStream_t stream) {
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
            batch_kernels, output_scale);
        return;
    }
    alias_solve_fused_taps<SCALE, KH, I><<<blocks, threads, 0, stream>>>(
        y.data_ptr<z>(), prior.data_ptr<z>(),
        static_cast<const float2 *>(tab.const_data_ptr()),
        static_cast<const float2 *>(twid.const_data_ptr()),
        lambda.const_data_ptr<float>(), out.data_ptr<z>(), total, C, I(h), I(w),
        batch_kernels, output_scale);
}
} // namespace converse2d::inference_detail
