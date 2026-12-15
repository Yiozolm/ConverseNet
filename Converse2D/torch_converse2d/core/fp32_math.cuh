#pragma once
#include <cstdint>

namespace converse2d {
constexpr int64_t kMaxGridY = 65535;
// Row pitch (complex elements) of COLUMN / ALIAS half spectra: W/2+1 rounded up to 8.
constexpr int64_t row_pitch(int64_t w) { return (w / 2 + 1 + 7) / 8 * 8; }
} // namespace converse2d

#ifdef __CUDACC__
#include <cuda_runtime.h>

namespace converse2d {

// Strict IEEE-754 error-free Knuth TwoSum accumulation in FP32.
// Avoids sm_120's 1/64-rate FP64 pipeline in training inner loops while
// preserving ~48-bit effective mantissa precision for scalar bias gradients.
__device__ __forceinline__ void two_sum_f32(float &hi, float &lo, float v) {
    const float s = __fadd_rn(hi, v);
    const float bb = __fsub_rn(s, hi);
    const float err = __fadd_rn(__fsub_rn(hi, __fsub_rn(s, bb)), __fsub_rn(v, bb));
    hi = s;
    lo = __fadd_rn(lo, err);
}

// Stage 1 of block-wide compensated FP32 TwoSum reduction: reduce within each
// warp (handling non-multiple-of-32 block sizes without partial-warp shuffle UB)
// and store warp partials into s_gd_warp[0..nwarps-1]. Caller must __syncthreads()
// before calling warp0_finalize_two_sum_f32.
template <unsigned THREADS>
__device__ __forceinline__ void warp_reduce_two_sum_f32(
    float gd_hi, float gd_lo, float2 *s_gd_warp, unsigned tid) {
    static_assert(THREADS >= 32u && THREADS <= 1024u, "block size must be in [32, 1024]");
    constexpr unsigned nwarps = (THREADS + 31u) / 32u;
    constexpr unsigned tail_lanes = THREADS & 31u;
    const unsigned lane = tid & 31u, warp = tid >> 5;
    const bool partial = (tail_lanes != 0u) && (warp == nwarps - 1u);
    const unsigned active_lanes = partial ? tail_lanes : 32u;
    const unsigned mask = partial ? ((1u << tail_lanes) - 1u) : 0xffffffffu;
#pragma unroll
    for (unsigned off = 16u; off > 0u; off >>= 1u) {
        const float ohi = __shfl_down_sync(mask, gd_hi, off);
        const float olo = __shfl_down_sync(mask, gd_lo, off);
        if (lane + off < active_lanes) {
            two_sum_f32(gd_hi, gd_lo, ohi);
            gd_lo = __fadd_rn(gd_lo, olo);
        }
    }
    if (lane == 0u)
        s_gd_warp[warp] = make_float2(gd_hi, gd_lo);
}

// Stage 2 of block-wide compensated FP32 TwoSum reduction: warp 0 folds warp
// partials and writes a single IEEE-754 double at tid == 0.
template <unsigned THREADS>
__device__ __forceinline__ void warp0_finalize_two_sum_f32(
    const float2 *s_gd_warp, unsigned tid, double *out_dst) {
    constexpr unsigned nwarps = (THREADS + 31u) / 32u;
    if (tid < 32u) {
        float whi = (tid < nwarps) ? s_gd_warp[tid].x : 0.f;
        float wlo = (tid < nwarps) ? s_gd_warp[tid].y : 0.f;
#pragma unroll
        for (unsigned off = 16u; off > 0u; off >>= 1u) {
            const float ohi = __shfl_down_sync(0xffffffffu, whi, off);
            const float olo = __shfl_down_sync(0xffffffffu, wlo, off);
            two_sum_f32(whi, wlo, ohi);
            wlo = __fadd_rn(wlo, olo);
        }
        if (tid == 0u)
            *out_dst = static_cast<double>(whi) + static_cast<double>(wlo);
    }
}

template <unsigned THREADS>
__device__ __forceinline__ void block_reduce_two_sum_f32(
    float gd_hi, float gd_lo, float2 *s_gd_warp, unsigned tid, double *out_dst) {
    warp_reduce_two_sum_f32<THREADS>(gd_hi, gd_lo, s_gd_warp, tid);
    __syncthreads();
    warp0_finalize_two_sum_f32<THREADS>(s_gd_warp, tid, out_dst);
}

} // namespace converse2d

namespace converse2d::taps_detail {

template <int S>
__device__ __forceinline__ float2 nearest_repeat_factor(float2 tw) {
    if constexpr (S == 2)
        return make_float2(1.0f + tw.x, tw.y);
    else {
        // On the unit circle, 1 + tw + tw^2 = tw * (1 + 2 Re(tw)).
        // This form also gives an exact zero at the third roots of unity.
        const float amplitude = 1.0f + 2.0f * tw.x;
        return make_float2(tw.x * amplitude, tw.y * amplitude);
    }
}

__device__ __forceinline__ float2 nearest_horizontal_factor(
        const float2 *uz, size_t v, bool mirrored) {
    float2 factor = __ldg(uz + v);
    if (mirrored)
        factor.y = -factor.y;
    return factor;
}

// Evaluates FB(u, v) = sum_a R[a, u] S_a(v) from separable tap tables stored
// as {S_c, A_1, D_1, ..., A_c, D_c} (c = KH / 2) and vertical twiddle
// t1 = exp(-2 pi i u / H) = (cos theta, -sin theta), using exact Chebyshev /
// double-angle recurrence for odd KH in {3, 5, 7}.
template <int KH>
__device__ __forceinline__ float2 eval_taps(const float2 *ctab, float2 t1) {
    float fr = ctab[0].x, fi = ctab[0].y;
    if constexpr (KH >= 3) {
        const float2 a1 = ctab[1], d1 = ctab[2];
        fr = fmaf(t1.y, d1.x, fmaf(t1.x, a1.x, fr));
        fi = fmaf(t1.y, d1.y, fmaf(t1.x, a1.y, fi));
    }
    if constexpr (KH >= 5) {
        const float c2 = fmaf(2.0f * t1.x, t1.x, -1.0f);
        const float s2 = 2.0f * t1.x * t1.y;
        const float2 a2 = ctab[3], d2 = ctab[4];
        fr = fmaf(s2, d2.x, fmaf(c2, a2.x, fr));
        fi = fmaf(s2, d2.y, fmaf(c2, a2.y, fi));
        if constexpr (KH >= 7) {
            const float c3 = fmaf(2.0f * t1.x, c2, -t1.x);
            const float s3 = fmaf(2.0f * t1.x, s2, -t1.y);
            const float2 a3 = ctab[5], d3 = ctab[6];
            fr = fmaf(s3, d3.x, fmaf(c3, a3.x, fr));
            fi = fmaf(s3, d3.y, fmaf(c3, a3.y, fi));
        }
    }
    return make_float2(fr, fi);
}

// Pure-FP32 two-component (double-float, ~48-bit mantissa) arithmetic for
// adaptive cancellation-triggered vertical tap evaluation (zero FP64 insns).
struct Df64 {
    float hi, lo;
};

__device__ __forceinline__ Df64 df_quick_two_sum(float a, float b) {
    const float s = __fadd_rn(a, b);
    return {s, __fsub_rn(b, __fsub_rn(s, a))};
}

__device__ __forceinline__ Df64 df_two_sum(float a, float b) {
    const float s = __fadd_rn(a, b);
    const float bb = __fsub_rn(s, a);
    return {s, __fadd_rn(__fsub_rn(a, __fsub_rn(s, bb)), __fsub_rn(b, bb))};
}

__device__ __forceinline__ Df64 df_add(Df64 a, Df64 b) {
    const Df64 s = df_two_sum(a.hi, b.hi);
    const Df64 t = df_two_sum(a.lo, b.lo);
    const Df64 r = df_quick_two_sum(s.hi, __fadd_rn(s.lo, t.hi));
    return df_quick_two_sum(r.hi, __fadd_rn(r.lo, t.lo));
}

__device__ __forceinline__ Df64 df_sub(Df64 a, Df64 b) {
    return df_add(a, {-b.hi, -b.lo});
}

__device__ __forceinline__ Df64 df_mul(Df64 a, Df64 b) {
    const float p = __fmul_rn(a.hi, b.hi);
    float e = __fmaf_rn(a.hi, b.hi, -p);
    e = __fmaf_rn(a.hi, b.lo, __fmaf_rn(a.lo, b.hi, e));
    return df_quick_two_sum(p, e);
}

__device__ __forceinline__ Df64 df_fma(Df64 a, Df64 b, Df64 c) {
    return df_add(c, df_mul(a, b));
}

// Refine to ~48-bit df64 whenever FP32 vertical evaluation cancels by >= 4 bits
// (max(|Re FB|, |Im FB|) + lam < M / 16), bounding worst-case |dFB|/(|FB|+lam)
// to O(u32 / (1/16)) while keeping normal frequencies on the pure FP32 path.
inline constexpr float kTapsCancelRatio = 0.0625f;

template <int KH>
__device__ __forceinline__ float taps_l1_bound(const float2 *ctab) {
    float m = fabsf(ctab[0].x) + fabsf(ctab[0].y);
#pragma unroll
    for (int k = 1; k < KH; ++k)
        m += fabsf(ctab[k].x) + fabsf(ctab[k].y);
    return m;
}

// Streams `tab_lo_col` directly from read-only global memory (zero SMEM/array
// register expansion). `ctab_hi` is already mirrored when `mirrored == true`;
// `tab_lo_col` stores the unmirrored Hermitian-half residuals.
template <int KH>
__device__ __forceinline__ float2 eval_taps_df64_stream(
    const float2 *ctab_hi, const float2 *tab_lo_col, bool mirrored,
    float2 t1_hi, float2 t1_lo) {
    float2 l0 = __ldg(&tab_lo_col[0]);
    if (mirrored) l0.y = -l0.y;
    Df64 fr{ctab_hi[0].x, l0.x};
    Df64 fi{ctab_hi[0].y, l0.y};
    if constexpr (KH >= 3) {
        const Df64 c1{t1_hi.x, t1_lo.x};
        const Df64 s1{t1_hi.y, t1_lo.y};
        float2 la = __ldg(&tab_lo_col[1]);
        float2 ld = __ldg(&tab_lo_col[2]);
        if (mirrored) { la.y = -la.y; ld.x = -ld.x; }
        fr = df_fma(s1, {ctab_hi[2].x, ld.x}, df_fma(c1, {ctab_hi[1].x, la.x}, fr));
        fi = df_fma(s1, {ctab_hi[2].y, ld.y}, df_fma(c1, {ctab_hi[1].y, la.y}, fi));
        if constexpr (KH >= 5) {
            const Df64 two_c1{__fmul_rn(2.0f, c1.hi), __fmul_rn(2.0f, c1.lo)};
            Df64 ck = df_sub(df_mul(two_c1, c1), {1.0f, 0.0f});
            Df64 sk = df_mul(two_c1, s1);
            la = __ldg(&tab_lo_col[3]);
            ld = __ldg(&tab_lo_col[4]);
            if (mirrored) { la.y = -la.y; ld.x = -ld.x; }
            fr = df_fma(sk, {ctab_hi[4].x, ld.x}, df_fma(ck, {ctab_hi[3].x, la.x}, fr));
            fi = df_fma(sk, {ctab_hi[4].y, ld.y}, df_fma(ck, {ctab_hi[3].y, la.y}, fi));
            if constexpr (KH >= 7) {
                ck = df_sub(df_mul(two_c1, ck), c1);
                sk = df_sub(df_mul(two_c1, sk), s1);
                la = __ldg(&tab_lo_col[5]);
                ld = __ldg(&tab_lo_col[6]);
                if (mirrored) { la.y = -la.y; ld.x = -ld.x; }
                fr = df_fma(sk, {ctab_hi[6].x, ld.x}, df_fma(ck, {ctab_hi[5].x, la.x}, fr));
                fi = df_fma(sk, {ctab_hi[6].y, ld.y}, df_fma(ck, {ctab_hi[5].y, la.y}, fi));
            }
        }
    }
    return make_float2(__fadd_rn(fr.hi, fr.lo), __fadd_rn(fi.hi, fi.lo));
}

// Device-side alias-group condition check (zero CPU-GPU sync, CUDA-Graph safe):
// sets *needs_df64 = 1 iff any alias group has a cancelled FP32 tap evaluation
// (max(|Re FB|, |Im FB|) < 0.25 * M) with den + sqrt(pw_mean) < M / 64,
// guaranteeing actual FP32 eval_taps error stays well below 1e-6 when 0.
inline constexpr float kTapsCheckRatio = 0.015625f; // 1 / 64

template <int SCALE, int KH>
__global__ void check_alias_taps_safe_kernel(
    const float2 *__restrict__ tab,
    const float2 *__restrict__ twid,
    const float *__restrict__ lam,
    int *__restrict__ needs_df64,
    int64_t total, int64_t out_channels, int64_t C,
    int64_t H, int64_t W) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total)
        return;
    const int64_t lr_w = W / 2 + 1;
    const int64_t w = i % lr_w;
    const int64_t rest = i / lr_w;
    const int64_t h = rest % H;
    const int64_t kbc = rest / H;
    const bool has_per_ch_lam = (lam != nullptr) && (out_channels == C);
    const float lam_c = has_per_ch_lam ? __ldg(&lam[kbc % out_channels]) : 0.0f;
    bool bad = has_per_ch_lam && !(isfinite(lam_c) && lam_c > 0.0f);
    const int64_t Ws = W * SCALE;
    const int64_t Ws_half = Ws / 2;
    const int64_t hr_w = Ws_half + 1;
    float pw_sum = 0.0f;
    float m_cancel = 0.0f;
#pragma unroll
    for (int dj = 0; dj < SCALE; ++dj) {
        const int64_t ww = w + dj * W;
        const bool mirrored = ww > Ws_half;
        const int64_t v_stored = mirrored ? (Ws - ww) : ww;
        const size_t col = static_cast<size_t>(kbc) * hr_w + v_stored;
        float2 ctab[KH];
        ctab[0] = __ldg(&tab[col * KH]);
        if (mirrored) ctab[0].y = -ctab[0].y;
#pragma unroll
        for (int k = 1; k <= KH / 2; ++k) {
            float2 ak = __ldg(&tab[col * KH + 2 * k - 1]);
            float2 dk = __ldg(&tab[col * KH + 2 * k]);
            if (mirrored) { ak.y = -ak.y; dk.x = -dk.x; }
            ctab[2 * k - 1] = ak;
            ctab[2 * k] = dk;
        }
        const float m = taps_l1_bound<KH>(ctab);
        if (!isfinite(m)) bad = true;
#pragma unroll
        for (int di = 0; di < SCALE; ++di) {
            const float2 tw = __ldg(&twid[h + di * H]);
            const float2 fb = eval_taps<KH>(ctab, tw);
            pw_sum = fmaf(fb.x, fb.x, fmaf(fb.y, fb.y, pw_sum));
            if (fmaxf(fabsf(fb.x), fabsf(fb.y)) < 0.25f * m)
                m_cancel = fmaxf(m_cancel, m);
        }
    }
    const float pw_mean = pw_sum * (1.0f / static_cast<float>(SCALE * SCALE));
    const float den = pw_mean + lam_c;
    if (bad || !isfinite(den) || (den + sqrtf(pw_mean) < kTapsCheckRatio * m_cancel)) {
        *needs_df64 = 1;
    }
}

inline void launch_check_alias_taps_safe(
    const float2 *tab, const float2 *twid, const float *lam, int *needs_df64,
    int64_t kb, int64_t out_channels, int64_t C, int64_t H, int64_t W,
    int64_t scale, int64_t kh, cudaStream_t stream) {
    const int64_t total = kb * out_channels * H * (W / 2 + 1);
    if (total <= 0) return;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    if (scale == 2) {
        if (kh == 3) check_alias_taps_safe_kernel<2, 3><<<blocks, 256, 0, stream>>>(tab, twid, lam, needs_df64, total, out_channels, C, H, W);
        else if (kh == 5) check_alias_taps_safe_kernel<2, 5><<<blocks, 256, 0, stream>>>(tab, twid, lam, needs_df64, total, out_channels, C, H, W);
        else if (kh == 7) check_alias_taps_safe_kernel<2, 7><<<blocks, 256, 0, stream>>>(tab, twid, lam, needs_df64, total, out_channels, C, H, W);
    } else if (scale == 3) {
        if (kh == 3) check_alias_taps_safe_kernel<3, 3><<<blocks, 256, 0, stream>>>(tab, twid, lam, needs_df64, total, out_channels, C, H, W);
        else if (kh == 5) check_alias_taps_safe_kernel<3, 5><<<blocks, 256, 0, stream>>>(tab, twid, lam, needs_df64, total, out_channels, C, H, W);
        else if (kh == 7) check_alias_taps_safe_kernel<3, 7><<<blocks, 256, 0, stream>>>(tab, twid, lam, needs_df64, total, out_channels, C, H, W);
    }
}

} // namespace converse2d::taps_detail
#endif
