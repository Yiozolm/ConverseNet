#pragma once
#include <cstdint>

namespace converse2d {
constexpr int64_t kMaxGridY = 65535;
// Row pitch (complex elements) of COLUMN / ALIAS half spectra: W/2+1 rounded up to 8.
constexpr int64_t row_pitch(int64_t w) { return (w / 2 + 1 + 7) / 8 * 8; }
} // namespace converse2d

#ifdef __CUDACC__
#include "compensated_math.cuh"
#include <cuda_runtime.h>

namespace converse2d {

// Strict IEEE-754 error-free Knuth TwoSum accumulation in FP32.
// Avoids sm_120's 1/64-rate FP64 pipeline in training inner loops while
// preserving ~48-bit effective mantissa precision for scalar bias gradients.
__device__ __forceinline__ void two_sum_f32(float &hi, float &lo, float v) {
    const math::Df64 r = math::df_two_sum(hi, v);
    hi = r.hi;
    lo = __fadd_rn(lo, r.lo);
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

__device__ __forceinline__ float2 quad_rotate_twiddle(float2 t0, unsigned q) {
    if (q == 0u)
        return t0;
    if (q == 1u)
        return make_float2(t0.y, -t0.x);
    if (q == 2u)
        return make_float2(-t0.x, -t0.y);
    return make_float2(-t0.y, t0.x);
}

// Quarter-turn Chebyshev even/odd harmonic butterfly (S5): evaluates FB at
// t^{(0)} = (c1, s1), t^{(1)} = (s1, -c1), t^{(2)} = (-c1, -s1), t^{(3)} = (-s1, c1)
// simultaneously by sharing (c2, s2), (c3, s3), even sums E_{0,1}, and odd sums O_{0,1}.
template <int KH>
__device__ __forceinline__ void eval_taps_quad(
    const float2 *ctab, float2 t0,
    float2 &fb0, float2 &fb1, float2 &fb2, float2 &fb3) {
    static_assert(KH >= 5, "quarter-turn harmonic butterfly requires KH >= 5");
    float2 e0 = ctab[0], e1 = ctab[0];
    const float2 a1 = ctab[1], d1 = ctab[2];
    float o0r = fmaf(t0.y, d1.x, t0.x * a1.x);
    float o0i = fmaf(t0.y, d1.y, t0.x * a1.y);
    float o1r = fmaf(-t0.x, d1.x, t0.y * a1.x);
    float o1i = fmaf(-t0.x, d1.y, t0.y * a1.y);
    const float two_cx = 2.0f * t0.x;
    const float c2 = fmaf(two_cx, t0.x, -1.0f);
    const float s2 = two_cx * t0.y;
    const float2 a2 = ctab[3], d2 = ctab[4];
    const float t2r = fmaf(s2, d2.x, c2 * a2.x);
    const float t2i = fmaf(s2, d2.y, c2 * a2.y);
    e0 = make_float2(e0.x + t2r, e0.y + t2i);
    e1 = make_float2(e1.x - t2r, e1.y - t2i);
    if constexpr (KH >= 7) {
        const float c3 = fmaf(two_cx, c2, -t0.x);
        const float s3 = fmaf(two_cx, s2, -t0.y);
        const float2 a3 = ctab[5], d3 = ctab[6];
        o0r = fmaf(s3, d3.x, fmaf(c3, a3.x, o0r));
        o0i = fmaf(s3, d3.y, fmaf(c3, a3.y, o0i));
        o1r = fmaf(c3, d3.x, fmaf(-s3, a3.x, o1r));
        o1i = fmaf(c3, d3.y, fmaf(-s3, a3.y, o1i));
    }
    fb0 = make_float2(e0.x + o0r, e0.y + o0i);
    fb1 = make_float2(e1.x + o1r, e1.y + o1i);
    fb2 = make_float2(e0.x - o0r, e0.y - o0i);
    fb3 = make_float2(e1.x - o1r, e1.y - o1i);
}

// Unified pure-FP32 double-float (~48-bit mantissa) primitives from core/compensated_math.cuh.
using math::Df64;
using math::df_quick_two_sum;
using math::df_two_sum;
using math::df_add;
using math::df_sub;
using math::df_mul;
using math::df_fma;

// L1 upper bound on separable vertical tap coefficients (used by check_alias_taps_safe_kernel).
template <int KH>
__device__ __forceinline__ float taps_l1_bound(const float2 *ctab) {
    float m = fabsf(ctab[0].x) + fabsf(ctab[0].y);
#pragma unroll
    for (int k = 1; k < KH; ++k)
        m += fabsf(ctab[k].x) + fabsf(ctab[k].y);
    return m;
}

// Device-side alias-group condition check (zero CPU-GPU sync, CUDA-Graph safe):
// atomically sets *needs_df64 = 1 iff any alias group has a non-finite tap bound, lam, or
// denominator, or den + sqrt(pw_mean) < M_max / 64 (the prior M/4 guard is
// strictly redundant for S <= 16 in exact arithmetic and yields FN = 0 in
// IEEE-754 binary32 RNE, with conservative-only FP for M_max <= 0x1.bb67aep-73).
inline constexpr float kTapsCheckRatio = 0.015625f; // 1 / 64

// Defined in core/fp32_math.cu so the 6 kernel specializations are emitted once.
void launch_check_alias_taps_safe(
    const float2 *tab, const float2 *twid, const float *lam, int *needs_df64,
    int64_t kb, int64_t out_channels, int64_t C, int64_t H, int64_t W,
    int64_t scale, int64_t kh, cudaStream_t stream);

} // namespace converse2d::taps_detail
#endif
