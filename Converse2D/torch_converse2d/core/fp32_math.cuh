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

} // namespace converse2d::taps_detail
#endif
