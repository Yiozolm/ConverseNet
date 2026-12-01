#pragma once
#include <cstdint>

namespace converse2d {
constexpr int64_t kMaxGridY = 65535;
// Row pitch (complex elements) of COLUMN / ALIAS half spectra: W/2+1 rounded up to 8.
constexpr int64_t row_pitch(int64_t w) { return (w / 2 + 1 + 7) / 8 * 8; }
} // namespace converse2d

#ifdef __CUDACC__
#include <cuda_runtime.h>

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
