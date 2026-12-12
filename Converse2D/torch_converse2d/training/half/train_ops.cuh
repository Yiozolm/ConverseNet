#pragma once
#include <cuda_runtime.h>

namespace converse2d::half_training {

// --- Spatial padding & adjoint folding helpers (formerly pad_ops.cuh) ---
__device__ __forceinline__ int map_pad_coord(int s, int n0, int pad_mode) {
    if (s >= 0 && s < n0)
        return s;
    if (pad_mode == 0)
        return s < 0 ? (s + n0) : (s - n0);
    if (pad_mode == 1)
        return s < 0 ? 0 : (n0 - 1);
    return s < 0 ? (-s) : (2 * n0 - 2 - s);
}

__device__ __forceinline__ float load_padded_sample(
    const float *xp, unsigned r, unsigned c, unsigned H0, unsigned W0,
    unsigned pad, int pad_mode) {
    const int sr = static_cast<int>(r) - static_cast<int>(pad);
    const int sc = static_cast<int>(c) - static_cast<int>(pad);
    if (pad_mode == 3) {
        return (sr >= 0 && sr < static_cast<int>(H0) &&
                sc >= 0 && sc < static_cast<int>(W0))
                   ? xp[static_cast<unsigned>(sr) * W0 + static_cast<unsigned>(sc)]
                   : 0.f;
    }
    const int mr = map_pad_coord(sr, static_cast<int>(H0), pad_mode);
    const int mc = map_pad_coord(sc, static_cast<int>(W0), pad_mode);
    return xp[static_cast<unsigned>(mr) * W0 + static_cast<unsigned>(mc)];
}

__device__ __forceinline__ float fold_padded_grad(
    const float *real, unsigned r0, unsigned c0, unsigned H0, unsigned W0,
    unsigned W, unsigned pad, int pad_mode) {
    auto row_sum = [&](unsigned r_idx) -> float {
        const float *row_p = real + r_idx * W;
        float s = row_p[c0 + pad];
        if (pad_mode == 0) {
            if (c0 >= W0 - pad)
                s += row_p[c0 + pad - W0];
            if (c0 < pad)
                s += row_p[c0 + pad + W0];
        } else if (pad_mode == 1) {
            if (c0 == 0u) {
                for (unsigned p = 0; p < pad; ++p)
                    s += row_p[p];
            }
            if (c0 + 1u == W0) {
                for (unsigned p = 0; p < pad; ++p)
                    s += row_p[W0 + pad + p];
            }
        } else if (pad_mode == 2) {
            if (c0 >= 1u && c0 <= pad)
                s += row_p[pad - c0];
            if (c0 + 2u <= W0 && (W0 - 2u - c0) < pad)
                s += row_p[2u * W0 + pad - 2u - c0];
        }
        return s;
    };
    float acc = row_sum(r0 + pad);
    if (pad_mode == 0) {
        if (r0 >= H0 - pad)
            acc += row_sum(r0 + pad - H0);
        if (r0 < pad)
            acc += row_sum(r0 + pad + H0);
    } else if (pad_mode == 1) {
        if (r0 == 0u) {
            for (unsigned p = 0; p < pad; ++p)
                acc += row_sum(p);
        }
        if (r0 + 1u == H0) {
            for (unsigned p = 0; p < pad; ++p)
                acc += row_sum(H0 + pad + p);
        }
    } else if (pad_mode == 2) {
        if (r0 >= 1u && r0 <= pad)
            acc += row_sum(pad - r0);
        if (r0 + 2u <= H0 && (H0 - 2u - r0) < pad)
            acc += row_sum(2u * H0 + pad - 2u - r0);
    }
    return acc;
}

// --- Separable Chebyshev tap gradient accumulation (formerly tap_gradient.cuh) ---
template <int KH>
__device__ __forceinline__ void accumulate_tap_gradient_ptr(float2 *gt,
                                                           float2 t, float gr, float gi) {
    gt[0].x += gr;
    gt[0].y += gi;
    gt[1].x = fmaf(t.x, gr, gt[1].x);
    gt[1].y = fmaf(t.x, gi, gt[1].y);
    gt[2].x = fmaf(t.y, gr, gt[2].x);
    gt[2].y = fmaf(t.y, gi, gt[2].y);
    if constexpr (KH >= 5) {
        const float c2 = fmaf(2.0f * t.x, t.x, -1.0f), s2 = 2.0f * t.x * t.y;
        gt[3].x = fmaf(c2, gr, gt[3].x);
        gt[3].y = fmaf(c2, gi, gt[3].y);
        gt[4].x = fmaf(s2, gr, gt[4].x);
        gt[4].y = fmaf(s2, gi, gt[4].y);
        if constexpr (KH >= 7) {
            const float c3 = fmaf(2.0f * t.x, c2, -t.x), s3 = fmaf(2.0f * t.x, s2, -t.y);
            gt[5].x = fmaf(c3, gr, gt[5].x);
            gt[5].y = fmaf(c3, gi, gt[5].y);
            gt[6].x = fmaf(s3, gr, gt[6].x);
            gt[6].y = fmaf(s3, gi, gt[6].y);
        }
    }
}

template <int KH>
__device__ __forceinline__ void accumulate_tap_gradient(float2 (&gt)[KH],
                                                       float2 t, float gr, float gi) {
    accumulate_tap_gradient_ptr<KH>(static_cast<float2 *>(gt), t, gr, gi);
}

} // namespace converse2d::half_training
