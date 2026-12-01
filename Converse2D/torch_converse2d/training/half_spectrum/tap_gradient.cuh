#pragma once
#include <cuda_runtime.h>

namespace converse2d::half_training {

template <int KH>
__device__ __forceinline__ void accumulate_tap_gradient(float2 (&gt)[KH],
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

} // namespace converse2d::half_training
