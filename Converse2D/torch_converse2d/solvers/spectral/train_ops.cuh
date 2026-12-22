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

// Transpose quarter-turn Chebyshev butterfly (S5): folds 4 quadrant tap gradients
// g0..g3 at t^{(0)}=(c1,s1), t^{(1)}=(s1,-c1), t^{(2)}=(-c1,-s1), t^{(3)}=(-s1,c1)
// in one shared harmonic evaluation (40 ops vs 80 ops for KH = 7).
template <int KH>
__device__ __forceinline__ void accumulate_tap_gradient_quad_ptr(
    float2 *gt, float2 t0, float2 g0, float2 g1, float2 g2, float2 g3) {
    static_assert(KH >= 7, "transpose quarter-turn butterfly requires KH >= 7");
    const float2 p0 = make_float2(g0.x + g2.x, g0.y + g2.y);
    const float2 p1 = make_float2(g1.x + g3.x, g1.y + g3.y);
    const float2 d0 = make_float2(g0.x - g2.x, g0.y - g2.y);
    const float2 d1 = make_float2(g1.x - g3.x, g1.y - g3.y);
    gt[0].x += p0.x + p1.x;
    gt[0].y += p0.y + p1.y;
    gt[1].x = fmaf(t0.y, d1.x, fmaf(t0.x, d0.x, gt[1].x));
    gt[1].y = fmaf(t0.y, d1.y, fmaf(t0.x, d0.y, gt[1].y));
    gt[2].x = fmaf(-t0.x, d1.x, fmaf(t0.y, d0.x, gt[2].x));
    gt[2].y = fmaf(-t0.x, d1.y, fmaf(t0.y, d0.y, gt[2].y));
    const float two_cx = 2.0f * t0.x;
    const float c2 = fmaf(two_cx, t0.x, -1.0f);
    const float s2 = two_cx * t0.y;
    const float2 te = make_float2(p0.x - p1.x, p0.y - p1.y);
    gt[3].x = fmaf(c2, te.x, gt[3].x);
    gt[3].y = fmaf(c2, te.y, gt[3].y);
    gt[4].x = fmaf(s2, te.x, gt[4].x);
    gt[4].y = fmaf(s2, te.y, gt[4].y);
    const float c3 = fmaf(two_cx, c2, -t0.x);
    const float s3 = fmaf(two_cx, s2, -t0.y);
    gt[5].x = fmaf(-s3, d1.x, fmaf(c3, d0.x, gt[5].x));
    gt[5].y = fmaf(-s3, d1.y, fmaf(c3, d0.y, gt[5].y));
    gt[6].x = fmaf(c3, d1.x, fmaf(s3, d0.x, gt[6].x));
    gt[6].y = fmaf(c3, d1.y, fmaf(s3, d0.y, gt[6].y));
}

template <int KH>
__device__ __forceinline__ void accumulate_tap_gradient_quad(
    float2 (&gt)[KH], float2 t0, float2 g0, float2 g1, float2 g2, float2 g3) {
    accumulate_tap_gradient_quad_ptr<KH>(static_cast<float2 *>(gt), t0, g0, g1, g2, g3);
}

// --- S2: Sterbenz-stabilized closed-form s=1 shared-prior (X0 = Y) backward ---
// Evaluates Re(conj(K) * (1 - K)) = kx * (1 - kx) - ky^2 without intermediate
// |K|^2 rounding cancellation near K -> 1 + 0i, and eliminates cross-terms in
// (gd, gk) via M' = (mult / D) * conj(g_tilde) * y.
__device__ __forceinline__ float s1_shared_cre(float kx, float ky) {
    return __fmaf_rn(kx, __fsub_rn(1.0f, kx), -__fmul_rn(ky, ky));
}

__device__ __forceinline__ double s1_shared_cre(double kx, double ky) {
    return __fma_rn(kx, __dsub_rn(1.0, kx), -__dmul_rn(ky, ky));
}

__device__ __forceinline__ float2 s1_shared_vjp_full_f32(
    float kx, float ky, float lam, float inv_d, float gx, float gy) {
    const float br = __fmul_rn(__fadd_rn(lam, kx), inv_d);
    const float bi = __fmul_rn(ky, inv_d);
    return make_float2(__fmaf_rn(br, gx, -__fmul_rn(bi, gy)),
                       __fmaf_rn(br, gy, __fmul_rn(bi, gx)));
}

__device__ __forceinline__ float2 s1_shared_vjp_res_f32(
    float c_re, float ky, float inv_d, float gx, float gy) {
    const float ar = __fmul_rn(c_re, inv_d);
    const float ai = __fmul_rn(ky, inv_d);
    return make_float2(__fmaf_rn(ar, gx, -__fmul_rn(ai, gy)),
                       __fmaf_rn(ar, gy, __fmul_rn(ai, gx)));
}

__device__ __forceinline__ void s1_shared_param_grads(
    float kx, float ky, float c_re, float inv_d,
    float mpr, float mpi, bool want_k,
    float &gd, float &gkr, float &gki) {
    gd = -__fmul_rn(__fmaf_rn(c_re, mpr, __fmul_rn(ky, mpi)), inv_d);
    if (want_k) {
        const float two_gd = __fadd_rn(gd, gd);
        const float one_m_2kx = __fmaf_rn(-2.0f, kx, 1.0f);
        gkr = __fmaf_rn(two_gd, kx, __fmul_rn(one_m_2kx, mpr));
        gki = __fmaf_rn(two_gd, ky, __fmaf_rn(-2.0f * ky, mpr, mpi));
    }
}

__device__ __forceinline__ void s1_shared_param_grads(
    double kx, double ky, double c_re, double inv_d,
    double mpr, double mpi, bool want_k,
    double &gd, double &gkr, double &gki) {
    gd = -__dmul_rn(__fma_rn(c_re, mpr, __dmul_rn(ky, mpi)), inv_d);
    if (want_k) {
        const double two_gd = __dadd_rn(gd, gd);
        const double one_m_2kx = __fma_rn(-2.0, kx, 1.0);
        gkr = __fma_rn(two_gd, kx, __dmul_rn(one_m_2kx, mpr));
        gki = __fma_rn(two_gd, ky, __fma_rn(-2.0 * ky, mpr, mpi));
    }
}

} // namespace converse2d::half_training
