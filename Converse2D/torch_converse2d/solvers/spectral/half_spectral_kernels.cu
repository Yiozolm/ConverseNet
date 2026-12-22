#include "half_training.h"
#include "train_ops.cuh"
#include "../../math/fp32_math.cuh"
#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/complex.h>
#include <climits>

namespace converse2d::half_training {
namespace {

template <class T> using Z = c10::complex<T>;

template <class T> __device__ __forceinline__ Z<T> cj(Z<T> z) {
    return Z<T>(z.real(), -z.imag());
}

template <class T> __device__ __forceinline__ T norm2(Z<T> z);
template <> __device__ __forceinline__ float norm2(Z<float> z) {
    return __fadd_rn(__fmul_rn(z.real(), z.real()), __fmul_rn(z.imag(), z.imag()));
}
template <> __device__ __forceinline__ double norm2(Z<double> z) {
    return __dadd_rn(__dmul_rn(z.real(), z.real()), __dmul_rn(z.imag(), z.imag()));
}

template <class T, class Idx>
__device__ __forceinline__ Z<T> read_half(const Z<T> *p, Idx bc, Idx h, Idx w,
                                          Idx H, Idx W) {
    const bool mirror = w > W / 2;
    if (mirror) {
        h = (H - h) % H;
        w = W - w;
    }
    const Z<T> z = p[(bc * H + h) * (W / 2 + 1) + w];
    return mirror ? cj(z) : z;
}

template <class Idx>
__device__ __forceinline__ Idx filter_channel(Idx bc, Idx C, Idx KB, Idx KC) {
    return (KB == 1 ? 0 : bc / C) * KC + (KC == 1 ? 0 : bc % C);
}

// ============================================================================
// 1. Scale = 1: Plane-looping forward & recomputed-Q backward (zero Q saved!)
// ============================================================================
template <class T>
__global__ void half_s1_forward_planes_kernel(
    const Z<T> *__restrict__ y, const Z<T> *__restrict__ p,
    const Z<T> *__restrict__ k, const T *__restrict__ l,
    Z<T> *__restrict__ out, T *__restrict__ d,
    int HW, int C, int B, int KB, int KC) {
    const int offset = blockIdx.x * blockDim.x + threadIdx.x;
    if (offset >= HW)
        return;
    const int row = blockIdx.y, kb = row / C, c = row - kb * C;
    const Z<T> filt = k[(int64_t(kb) * KC + (KC == 1 ? 0 : c)) * HW + offset];
    const T denom = norm2(filt) + l[c];
    d[int64_t(row) * HW + offset] = denom;
    const int first = (KB == 1) ? 0 : kb;
    const int last = (KB == 1) ? B : (kb + 1);
    for (int b = first; b < last; ++b) {
        const int64_t i = (int64_t(b) * C + c) * HW + offset;
        const Z<T> pr = p[i];
        const Z<T> q = (y[i] - filt * pr) / denom;
        out[i] = pr + cj(filt) * q;
    }
}

template <class T>
__global__ void half_s1_backward_planes_kernel(
    const Z<T> *__restrict__ g, const Z<T> *__restrict__ y,
    const Z<T> *__restrict__ p, const Z<T> *__restrict__ k,
    const T *__restrict__ d, Z<T> *__restrict__ gy, Z<T> *__restrict__ gp,
    Z<T> *__restrict__ gk_row, double *__restrict__ gd_row,
    int HW, int C, int B, int KB, int KC, bool shared) {
    const int offset = blockIdx.x * blockDim.x + threadIdx.x;
    if (offset >= HW)
        return;
    const int row = blockIdx.y, kb = row / C, c = row - kb * C;
    const Z<T> filt = k[(int64_t(kb) * KC + (KC == 1 ? 0 : c)) * HW + offset];
    const T denom = d[int64_t(row) * HW + offset];
    const int first = (KB == 1) ? 0 : kb;
    const int last = (KB == 1) ? B : (kb + 1);

    Z<T> gk_acc(0, 0);
    double gd_acc = 0.0;
    if (shared && !gy) {
        const T inv_d = T(1) / denom;
        const T c_re = s1_shared_cre(filt.real(), filt.imag());
        const T ar = c_re * inv_d, ai = filt.imag() * inv_d;
        double m_re = 0.0, m_im = 0.0;
        for (int b = first; b < last; ++b) {
            const int64_t i = (int64_t(b) * C + c) * HW + offset;
            const Z<T> grad = g[i];
            if (gp) {
                gp[i] = Z<T>(grad.real() + (ar * grad.real() - ai * grad.imag()),
                             grad.imag() + (ar * grad.imag() + ai * grad.real()));
            }
            if (gk_row || gd_row) {
                const Z<T> yv = y[i];
                m_re += static_cast<double>(grad.real()) * static_cast<double>(yv.real()) +
                        static_cast<double>(grad.imag()) * static_cast<double>(yv.imag());
                m_im += static_cast<double>(grad.real()) * static_cast<double>(yv.imag()) -
                        static_cast<double>(grad.imag()) * static_cast<double>(yv.real());
            }
        }
        if (gk_row || gd_row) {
            T gd_val = T(0), gkr = T(0), gki = T(0);
            s1_shared_param_grads(filt.real(), filt.imag(), c_re, inv_d,
                                  static_cast<T>(m_re) * inv_d,
                                  static_cast<T>(m_im) * inv_d,
                                  gk_row != nullptr, gd_val, gkr, gki);
            gd_acc = static_cast<double>(gd_val);
            gk_acc = Z<T>(gkr, gki);
        }
    } else {
        for (int b = first; b < last; ++b) {
            const int64_t i = (int64_t(b) * C + c) * HW + offset;
            const Z<T> grad = g[i];
            const Z<T> r = (filt * grad) / denom;
            if (gy)
                gy[i] = r;
            if (gp) {
                const Z<T> gp_val = grad - cj(filt) * r;
                gp[i] = shared ? (r + gp_val) : gp_val;
            }
            if (gk_row || gd_row) {
                const Z<T> pr = p[i];
                const Z<T> q = (y[i] - filt * pr) / denom;
                const T gd_val = -(cj(r) * q).real();
                gd_acc += static_cast<double>(gd_val);
                if (gk_row)
                    gk_acc += cj(grad) * q - cj(pr) * r + filt * (T(2) * gd_val);
            }
        }
    }
    if (gk_row)
        gk_row[int64_t(row) * HW + offset] = gk_acc;
    if (gd_row)
        gd_row[int64_t(row) * HW + offset] = gd_acc;
}

// ============================================================================
// 2. Scale = 2: 4-Alias Register-Fused Half-Spectrum Forward & Backward
// ============================================================================
template <class T>
__global__ void half_s2_forward_kernel(
    const Z<T> *__restrict__ y, const Z<T> *__restrict__ p,
    const Z<T> *__restrict__ k, const T *__restrict__ l,
    Z<T> *__restrict__ out, Z<T> *__restrict__ q, T *__restrict__ d,
    int32_t n, int32_t C, int32_t H, int32_t W, int32_t KB, int32_t KC) {
    const int32_t i = int32_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const int32_t sw = W / 2 + 1, w = i % sw, h = (i / sw) % H, bc = i / (H * sw);
    const int32_t hs = 2 * H, ws = 2 * W, stored = W + 1;
    const int32_t kc_idx = filter_channel(bc, C, KB, KC);
    Z<T> filters[4], priors[4];
    int32_t offsets[4];
    bool mirrors[4];
    Z<T> prediction(0, 0);
    T power = 0;
#pragma unroll
    for (int32_t a = 0; a < 2; ++a) {
#pragma unroll
        for (int32_t b = 0; b < 2; ++b) {
            const int32_t j = 2 * a + b;
            int32_t hh = h + a * H, ww = w + b * W;
            mirrors[j] = ww > W;
            if (mirrors[j]) {
                hh = (hs - hh) % hs;
                ww = ws - ww;
            }
            offsets[j] = hh * stored + ww;
            filters[j] = k[int64_t(kc_idx) * hs * stored + offsets[j]];
            priors[j] = p[int64_t(bc) * hs * stored + offsets[j]];
            const Z<T> fk = mirrors[j] ? cj(filters[j]) : filters[j];
            const Z<T> pr = mirrors[j] ? cj(priors[j]) : priors[j];
            prediction += fk * pr;
            power += norm2(fk);
        }
    }
    const T denom = power / T(4) + l[bc % C];
    const Z<T> corr = (y[i] - prediction / T(4)) / denom;
    d[i] = denom;
    q[i] = corr;
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
        if (2 * w == W && mirrors[j])
            continue;
        const Z<T> val = mirrors[j] ? cj(corr) : corr;
        out[int64_t(bc) * hs * stored + offsets[j]] =
            priors[j] + cj(filters[j]) * val;
    }
}

template <class T>
__global__ void half_s2_backward_kernel(
    const Z<T> *__restrict__ g, const Z<T> *__restrict__ p,
    const Z<T> *__restrict__ k, const Z<T> *__restrict__ q,
    const T *__restrict__ d, Z<T> *__restrict__ r, T *__restrict__ gd,
    double *__restrict__ gd64, Z<T> *__restrict__ gp, Z<T> *__restrict__ gk,
    int32_t n, int32_t C, int32_t H, int32_t W, int32_t KB, int32_t KC) {
    const int32_t i = int32_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const int32_t sw = W / 2 + 1, w = i % sw, h = (i / sw) % H, bc = i / (H * sw);
    const int32_t hs = 2 * H, ws = 2 * W, stored = W + 1;
    const int32_t kc_idx = filter_channel(bc, C, KB, KC);
    const bool nyquist = (2 * w == W);
    Z<T> filters[4], grads[4];
    int32_t offsets[4];
    bool mirrors[4];
#pragma unroll
    for (int32_t a = 0; a < 2; ++a) {
#pragma unroll
        for (int32_t b = 0; b < 2; ++b) {
            const int32_t j = 2 * a + b;
            int32_t hh = h + a * H, ww = w + b * W;
            mirrors[j] = ww > W;
            if (mirrors[j]) {
                hh = (hs - hh) % hs;
                ww = ws - ww;
            }
            offsets[j] = hh * stored + ww;
            filters[j] = k[int64_t(kc_idx) * hs * stored + offsets[j]];
            grads[j] = g[int64_t(bc) * hs * stored + offsets[j]];
        }
    }
    Z<T> sum(0, 0);
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
        if ((w == 0 || nyquist) && mirrors[j])
            continue;
        const Z<T> fg = filters[j] * grads[j];
        sum += mirrors[j] ? cj(fg) : fg;
    }
    const Z<T> val = sum / d[i];
    const Z<T> corr = q[i];
    const T denom_grad = -(cj(val) * corr).real();
    if (r)
        r[i] = val;
    if (gd)
        gd[i] = denom_grad;
    if (gd64)
        gd64[i] = static_cast<double>(denom_grad);
    if (!(gp || gk))
        return;
    Z<T> neighbor(0, 0);
    T neighbor_power = 0;
    if (nyquist) {
        Z<T> other_sum(0, 0);
#pragma unroll
        for (int32_t a = 0; a < 2; ++a) {
            const int32_t j = 2 * a + 1;
            other_sum += filters[j] * grads[j];
        }
        const int32_t other = (bc * H + (H - h) % H) * sw + w;
        neighbor = other_sum / d[other];
        neighbor_power = -(cj(neighbor) * q[other]).real();
    }
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
        if (nyquist && mirrors[j])
            continue;
        Z<T> alias_val = mirrors[j] ? cj(val) : val;
        T alias_pow = denom_grad;
        if (nyquist) {
            alias_val += cj(neighbor);
            alias_pow += neighbor_power;
        }
        alias_val /= T(4);
        alias_pow /= T(4);
        const int64_t idx = int64_t(bc) * hs * stored + offsets[j];
        if (gp)
            gp[idx] = grads[j] - cj(filters[j]) * alias_val;
        if (gk) {
            const Z<T> c_val = mirrors[j] ? cj(corr) : corr;
            gk[idx] = cj(grads[j]) * c_val - cj(p[idx]) * alias_val +
                      filters[j] * (T(2) * alias_pow);
        }
    }
}

// ============================================================================
// 3. Scale = 3: 9-Alias Register-Fused Half-Spectrum Forward & Backward
// ============================================================================
template <class T>
__global__ void half_s3_forward_kernel(
    const Z<T> *__restrict__ y, const Z<T> *__restrict__ p,
    const Z<T> *__restrict__ k, const T *__restrict__ l,
    Z<T> *__restrict__ out, Z<T> *__restrict__ q, T *__restrict__ d,
    int32_t n, int32_t C, int32_t H, int32_t W, int32_t KB, int32_t KC) {
    const int32_t i = int32_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const int32_t sw = W / 2 + 1, w = i % sw, h = (i / sw) % H, bc = i / (H * sw);
    const int32_t hs = 3 * H, ws = 3 * W, stored = ws / 2 + 1;
    const int32_t kc_idx = filter_channel(bc, C, KB, KC);
    const bool boundary = (w == 0 || 2 * w == W);
    Z<T> filters[9], priors[9];
    int32_t offsets[9];
    bool mirrors[9];
    Z<T> prediction(0, 0);
    T power = 0;
#pragma unroll
    for (int32_t a = 0; a < 3; ++a) {
#pragma unroll
        for (int32_t b = 0; b < 3; ++b) {
            const int32_t j = 3 * a + b;
            int32_t hh = h + a * H, ww = w + b * W;
            mirrors[j] = ww > ws / 2;
            if (mirrors[j]) {
                hh = (hs - hh) % hs;
                ww = ws - ww;
            }
            offsets[j] = hh * stored + ww;
            filters[j] = k[int64_t(kc_idx) * hs * stored + offsets[j]];
            priors[j] = p[int64_t(bc) * hs * stored + offsets[j]];
            const Z<T> fk = mirrors[j] ? cj(filters[j]) : filters[j];
            const Z<T> pr = mirrors[j] ? cj(priors[j]) : priors[j];
            prediction += fk * pr;
            power += norm2(fk);
        }
    }
    const T denom = power / T(9) + l[bc % C];
    const Z<T> corr = (y[i] - prediction / T(9)) / denom;
    d[i] = denom;
    q[i] = corr;
#pragma unroll
    for (int32_t j = 0; j < 9; ++j) {
        if (boundary && mirrors[j])
            continue;
        out[int64_t(bc) * hs * stored + offsets[j]] =
            priors[j] + cj(filters[j]) * (mirrors[j] ? cj(corr) : corr);
    }
}

template <class T>
__global__ void half_s3_backward_kernel(
    const Z<T> *__restrict__ g, const Z<T> *__restrict__ p,
    const Z<T> *__restrict__ k, const Z<T> *__restrict__ q,
    const T *__restrict__ d, Z<T> *__restrict__ r, T *__restrict__ gd,
    double *__restrict__ gd64, Z<T> *__restrict__ gp, Z<T> *__restrict__ gk,
    int32_t n, int32_t C, int32_t H, int32_t W, int32_t KB, int32_t KC) {
    const int32_t i = int32_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const int32_t sw = W / 2 + 1, w = i % sw, h = (i / sw) % H, bc = i / (H * sw);
    const int32_t hs = 3 * H, ws = 3 * W, stored = ws / 2 + 1;
    const int32_t kc_idx = filter_channel(bc, C, KB, KC);
    const bool boundary = (w == 0 || 2 * w == W);
    Z<T> filters[9], grads[9];
    int32_t offsets[9];
    bool mirrors[9];
#pragma unroll
    for (int32_t a = 0; a < 3; ++a) {
#pragma unroll
        for (int32_t b = 0; b < 3; ++b) {
            const int32_t j = 3 * a + b;
            int32_t hh = h + a * H, ww = w + b * W;
            mirrors[j] = ww > ws / 2;
            if (mirrors[j]) {
                hh = (hs - hh) % hs;
                ww = ws - ww;
            }
            offsets[j] = hh * stored + ww;
            filters[j] = k[int64_t(kc_idx) * hs * stored + offsets[j]];
            grads[j] = g[int64_t(bc) * hs * stored + offsets[j]];
        }
    }
    Z<T> sum(0, 0);
#pragma unroll
    for (int32_t j = 0; j < 9; ++j) {
        if (boundary && mirrors[j])
            continue;
        const Z<T> fg = filters[j] * grads[j];
        sum += mirrors[j] ? cj(fg) : fg;
    }
    const Z<T> val = sum / d[i];
    const Z<T> corr = q[i];
    const T denom_grad = -(cj(val) * corr).real();
    if (r)
        r[i] = val;
    if (gd)
        gd[i] = denom_grad;
    if (gd64)
        gd64[i] = static_cast<double>(denom_grad);
    if (!(gp || gk))
        return;
    Z<T> neighbor(0, 0);
    T neighbor_power = 0;
    if (boundary) {
        const int32_t other_h = (H - h) % H;
        if (other_h == h) {
            neighbor = val;
            neighbor_power = denom_grad;
        } else {
            Z<T> other_sum(0, 0);
#pragma unroll
            for (int32_t a = 0; a < 3; ++a) {
#pragma unroll
                for (int32_t b = 0; b < 3; ++b) {
                    const int32_t hh = other_h + a * H, ww = w + b * W;
                    if (ww <= ws / 2) {
                        other_sum += k[(int64_t(kc_idx) * hs + hh) * stored + ww] *
                                     g[(int64_t(bc) * hs + hh) * stored + ww];
                    }
                }
            }
            const int32_t other = (bc * H + other_h) * sw + w;
            neighbor = other_sum / d[other];
            neighbor_power = -(cj(neighbor) * q[other]).real();
        }
    }
#pragma unroll
    for (int32_t j = 0; j < 9; ++j) {
        if (boundary && mirrors[j])
            continue;
        Z<T> alias_val = mirrors[j] ? cj(val) : val;
        T alias_pow = denom_grad;
        const int32_t col = offsets[j] % stored;
        if (boundary && col > 0 && 2 * col != ws) {
            alias_val += cj(neighbor);
            alias_pow += neighbor_power;
        }
        alias_val /= T(9);
        alias_pow /= T(9);
        const int64_t idx = int64_t(bc) * hs * stored + offsets[j];
        if (gp)
            gp[idx] = grads[j] - cj(filters[j]) * alias_val;
        if (gk) {
            const Z<T> c_val = mirrors[j] ? cj(corr) : corr;
            gk[idx] = cj(grads[j]) * c_val - cj(p[idx]) * alias_val +
                      filters[j] * (T(2) * alias_pow);
        }
    }
}

// ============================================================================
// 4. Generic Scale (s >= 1 fallback & broadcast filter gradient reduction)
// ============================================================================
template <class T>
__global__ void half_generic_solve_alias_kernel(
    const Z<T> *y, const Z<T> *prior, const Z<T> *k, const T *lambda,
    Z<T> *q, T *d, int64_t n, int64_t C, int64_t H, int64_t W, int64_t s,
    int64_t KB, int64_t KC) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const int64_t sw = W / 2 + 1, w = i % sw, h = (i / sw) % H, bc = i / (H * sw);
    const int64_t kc_idx = filter_channel(bc, C, KB, KC);
    Z<T> prediction(0, 0);
    T power = 0;
    for (int64_t a = 0; a < s; ++a) {
        for (int64_t b = 0; b < s; ++b) {
            const Z<T> fk = read_half(k, kc_idx, h + a * H, w + b * W, H * s, W * s);
            prediction += fk * read_half(prior, bc, h + a * H, w + b * W, H * s, W * s);
            power += norm2(fk);
        }
    }
    const T count = T(s) * T(s);
    d[i] = power / count + lambda[bc % C];
    q[i] = (y[i] - prediction / count) / d[i];
}

template <class T>
__global__ void half_generic_solve_output_kernel(
    const Z<T> *prior, const Z<T> *k, const Z<T> *q, Z<T> *out,
    int64_t n, int64_t C, int64_t H, int64_t W, int64_t s,
    int64_t KB, int64_t KC) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const int64_t hs = H * s, sw = W * s / 2 + 1;
    const int64_t w = i % sw, h = (i / sw) % hs, bc = i / (hs * sw);
    const int64_t kc_idx = filter_channel(bc, C, KB, KC);
    out[i] = prior[i] + cj(k[(kc_idx * hs + h) * sw + w]) * read_half(q, bc, h % H, w % W, H, W);
}

template <class T>
__global__ void half_generic_adjoint_q_kernel(
    const Z<T> *g, const Z<T> *k, const Z<T> *q, const T *d,
    Z<T> *r, T *gd, double *gd64, int64_t n, int64_t C, int64_t H, int64_t W,
    int64_t s, int64_t KB, int64_t KC) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const int64_t sw = W / 2 + 1, w = i % sw, h = (i / sw) % H, bc = i / (H * sw);
    const int64_t hs = H * s, ws = W * s, hsw = ws / 2 + 1;
    const int64_t kc_idx = filter_channel(bc, C, KB, KC);
    Z<T> sum(0, 0);
    for (int64_t a = 0; a < s; ++a) {
        for (int64_t b = 0; b < s; ++b) {
            int64_t hh = h + a * H, ww = w + b * W;
            if (ww <= ws / 2)
                sum += k[(kc_idx * hs + hh) * hsw + ww] * g[(bc * hs + hh) * hsw + ww];
            if (w > 0 && 2 * w != W) {
                hh = (H - h) % H + a * H;
                ww = W - w + b * W;
                if (ww <= ws / 2)
                    sum += cj(k[(kc_idx * hs + hh) * hsw + ww] * g[(bc * hs + hh) * hsw + ww]);
            }
        }
    }
    const Z<T> val = sum / d[i];
    r[i] = val;
    const T dg = -(cj(val) * q[i]).real();
    if (gd)
        gd[i] = dg;
    if (gd64)
        gd64[i] = static_cast<double>(dg);
}

template <class T>
__device__ __forceinline__ void alias_adjoint_at_hr(
    const Z<T> *r, const T *gd, int64_t bc, int64_t h, int64_t w,
    int64_t H, int64_t W, int64_t s, Z<T> &value, T &power) {
    const int64_t hs = H * s, ws = W * s, sw = W / 2 + 1;
    value = Z<T>(0, 0);
    power = 0;
    int64_t lh = h % H, lw = w % W;
    if (lw <= W / 2) {
        const int64_t j = (bc * H + lh) * sw + lw;
        value += r[j];
        if (gd)
            power += gd[j];
    }
    if (w > 0 && 2 * w != ws) {
        lh = ((hs - h) % hs) % H;
        lw = (ws - w) % W;
        if (lw <= W / 2) {
            const int64_t j = (bc * H + lh) * sw + lw;
            value += cj(r[j]);
            if (gd)
                power += gd[j];
        }
    }
    const T count = T(s) * T(s);
    value /= count;
    power /= count;
}

template <class T>
__global__ void half_generic_adjoint_inputs_kernel(
    const Z<T> *g, const Z<T> *prior, const Z<T> *k, const Z<T> *q,
    const Z<T> *r, const T *gd, Z<T> *gp, Z<T> *gk,
    int64_t n, int64_t C, int64_t H, int64_t W, int64_t s,
    int64_t KB, int64_t KC, bool shared_s1) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const int64_t hs = H * s, sw = W * s / 2 + 1;
    const int64_t w = i % sw, h = (i / sw) % hs, bc = i / (hs * sw);
    const int64_t kc_idx = filter_channel(bc, C, KB, KC), ki = (kc_idx * hs + h) * sw + w;
    Z<T> value;
    T power;
    alias_adjoint_at_hr(r, gd, bc, h, w, H, W, s, value, power);
    if (gp) {
        const Z<T> gp_val = g[i] - cj(k[ki]) * value;
        gp[i] = shared_s1 ? (r[i] + gp_val) : gp_val;
    }
    if (gk) {
        gk[i] = cj(g[i]) * read_half(q, bc, h % H, w % W, H, W) -
                cj(prior[i]) * value + k[ki] * (T(2) * power);
    }
}

template <class T>
__global__ void half_generic_adjoint_filter_kernel(
    const Z<T> *g, const Z<T> *prior, const Z<T> *k, const Z<T> *q,
    const Z<T> *r, const T *gd, Z<T> *gk,
    int64_t n, int64_t B, int64_t C, int64_t H, int64_t W, int64_t s,
    int64_t KB, int64_t KC) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const int64_t hs = H * s, sw = W * s / 2 + 1;
    const int64_t w = i % sw, h = (i / sw) % hs, kbc = i / (hs * sw);
    const int64_t first_b = (KB == 1) ? 0 : (kbc / KC);
    const int64_t last_b = (KB == 1) ? B : (first_b + 1);
    const int64_t first_c = (KC == 1) ? 0 : (kbc % KC);
    const int64_t last_c = (KC == 1) ? C : (first_c + 1);
    Z<T> sum(0, 0);
    for (int64_t b = first_b; b < last_b; ++b) {
        for (int64_t c = first_c; c < last_c; ++c) {
            const int64_t bc = b * C + c, j = (bc * hs + h) * sw + w;
            Z<T> value;
            T power;
            alias_adjoint_at_hr(r, gd, bc, h, w, H, W, s, value, power);
            sum += cj(g[j]) * read_half(q, bc, h % H, w % W, H, W) -
                   cj(prior[j]) * value + k[i] * (T(2) * power);
        }
    }
    gk[i] = sum;
}

at::Tensor plain(const at::Tensor &t) {
    return t.resolve_conj().resolve_neg().contiguous();
}

} // namespace

std::vector<at::Tensor> half_spectral_forward_cuda(
    const at::Tensor &fy, const at::Tensor &fx0, const at::Tensor &fb,
    const at::Tensor &lambda, int64_t H, int64_t W, int64_t s, bool shared) {
    c10::cuda::CUDAGuard guard(fy.device());
    auto stream = c10::cuda::getCurrentCUDAStream(fy.get_device());
    auto y = plain(fy);
    auto p = shared ? y : plain(fx0);
    auto k = plain(fb);
    auto l = plain(lambda);
    auto out = at::empty(p.sizes(), p.options());

    const int64_t B = y.size(0), C = y.size(1), KB = k.size(0), KC = k.size(1);
    const int64_t lr_plane = H * (W / 2 + 1);
    const int64_t rows = KB * C;

    if (s == 1 && lr_plane <= INT32_MAX - 255 && rows <= 65535 && B <= INT32_MAX) {
        auto d = at::empty({KB, C, H, W / 2 + 1}, l.options());
        const dim3 grid(static_cast<unsigned>((lr_plane + 255) / 256),
                        static_cast<unsigned>(rows));
        AT_DISPATCH_FLOATING_TYPES(l.scalar_type(), "half_s1_forward", [&] {
            half_s1_forward_planes_kernel<scalar_t><<<grid, 256, 0, stream>>>(
                y.data_ptr<Z<scalar_t>>(), p.data_ptr<Z<scalar_t>>(),
                k.data_ptr<Z<scalar_t>>(), l.data_ptr<scalar_t>(),
                out.data_ptr<Z<scalar_t>>(), d.data_ptr<scalar_t>(),
                static_cast<int>(lr_plane), static_cast<int>(C),
                static_cast<int>(B), static_cast<int>(KB), static_cast<int>(KC));
        });
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {out, at::Tensor(), d};
    }

    auto q = at::empty(y.sizes(), y.options());
    auto d = at::empty(y.sizes(), l.options());
    const bool safe32 = p.numel() <= INT32_MAX - 256 && H <= INT32_MAX / s && W <= INT32_MAX / s;
    if (s == 2 && safe32) {
        AT_DISPATCH_FLOATING_TYPES(l.scalar_type(), "half_s2_forward", [&] {
            half_s2_forward_kernel<scalar_t><<<(q.numel() + 255) / 256, 256, 0, stream>>>(
                y.data_ptr<Z<scalar_t>>(), p.data_ptr<Z<scalar_t>>(),
                k.data_ptr<Z<scalar_t>>(), l.data_ptr<scalar_t>(),
                out.data_ptr<Z<scalar_t>>(), q.data_ptr<Z<scalar_t>>(),
                d.data_ptr<scalar_t>(), static_cast<int32_t>(q.numel()),
                static_cast<int32_t>(C), static_cast<int32_t>(H),
                static_cast<int32_t>(W), static_cast<int32_t>(KB),
                static_cast<int32_t>(KC));
        });
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {out, q, d};
    }
    if (s == 3 && safe32) {
        AT_DISPATCH_FLOATING_TYPES(l.scalar_type(), "half_s3_forward", [&] {
            half_s3_forward_kernel<scalar_t><<<(q.numel() + 255) / 256, 256, 0, stream>>>(
                y.data_ptr<Z<scalar_t>>(), p.data_ptr<Z<scalar_t>>(),
                k.data_ptr<Z<scalar_t>>(), l.data_ptr<scalar_t>(),
                out.data_ptr<Z<scalar_t>>(), q.data_ptr<Z<scalar_t>>(),
                d.data_ptr<scalar_t>(), static_cast<int32_t>(q.numel()),
                static_cast<int32_t>(C), static_cast<int32_t>(H),
                static_cast<int32_t>(W), static_cast<int32_t>(KB),
                static_cast<int32_t>(KC));
        });
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {out, q, d};
    }

    AT_DISPATCH_FLOATING_TYPES(l.scalar_type(), "half_generic_forward", [&] {
        half_generic_solve_alias_kernel<scalar_t><<<(q.numel() + 255) / 256, 256, 0, stream>>>(
            y.data_ptr<Z<scalar_t>>(), p.data_ptr<Z<scalar_t>>(),
            k.data_ptr<Z<scalar_t>>(), l.data_ptr<scalar_t>(),
            q.data_ptr<Z<scalar_t>>(), d.data_ptr<scalar_t>(),
            q.numel(), C, H, W, s, KB, KC);
        half_generic_solve_output_kernel<scalar_t><<<(out.numel() + 255) / 256, 256, 0, stream>>>(
            p.data_ptr<Z<scalar_t>>(), k.data_ptr<Z<scalar_t>>(),
            q.data_ptr<Z<scalar_t>>(), out.data_ptr<Z<scalar_t>>(),
            out.numel(), C, H, W, s, KB, KC);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, q, d};
}

std::vector<at::Tensor> half_spectral_backward_cuda(
    const at::Tensor &grad, const at::Tensor &fy, const at::Tensor &fx0,
    const at::Tensor &fb, const at::Tensor &q0, const at::Tensor &d0,
    int64_t H, int64_t W, int64_t s, bool shared,
    bool need_y, bool need_p, bool need_k, bool need_l) {
    if (!(need_y || need_p || need_k || need_l))
        return {at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
    c10::cuda::CUDAGuard guard(grad.device());
    auto stream = c10::cuda::getCurrentCUDAStream(grad.get_device());
    auto g = plain(grad);
    auto k = plain(fb);
    auto d = plain(d0);
    const int64_t B = g.size(0), C = g.size(1), KB = k.size(0), KC = k.size(1);
    const int64_t lr_plane = H * (W / 2 + 1);
    const int64_t rows = KB * C;

    // Fast path for s=1 with recomputed Q (q0 is undefined when s=1 hit plane-loop forward)
    if (s == 1 && !q0.defined()) {
        const bool want_gy = need_y && !shared;
        const bool want_gp = need_p || (shared && need_y);
        auto y = (need_k || need_l) ? plain(fy) : at::Tensor();
        auto p = (need_k || need_l) ? (shared ? y : plain(fx0)) : at::Tensor();
        auto gy = want_gy ? at::empty(g.sizes(), g.options()) : at::Tensor();
        auto gp = want_gp ? at::empty(g.sizes(), g.options()) : at::Tensor();
        auto gk_row = need_k ? at::empty({KB, C, H, W / 2 + 1}, k.options()) : at::Tensor();
        auto gd_row = need_l ? at::empty({KB, C, H, W / 2 + 1}, d.options().dtype(at::kDouble))
                             : at::Tensor();
        const dim3 grid(static_cast<unsigned>((lr_plane + 255) / 256),
                        static_cast<unsigned>(rows));
        AT_DISPATCH_FLOATING_TYPES(d.scalar_type(), "half_s1_backward", [&] {
            half_s1_backward_planes_kernel<scalar_t><<<grid, 256, 0, stream>>>(
                g.data_ptr<Z<scalar_t>>(),
                y.defined() ? y.data_ptr<Z<scalar_t>>() : nullptr,
                p.defined() ? p.data_ptr<Z<scalar_t>>() : nullptr,
                k.data_ptr<Z<scalar_t>>(), d.data_ptr<scalar_t>(),
                gy.defined() ? gy.data_ptr<Z<scalar_t>>() : nullptr,
                gp.defined() ? gp.data_ptr<Z<scalar_t>>() : nullptr,
                gk_row.defined() ? gk_row.data_ptr<Z<scalar_t>>() : nullptr,
                gd_row.defined() ? gd_row.data_ptr<double>() : nullptr,
                static_cast<int>(lr_plane), static_cast<int>(C),
                static_cast<int>(B), static_cast<int>(KB), static_cast<int>(KC),
                shared);
        });
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        at::Tensor gk = need_k ? (KC == C ? gk_row : gk_row.sum(1, true)) : at::Tensor();
        at::Tensor gl = need_l ? gd_row.sum({0, 2, 3}, true).to(d.scalar_type()) : at::Tensor();
        return {shared ? (need_y ? gp : at::Tensor()) : gy,
                shared ? at::Tensor() : gp,
                gk, gl};
    }

    auto p = plain(fx0);
    auto q = plain(q0);
    const bool no_broadcast = (KB == B && KC == C);
    const bool reduce_filter = need_k && !no_broadcast;
    const bool safe32 = p.numel() <= INT32_MAX - 256 && H <= INT32_MAX / s && W <= INT32_MAX / s;
    const bool want_r = need_y || reduce_filter || !(s == 2 || s == 3) || !safe32;
    auto r = want_r ? at::empty(q.sizes(), q.options()) : at::Tensor();
    auto gd = (reduce_filter || (!(s == 2 || s == 3) && need_k))
                  ? at::empty(d.sizes(), d.options())
                  : at::Tensor();
    auto gd64 = need_l ? at::empty(d.sizes(), d.options().dtype(at::kDouble)) : at::Tensor();
    const bool want_gp = need_p || (shared && s == 1 && need_y);
    auto gp = want_gp ? at::empty(p.sizes(), p.options()) : at::Tensor();
    auto gk = need_k ? at::empty(k.sizes(), k.options()) : at::Tensor();

    if ((s == 2 || s == 3) && safe32) {
        AT_DISPATCH_FLOATING_TYPES(d.scalar_type(), "half_s23_backward", [&] {
            if (s == 2) {
                half_s2_backward_kernel<scalar_t><<<(q.numel() + 255) / 256, 256, 0, stream>>>(
                    g.data_ptr<Z<scalar_t>>(), p.data_ptr<Z<scalar_t>>(),
                    k.data_ptr<Z<scalar_t>>(), q.data_ptr<Z<scalar_t>>(),
                    d.data_ptr<scalar_t>(),
                    r.defined() ? r.data_ptr<Z<scalar_t>>() : nullptr,
                    gd.defined() ? gd.data_ptr<scalar_t>() : nullptr,
                    gd64.defined() ? gd64.data_ptr<double>() : nullptr,
                    gp.defined() ? gp.data_ptr<Z<scalar_t>>() : nullptr,
                    (need_k && no_broadcast) ? gk.data_ptr<Z<scalar_t>>() : nullptr,
                    static_cast<int32_t>(q.numel()), static_cast<int32_t>(C),
                    static_cast<int32_t>(H), static_cast<int32_t>(W),
                    static_cast<int32_t>(KB), static_cast<int32_t>(KC));
            } else {
                half_s3_backward_kernel<scalar_t><<<(q.numel() + 255) / 256, 256, 0, stream>>>(
                    g.data_ptr<Z<scalar_t>>(), p.data_ptr<Z<scalar_t>>(),
                    k.data_ptr<Z<scalar_t>>(), q.data_ptr<Z<scalar_t>>(),
                    d.data_ptr<scalar_t>(),
                    r.defined() ? r.data_ptr<Z<scalar_t>>() : nullptr,
                    gd.defined() ? gd.data_ptr<scalar_t>() : nullptr,
                    gd64.defined() ? gd64.data_ptr<double>() : nullptr,
                    gp.defined() ? gp.data_ptr<Z<scalar_t>>() : nullptr,
                    (need_k && no_broadcast) ? gk.data_ptr<Z<scalar_t>>() : nullptr,
                    static_cast<int32_t>(q.numel()), static_cast<int32_t>(C),
                    static_cast<int32_t>(H), static_cast<int32_t>(W),
                    static_cast<int32_t>(KB), static_cast<int32_t>(KC));
            }
            if (reduce_filter) {
                half_generic_adjoint_filter_kernel<scalar_t><<<(k.numel() + 255) / 256, 256, 0, stream>>>(
                    g.data_ptr<Z<scalar_t>>(), p.data_ptr<Z<scalar_t>>(),
                    k.data_ptr<Z<scalar_t>>(), q.data_ptr<Z<scalar_t>>(),
                    r.data_ptr<Z<scalar_t>>(), gd.data_ptr<scalar_t>(),
                    gk.data_ptr<Z<scalar_t>>(), k.numel(), B, C, H, W, s, KB, KC);
            }
        });
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        auto gl = need_l ? gd64.sum({0, 2, 3}, true).to(d.scalar_type()) : at::Tensor();
        return {need_y ? r : at::Tensor(), gp, gk, gl};
    }

    AT_DISPATCH_FLOATING_TYPES(d.scalar_type(), "half_generic_backward", [&] {
        half_generic_adjoint_q_kernel<scalar_t><<<(r.numel() + 255) / 256, 256, 0, stream>>>(
            g.data_ptr<Z<scalar_t>>(), k.data_ptr<Z<scalar_t>>(),
            q.data_ptr<Z<scalar_t>>(), d.data_ptr<scalar_t>(),
            r.data_ptr<Z<scalar_t>>(),
            gd.defined() ? gd.data_ptr<scalar_t>() : nullptr,
            gd64.defined() ? gd64.data_ptr<double>() : nullptr,
            r.numel(), C, H, W, s, KB, KC);
        if (want_gp || (need_k && no_broadcast)) {
            half_generic_adjoint_inputs_kernel<scalar_t><<<(p.numel() + 255) / 256, 256, 0, stream>>>(
                g.data_ptr<Z<scalar_t>>(), p.data_ptr<Z<scalar_t>>(),
                k.data_ptr<Z<scalar_t>>(), q.data_ptr<Z<scalar_t>>(),
                r.data_ptr<Z<scalar_t>>(),
                gd.defined() ? gd.data_ptr<scalar_t>() : nullptr,
                want_gp ? gp.data_ptr<Z<scalar_t>>() : nullptr,
                (need_k && no_broadcast) ? gk.data_ptr<Z<scalar_t>>() : nullptr,
                p.numel(), C, H, W, s, KB, KC, shared && s == 1);
        }
        if (reduce_filter) {
            half_generic_adjoint_filter_kernel<scalar_t><<<(k.numel() + 255) / 256, 256, 0, stream>>>(
                g.data_ptr<Z<scalar_t>>(), p.data_ptr<Z<scalar_t>>(),
                k.data_ptr<Z<scalar_t>>(), q.data_ptr<Z<scalar_t>>(),
                r.data_ptr<Z<scalar_t>>(), gd.data_ptr<scalar_t>(),
                gk.data_ptr<Z<scalar_t>>(), k.numel(), B, C, H, W, s, KB, KC);
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto gl = need_l ? gd64.sum({0, 2, 3}, true).to(d.scalar_type()) : at::Tensor();
    if (shared && s == 1)
        return {need_y ? gp : at::Tensor(), at::Tensor(), gk, gl};
    return {need_y ? r : at::Tensor(), gp, gk, gl};
}

// ============================================================================
// 5. Fast FP32 Spatial & Taps-Inplace Kernels (Zero D2D Clone, Folded 1/N,
//    Plane-Looping s=1/2/3, Implicit Nearest-Prior ZOH & Block-Reduced gd)
// ============================================================================
namespace {

__device__ __forceinline__ float2 f2_conj(float2 a) {
    return make_float2(a.x, -a.y);
}

__device__ __forceinline__ float2 f2_add(float2 a, float2 b) {
    return make_float2(a.x + b.x, a.y + b.y);
}

__device__ __forceinline__ float2 f2_sub(float2 a, float2 b) {
    return make_float2(a.x - b.x, a.y - b.y);
}

__device__ __forceinline__ float2 f2_scale(float2 a, float s) {
    return make_float2(a.x * s, a.y * s);
}

__device__ __forceinline__ float2 f2_div_scalar(float2 a, float d) {
    return make_float2(a.x / d, a.y / d);
}

__device__ __forceinline__ float2 f2_mul(float2 a, float2 b) {
    return make_float2(fmaf(a.x, b.x, -a.y * b.y),
                       fmaf(a.x, b.y, a.y * b.x));
}

__device__ __forceinline__ float2 f2_cmul_conj_a(float2 a, float2 b) {
    // conj(a) * b = (a.x - i a.y)(b.x + i b.y)
    return make_float2(fmaf(a.x, b.x, a.y * b.y),
                       fmaf(a.x, b.y, -a.y * b.x));
}

__device__ __forceinline__ float f2_norm2(float2 a) {
    return __fadd_rn(__fmul_rn(a.x, a.x), __fmul_rn(a.y, a.y));
}

__device__ __forceinline__ void block_reduce_gd256(
    double val, double *s_gd, double *grad_lam_partials,
    int64_t row_slot, int64_t C, int64_t c) {
    const unsigned tid = threadIdx.x + threadIdx.y * blockDim.x;
    s_gd[tid] = val;
    __syncthreads();
    if (tid < 128u) s_gd[tid] += s_gd[tid + 128u];
    __syncthreads();
    if (tid < 64u) s_gd[tid] += s_gd[tid + 64u];
    __syncthreads();
    if (tid < 32u) s_gd[tid] += s_gd[tid + 32u];
    __syncthreads();
    if (tid == 0u) {
        double total = 0.0;
#pragma unroll
        for (int k = 0; k < 32; ++k)
            total += s_gd[k];
        grad_lam_partials[row_slot * C + c] = total;
    }
}

// 5A. Zero-saved-spectrum in-place Chebyshev-taps s=1 shared-prior kernels
//     (covers H > 128 such as 256x256, 512x512, 1024x1024 and arbitrary shapes).
template <int KH>
__global__ void s1_shared_taps_fwd_inplace_kernel(
    float2 *__restrict__ z, const float2 *__restrict__ tab,
    const float2 *__restrict__ twid, const float *__restrict__ lamv,
    int64_t B, int64_t C, int64_t KB, int64_t KC, int64_t H, int64_t wh,
    float inv_hw, const float2 *__restrict__ fb_exact,
    const int *__restrict__ needs_df64) {
    const int64_t v = int64_t(blockIdx.x) * 32 + threadIdx.x;
    if (v >= wh)
        return;
    const int64_t row = blockIdx.y; // kb * C + c
    const int64_t kb = row / C, c = row - kb * C;
    const int64_t first_b = (KB == 1) ? 0 : kb;
    const int64_t last_b = (KB == 1) ? B : (kb + 1);
    const float lam = __ldg(lamv + c);
    const bool use_fb = (fb_exact != nullptr) &&
                        (needs_df64 == nullptr || __ldg(needs_df64) != 0);
    const int64_t eff_kc = KC > 0 ? KC : C;
    const int64_t fb_plane = kb * eff_kc + (eff_kc == 1 ? 0 : c);

    float2 ctab[KH];
    if (!use_fb) {
#pragma unroll
        for (int m = 0; m < KH; ++m)
            ctab[m] = __ldg(tab + (row * wh + v) * KH + m);
    }

    const int64_t plane_stride = H * wh;
    for (int64_t u = threadIdx.y; u < H; u += 8) {
        const float2 kv = __builtin_expect(use_fb, 0)
            ? __ldg(&fb_exact[(fb_plane * H + u) * wh + v])
            : converse2d::taps_detail::eval_taps<KH>(ctab, __ldg(twid + u));
        const float denom = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, lam));
        const float r = inv_hw / denom;
        const float2 g_filt = make_float2((lam + kv.x) * r, -kv.y * r);
        for (int64_t b = first_b; b < last_b; ++b) {
            const int64_t idx = (b * C + c) * plane_stride + u * wh + v;
            z[idx] = f2_mul(z[idx], g_filt);
        }
    }
}

template <int KH>
__global__ void s1_shared_taps_bwd_inplace_kernel(
    float2 *__restrict__ u_spec, const float2 *__restrict__ y_spec,
    const float2 *__restrict__ tab, const float2 *__restrict__ twid,
    const float *__restrict__ lamv, float2 *__restrict__ grad_tab_partials,
    double *__restrict__ grad_lam_partials, int64_t B, int64_t C, int64_t KB,
    int64_t KC, int64_t H, int64_t W, int64_t wh, int64_t col_tiles,
    float inv_hw, bool need_x, bool need_k, bool need_b,
    const float2 *__restrict__ fb_exact, const int *__restrict__ needs_df64) {
    __shared__ float2 s_gt[8][32][KH];
    __shared__ double s_gd[256];

    const unsigned tx = threadIdx.x, ty = threadIdx.y;
    const int64_t v = int64_t(blockIdx.x) * 32 + tx;
    const bool valid_v = (v < wh);
    const int64_t row = blockIdx.y; // kb * C + c
    const int64_t kb = row / C, c = row - kb * C;
    const int64_t first_b = (KB == 1) ? 0 : kb;
    const int64_t last_b = (KB == 1) ? B : (kb + 1);
    const float lam = __ldg(lamv + c);
    const float mult = (v == 0 || 2 * v == W) ? 1.0f : 2.0f;
    const bool use_fb = (fb_exact != nullptr) &&
                        (needs_df64 == nullptr || __ldg(needs_df64) != 0);
    const int64_t eff_kc = KC > 0 ? KC : C;
    const int64_t fb_plane = kb * eff_kc + (eff_kc == 1 ? 0 : c);

    float2 ctab[KH];
    float2 gt_acc[KH];
#pragma unroll
    for (int m = 0; m < KH; ++m) {
        ctab[m] = (valid_v && !use_fb) ? __ldg(tab + (row * wh + v) * KH + m) : make_float2(0.f, 0.f);
        gt_acc[m] = make_float2(0.f, 0.f);
    }
    double gd_sum = 0.0;

    if (valid_v) {
        const int64_t plane_stride = H * wh;
        for (int64_t u = ty; u < H; u += 8) {
            const float2 t1 = __ldg(twid + u);
            const float2 kv = __builtin_expect(use_fb, 0)
                ? __ldg(&fb_exact[(fb_plane * H + u) * wh + v])
                : converse2d::taps_detail::eval_taps<KH>(ctab, t1);
            const float denom = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, lam));
            const float inv_d = __fdiv_rn(1.0f, denom);
            float gkr_sum = 0.f, gki_sum = 0.f;
            double m_re = 0.0, m_im = 0.0;

            for (int64_t b = first_b; b < last_b; ++b) {
                const int64_t idx = (b * C + c) * plane_stride + u * wh + v;
                const float2 u_val = u_spec[idx];
                const float2 g_tilde = f2_scale(u_val, inv_hw);
                if (need_x) {
                    u_spec[idx] = s1_shared_vjp_full_f32(
                        kv.x, kv.y, lam, inv_d, g_tilde.x, g_tilde.y);
                }
                if (need_k || need_b) {
                    const float2 y_uv = __ldg(y_spec + idx);
                    const double gx = g_tilde.x, gy = g_tilde.y;
                    const double yx = y_uv.x, yy = y_uv.y;
                    m_re = __fma_rn(gx, yx, __fma_rn(gy, yy, m_re));
                    m_im = __fma_rn(gx, yy, __fma_rn(-gy, yx, m_im));
                }
            }
            if (need_k || need_b) {
                const float c_re = s1_shared_cre(kv.x, kv.y);
                const float s_md = __fmul_rn(mult, inv_d);
                const float mpr = __fmul_rn(static_cast<float>(m_re), s_md);
                const float mpi = __fmul_rn(static_cast<float>(m_im), s_md);
                float gd = 0.f;
                s1_shared_param_grads(kv.x, kv.y, c_re, inv_d, mpr, mpi,
                                      need_k, gd, gkr_sum, gki_sum);
                if (need_b)
                    gd_sum += static_cast<double>(gd);
            }
            if (need_k) {
                gt_acc[0].x += gkr_sum;
                gt_acc[0].y += gki_sum;
                if constexpr (KH >= 3) {
                    gt_acc[1].x = fmaf(t1.x, gkr_sum, gt_acc[1].x);
                    gt_acc[1].y = fmaf(t1.x, gki_sum, gt_acc[1].y);
                    gt_acc[2].x = fmaf(t1.y, gkr_sum, gt_acc[2].x);
                    gt_acc[2].y = fmaf(t1.y, gki_sum, gt_acc[2].y);
                }
                if constexpr (KH >= 5) {
                    const float c2 = fmaf(2.0f * t1.x, t1.x, -1.0f);
                    const float s2 = 2.0f * t1.x * t1.y;
                    gt_acc[3].x = fmaf(c2, gkr_sum, gt_acc[3].x);
                    gt_acc[3].y = fmaf(c2, gki_sum, gt_acc[3].y);
                    gt_acc[4].x = fmaf(s2, gkr_sum, gt_acc[4].x);
                    gt_acc[4].y = fmaf(s2, gki_sum, gt_acc[4].y);
                    if constexpr (KH >= 7) {
                        const float c3 = fmaf(2.0f * t1.x, c2, -t1.x);
                        const float s3 = fmaf(2.0f * t1.x, s2, -t1.y);
                        gt_acc[5].x = fmaf(c3, gkr_sum, gt_acc[5].x);
                        gt_acc[5].y = fmaf(c3, gki_sum, gt_acc[5].y);
                        gt_acc[6].x = fmaf(s3, gkr_sum, gt_acc[6].x);
                        gt_acc[6].y = fmaf(s3, gki_sum, gt_acc[6].y);
                    }
                }
            }
        }
    }

    if (need_k) {
#pragma unroll
        for (int m = 0; m < KH; ++m)
            s_gt[ty][tx][m] = gt_acc[m];
        __syncthreads();
        if (ty == 0u && valid_v) {
            float2 *dst = grad_tab_partials + (row * wh + v) * KH;
#pragma unroll
            for (int m = 0; m < KH; ++m) {
                float sx = 0.f, sy = 0.f;
#pragma unroll
                for (int wy = 0; wy < 8; ++wy) {
                    sx += s_gt[wy][tx][m].x;
                    sy += s_gt[wy][tx][m].y;
                }
                dst[m] = make_float2(sx, sy);
            }
        }
    }
    if (need_b) {
        if (need_k)
            __syncthreads();
        block_reduce_gd256(gd_sum, s_gd, grad_lam_partials,
                           kb * col_tiles + blockIdx.x, C, c);
    }
}

// 5B. Plane-looping FP32 spatial kernels for s=1 (indep/fallback) and s in {2, 3}
//     (general independent prior OR implicit nearest-neighbor prior).
__global__ void spatial_s1_fwd_planes_kernel(
    const float2 *__restrict__ y, const float2 *__restrict__ p,
    const float2 *__restrict__ k, const float *__restrict__ l,
    float2 *__restrict__ out, float *__restrict__ d,
    int64_t HW, int64_t B, int64_t C, int64_t KB, int64_t KC, float inv_hw) {
    const int64_t offset = int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (offset >= HW)
        return;
    const int64_t row = blockIdx.y, kb = row / C, c = row - kb * C;
    const float2 filt = __ldg(k + (kb * KC + (KC == 1 ? 0 : c)) * HW + offset);
    const float denom = f2_norm2(filt) + __ldg(l + c);
    d[row * HW + offset] = denom;
    const int64_t first = (KB == 1) ? 0 : kb;
    const int64_t last = (KB == 1) ? B : (kb + 1);
    for (int64_t b = first; b < last; ++b) {
        const int64_t i = (b * C + c) * HW + offset;
        const float2 pr = __ldg(p + i);
        const float2 q = f2_div_scalar(f2_sub(__ldg(y + i), f2_mul(filt, pr)), denom);
        const float2 z_val = f2_add(pr, f2_cmul_conj_a(filt, q));
        out[i] = (inv_hw == 1.0f) ? z_val : f2_scale(z_val, inv_hw);
    }
}

__global__ void spatial_s1_bwd_planes_kernel(
    const float2 *__restrict__ u_grad, const float2 *__restrict__ y,
    const float2 *__restrict__ p, const float2 *__restrict__ k,
    const float *__restrict__ d, float2 *__restrict__ gy,
    float2 *__restrict__ gp, float2 *__restrict__ gk_row,
    double *__restrict__ gd_partials, int64_t HW, int64_t W, int64_t sw,
    int64_t tiles_x, int64_t B, int64_t C, int64_t KB, int64_t KC,
    float inv_hw, bool shared, bool need_b) {
    __shared__ double s_gd[256];
    const int64_t offset = int64_t(blockIdx.x) * 256 + threadIdx.x;
    const int64_t row = blockIdx.y, kb = row / C, c = row - kb * C;
    double gd_acc = 0.0;

    if (offset < HW) {
        const int64_t w = offset % sw;
        const double mult = (w > 0 && 2 * w != W) ? 2.0 : 1.0;
        const float2 filt = __ldg(k + (kb * KC + (KC == 1 ? 0 : c)) * HW + offset);
        const float denom = __ldg(d + row * HW + offset);
        const int64_t first = (KB == 1) ? 0 : kb;
        const int64_t last = (KB == 1) ? B : (kb + 1);
        float2 gk_acc = make_float2(0.f, 0.f);
        if (shared && !gy) {
            const float inv_d = __fdiv_rn(1.0f, denom);
            const float c_re = s1_shared_cre(filt.x, filt.y);
            double m_re = 0.0, m_im = 0.0;
            for (int64_t b = first; b < last; ++b) {
                const int64_t i = (b * C + c) * HW + offset;
                const float2 g_tilde = f2_scale(__ldg(u_grad + i), inv_hw);
                if (gp) {
                    const float2 res = s1_shared_vjp_res_f32(
                        c_re, filt.y, inv_d, g_tilde.x, g_tilde.y);
                    gp[i] = make_float2(__fadd_rn(g_tilde.x, res.x),
                                        __fadd_rn(g_tilde.y, res.y));
                }
                if (gk_row || need_b) {
                    const float2 yv = __ldg(y + i);
                    const double gx = g_tilde.x, gy = g_tilde.y;
                    const double yx = yv.x, yy = yv.y;
                    m_re = __fma_rn(gx, yx, __fma_rn(gy, yy, m_re));
                    m_im = __fma_rn(gx, yy, __fma_rn(-gy, yx, m_im));
                }
            }
            if (gk_row || need_b) {
                float gd_val = 0.f;
                s1_shared_param_grads(
                    filt.x, filt.y, c_re, inv_d,
                    __fmul_rn(static_cast<float>(m_re), inv_d),
                    __fmul_rn(static_cast<float>(m_im), inv_d),
                    gk_row != nullptr, gd_val, gk_acc.x, gk_acc.y);
                if (need_b)
                    gd_acc = static_cast<double>(gd_val) * mult;
            }
        } else {
            for (int64_t b = first; b < last; ++b) {
                const int64_t i = (b * C + c) * HW + offset;
                const float2 g_tilde = f2_scale(__ldg(u_grad + i), inv_hw);
                const float2 r_tilde = f2_div_scalar(f2_mul(filt, g_tilde), denom);
                if (gy)
                    gy[i] = r_tilde;
                if (gp) {
                    const float2 gp_val = f2_sub(g_tilde, f2_cmul_conj_a(filt, r_tilde));
                    gp[i] = shared ? f2_add(r_tilde, gp_val) : gp_val;
                }
                if (gk_row || need_b) {
                    const float2 pr = __ldg(p + i);
                    const float2 q = f2_div_scalar(f2_sub(__ldg(y + i), f2_mul(filt, pr)), denom);
                    const float gd_val = -fmaf(r_tilde.x, q.x, r_tilde.y * q.y);
                    if (need_b)
                        gd_acc += static_cast<double>(gd_val) * mult;
                    if (gk_row) {
                        const float2 term = f2_add(
                            f2_sub(f2_cmul_conj_a(g_tilde, q),
                                   f2_cmul_conj_a(pr, r_tilde)),
                            f2_scale(filt, 2.0f * gd_val));
                        gk_acc = f2_add(gk_acc, term);
                    }
                }
            }
        }
        if (gk_row)
            gk_row[row * HW + offset] = gk_acc;
    }
    if (need_b)
        block_reduce_gd256(gd_acc, s_gd, gd_partials,
                           kb * tiles_x + blockIdx.x, C, c);
}

template <int S, bool NEAREST>
__global__ void spatial_alias_fwd_planes_kernel(
    const float2 *__restrict__ y, const float2 *__restrict__ p,
    const float2 *__restrict__ k, const float *__restrict__ l,
    const float2 *__restrict__ twid, const float2 *__restrict__ uz,
    float2 *__restrict__ out, float2 *__restrict__ q_out,
    float *__restrict__ d_out, int32_t lr_plane, int32_t B, int32_t C,
    int32_t H, int32_t W, int32_t KB, int32_t KC, float inv_hw) {
    constexpr int N_ALIAS = S * S;
    constexpr float count_f = static_cast<float>(N_ALIAS);
    const int32_t i = int32_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= lr_plane)
        return;

    const int32_t sw = W / 2 + 1, w = i % sw, h = i / sw;
    const int32_t hs = S * H, ws = S * W, stored = ws / 2 + 1;
    const int64_t hr_plane = int64_t(hs) * stored;
    const int32_t row = blockIdx.y, kb = row / C, c = row - kb * C;
    const int64_t k_plane = (int64_t(kb) * KC + (KC == 1 ? 0 : c)) * hr_plane;
    const bool skip_mirror = (w == 0 || 2 * w == W);

    float2 filters[N_ALIAS];
    float2 phi_stored[NEAREST ? N_ALIAS : 1];
    int32_t offsets[N_ALIAS];
    bool mirrors[N_ALIAS];
    float power = 0.f;
    float2 m_nearest = make_float2(0.f, 0.f);

#pragma unroll
    for (int a = 0; a < S; ++a) {
        const int32_t u0 = h + a * H;
        float2 phi_u = make_float2(0.f, 0.f);
        if constexpr (NEAREST)
            phi_u = converse2d::taps_detail::nearest_repeat_factor<S>(__ldg(twid + u0));
#pragma unroll
        for (int b_al = 0; b_al < S; ++b_al) {
            const int j = a * S + b_al;
            int32_t hh = u0, ww = w + b_al * W;
            mirrors[j] = (ww > ws / 2);
            if (mirrors[j]) {
                hh = (hs - hh) % hs;
                ww = ws - ww;
            }
            offsets[j] = hh * stored + ww;
            filters[j] = __ldg(k + k_plane + offsets[j]);
            const float2 fk = mirrors[j] ? f2_conj(filters[j]) : filters[j];
            power += f2_norm2(fk);
            if constexpr (NEAREST) {
                const float2 phi_v = converse2d::taps_detail::nearest_horizontal_factor(
                    uz, static_cast<size_t>(ww), mirrors[j]);
                const float2 phi = f2_mul(phi_u, phi_v);
                m_nearest = f2_add(m_nearest, f2_mul(fk, phi));
                phi_stored[j] = mirrors[j] ? f2_conj(phi) : phi;
            }
        }
    }

    const float denom = power / count_f + __ldg(l + c);
    d_out[int64_t(row) * lr_plane + i] = denom;
    if constexpr (NEAREST)
        m_nearest = make_float2(1.0f - m_nearest.x / count_f, -m_nearest.y / count_f);

    const int32_t first_b = (KB == 1) ? 0 : kb;
    const int32_t last_b = (KB == 1) ? B : (kb + 1);
    for (int32_t b = first_b; b < last_b; ++b) {
        const int64_t bc = int64_t(b) * C + c;
        const float2 y_val = __ldg(y + bc * lr_plane + i);
        float2 corr;
        float2 priors[NEAREST ? 1 : N_ALIAS];

        if constexpr (NEAREST) {
            corr = f2_div_scalar(f2_mul(y_val, m_nearest), denom);
        } else {
            float2 pred = make_float2(0.f, 0.f);
#pragma unroll
            for (int j = 0; j < N_ALIAS; ++j) {
                priors[j] = __ldg(p + bc * hr_plane + offsets[j]);
                const float2 fk = mirrors[j] ? f2_conj(filters[j]) : filters[j];
                const float2 pr = mirrors[j] ? f2_conj(priors[j]) : priors[j];
                pred = f2_add(pred, f2_mul(fk, pr));
            }
            corr = f2_div_scalar(f2_sub(y_val, f2_div_scalar(pred, count_f)), denom);
        }
        q_out[bc * lr_plane + i] = corr;

#pragma unroll
        for (int j = 0; j < N_ALIAS; ++j) {
            if (skip_mirror && mirrors[j])
                continue;
            const float2 c_ref = mirrors[j] ? f2_conj(corr) : corr;
            float2 pr_stored;
            if constexpr (NEAREST) {
                const float2 y_ref = mirrors[j] ? f2_conj(y_val) : y_val;
                pr_stored = f2_mul(phi_stored[j], y_ref);
            } else {
                pr_stored = priors[j];
            }
            const float2 z_val = f2_add(pr_stored, f2_cmul_conj_a(filters[j], c_ref));
            out[bc * hr_plane + offsets[j]] =
                (inv_hw == 1.0f) ? z_val : f2_scale(z_val, inv_hw);
        }
    }
}

template <int S, bool NEAREST>
__global__ void spatial_alias_bwd_planes_kernel(
    const float2 *__restrict__ u_grad, const float2 *__restrict__ y,
    const float2 *__restrict__ p, const float2 *__restrict__ k,
    const float2 *__restrict__ q, const float *__restrict__ d,
    const float2 *__restrict__ twid, const float2 *__restrict__ uz,
    float2 *__restrict__ gy, float2 *__restrict__ gp,
    float2 *__restrict__ gk_row, double *__restrict__ gd_partials,
    int32_t lr_plane, int32_t tiles_x, int32_t B, int32_t C, int32_t H,
    int32_t W, int32_t KB, int32_t KC, float inv_hw, bool need_b) {
    __shared__ double s_gd[256];
    constexpr int N_ALIAS = S * S;
    constexpr float count_f = static_cast<float>(N_ALIAS);

    const int32_t i = int32_t(blockIdx.x) * 256 + threadIdx.x;
    const int32_t row = blockIdx.y, kb = row / C, c = row - kb * C;
    double gd_acc = 0.0;

    if (i < lr_plane) {
        const int32_t sw = W / 2 + 1, w = i % sw, h = i / sw;
        const int32_t hs = S * H, ws = S * W, stored = ws / 2 + 1;
        const int64_t hr_plane = int64_t(hs) * stored;
        const int64_t k_plane = (int64_t(kb) * KC + (KC == 1 ? 0 : c)) * hr_plane;
        const bool skip_mirror = (w == 0 || 2 * w == W);
        const double lr_mult = (w > 0 && 2 * w != W) ? 2.0 : 1.0;

        float2 filters[N_ALIAS];
        float2 gk_acc[N_ALIAS];
        float2 phi_full[NEAREST ? N_ALIAS : 1];
        int32_t offsets[N_ALIAS];
        bool mirrors[N_ALIAS];

#pragma unroll
        for (int a = 0; a < S; ++a) {
            const int32_t u0 = h + a * H;
            float2 phi_u = make_float2(0.f, 0.f);
            if constexpr (NEAREST)
                phi_u = converse2d::taps_detail::nearest_repeat_factor<S>(__ldg(twid + u0));
#pragma unroll
            for (int b_al = 0; b_al < S; ++b_al) {
                const int j = a * S + b_al;
                int32_t hh = u0, ww = w + b_al * W;
                mirrors[j] = (ww > ws / 2);
                if (mirrors[j]) {
                    hh = (hs - hh) % hs;
                    ww = ws - ww;
                }
                offsets[j] = hh * stored + ww;
                filters[j] = __ldg(k + k_plane + offsets[j]);
                gk_acc[j] = make_float2(0.f, 0.f);
                if constexpr (NEAREST) {
                    const float2 phi_v = converse2d::taps_detail::nearest_horizontal_factor(
                        uz, static_cast<size_t>(ww), mirrors[j]);
                    phi_full[j] = f2_mul(phi_u, phi_v);
                }
            }
        }

        const float denom = __ldg(d + int64_t(row) * lr_plane + i);
        const int32_t first_b = (KB == 1) ? 0 : kb;
        const int32_t last_b = (KB == 1) ? B : (kb + 1);

        for (int32_t b = first_b; b < last_b; ++b) {
            const int64_t bc = int64_t(b) * C + c;
            float2 grads[N_ALIAS];
            float2 sum_fg = make_float2(0.f, 0.f);
#pragma unroll
            for (int j = 0; j < N_ALIAS; ++j) {
                grads[j] = f2_scale(__ldg(u_grad + bc * hr_plane + offsets[j]), inv_hw);
                const float2 fk = mirrors[j] ? f2_conj(filters[j]) : filters[j];
                const float2 gf = mirrors[j] ? f2_conj(grads[j]) : grads[j];
                sum_fg = f2_add(sum_fg, f2_mul(fk, gf));
            }
            const float2 r_tilde = f2_div_scalar(sum_fg, denom);
            const float2 r_div = f2_div_scalar(r_tilde, count_f);

            if constexpr (NEAREST) {
                if (gy) {
                    float2 gx_acc = r_tilde;
#pragma unroll
                    for (int j = 0; j < N_ALIAS; ++j) {
                        const float2 fk = mirrors[j] ? f2_conj(filters[j]) : filters[j];
                        const float2 gf = mirrors[j] ? f2_conj(grads[j]) : grads[j];
                        const float2 gp_full = f2_sub(gf, f2_cmul_conj_a(fk, r_div));
                        gx_acc = f2_add(gx_acc, f2_cmul_conj_a(phi_full[j], gp_full));
                    }
                    gy[bc * lr_plane + i] = gx_acc;
                }
            } else {
                if (gy)
                    gy[bc * lr_plane + i] = r_tilde;
                if (gp) {
#pragma unroll
                    for (int j = 0; j < N_ALIAS; ++j) {
                        if (skip_mirror && mirrors[j])
                            continue;
                        const float2 r_ref = mirrors[j] ? f2_conj(r_div) : r_div;
                        gp[bc * hr_plane + offsets[j]] =
                            f2_sub(grads[j], f2_cmul_conj_a(filters[j], r_ref));
                    }
                }
            }

            if (gk_row || need_b) {
                const float2 corr = __ldg(q + bc * lr_plane + i);
                const float gd_val = -fmaf(r_tilde.x, corr.x, r_tilde.y * corr.y);
                if (need_b)
                    gd_acc += static_cast<double>(gd_val) * lr_mult;
                if (gk_row) {
                    const float gd_div = gd_val / count_f;
                    float2 y_val = make_float2(0.f, 0.f);
                    if constexpr (NEAREST)
                        y_val = __ldg(y + bc * lr_plane + i);
#pragma unroll
                    for (int j = 0; j < N_ALIAS; ++j) {
                        if (skip_mirror && mirrors[j])
                            continue;
                        const float2 c_ref = mirrors[j] ? f2_conj(corr) : corr;
                        const float2 r_ref = mirrors[j] ? f2_conj(r_div) : r_div;
                        float2 pr_stored;
                        if constexpr (NEAREST) {
                            const float2 phi_st = mirrors[j] ? f2_conj(phi_full[j]) : phi_full[j];
                            const float2 y_ref = mirrors[j] ? f2_conj(y_val) : y_val;
                            pr_stored = f2_mul(phi_st, y_ref);
                        } else {
                            pr_stored = __ldg(p + bc * hr_plane + offsets[j]);
                        }
                        const float2 term = f2_add(
                            f2_sub(f2_cmul_conj_a(grads[j], c_ref),
                                   f2_cmul_conj_a(pr_stored, r_ref)),
                            f2_scale(filters[j], 2.0f * gd_div));
                        gk_acc[j] = f2_add(gk_acc[j], term);
                    }
                }
            }
        }

        if (gk_row) {
#pragma unroll
            for (int j = 0; j < N_ALIAS; ++j) {
                if (skip_mirror && mirrors[j])
                    continue;
                gk_row[int64_t(row) * hr_plane + offsets[j]] = gk_acc[j];
            }
        }
    }

    if (need_b)
        block_reduce_gd256(gd_acc, s_gd, gd_partials,
                           int64_t(kb) * tiles_x + blockIdx.x, C, c);
}

} // namespace

void s1_shared_taps_forward_inplace_cuda(
    at::Tensor &z, const at::Tensor &tab, const at::Tensor &twid,
    const at::Tensor &lam, int64_t B, int64_t C, int64_t KB,
    int64_t H, int64_t W, int kh, int64_t KC,
    const at::Tensor &fb_exact, const at::Tensor &needs_df64) {
    c10::cuda::CUDAGuard guard(z.device());
    auto stream = c10::cuda::getCurrentCUDAStream(z.get_device());
    const int64_t wh = W / 2 + 1;
    const int64_t n_hw = H * W;
    const float inv_hw = ((n_hw & (n_hw - 1)) == 0)
        ? static_cast<float>(1.0 / static_cast<double>(n_hw))
        : 1.0f;
    const dim3 block(32, 8);
    const dim3 grid(static_cast<unsigned>((wh + 31) / 32),
                    static_cast<unsigned>(KB * C));
    auto *z_p = reinterpret_cast<float2 *>(z.data_ptr());
    const auto *tab_p = reinterpret_cast<const float2 *>(tab.data_ptr());
    const auto *tw_p = reinterpret_cast<const float2 *>(twid.data_ptr());
    const auto *lam_p = lam.data_ptr<float>();
    const auto *fb_p = fb_exact.defined() ? reinterpret_cast<const float2 *>(fb_exact.const_data_ptr()) : nullptr;
    const int *flag_p = needs_df64.defined() ? needs_df64.const_data_ptr<int>() : nullptr;
    if (kh == 3)
        s1_shared_taps_fwd_inplace_kernel<3><<<grid, block, 0, stream>>>(z_p, tab_p, tw_p, lam_p, B, C, KB, KC, H, wh, inv_hw, fb_p, flag_p);
    else if (kh == 5)
        s1_shared_taps_fwd_inplace_kernel<5><<<grid, block, 0, stream>>>(z_p, tab_p, tw_p, lam_p, B, C, KB, KC, H, wh, inv_hw, fb_p, flag_p);
    else
        s1_shared_taps_fwd_inplace_kernel<7><<<grid, block, 0, stream>>>(z_p, tab_p, tw_p, lam_p, B, C, KB, KC, H, wh, inv_hw, fb_p, flag_p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::pair<at::Tensor, at::Tensor> s1_shared_taps_backward_inplace_cuda(
    at::Tensor &u_spec, const at::Tensor &y_spec, const at::Tensor &tab,
    const at::Tensor &twid, const at::Tensor &lam, int64_t B, int64_t C,
    int64_t KB, int64_t H, int64_t W, int kh,
    bool need_x, bool need_k, bool need_b, int64_t KC,
    const at::Tensor &fb_exact, const at::Tensor &needs_df64) {
    c10::cuda::CUDAGuard guard(u_spec.device());
    auto stream = c10::cuda::getCurrentCUDAStream(u_spec.get_device());
    const int64_t wh = W / 2 + 1;
    const int64_t col_tiles = (wh + 31) / 32;
    const float inv_hw = static_cast<float>(1.0 / (static_cast<double>(H) * static_cast<double>(W)));
    auto grad_tab = need_k
        ? at::empty({KB * C, wh, kh}, u_spec.options().dtype(at::kComplexFloat))
        : at::Tensor();
    auto grad_lam = need_b
        ? at::empty({KB * col_tiles, C}, u_spec.options().dtype(at::kDouble))
        : at::Tensor();

    const dim3 block(32, 8);
    const dim3 grid(static_cast<unsigned>(col_tiles), static_cast<unsigned>(KB * C));
    auto *u_p = reinterpret_cast<float2 *>(u_spec.data_ptr());
    const auto *y_p = y_spec.defined() ? reinterpret_cast<const float2 *>(y_spec.data_ptr()) : nullptr;
    const auto *tab_p = reinterpret_cast<const float2 *>(tab.data_ptr());
    const auto *tw_p = reinterpret_cast<const float2 *>(twid.data_ptr());
    const auto *lam_p = lam.data_ptr<float>();
    const auto *fb_p = fb_exact.defined() ? reinterpret_cast<const float2 *>(fb_exact.const_data_ptr()) : nullptr;
    const int *flag_p = needs_df64.defined() ? needs_df64.const_data_ptr<int>() : nullptr;
    auto *gt_p = need_k ? reinterpret_cast<float2 *>(grad_tab.data_ptr()) : nullptr;
    auto *gl_p = need_b ? grad_lam.data_ptr<double>() : nullptr;

    if (kh == 3)
        s1_shared_taps_bwd_inplace_kernel<3><<<grid, block, 0, stream>>>(
            u_p, y_p, tab_p, tw_p, lam_p, gt_p, gl_p, B, C, KB, KC, H, W, wh, col_tiles, inv_hw, need_x, need_k, need_b, fb_p, flag_p);
    else if (kh == 5)
        s1_shared_taps_bwd_inplace_kernel<5><<<grid, block, 0, stream>>>(
            u_p, y_p, tab_p, tw_p, lam_p, gt_p, gl_p, B, C, KB, KC, H, W, wh, col_tiles, inv_hw, need_x, need_k, need_b, fb_p, flag_p);
    else
        s1_shared_taps_bwd_inplace_kernel<7><<<grid, block, 0, stream>>>(
            u_p, y_p, tab_p, tw_p, lam_p, gt_p, gl_p, B, C, KB, KC, H, W, wh, col_tiles, inv_hw, need_x, need_k, need_b, fb_p, flag_p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {grad_tab, grad_lam};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> spatial_spectral_forward_cuda(
    const at::Tensor &fy, const at::Tensor &fx0, const at::Tensor &fb,
    const at::Tensor &lam, const at::Tensor &twid, const at::Tensor &uz,
    int64_t H, int64_t W, int64_t s, bool shared, bool nearest) {
    c10::cuda::CUDAGuard guard(fy.device());
    auto stream = c10::cuda::getCurrentCUDAStream(fy.get_device());
    const int64_t B = fy.size(0), C = fy.size(1), KB = fb.size(0), KC = fb.size(1);
    const int64_t Hs = H * s, Ws = W * s, lr_plane = H * (W / 2 + 1);
    const int64_t n_hr = Hs * Ws;
    const bool pow2_hr = (n_hr & (n_hr - 1)) == 0;
    const float inv_hw = pow2_hr
        ? static_cast<float>(1.0 / static_cast<double>(n_hr))
        : 1.0f;

    auto y = plain(fy);
    auto p = nearest ? at::Tensor() : (shared ? y : plain(fx0));
    auto k = plain(fb);
    auto l = plain(lam);
    auto out = at::empty({B, C, Hs, Ws / 2 + 1}, y.options());
    auto d = at::empty({KB, C, H, W / 2 + 1}, l.options());
    const dim3 grid(static_cast<unsigned>((lr_plane + 255) / 256),
                    static_cast<unsigned>(KB * C));

    if (s == 1) {
        spatial_s1_fwd_planes_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const float2 *>(y.data_ptr()),
            reinterpret_cast<const float2 *>(p.data_ptr()),
            reinterpret_cast<const float2 *>(k.data_ptr()),
            l.data_ptr<float>(),
            reinterpret_cast<float2 *>(out.data_ptr()),
            d.data_ptr<float>(), lr_plane, B, C, KB, KC, inv_hw);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {out, at::Tensor(), d};
    }

    auto q = at::empty(y.sizes(), y.options());
    const auto *y_p = reinterpret_cast<const float2 *>(y.data_ptr());
    const auto *p_p = nearest ? nullptr : reinterpret_cast<const float2 *>(p.data_ptr());
    const auto *k_p = reinterpret_cast<const float2 *>(k.data_ptr());
    const auto *l_p = l.data_ptr<float>();
    const auto *tw_p = nearest ? reinterpret_cast<const float2 *>(twid.data_ptr()) : nullptr;
    const auto *uz_p = nearest ? reinterpret_cast<const float2 *>(uz.data_ptr()) : nullptr;
    auto *out_p = reinterpret_cast<float2 *>(out.data_ptr());
    auto *q_p = reinterpret_cast<float2 *>(q.data_ptr());
    auto *d_p = d.data_ptr<float>();

    if (s == 2) {
        if (nearest)
            spatial_alias_fwd_planes_kernel<2, true><<<grid, 256, 0, stream>>>(
                y_p, p_p, k_p, l_p, tw_p, uz_p, out_p, q_p, d_p,
                static_cast<int32_t>(lr_plane), static_cast<int32_t>(B),
                static_cast<int32_t>(C), static_cast<int32_t>(H),
                static_cast<int32_t>(W), static_cast<int32_t>(KB),
                static_cast<int32_t>(KC), inv_hw);
        else
            spatial_alias_fwd_planes_kernel<2, false><<<grid, 256, 0, stream>>>(
                y_p, p_p, k_p, l_p, tw_p, uz_p, out_p, q_p, d_p,
                static_cast<int32_t>(lr_plane), static_cast<int32_t>(B),
                static_cast<int32_t>(C), static_cast<int32_t>(H),
                static_cast<int32_t>(W), static_cast<int32_t>(KB),
                static_cast<int32_t>(KC), inv_hw);
    } else {
        if (nearest)
            spatial_alias_fwd_planes_kernel<3, true><<<grid, 256, 0, stream>>>(
                y_p, p_p, k_p, l_p, tw_p, uz_p, out_p, q_p, d_p,
                static_cast<int32_t>(lr_plane), static_cast<int32_t>(B),
                static_cast<int32_t>(C), static_cast<int32_t>(H),
                static_cast<int32_t>(W), static_cast<int32_t>(KB),
                static_cast<int32_t>(KC), inv_hw);
        else
            spatial_alias_fwd_planes_kernel<3, false><<<grid, 256, 0, stream>>>(
                y_p, p_p, k_p, l_p, tw_p, uz_p, out_p, q_p, d_p,
                static_cast<int32_t>(lr_plane), static_cast<int32_t>(B),
                static_cast<int32_t>(C), static_cast<int32_t>(H),
                static_cast<int32_t>(W), static_cast<int32_t>(KB),
                static_cast<int32_t>(KC), inv_hw);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, q, d};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
spatial_spectral_backward_cuda(
    const at::Tensor &u_grad, const at::Tensor &fy, const at::Tensor &fx0,
    const at::Tensor &fb, const at::Tensor &q0, const at::Tensor &d0,
    const at::Tensor &twid, const at::Tensor &uz, int64_t H, int64_t W,
    int64_t s, bool shared, bool nearest, bool need_y, bool need_p,
    bool need_k, bool need_b) {
    c10::cuda::CUDAGuard guard(u_grad.device());
    auto stream = c10::cuda::getCurrentCUDAStream(u_grad.get_device());
    auto u = plain(u_grad);
    auto k = plain(fb);
    auto d = plain(d0);
    const int64_t B = u.size(0), C = u.size(1), KB = k.size(0), KC = k.size(1);
    const int64_t Hs = H * s, Ws = W * s, sw = W / 2 + 1, lr_plane = H * sw;
    const int64_t tiles_x = (lr_plane + 255) / 256;
    const float inv_hw = static_cast<float>(1.0 / (static_cast<double>(Hs) * static_cast<double>(Ws)));
    const dim3 grid(static_cast<unsigned>(tiles_x), static_cast<unsigned>(KB * C));

    if (s == 1) {
        const bool want_gy = need_y && !shared;
        const bool want_gp = need_p || (shared && need_y);
        auto y = (need_k || need_b) ? plain(fy) : at::Tensor();
        auto p = (need_k || need_b) ? (shared ? y : plain(fx0)) : at::Tensor();
        auto gy = want_gy ? at::empty({B, C, H, sw}, u.options()) : at::Tensor();
        auto gp = want_gp ? at::empty({B, C, H, sw}, u.options()) : at::Tensor();
        auto gk_row = need_k ? at::empty({KB, C, H, sw}, u.options()) : at::Tensor();
        auto gd_partials = need_b
            ? at::empty({KB * tiles_x, C}, d.options().dtype(at::kDouble))
            : at::Tensor();

        spatial_s1_bwd_planes_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const float2 *>(u.data_ptr()),
            y.defined() ? reinterpret_cast<const float2 *>(y.data_ptr()) : nullptr,
            p.defined() ? reinterpret_cast<const float2 *>(p.data_ptr()) : nullptr,
            reinterpret_cast<const float2 *>(k.data_ptr()),
            d.data_ptr<float>(),
            gy.defined() ? reinterpret_cast<float2 *>(gy.data_ptr()) : nullptr,
            gp.defined() ? reinterpret_cast<float2 *>(gp.data_ptr()) : nullptr,
            gk_row.defined() ? reinterpret_cast<float2 *>(gk_row.data_ptr()) : nullptr,
            gd_partials.defined() ? gd_partials.data_ptr<double>() : nullptr,
            lr_plane, W, sw, tiles_x, B, C, KB, KC, inv_hw, shared, need_b);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        at::Tensor gk = need_k ? (KC == C ? gk_row : gk_row.sum(1, true)) : at::Tensor();
        return {shared ? (need_y ? gp : at::Tensor()) : gy,
                shared ? at::Tensor() : gp, gk, gd_partials};
    }

    auto q = (need_k || need_b) ? plain(q0) : at::Tensor();
    auto y = (nearest && need_k) ? plain(fy) : at::Tensor();
    auto p = (!nearest && need_k) ? plain(fx0) : at::Tensor();
    auto gy = need_y ? at::empty({B, C, H, sw}, u.options()) : at::Tensor();
    auto gp = (!nearest && need_p) ? at::empty({B, C, Hs, Ws / 2 + 1}, u.options()) : at::Tensor();
    auto gk_row = need_k ? at::empty({KB, C, Hs, Ws / 2 + 1}, u.options()) : at::Tensor();
    auto gd_partials = need_b
        ? at::empty({KB * tiles_x, C}, d.options().dtype(at::kDouble))
        : at::Tensor();

    const auto *u_p = reinterpret_cast<const float2 *>(u.data_ptr());
    const auto *y_p = y.defined() ? reinterpret_cast<const float2 *>(y.data_ptr()) : nullptr;
    const auto *p_p = p.defined() ? reinterpret_cast<const float2 *>(p.data_ptr()) : nullptr;
    const auto *k_p = reinterpret_cast<const float2 *>(k.data_ptr());
    const auto *q_p = q.defined() ? reinterpret_cast<const float2 *>(q.data_ptr()) : nullptr;
    const auto *d_p = d.data_ptr<float>();
    const auto *tw_p = nearest ? reinterpret_cast<const float2 *>(twid.data_ptr()) : nullptr;
    const auto *uz_p = nearest ? reinterpret_cast<const float2 *>(uz.data_ptr()) : nullptr;
    auto *gy_p = gy.defined() ? reinterpret_cast<float2 *>(gy.data_ptr()) : nullptr;
    auto *gp_p = gp.defined() ? reinterpret_cast<float2 *>(gp.data_ptr()) : nullptr;
    auto *gk_p = gk_row.defined() ? reinterpret_cast<float2 *>(gk_row.data_ptr()) : nullptr;
    auto *gd_p = gd_partials.defined() ? gd_partials.data_ptr<double>() : nullptr;

    if (s == 2) {
        if (nearest)
            spatial_alias_bwd_planes_kernel<2, true><<<grid, 256, 0, stream>>>(
                u_p, y_p, p_p, k_p, q_p, d_p, tw_p, uz_p, gy_p, gp_p, gk_p, gd_p,
                static_cast<int32_t>(lr_plane), static_cast<int32_t>(tiles_x),
                static_cast<int32_t>(B), static_cast<int32_t>(C),
                static_cast<int32_t>(H), static_cast<int32_t>(W),
                static_cast<int32_t>(KB), static_cast<int32_t>(KC), inv_hw, need_b);
        else
            spatial_alias_bwd_planes_kernel<2, false><<<grid, 256, 0, stream>>>(
                u_p, y_p, p_p, k_p, q_p, d_p, tw_p, uz_p, gy_p, gp_p, gk_p, gd_p,
                static_cast<int32_t>(lr_plane), static_cast<int32_t>(tiles_x),
                static_cast<int32_t>(B), static_cast<int32_t>(C),
                static_cast<int32_t>(H), static_cast<int32_t>(W),
                static_cast<int32_t>(KB), static_cast<int32_t>(KC), inv_hw, need_b);
    } else {
        if (nearest)
            spatial_alias_bwd_planes_kernel<3, true><<<grid, 256, 0, stream>>>(
                u_p, y_p, p_p, k_p, q_p, d_p, tw_p, uz_p, gy_p, gp_p, gk_p, gd_p,
                static_cast<int32_t>(lr_plane), static_cast<int32_t>(tiles_x),
                static_cast<int32_t>(B), static_cast<int32_t>(C),
                static_cast<int32_t>(H), static_cast<int32_t>(W),
                static_cast<int32_t>(KB), static_cast<int32_t>(KC), inv_hw, need_b);
        else
            spatial_alias_bwd_planes_kernel<3, false><<<grid, 256, 0, stream>>>(
                u_p, y_p, p_p, k_p, q_p, d_p, tw_p, uz_p, gy_p, gp_p, gk_p, gd_p,
                static_cast<int32_t>(lr_plane), static_cast<int32_t>(tiles_x),
                static_cast<int32_t>(B), static_cast<int32_t>(C),
                static_cast<int32_t>(H), static_cast<int32_t>(W),
                static_cast<int32_t>(KB), static_cast<int32_t>(KC), inv_hw, need_b);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    at::Tensor gk = need_k ? (KC == C ? gk_row : gk_row.sum(1, true)) : at::Tensor();
    return {gy, gp, gk, gd_partials};
}

} // namespace converse2d::half_training
