#include "half_training.h"
#include "../../core/cache.h"
#include "../../core/fp32_math.cuh"
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/complex.h>
#include <algorithm>
#include <atomic>
#include <list>
#include <memory>
#include <mutex>

namespace converse2d::half_training {
namespace {

using cf = c10::complex<float>;
using cd = c10::complex<double>;

// One-shot geometry initializer: ew64[kw, wh], twid[hs], twid_lo[hs], optional r64[kh, hs], optional uz[wh].
__global__ void psf_geom_init_kernel(
    cd *__restrict__ ew, float2 *__restrict__ twid, float2 *__restrict__ twid_lo,
    cd *__restrict__ r64, float2 *__restrict__ uz, int64_t hs, int64_t ws,
    int64_t wh, int64_t kh, int64_t kw, int64_t nearest_scale, int64_t total) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total)
        return;
    if (i < kw * wh) {
        const int64_t b = i / wh, v = i - b * wh;
        int64_t m = (v * (b - kw / 2)) % ws;
        m += m < 0 ? ws : 0;
        double sn, cs;
        sincospi(-2.0 * static_cast<double>(m) / static_cast<double>(ws), &sn, &cs);
        ew[i] = cd(cs, sn);
    }
    if (twid && i < hs) {
        double sn, cs;
        sincospi(-2.0 * static_cast<double>(i) / static_cast<double>(hs), &sn, &cs);
        const float ch = static_cast<float>(cs);
        const float sh = static_cast<float>(sn);
        twid[i] = make_float2(ch, sh);
        if (twid_lo) {
            twid_lo[i] = make_float2(static_cast<float>(cs - static_cast<double>(ch)),
                                     static_cast<float>(sn - static_cast<double>(sh)));
        }
    }
    if (r64 && i < kh * hs) {
        const int64_t a = i / hs, u = i - a * hs;
        int64_t m = (u * (a - kh / 2)) % hs;
        m += m < 0 ? hs : 0;
        double sn, cs;
        sincospi(-2.0 * static_cast<double>(m) / static_cast<double>(hs), &sn, &cs);
        r64[i] = cd(cs, sn);
    }
    if (uz && i < wh) {
        double re = 1.0, im = 0.0;
        for (int64_t r = 1; r < nearest_scale; ++r) {
            const int64_t m = (i * r) % ws;
            double sn, cs;
            sincospi(-2.0 * static_cast<double>(m) / static_cast<double>(ws), &sn, &cs);
            re += cs;
            im += sn;
        }
        uz[i] = make_float2(static_cast<float>(re), static_cast<float>(im));
    }
}

struct GeomKey {
    int dev;
    int64_t stream_id;
    int64_t hs, ws, kh, kw, nearest_scale;
    bool need_r64;
    bool operator==(const GeomKey &o) const {
        return dev == o.dev && stream_id == o.stream_id && hs == o.hs &&
               ws == o.ws && kh == o.kh && kw == o.kw &&
               nearest_scale == o.nearest_scale && need_r64 == o.need_r64;
    }
};

struct GeomCacheEntry {
    GeomKey key;
    PsfGeometry geom;
};

static std::atomic<uint64_t> g_geom_epoch{1};
std::mutex g_geom_mutex;
std::list<std::shared_ptr<const GeomCacheEntry>> g_geom_lru;
thread_local std::weak_ptr<const GeomCacheEntry> tls_last_geom;
thread_local uint64_t tls_last_geom_epoch = 0;
constexpr size_t kMaxGeomEntries = 64;

// General fallback S[kbc, a, v] = sum_{b=0..kw-1} w[kbc, a, b] * Ew[b, v] in FP64.
__global__ void psf_col_table64_kernel(
    const float *__restrict__ weight, const float *__restrict__ bias,
    const cd *__restrict__ ew, cd *__restrict__ s, float *__restrict__ lam,
    int64_t total_s, int64_t C, int64_t kh, int64_t kw, int64_t wh, double eps) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (lam && i < C) {
        const double bd = static_cast<double>(bias[i]) - 9.0;
        const double sig = 1.0 / (1.0 + exp(-bd));
        lam[i] = static_cast<float>(sig + eps);
    }
    if (i >= total_s)
        return;
    const int64_t v = i % wh, rest = i / wh;
    const int64_t a = rest % kh, kbc = rest / kh;
    const float *row = weight + (kbc * kh + a) * kw;
    double re = 0.0, im = 0.0;
    for (int64_t b = 0; b < kw; ++b) {
        const cd e = ew[b * wh + v];
        const double wb = static_cast<double>(row[b]);
        re += wb * e.real();
        im += wb * e.imag();
    }
    s[i] = cd(re, im);
}

// General fallback K_half[kbc, u, v] = c64(sum_{a=0..kh-1} R[a, u] * S[kbc, a, v]).
__global__ void psf_synthesize_half_kernel(const cd *__restrict__ r,
                                           const cd *__restrict__ s,
                                           cf *__restrict__ out, int64_t total,
                                           int64_t kh, int64_t hs, int64_t wh) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total)
        return;
    const int64_t v = i % wh, rest = i / wh;
    const int64_t u = rest % hs, kbc = rest / hs;
    const cd *col = s + kbc * kh * wh + v;
    double fr = 0.0, fi = 0.0;
    for (int64_t a = 0; a < kh; ++a) {
        const cd ra = r[a * hs + u], sa = col[a * wh];
        fr += ra.real() * sa.real() - ra.imag() * sa.imag();
        fi += ra.real() * sa.imag() + ra.imag() * sa.real();
    }
    out[i] = cf(static_cast<float>(fr), static_cast<float>(fi));
}

// Symmetric FP64 horizontal tap preparation {S_c, A_1, D_1, ..., A_c, D_c} + optional FP64 regularizer.
// out_channels == KC for compact PSF synthesis, or C for expanded ZSplit/TapsS1 tables.
__global__ void sym_tap_prep_kernel(
    const float *__restrict__ weight, const float *__restrict__ bias,
    const cd *__restrict__ ew, float2 *__restrict__ tab, float2 *__restrict__ tab_lo,
    float *__restrict__ lam, int64_t total_tab, int64_t out_channels, int64_t C,
    int64_t KC, int64_t kh, int64_t kw, int64_t wh, double eps) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (lam && i < C) {
        const double bd = static_cast<double>(bias[i]) - 9.0;
        const double sig = 1.0 / (1.0 + exp(-bd));
        lam[i] = static_cast<float>(sig + eps);
    }
    if (i >= total_tab)
        return;
    const int64_t v = i % wh, kbc = i / wh;
    const int64_t c = kbc % out_channels, kb = kbc / out_channels;
    const int64_t center = kh / 2;
    const float *kernel = weight + (kb * KC + (KC == 1 ? 0 : c)) * kh * kw;
    const auto row_spec = [&](int64_t a) {
        const float *row = kernel + a * kw;
        double re = 0.0, im = 0.0;
        for (int64_t b = 0; b < kw; ++b) {
            const cd e = ew[b * wh + v];
            const double wb = static_cast<double>(row[b]);
            re += wb * e.real();
            im += wb * e.imag();
        }
        return make_double2(re, im);
    };
    float2 *out = tab + i * kh;
    float2 *out_lo = tab_lo ? (tab_lo + i * kh) : nullptr;
    auto write_split = [&](int64_t idx, double re, double im) {
        const float rh = static_cast<float>(re);
        const float ih = static_cast<float>(im);
        out[idx] = make_float2(rh, ih);
        if (out_lo) {
            out_lo[idx] = make_float2(static_cast<float>(re - static_cast<double>(rh)),
                                      static_cast<float>(im - static_cast<double>(ih)));
        }
    };
    const auto mid = row_spec(center);
    write_split(0, mid.x, mid.y);
    for (int64_t k = 1; k <= center; ++k) {
        const auto lo = row_spec(center - k), hi = row_spec(center + k);
        write_split(2 * k - 1, lo.x + hi.x, lo.y + hi.y);
        write_split(2 * k, lo.y - hi.y, hi.x - lo.x);
    }
}

// Fast Chebyshev-symmetric PSF synthesis (eliminates 1:64 FP64 stalls on sm_120).
// When tab_lo / twid_lo are non-null, adaptively refines cancelled bins to ~48-bit df64.
template <int KH>
__global__ void psf_sym_synth_half_kernel(const float2 *__restrict__ tab,
                                          const float2 *__restrict__ tab_lo,
                                          const float2 *__restrict__ twid,
                                          const float2 *__restrict__ twid_lo,
                                          const int *__restrict__ needs_df64,
                                          const float *__restrict__ lam,
                                          float2 *__restrict__ out,
                                          int64_t total, int64_t hs,
                                          int64_t wh, int64_t kc) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total)
        return;
    const int64_t v = i % wh, rest = i / wh;
    const int64_t u = rest % hs, kbc = rest / hs;
    const int64_t col = kbc * wh + v;
    float2 ctab[KH];
#pragma unroll
    for (int m = 0; m < KH; ++m)
        ctab[m] = __ldg(tab + col * KH + m);
    const float2 t1 = __ldg(twid + u);
    float2 fb = converse2d::taps_detail::eval_taps<KH>(ctab, t1);
    const bool use_lo = (tab_lo != nullptr) && (needs_df64 == nullptr || __ldg(needs_df64) != 0);
    if (__builtin_expect(use_lo, 0)) {
        const float m = converse2d::taps_detail::taps_l1_bound<KH>(ctab);
        const float lam_v = (lam && kc > 1) ? __ldg(lam + (kbc % kc)) : 0.0f;
        if (__builtin_expect(
                fmaxf(fabsf(fb.x), fabsf(fb.y)) + lam_v <
                    converse2d::taps_detail::kTapsCancelRatio * m,
                0)) {
            fb = converse2d::taps_detail::eval_taps_df64_stream<KH>(
                ctab, tab_lo + col * KH, false, t1, __ldg(twid_lo + u));
        }
    }
    out[i] = fb;
}

// Coalesced symmetric vertical 1D adjoint for KH in {3, 5, 7}:
// Each warp owns a single kbc and 32 consecutive columns v, reading gk[kbc, u, v]
// once (instead of KH times) and accumulating 32-row FP32 FMA chunks into FP64.
template <int KH>
__global__ void psf_sym_adjoint_u_kernel(const float2 *__restrict__ gk,
                                         const float2 *__restrict__ twid,
                                         cd *__restrict__ gs, int64_t kbc_total,
                                         int64_t hs, int64_t ws, int64_t wh,
                                         bool full_scale_gk) {
    const int64_t v = int64_t(blockIdx.x) * 32 + threadIdx.x;
    const int64_t kbc = int64_t(blockIdx.y) * blockDim.y + threadIdx.y;
    if (kbc >= kbc_total || v >= wh)
        return;

    const float2 *gk_base = gk + kbc * hs * wh + v;
    double2 acc[KH];
#pragma unroll
    for (int m = 0; m < KH; ++m)
        acc[m] = make_double2(0.0, 0.0);

    for (int64_t u0 = 0; u0 < hs; u0 += 32) {
        const int64_t u_end = (u0 + 32 < hs) ? (u0 + 32) : hs;
        float2 sub[KH];
#pragma unroll
        for (int m = 0; m < KH; ++m)
            sub[m] = make_float2(0.f, 0.f);

        for (int64_t u = u0; u < u_end; ++u) {
            const float2 g = __ldg(gk_base + u * wh);
            const float2 t1 = __ldg(twid + u);
            sub[0].x += g.x;
            sub[0].y += g.y;
            if constexpr (KH >= 3) {
                sub[1].x = fmaf(t1.x, g.x, sub[1].x);
                sub[1].y = fmaf(t1.x, g.y, sub[1].y);
                sub[2].x = fmaf(t1.y, g.x, sub[2].x);
                sub[2].y = fmaf(t1.y, g.y, sub[2].y);
            }
            if constexpr (KH >= 5) {
                const float c2 = fmaf(2.0f * t1.x, t1.x, -1.0f);
                const float s2 = 2.0f * t1.x * t1.y;
                sub[3].x = fmaf(c2, g.x, sub[3].x);
                sub[3].y = fmaf(c2, g.y, sub[3].y);
                sub[4].x = fmaf(s2, g.x, sub[4].x);
                sub[4].y = fmaf(s2, g.y, sub[4].y);
                if constexpr (KH >= 7) {
                    const float c3 = fmaf(2.0f * t1.x, c2, -t1.x);
                    const float s3 = fmaf(2.0f * t1.x, s2, -t1.y);
                    sub[5].x = fmaf(c3, g.x, sub[5].x);
                    sub[5].y = fmaf(c3, g.y, sub[5].y);
                    sub[6].x = fmaf(s3, g.x, sub[6].x);
                    sub[6].y = fmaf(s3, g.y, sub[6].y);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < KH; ++m) {
            acc[m].x += static_cast<double>(sub[m].x);
            acc[m].y += static_cast<double>(sub[m].y);
        }
    }

    const double mult = (full_scale_gk && v > 0 && 2 * v != ws) ? 2.0 : 1.0;
    constexpr int center = KH / 2;
    cd *gs_col = gs + kbc * KH * wh + v;
    gs_col[center * wh] = cd(acc[0].x * mult, acc[0].y * mult);
#pragma unroll
    for (int k = 1; k <= center; ++k) {
        const double2 ga = acc[2 * k - 1], gd = acc[2 * k];
        gs_col[(center - k) * wh] = cd((ga.x - gd.y) * mult, (ga.y + gd.x) * mult);
        gs_col[(center + k) * wh] = cd((ga.x + gd.y) * mult, (ga.y - gd.x) * mult);
    }
}

// General fallback vertical 1D adjoint (handles arbitrary kh such as kh=9).
__global__ void psf_adjoint_u_general_kernel(
    const cf *__restrict__ gk, const cd *__restrict__ r, cd *__restrict__ gs,
    int64_t total, int64_t kh, int64_t hs, int64_t ws, int64_t wh,
    bool full_scale_gk) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total)
        return;
    const int64_t v = i % wh, rest = i / wh;
    const int64_t a = rest % kh, kbc = rest / kh;
    const cf *gk_col = gk + kbc * hs * wh + v;
    const cd *ra = r + a * hs;
    double re = 0.0, im = 0.0;
    for (int64_t u = 0; u < hs; ++u) {
        const cf g = gk_col[u * wh];
        const cd ru = ra[u];
        const double gx = static_cast<double>(g.real());
        const double gy = static_cast<double>(g.imag());
        re += ru.real() * gx + ru.imag() * gy;
        im += ru.real() * gy - ru.imag() * gx;
    }
    const double mult = (full_scale_gk && v > 0 && 2 * v != ws) ? 2.0 : 1.0;
    gs[i] = cd(re * mult, im * mult);
}

// Fused horizontal 1D adjoint + optional FP64 regularizer bias gradient finalizer.
__global__ void psf_adjoint_v_and_bias_kernel(
    const cd *__restrict__ gs, const cd *__restrict__ ew, float *__restrict__ gw,
    const double *__restrict__ grad_lam_partials, const float *__restrict__ bias,
    float *__restrict__ grad_bias, int64_t total_gw, int64_t lam_rows,
    int64_t C, int64_t kh, int64_t kw, int64_t wh) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gw && i < total_gw) {
        const int64_t b = i % kw, rest = i / kw;
        const int64_t a = rest % kh, kbc = rest / kh;
        const cd *gs_row = gs + (kbc * kh + a) * wh;
        const cd *ew_row = ew + b * wh;
        double acc = 0.0;
        for (int64_t v = 0; v < wh; ++v) {
            const cd g = gs_row[v], e = ew_row[v];
            acc += g.real() * e.real() + g.imag() * e.imag();
        }
        gw[i] = static_cast<float>(acc);
    }
    if (grad_bias && i >= total_gw && i < total_gw + C) {
        const int64_t c = i - total_gw;
        double glam = 0.0;
        for (int64_t r = 0; r < lam_rows; ++r)
            glam += grad_lam_partials[r * C + c];
        const double bd = static_cast<double>(bias[c]) - 9.0;
        const double sig = 1.0 / (1.0 + exp(-bd));
        grad_bias[c] = static_cast<float>(glam * sig * (1.0 - sig));
    }
}

// Single-launch Tier H2 / TapsS1 finalizer: block-cooperative (32x8) FP64
// reduction of grad_tab_partials -> grad_weight and grad_lam_partials -> grad_bias.
// Each weight block owns one (kbc, a_row) so grad_tab is read once across all kw
// columns with coalesced frequency tiles and zero a_row warp divergence.
__global__ void __launch_bounds__(256) dx_train_finalize_both_kernel(
    const cf *__restrict__ grad_tab, const cd *__restrict__ ew,
    float *__restrict__ grad_weight,
    const double *__restrict__ grad_lam_partials, const float *__restrict__ bias,
    float *__restrict__ grad_bias, int64_t w_blocks, int64_t partial_batches,
    int64_t lam_rows, int64_t C, int64_t KB, int64_t KC, int64_t kh, int64_t kw,
    int64_t wh) {
    __shared__ double s_re[8][32];
    __shared__ double s_im[8][32];
    const int tx = int(threadIdx.x);
    const int ty = int(threadIdx.y);
    const int64_t bid = int64_t(blockIdx.x);

    if (bid < w_blocks) {
        const int64_t a_row = bid % kh;
        const int64_t kbc = bid / kh;
        const int64_t kb = kbc / KC, kc_idx = kbc % KC;
        const int64_t first_b = (KB == 1) ? 0 : kb;
        const int64_t n_b = (KB == 1) ? partial_batches : 1;
        const int64_t first_c = (KC == 1) ? 0 : kc_idx;
        const int64_t n_c = (KC == 1) ? C : 1;
        const int64_t total_bc = n_b * n_c;
        const int64_t center = kh / 2;
        const int tap_mode = (a_row == center) ? 0 : ((a_row < center) ? 1 : 2);
        const int64_t k_sym = (tap_mode == 1) ? (center - a_row) : (a_row - center);

        for (int64_t b0 = 0; b0 < kw; b0 += 8) {
            const int64_t b_col = b0 + ty;
            const bool active_col = (b_col < kw);
            double acc = 0.0;

            for (int64_t v0 = 0; v0 < wh; v0 += 32) {
                const int64_t v = v0 + tx;
                double re = 0.0, im = 0.0;
                if (v < wh) {
                    if (n_c == 1) {
                        const int64_t cc = first_c;
                        for (int64_t p = ty; p < n_b; p += 8) {
                            const int64_t bb = first_b + p;
                            const cf *pt = grad_tab + ((bb * C + cc) * wh + v) * kh;
                            if (tap_mode == 0) {
                                re += static_cast<double>(pt[0].real());
                                im += static_cast<double>(pt[0].imag());
                            } else {
                                const cf ga = pt[2 * k_sym - 1], gd = pt[2 * k_sym];
                                if (tap_mode == 1) {
                                    re += static_cast<double>(ga.real()) - static_cast<double>(gd.imag());
                                    im += static_cast<double>(ga.imag()) + static_cast<double>(gd.real());
                                } else {
                                    re += static_cast<double>(ga.real()) + static_cast<double>(gd.imag());
                                    im += static_cast<double>(ga.imag()) - static_cast<double>(gd.real());
                                }
                            }
                        }
                    } else {
                        for (int64_t p = ty; p < total_bc; p += 8) {
                            const int64_t bb = first_b + (p / n_c);
                            const int64_t cc = first_c + (p % n_c);
                            const cf *pt = grad_tab + ((bb * C + cc) * wh + v) * kh;
                            if (tap_mode == 0) {
                                re += static_cast<double>(pt[0].real());
                                im += static_cast<double>(pt[0].imag());
                            } else {
                                const cf ga = pt[2 * k_sym - 1], gd = pt[2 * k_sym];
                                if (tap_mode == 1) {
                                    re += static_cast<double>(ga.real()) - static_cast<double>(gd.imag());
                                    im += static_cast<double>(ga.imag()) + static_cast<double>(gd.real());
                                } else {
                                    re += static_cast<double>(ga.real()) + static_cast<double>(gd.imag());
                                    im += static_cast<double>(ga.imag()) - static_cast<double>(gd.real());
                                }
                            }
                        }
                    }
                }
                s_re[ty][tx] = re;
                s_im[ty][tx] = im;
                __syncthreads();
                if (ty == 0 && v < wh) {
                    double tre = s_re[0][tx], tim = s_im[0][tx];
#pragma unroll
                    for (int r = 1; r < 8; ++r) {
                        tre += s_re[r][tx];
                        tim += s_im[r][tx];
                    }
                    s_re[0][tx] = tre;
                    s_im[0][tx] = tim;
                }
                __syncthreads();
                if (active_col && v < wh) {
                    const cd e = ew[b_col * wh + v];
                    acc += s_re[0][tx] * e.real() + s_im[0][tx] * e.imag();
                }
                __syncthreads();
            }

            if (active_col) {
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    acc += __shfl_down_sync(0xffffffffu, acc, off);
                }
                if (tx == 0) {
                    grad_weight[(kbc * kh + a_row) * kw + b_col] = static_cast<float>(acc);
                }
            }
        }
        return;
    }

    if (grad_bias) {
        const int64_t c = (bid - w_blocks) * 32 + tx;
        double glam = 0.0;
        if (c < C) {
            for (int64_t r = ty; r < lam_rows; r += 8) {
                glam += grad_lam_partials[r * C + c];
            }
        }
        s_re[ty][tx] = glam;
        __syncthreads();
        if (ty == 0 && c < C) {
            double total = s_re[0][tx];
#pragma unroll
            for (int r = 1; r < 8; ++r) {
                total += s_re[r][tx];
            }
            const double bd = static_cast<double>(bias[c]) - 9.0;
            const double sig = 1.0 / (1.0 + exp(-bd));
            grad_bias[c] = static_cast<float>(total * sig * (1.0 - sig));
        }
    }
}

} // namespace

void clear_half_training_cache() {
    std::lock_guard<std::mutex> lock(g_geom_mutex);
    g_geom_lru.clear();
    g_geom_epoch.fetch_add(1, std::memory_order_release);
}

PsfGeometry get_psf_geometry(int dev, int64_t hs, int64_t ws, int64_t kh,
                             int64_t kw, int64_t nearest_scale) {
    c10::cuda::CUDAGuard guard(dev);
    auto stream = c10::cuda::getCurrentCUDAStream(dev);
    const bool sym_kh = (kh == 3 || kh == 5 || kh == 7);
    const bool need_r64 = !sym_kh;
    const int64_t ns = (nearest_scale == 2 || nearest_scale == 3) ? nearest_scale : 1;
    const GeomKey key{dev, stream.id(), hs, ws, kh, kw, ns, need_r64};

    const bool cacheable =
        !converse2d::cache::graph_cache_active &&
        c10::cuda::currentStreamCaptureStatusMayInitCtx() ==
            c10::cuda::CaptureStatus::None;
    const uint64_t epoch = cacheable
        ? g_geom_epoch.load(std::memory_order_acquire)
        : 0;

    if (cacheable) {
        if (tls_last_geom_epoch == epoch) {
            if (const auto hit = tls_last_geom.lock(); hit && hit->key == key)
                return hit->geom;
        }
        std::lock_guard<std::mutex> lock(g_geom_mutex);
        for (auto it = g_geom_lru.begin(); it != g_geom_lru.end(); ++it) {
            if ((*it)->key == key) {
                g_geom_lru.splice(g_geom_lru.begin(), g_geom_lru, it);
                tls_last_geom = *it;
                tls_last_geom_epoch = epoch;
                return (*it)->geom;
            }
        }
    }

    const int64_t wh = ws / 2 + 1;
    auto opts_dev = at::TensorOptions().device(at::kCUDA, dev);
    PsfGeometry geom;
    geom.ew64 = at::empty({kw, wh}, opts_dev.dtype(at::kComplexDouble));
    geom.twid = at::empty({hs}, opts_dev.dtype(at::kComplexFloat));
    geom.twid_lo = at::empty({hs}, opts_dev.dtype(at::kComplexFloat));
    if (need_r64)
        geom.r64 = at::empty({kh, hs}, opts_dev.dtype(at::kComplexDouble));
    if (ns > 1)
        geom.uz = at::empty({wh}, opts_dev.dtype(at::kComplexFloat));

    const int64_t total = std::max(
        std::max(kw * wh, hs),
        std::max(need_r64 ? kh * hs : int64_t{0}, ns > 1 ? wh : int64_t{0}));
    psf_geom_init_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        geom.ew64.data_ptr<cd>(),
        reinterpret_cast<float2 *>(geom.twid.data_ptr()),
        reinterpret_cast<float2 *>(geom.twid_lo.data_ptr()),
        need_r64 ? geom.r64.data_ptr<cd>() : nullptr,
        ns > 1 ? reinterpret_cast<float2 *>(geom.uz.data_ptr()) : nullptr,
        hs, ws, wh, kh, kw, ns, total);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (cacheable) {
        std::lock_guard<std::mutex> lock(g_geom_mutex);
        if (epoch == g_geom_epoch.load(std::memory_order_relaxed)) {
            g_geom_lru.push_front(std::make_shared<const GeomCacheEntry>(
                GeomCacheEntry{key, geom}));
            tls_last_geom = g_geom_lru.front();
            tls_last_geom_epoch = epoch;
            while (g_geom_lru.size() > kMaxGeomEntries)
                g_geom_lru.pop_back();
        }
    }
    return geom;
}

std::pair<at::Tensor, at::Tensor> separable_psf_and_lam_forward(
    const at::Tensor &weight, const at::Tensor &bias, int64_t hs, int64_t ws,
    int64_t C, double eps, int64_t nearest_scale) {
    auto w = weight.resolve_conj().resolve_neg().contiguous();
    const bool has_bias = bias.defined();
    auto b = has_bias ? bias.resolve_conj().resolve_neg().contiguous() : at::Tensor();
    const int dev = w.get_device();
    c10::cuda::CUDAGuard guard(dev);
    auto stream = c10::cuda::getCurrentCUDAStream(dev);
    const int64_t kb = w.size(0), kc = w.size(1), kh = w.size(2), kw = w.size(3);
    const int64_t kbc = kb * kc, wh = ws / 2 + 1;
    auto geom = get_psf_geometry(dev, hs, ws, kh, kw);
    auto c64 = w.options().dtype(at::kComplexFloat);
    auto out = at::empty({kb, kc, hs, wh}, c64);
    auto lam = has_bias ? at::empty({1, C, 1, 1}, w.options().dtype(at::kFloat))
                        : at::Tensor();

    if (kh == 3 || kh == 5 || kh == 7) {
        const bool check_alias = (nearest_scale == 2 || nearest_scale == 3) &&
                                 hs % nearest_scale == 0 && ws % nearest_scale == 0;
        const int64_t total_tab = kbc * wh;
        const int64_t launch_prep = std::max(total_tab, has_bias ? C : int64_t{0});
        auto tab = at::empty({total_tab * kh}, c64);
        auto tab_lo = check_alias ? at::empty({total_tab * kh}, c64) : at::Tensor();
        auto *tab_lo_p = check_alias ? reinterpret_cast<float2 *>(tab_lo.data_ptr()) : nullptr;
        auto *tw_lo_p = check_alias ? reinterpret_cast<const float2 *>(geom.twid_lo.data_ptr()) : nullptr;
        const float *lam_p = (check_alias && has_bias) ? lam.data_ptr<float>() : nullptr;
        sym_tap_prep_kernel<<<(launch_prep + 255) / 256, 256, 0, stream>>>(
            w.data_ptr<float>(), has_bias ? b.data_ptr<float>() : nullptr,
            geom.ew64.data_ptr<cd>(),
            reinterpret_cast<float2 *>(tab.data_ptr()), tab_lo_p,
            has_bias ? lam.data_ptr<float>() : nullptr,
            total_tab, kc, C, kc, kh, kw, wh, eps);
        at::Tensor flag_t;
        if (check_alias) {
            flag_t = at::zeros({1}, w.options().dtype(at::kInt));
            converse2d::taps_detail::launch_check_alias_taps_safe(
                reinterpret_cast<const float2 *>(tab.const_data_ptr()),
                reinterpret_cast<const float2 *>(geom.twid.const_data_ptr()),
                lam_p, flag_t.data_ptr<int>(),
                kb, kc, C, hs / nearest_scale, ws / nearest_scale,
                nearest_scale, kh, stream.stream());
        }
        const int *flag_p = flag_t.defined() ? flag_t.data_ptr<int>() : nullptr;
        const int64_t total_out = kbc * hs * wh;
        const dim3 grid((total_out + 255) / 256);
        const auto *tab_p = reinterpret_cast<const float2 *>(tab.data_ptr());
        const auto *tw_p = reinterpret_cast<const float2 *>(geom.twid.data_ptr());
        auto *out_p = reinterpret_cast<float2 *>(out.data_ptr());
        if (kh == 3)
            psf_sym_synth_half_kernel<3><<<grid, 256, 0, stream>>>(tab_p, tab_lo_p, tw_p, tw_lo_p, flag_p, lam_p, out_p, total_out, hs, wh, kc);
        else if (kh == 5)
            psf_sym_synth_half_kernel<5><<<grid, 256, 0, stream>>>(tab_p, tab_lo_p, tw_p, tw_lo_p, flag_p, lam_p, out_p, total_out, hs, wh, kc);
        else
            psf_sym_synth_half_kernel<7><<<grid, 256, 0, stream>>>(tab_p, tab_lo_p, tw_p, tw_lo_p, flag_p, lam_p, out_p, total_out, hs, wh, kc);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {out, lam};
    }

    auto s = at::empty({kbc, kh, wh}, w.options().dtype(at::kComplexDouble));
    const int64_t total_s = kbc * kh * wh;
    const int64_t launch_s = std::max(total_s, has_bias ? C : int64_t{0});
    psf_col_table64_kernel<<<(launch_s + 255) / 256, 256, 0, stream>>>(
        w.data_ptr<float>(), has_bias ? b.data_ptr<float>() : nullptr,
        geom.ew64.data_ptr<cd>(), s.data_ptr<cd>(),
        has_bias ? lam.data_ptr<float>() : nullptr,
        total_s, C, kh, kw, wh, eps);
    const int64_t total_out = kbc * hs * wh;
    psf_synthesize_half_kernel<<<(total_out + 255) / 256, 256, 0, stream>>>(
        geom.r64.data_ptr<cd>(), s.data_ptr<cd>(), out.data_ptr<cf>(),
        total_out, kh, hs, wh);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, lam};
}

at::Tensor separable_psf_rfft2_forward(const at::Tensor &weight, int64_t hs,
                                       int64_t ws) {
    return separable_psf_and_lam_forward(weight, at::Tensor(), hs, ws, 0, 0.0).first;
}

std::pair<at::Tensor, at::Tensor> separable_psf_and_bias_backward(
    const at::Tensor &grad_k, const at::Tensor &grad_lam_partials,
    const at::Tensor &bias, int64_t kh, int64_t kw, int64_t hs, int64_t ws,
    int64_t C, bool need_k, bool need_b, bool full_scale_gk) {
    const int dev = need_k ? grad_k.get_device() : bias.get_device();
    c10::cuda::CUDAGuard guard(dev);
    auto stream = c10::cuda::getCurrentCUDAStream(dev);
    auto opts_f32 = at::TensorOptions().device(at::kCUDA, dev).dtype(at::kFloat);
    at::Tensor gs, gw, gb;
    PsfGeometry geom;
    int64_t total_gw = 0;

    if (need_k) {
        auto gk = grad_k.resolve_conj().resolve_neg().contiguous();
        const int64_t kb = gk.size(0), kc = gk.size(1), kbc = kb * kc, wh = ws / 2 + 1;
        geom = get_psf_geometry(dev, hs, ws, kh, kw);
        gs = at::empty({kbc, kh, wh}, opts_f32.dtype(at::kComplexDouble));
        gw = at::empty({kb, kc, kh, kw}, opts_f32);
        total_gw = kbc * kh * kw;

        if (kh == 3 || kh == 5 || kh == 7) {
            const dim3 block(32, 4);
            const dim3 grid(static_cast<unsigned>((wh + 31) / 32),
                            static_cast<unsigned>((kbc + 3) / 4));
            const auto *gk_p = reinterpret_cast<const float2 *>(gk.data_ptr());
            const auto *tw_p = reinterpret_cast<const float2 *>(geom.twid.data_ptr());
            if (kh == 3)
                psf_sym_adjoint_u_kernel<3><<<grid, block, 0, stream>>>(gk_p, tw_p, gs.data_ptr<cd>(), kbc, hs, ws, wh, full_scale_gk);
            else if (kh == 5)
                psf_sym_adjoint_u_kernel<5><<<grid, block, 0, stream>>>(gk_p, tw_p, gs.data_ptr<cd>(), kbc, hs, ws, wh, full_scale_gk);
            else
                psf_sym_adjoint_u_kernel<7><<<grid, block, 0, stream>>>(gk_p, tw_p, gs.data_ptr<cd>(), kbc, hs, ws, wh, full_scale_gk);
        } else {
            const int64_t total_gs = kbc * kh * wh;
            psf_adjoint_u_general_kernel<<<(total_gs + 255) / 256, 256, 0, stream>>>(
                gk.data_ptr<cf>(), geom.r64.data_ptr<cd>(), gs.data_ptr<cd>(),
                total_gs, kh, hs, ws, wh, full_scale_gk);
        }
    }

    int64_t lam_rows = 0;
    at::Tensor b_contig;
    if (need_b) {
        b_contig = bias.resolve_conj().resolve_neg().contiguous();
        gb = at::empty({1, C, 1, 1}, opts_f32);
        lam_rows = grad_lam_partials.numel() / C;
    }

    const int64_t launch_total = total_gw + (need_b ? C : 0);
    if (launch_total > 0) {
        const int64_t wh = ws / 2 + 1;
        psf_adjoint_v_and_bias_kernel<<<(launch_total + 127) / 128, 128, 0, stream>>>(
            need_k ? gs.data_ptr<cd>() : nullptr,
            need_k ? geom.ew64.data_ptr<cd>() : nullptr,
            need_k ? gw.data_ptr<float>() : nullptr,
            need_b ? grad_lam_partials.data_ptr<double>() : nullptr,
            need_b ? b_contig.data_ptr<float>() : nullptr,
            need_b ? gb.data_ptr<float>() : nullptr,
            total_gw, lam_rows, C, kh, kw, wh);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {gw, gb};
}

at::Tensor separable_psf_rfft2_backward(const at::Tensor &grad_k, int64_t kh,
                                        int64_t kw, int64_t hs, int64_t ws,
                                        bool full_scale_gk) {
    return separable_psf_and_bias_backward(
               grad_k, at::Tensor(), at::Tensor(), kh, kw, hs, ws, 0,
               /*need_k=*/true, /*need_b=*/false, full_scale_gk)
        .first;
}

DxTrainTapPrep dx_train_prepare_taps(const at::Tensor &weight,
                                     const at::Tensor &bias,
                                     int64_t H, int64_t W, int64_t C,
                                     double eps, int64_t nearest_scale,
                                     const at::Tensor &existing_flag) {
    auto w = weight.resolve_conj().resolve_neg().contiguous();
    auto b = bias.resolve_conj().resolve_neg().contiguous();
    const int dev = w.get_device();
    c10::cuda::CUDAGuard guard(dev);
    auto stream = c10::cuda::getCurrentCUDAStream(dev);
    const int64_t kb = w.size(0), kc = w.size(1), kh = w.size(2), kw = w.size(3);
    const int64_t wh = W / 2 + 1;
    const int64_t total_tab = kb * C * wh;
    const int64_t launch_n = std::max(total_tab, C);
    auto geom = get_psf_geometry(dev, H, W, kh, kw, nearest_scale);
    const bool want_lo = (nearest_scale == 2 || nearest_scale == 3) &&
                         H % nearest_scale == 0 && W % nearest_scale == 0;
    auto tab_lo = want_lo ? at::empty({total_tab * kh}, w.options().dtype(at::kComplexFloat))
                          : at::Tensor();
    at::Tensor flag_t;
    if (want_lo) {
        flag_t = existing_flag.defined() ? existing_flag : at::zeros({1}, w.options().dtype(at::kInt));
    }
    DxTrainTapPrep prep{
        at::empty({total_tab * kh}, w.options().dtype(at::kComplexFloat)),
        geom.twid,
        at::empty({C}, w.options().dtype(at::kFloat)),
        geom.uz,
        tab_lo,
        want_lo ? geom.twid_lo : at::Tensor(),
        flag_t,
    };
    sym_tap_prep_kernel<<<(launch_n + 255) / 256, 256, 0, stream>>>(
        w.data_ptr<float>(), b.data_ptr<float>(), geom.ew64.data_ptr<cd>(),
        reinterpret_cast<float2 *>(prep.tab.data_ptr()),
        want_lo ? reinterpret_cast<float2 *>(prep.tab_lo.data_ptr()) : nullptr,
        prep.lam.data_ptr<float>(), total_tab, C, C, kc, kh, kw, wh, eps);
    if (want_lo && !existing_flag.defined()) {
        converse2d::taps_detail::launch_check_alias_taps_safe(
            reinterpret_cast<const float2 *>(prep.tab.const_data_ptr()),
            reinterpret_cast<const float2 *>(prep.twid.const_data_ptr()),
            prep.lam.const_data_ptr<float>(), prep.needs_df64.data_ptr<int>(),
            kb, C, C, H / nearest_scale, W / nearest_scale,
            nearest_scale, kh, stream.stream());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return prep;
}

std::pair<at::Tensor, at::Tensor> dx_train_finalize_taps_and_bias(
    const at::Tensor &grad_tab_partials, const at::Tensor &grad_lam_partials,
    const at::Tensor &bias, int64_t partial_batches, int64_t C, int64_t KB,
    int64_t KC, int64_t kh, int64_t kw, int64_t H, int64_t W, bool need_k,
    bool need_b) {
    const int dev = bias.get_device();
    c10::cuda::CUDAGuard guard(dev);
    auto stream = c10::cuda::getCurrentCUDAStream(dev);
    auto f32 = bias.options().dtype(at::kFloat);
    const int64_t wh = W / 2 + 1;
    PsfGeometry geom;
    at::Tensor gw, gb, b_contig;
    if (need_k) {
        geom = get_psf_geometry(dev, H, W, kh, kw);
        gw = at::empty({KB, KC, kh, kw}, f32);
    }
    int64_t lam_rows = 0;
    if (need_b) {
        b_contig = bias.resolve_conj().resolve_neg().contiguous();
        gb = at::empty({1, C, 1, 1}, f32);
        lam_rows = grad_lam_partials.numel() / C;
    }
    const int64_t w_blocks = need_k ? (KB * KC * kh) : 0;
    const int64_t b_blocks = need_b ? ((C + 31) / 32) : 0;
    const int64_t total_blocks = w_blocks + b_blocks;
    if (total_blocks > 0) {
        const dim3 grid(static_cast<unsigned>(total_blocks));
        const dim3 block(32, 8);
        dx_train_finalize_both_kernel<<<grid, block, 0, stream>>>(
            need_k ? grad_tab_partials.data_ptr<cf>() : nullptr,
            need_k ? geom.ew64.data_ptr<cd>() : nullptr,
            need_k ? gw.data_ptr<float>() : nullptr,
            need_b ? grad_lam_partials.data_ptr<double>() : nullptr,
            need_b ? b_contig.data_ptr<float>() : nullptr,
            need_b ? gb.data_ptr<float>() : nullptr,
            w_blocks, partial_batches, lam_rows, C, KB, KC, kh, kw, wh);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {gw, gb};
}

} // namespace converse2d::half_training
