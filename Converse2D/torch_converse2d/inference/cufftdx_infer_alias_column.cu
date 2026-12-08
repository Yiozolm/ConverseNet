// Alias-coupled three-pass cuFFTDx column fusion for s in {2, 3}
// (fixed_filter_launch.h). Supports explicit prior x0 and implicit nearest prior
// (when taps.uz != nullptr) with register-vertical alias reduction and G=4 sector alignment.
// No ATen headers; see fixed_filter_launch.h.
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#include "cufftdx_infer.h"

#include <algorithm>

#ifdef CONVERSE2D_WITH_CUFFTDX
#include "../core/cufftdx_alias.cuh"
#include "../core/cufftdx_tma.cuh"

#ifndef CONVERSE2D_FIXED_FILTER_SM
#define CONVERSE2D_FIXED_FILTER_SM 800
#endif

namespace converse2d::fixed_filter {
namespace {
namespace dx = converse2d::dx;
namespace tma = converse2d::tma;
constexpr unsigned ARCH = CONVERSE2D_FIXED_FILTER_SM;

template <class P>
__device__ __forceinline__ void alias_scalar_load_tile(
    typename P::complex_type *buf, const typename P::complex_type *zp,
    unsigned tid, unsigned w0, unsigned W, unsigned lr_half, unsigned pitch) {
    using C = typename P::complex_type;
    const unsigned Ws = W * P::S;
    const unsigned Ws_half = Ws / 2u;
    for (unsigned e = tid; e < P::height * P::F; e += P::threads) {
        const unsigned u = e / P::F, f = e - u * P::F;
        const unsigned b = f / P::G_, g = f - b * P::G_;
        const unsigned w = w0 + g;
        if (w < lr_half) {
            const unsigned v_full = w + b * W;
            const bool mirrored = v_full > Ws_half;
            const unsigned v_stored = mirrored ? (Ws - v_full) : v_full;
            C val = zp[static_cast<size_t>(u) * pitch + v_stored];
            if (mirrored)
                val.y = -val.y;
            tma::tma_c_ref<P::SWIZZLE, P::G_>(buf + b * P::slab_elems, u, g) = val;
        }
    }
}

template <class P>
__device__ __forceinline__ void alias_scalar_store_tile(
    const typename P::complex_type *buf, typename P::complex_type *zp,
    unsigned tid, unsigned w0, unsigned W, unsigned lr_half, unsigned pitch) {
    using C = typename P::complex_type;
    const unsigned Ws = W * P::S;
    const unsigned Ws_half = Ws / 2u;
    for (unsigned e = tid; e < P::height * P::F; e += P::threads) {
        const unsigned u = e / P::F, f = e - u * P::F;
        const unsigned b = f / P::G_, g = f - b * P::G_;
        const unsigned wg = w0 + g;
        if (wg < lr_half) {
            const unsigned v_full = wg + b * W;
            const bool mirrored = v_full > Ws_half;
            if (!mirrored || (wg > 0u && 2u * wg < W)) {
                const unsigned v_stored = mirrored ? (Ws - v_full) : v_full;
                C val = tma::tma_c_cref<P::SWIZZLE, P::G_>(buf + b * P::slab_elems, u, g);
                if (mirrored)
                    val.y = -val.y;
                zp[static_cast<size_t>(u) * pitch + v_stored] = val;
            }
        }
    }
}

template <class P, int KH, bool NEAREST>
__device__ __forceinline__ void alias_load_taps_smem(
    const dx::AliasColArgs &a, float2 *stab, float2 *suz, unsigned tid,
    unsigned gplane, unsigned w0) {
    constexpr unsigned F = P::F, G = P::G_;
    const unsigned Ws = a.W * P::S;
    const unsigned Ws_half = Ws / 2u;
    if (tid < F) {
        const unsigned b = tid / G, g = tid - b * G;
        const unsigned w = w0 + g;
        if (w < a.lr_half) {
            const unsigned v_full = w + b * a.W;
            const bool mirrored = v_full > Ws_half;
            const unsigned v_stored = mirrored ? (Ws - v_full) : v_full;
            if constexpr (NEAREST)
                suz[tid] = taps_detail::nearest_horizontal_factor(a.uz, v_stored, mirrored);
            const size_t col = static_cast<size_t>(gplane) * a.hr_half + v_stored;
            float2 sc = __ldg(&a.tab[col * KH]);
            if (mirrored)
                sc.y = -sc.y;
            stab[tid * KH] = sc;
#pragma unroll
            for (int k = 1; k <= KH / 2; ++k) {
                float2 ak = __ldg(&a.tab[col * KH + 2 * k - 1]);
                float2 dk = __ldg(&a.tab[col * KH + 2 * k]);
                if (mirrored) {
                    ak.y = -ak.y;
                    dk.x = -dk.x;
                }
                stab[tid * KH + 2 * k - 1] = ak;
                stab[tid * KH + 2 * k] = dk;
            }
        }
    }
}

template <class P, int KH, bool NEAREST>
__device__ __forceinline__ void alias_spectral_solve(
    typename P::complex_type (&reg)[P::storage], const float2 *stab, const float2 *stwid,
    const float2 *suz, const float2 *fy_smem, dx::Part3 *part_smem,
    const dx::AliasColArgs &a, unsigned tx, unsigned f_lane, unsigned g_lane,
    unsigned c, bool active) {
    using C = typename P::complex_type;
    constexpr unsigned HS = P::height, S = P::S, G = P::G_, F = P::F;
    constexpr unsigned EPT = P::EPT_, K_SUB = P::K_SUB, PADG = P::PADG;
    float2 fb_reg[EPT];
    float2 fy_reg[NEAREST ? K_SUB : 1];
    if (active) {
        float2 tw_reg[EPT];
        if constexpr (EPT % 4u == 0u && HS % 4u == 0u) {
            constexpr unsigned Q = EPT / 4u;
#pragma unroll
            for (unsigned i = 0; i < Q; ++i) {
                const float2 t0 = stwid[tx + i * P::TX];
                tw_reg[i] = t0;
                tw_reg[i + Q] = make_float2(t0.y, -t0.x);
                tw_reg[i + 2u * Q] = make_float2(-t0.x, -t0.y);
                tw_reg[i + 3u * Q] = make_float2(-t0.y, t0.x);
            }
        } else if constexpr (EPT % 2u == 0u && HS % 2u == 0u) {
            constexpr unsigned Q = EPT / 2u;
#pragma unroll
            for (unsigned i = 0; i < Q; ++i) {
                const float2 t0 = stwid[tx + i * P::TX];
                tw_reg[i] = t0;
                tw_reg[i + Q] = make_float2(-t0.x, -t0.y);
            }
        } else {
#pragma unroll
            for (unsigned i = 0; i < EPT; ++i)
                tw_reg[i] = stwid[tx + i * P::TX];
        }
        float2 ctab_local[KH];
#pragma unroll
        for (int k = 0; k < KH; ++k)
            ctab_local[k] = stab[f_lane * KH + k];
#pragma unroll
        for (unsigned i = 0; i < EPT; ++i)
            fb_reg[i] = dx::eval_taps<KH>(ctab_local, tw_reg[i]);
#pragma unroll
        for (unsigned m = 0; m < K_SUB; ++m) {
            float sr = 0.f, si = 0.f, pw = 0.f;
            if constexpr (NEAREST) {
                const unsigned h = tx + m * P::TX;
                fy_reg[m] = fy_smem[h * PADG + g_lane];
            }
#pragma unroll
            for (unsigned di = 0; di < S; ++di) {
                const unsigned idx = m + di * K_SUB;
                if constexpr (NEAREST) {
                    const auto u = taps_detail::nearest_repeat_factor<S>(tw_reg[idx]);
                    const auto p = dx::cmul(fy_reg[m], dx::cmul(u, suz[f_lane]));
                    reg[idx] = C{p.x, p.y};
                }
                const C x0 = reg[idx];
                const float2 fb = fb_reg[idx];
                sr = fmaf(fb.x, x0.x, fmaf(-fb.y, x0.y, sr));
                si = fmaf(fb.x, x0.y, fmaf(fb.y, x0.x, si));
                pw = fmaf(fb.x, fb.x, fmaf(fb.y, fb.y, pw));
            }
            part_smem[(m * F + f_lane) * P::TX + tx] = dx::Part3{sr, si, pw};
        }
    }
    __syncthreads();

    if (active) {
        const float lam = __ldg(a.lamv + c);
        constexpr float s2 = static_cast<float>(S * S);
#pragma unroll
        for (unsigned m = 0; m < K_SUB; ++m) {
            const unsigned h = tx + m * P::TX;
            float total_sr = 0.f, total_si = 0.f, total_pw = 0.f;
#pragma unroll
            for (unsigned dj = 0; dj < S; ++dj) {
                const dx::Part3 p = part_smem[(m * F + (dj * G + g_lane)) * P::TX + tx];
                total_sr += p.sr;
                total_si += p.si;
                total_pw += p.pw;
            }
            const float2 fy = NEAREST ? fy_reg[m] : fy_smem[h * PADG + g_lane];
            const float den = total_pw / s2 + lam;
            const float qr = (fy.x - total_sr / s2) / den;
            const float qi = (fy.y - total_si / s2) / den;
#pragma unroll
            for (unsigned di = 0; di < S; ++di) {
                const unsigned idx = m + di * K_SUB;
                const C x0 = reg[idx];
                const float2 fb = fb_reg[idx];
                const float vr = NEAREST ? fmaf(fb.x, qr, fmaf(fb.y, qi, x0.x))
                                         : x0.x + fmaf(fb.x, qr, fb.y * qi);
                const float vi = NEAREST ? fmaf(fb.x, qi, fmaf(-fb.y, qr, x0.y))
                                         : x0.y + fmaf(fb.x, qi, -fb.y * qr);
                reg[idx] = C{vr * a.inv_hw, vi * a.inv_hw};
            }
        }
    }
    __syncthreads();
}

template <class P, int KH, bool NEAREST, bool USE_PDL>
#ifdef __CUDA_ARCH__
__global__ void __launch_bounds__(
    P::threads, NEAREST ? P::nearest_min_blocks_1buf(__CUDA_ARCH__)
                        : P::min_blocks_1buf(__CUDA_ARCH__))
#else
__global__ void __launch_bounds__(P::threads, 1)
#endif
    alias_column_taps_tma_1buf_kernel(const __grid_constant__ CUtensorMap tmap,
                                      const __grid_constant__ CUtensorMap tmap_pad,
                                      const dx::AliasColArgs a) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    using ColF = typename P::ColF;
    using ColI = typename P::ColI;
    using C = typename P::complex_type;
    constexpr unsigned HS = P::height;
    constexpr unsigned S = P::S;
    constexpr unsigned G = P::G_;
    constexpr unsigned H = P::H_LR;
    constexpr unsigned EPT = P::EPT_;
    constexpr unsigned PADG = P::PADG;

    extern __shared__ __align__(128) unsigned char smem[];
    C *tile = reinterpret_cast<C *>(smem);
    float2 *stab = reinterpret_cast<float2 *>(smem + P::buf_bytes);
    float2 *stwid = reinterpret_cast<float2 *>(smem + P::buf_bytes + P::tap_bytes);
    uint64_t *mbar = reinterpret_cast<uint64_t *>(
        smem + P::buf_bytes + P::tap_bytes + P::twid_bytes);
    float2 *suz = reinterpret_cast<float2 *>(smem + P::smem_1buf);

    const unsigned tid = dx::column_tid<ColF>();
    const unsigned tx = tid % P::TX, f_lane = tid / P::TX;
    const unsigned b_lane = f_lane / G, g_lane = f_lane - b_lane * G;
    const unsigned plane = blockIdx.y;
    const unsigned w0 = blockIdx.x * G;
    const unsigned gplane = a.batch_kernels
                                ? (plane + a.plane_offset)
                                : (plane + a.plane_offset) % a.channels;
    const unsigned c = (plane + a.plane_offset) % a.channels;
    const bool active = (w0 + g_lane) < a.lr_half;
    const bool clean = tma::alias_group_is_tma_clean<S, G>(w0, a.W, a.lr_half);
    const unsigned Ws = a.W * S;
    const unsigned Ws_half = Ws / 2u;
    const unsigned last_v_lo = w0 + (S - 1u) * a.W;
    const unsigned last_v_hi = last_v_lo + (G - 1u);
    const unsigned last_x = (last_v_lo > Ws_half) ? (Ws - last_v_hi) : last_v_lo;
    const bool last_odd = clean && ((last_x & 1u) != 0u);
    const bool my_is_odd_last = last_odd && (b_lane == S - 1u);
    const bool branch_mirrored = clean && ((w0 + b_lane * a.W) > Ws_half);
    const unsigned g_smem = branch_mirrored ? (G - 1u - g_lane) : g_lane;

    C *zp = reinterpret_cast<C *>(a.z) + static_cast<size_t>(plane) * HS * a.pitch;
    const float2 *fyp = a.fy + static_cast<size_t>(plane) * H * a.lr_half;

    if (tid == 0u) {
        tma::tma_init_mbar(mbar, 1u);
        tma::tma_fence_mbar_init();
    }
    alias_load_taps_smem<P, KH, NEAREST>(a, stab, suz, tid, gplane, w0);
    for (unsigned e = tid; e < P::TW_N; e += P::threads)
        stwid[e] = __ldg(&a.twid[e]);
    __syncthreads();

    if constexpr (USE_PDL) {
        cudaGridDependencySynchronize();
    }

    dx::Part3 *part_smem = reinterpret_cast<dx::Part3 *>(smem);
    float2 *fy_smem = reinterpret_cast<float2 *>(smem + P::part_bytes);
    const auto load_fy = [&] {
        for (unsigned e = tid; e < H * G; e += P::threads) {
            const unsigned h = e / G, g = e - h * G;
            if (w0 + g < a.lr_half)
                fy_smem[h * PADG + g] =
                    __ldg(fyp + static_cast<size_t>(h) * a.lr_half + w0 + g);
        }
    };

    C reg[P::storage];
    if constexpr (NEAREST) {
#pragma unroll
        for (unsigned i = 0; i < EPT; ++i)
            reg[i] = C{0.f, 0.f};
        load_fy();
        __syncthreads();
    } else {
        if (clean) {
            if (tid == 0u) {
                uint64_t tok = 0;
                tma::issue_alias_g2s<P>(tile, &tmap, &tmap_pad, w0, plane, a.W, true, mbar, tok);
                tma::tma_wait_mbar(mbar, tok);
            }
        } else {
            alias_scalar_load_tile<P>(tile, zp, tid, w0, a.W, a.lr_half, a.pitch);
        }
        __syncthreads();

        const C *my_slab = tile + b_lane * P::slab_elems;
#pragma unroll
        for (unsigned i = 0; i < EPT; ++i) {
            const unsigned row = tx + i * P::TX;
            C val{0.f, 0.f};
            if (active) {
                if (my_is_odd_last)
                    val = my_slab[row * P::G_PAD + (g_smem + 1u)];
                else
                    val = tma::tma_c_cref<P::SWIZZLE, G>(my_slab, row, g_smem);
                if (branch_mirrored)
                    val.y = -val.y;
            }
            reg[i] = val;
        }
        __syncthreads();
        ColF().execute(reg, tile);
        __syncthreads();
        load_fy();
    }

    alias_spectral_solve<P, KH, NEAREST>(reg, stab, stwid, suz, fy_smem, part_smem,
                                         a, tx, f_lane, g_lane, c, active);

    ColI().execute(reg, tile);
    __syncthreads();

    C *my_out_slab = tile + b_lane * P::slab_elems;
    if (active) {
#pragma unroll
        for (unsigned i = 0; i < EPT; ++i) {
            const unsigned row = tx + i * P::TX;
            C val = reg[i];
            if (branch_mirrored)
                val.y = -val.y;
            if (my_is_odd_last)
                my_out_slab[row * G + g_smem] = val;
            else
                tma::tma_c_ref<P::SWIZZLE, G>(my_out_slab, row, g_smem) = val;
        }
    }
    if (clean) {
        tma::tma_fence_proxy_shared();
        __syncthreads();
        if (tid == 0u)
            tma::issue_alias_s2g_even<P>(tile, &tmap, w0, plane, a.W);
        if (last_odd) {
            tma::alias_store_odd_mirrored_branch<P>(
                tile + (S - 1u) * P::slab_elems, zp, tid, last_x, a.pitch);
        }
        if (tid == 0u)
            tma::tma_wait_s2g_read<0>();
    } else {
        __syncthreads();
        alias_scalar_store_tile<P>(tile, zp, tid, w0, a.W, a.lr_half, a.pitch);
    }
    if constexpr (USE_PDL) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

template <class P, int KH, bool USE_PDL>
#ifdef __CUDA_ARCH__
__global__ void __launch_bounds__(P::threads, P::min_blocks_pipe2(__CUDA_ARCH__))
#else
__global__ void __launch_bounds__(P::threads, 1)
#endif
    alias_column_taps_tma_pipe2_kernel(const __grid_constant__ CUtensorMap tmap,
                                const __grid_constant__ CUtensorMap tmap_pad,
                                const dx::AliasColArgs a,
                                unsigned groups, unsigned total_items) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    if constexpr (P::smem_pipe2 <= dx::arch_optin_smem(__CUDA_ARCH__) &&
                  dx::column_fft_factor(P::height) == 0u && P::EPT_ < 24u) {
        using ColF = typename P::ColF;
        using ColI = typename P::ColI;
        using C = typename P::complex_type;
        constexpr unsigned EPT = P::EPT_;

        extern __shared__ __align__(128) unsigned char smem[];
        C *buf0 = reinterpret_cast<C *>(smem);
        C *buf1 = reinterpret_cast<C *>(smem + P::buf_bytes);
        float2 *stab = reinterpret_cast<float2 *>(smem + 2u * P::buf_bytes);
        float2 *stwid = reinterpret_cast<float2 *>(smem + 2u * P::buf_bytes + P::tap_bytes);
        uint64_t *mbar = reinterpret_cast<uint64_t *>(
            smem + 2u * P::buf_bytes + P::tap_bytes + P::twid_bytes);
        // Two mbarriers and the issuing thread's phase tokens share the reserved tail.
        uint64_t *tokens = mbar + 2;

        const unsigned tid = dx::column_tid<ColF>();
        const unsigned tx = tid % P::TX, f_lane = tid / P::TX;
        const unsigned b_lane = f_lane / P::G_, g_lane = f_lane - b_lane * P::G_;
        const unsigned Ws = a.W * P::S;
        const unsigned Ws_half = Ws / 2u;

        // Load vertical twiddles ONCE per persistent CTA!
        for (unsigned e = tid; e < P::TW_N; e += P::threads)
            stwid[e] = __ldg(&a.twid[e]);

        if (tid == 0u) {
            tma::tma_init_mbar(&mbar[0], 1u);
            tma::tma_init_mbar(&mbar[1], 1u);
            tma::tma_fence_mbar_init();
        }
        __syncthreads();

        auto decode = [&](unsigned item, unsigned &plane, unsigned &w0) {
            plane = item / groups;
            w0 = (item - plane * groups) * P::G_;
        };

        if constexpr (USE_PDL)
            cudaGridDependencySynchronize();
        if (tid == 0u) {
            unsigned plane, w0;
            decode(blockIdx.x, plane, w0);
            const bool clean = tma::alias_group_is_tma_clean<P::S, P::G_>(w0, a.W, a.lr_half);
            tma::issue_alias_g2s<P>(buf0, &tmap, &tmap_pad, w0, plane, a.W, clean, &mbar[0], tokens[0]);
        }

        unsigned cur = 0u;
        for (unsigned item = blockIdx.x; item < total_items; item += gridDim.x, cur ^= 1u) {
            C *b_cur = cur ? buf1 : buf0;
            unsigned plane_cur, w0_cur;
            decode(item, plane_cur, w0_cur);
            const bool clean_cur = tma::alias_group_is_tma_clean<P::S, P::G_>(w0_cur, a.W, a.lr_half);

            const unsigned next_item = item + gridDim.x;
            const bool has_next = next_item < total_items;

            const unsigned gplane = a.batch_kernels
                                        ? (plane_cur + a.plane_offset)
                                        : (plane_cur + a.plane_offset) % a.channels;
            const unsigned c = (plane_cur + a.plane_offset) % a.channels;
            const bool active = (w0_cur + g_lane) < a.lr_half;
            const unsigned last_v_lo = w0_cur + (P::S - 1u) * a.W;
            const unsigned last_v_hi = last_v_lo + (P::G_ - 1u);
            const unsigned last_x = (last_v_lo > Ws_half) ? (Ws - last_v_hi) : last_v_lo;
            const bool last_odd = clean_cur && ((last_x & 1u) != 0u);
            const bool my_is_odd_last = last_odd && (b_lane == P::S - 1u);
            const bool branch_mirrored = clean_cur && ((w0_cur + b_lane * a.W) > Ws_half);
            const unsigned g_smem = branch_mirrored ? (P::G_ - 1u - g_lane) : g_lane;

            C *zp = reinterpret_cast<C *>(a.z) + static_cast<size_t>(plane_cur) * P::height * a.pitch;
            const float2 *fyp = a.fy + static_cast<size_t>(plane_cur) * P::H_LR * a.lr_half;

            if (tid == 0u)
                tma::tma_wait_mbar(&mbar[cur], tokens[cur]);
            __syncthreads();

            if (!clean_cur) {
                alias_scalar_load_tile<P>(b_cur, zp, tid, w0_cur, a.W, a.lr_half, a.pitch);
                __syncthreads();
            }

            alias_load_taps_smem<P, KH, false>(a, stab, nullptr, tid, gplane, w0_cur);

            C reg[P::storage];
            const C *my_slab = b_cur + b_lane * P::slab_elems;
#pragma unroll
            for (unsigned i = 0; i < EPT; ++i) {
                const unsigned row = tx + i * P::TX;
                C val{0.f, 0.f};
                if (active) {
                    if (my_is_odd_last) {
                        val = my_slab[row * P::G_PAD + (g_smem + 1u)];
                    } else {
                        val = tma::tma_c_cref<P::SWIZZLE, P::G_>(my_slab, row, g_smem);
                    }
                    if (branch_mirrored)
                        val.y = -val.y;
                }
                reg[i] = val;
            }
            __syncthreads();

            ColF().execute(reg, b_cur);
            __syncthreads();

            // The alternate buffer is reusable once its previous S2G has read it.
            if (has_next && tid == 0u) {
                unsigned plane_nxt, w0_nxt;
                decode(next_item, plane_nxt, w0_nxt);
                const bool clean_nxt = tma::alias_group_is_tma_clean<P::S, P::G_>(w0_nxt, a.W, a.lr_half);
                tma::tma_wait_s2g_read<0>();
                const unsigned next = cur ^ 1u;
                C *b_nxt = next ? buf1 : buf0;
                tma::issue_alias_g2s<P>(b_nxt, &tmap, &tmap_pad, w0_nxt, plane_nxt, a.W,
                                       clean_nxt, &mbar[next], tokens[next]);
            }

            auto *part_smem = reinterpret_cast<dx::Part3 *>(b_cur);
            auto *fy_smem = reinterpret_cast<float2 *>(reinterpret_cast<unsigned char *>(b_cur) + P::part_bytes);
            for (unsigned e = tid; e < P::H_LR * P::G_; e += P::threads) {
                const unsigned h = e / P::G_, g = e - h * P::G_;
                if (w0_cur + g < a.lr_half)
                    fy_smem[h * P::PADG + g] =
                        __ldg(fyp + static_cast<size_t>(h) * a.lr_half + w0_cur + g);
            }
            alias_spectral_solve<P, KH, false>(reg, stab, stwid, nullptr, fy_smem, part_smem,
                                              a, tx, f_lane, g_lane, c, active);

            ColI().execute(reg, b_cur);
            __syncthreads();

            C *my_out_slab = b_cur + b_lane * P::slab_elems;
            if (active) {
#pragma unroll
                for (unsigned i = 0; i < EPT; ++i) {
                    const unsigned row = tx + i * P::TX;
                    C val = reg[i];
                    if (branch_mirrored)
                        val.y = -val.y;
                    if (my_is_odd_last) {
                        my_out_slab[row * P::G_ + g_smem] = val;
                    } else {
                        tma::tma_c_ref<P::SWIZZLE, P::G_>(my_out_slab, row, g_smem) = val;
                    }
                }
            }
            if (clean_cur) {
                tma::tma_fence_proxy_shared();
                __syncthreads();
                if (tid == 0u) {
                    tma::issue_alias_s2g_even<P>(b_cur, &tmap, w0_cur, plane_cur, a.W);
                }
                if (last_odd) {
                    tma::alias_store_odd_mirrored_branch<P>(b_cur + (P::S - 1u) * P::slab_elems,
                                                       zp, tid, last_x, a.pitch);
                    __syncthreads();
                }
            } else {
                __syncthreads();
                alias_scalar_store_tile<P>(b_cur, zp, tid, w0_cur, a.W, a.lr_half, a.pitch);
                __syncthreads();
            }
        }

        if (tid == 0u)
            tma::tma_wait_s2g_read<0>();
        if constexpr (USE_PDL)
            cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}


template <class P>
struct TmaAliasTraits {
    static constexpr bool supported = false;
};

template <unsigned HS, unsigned S, unsigned G, unsigned A, unsigned EPT>
struct TmaAliasTraits<dx::AliasColumn<HS, S, G, A, EPT>> {
    static constexpr unsigned swz = (G == 4u) ? 32u : (G == 8u) ? 64u : 0u;
    static constexpr bool supported = HS >= 64u && HS <= 1024u && tma::tma_swizzle_compatible(HS, G, swz);
    using TmaP = tma::TmaAliasColumn<HS, S, G, tma::kTmaDxArch, EPT, supported ? swz : 0u>;
};

using AliasS2H16 = dx::AliasColumn<16, 2, 8, ARCH, 4>;
using AliasS2H32 = dx::AliasColumn<32, 2, 8, ARCH, 4>;
using AliasS2H48 = dx::AliasColumn<48, 2, 8, ARCH, 6>;
using AliasS2H64 = dx::AliasColumn<64, 2, 8, ARCH, 8>;
using AliasS2H96 = dx::AliasColumn<96, 2, 4, ARCH, 12>;
using AliasS2H128 = dx::AliasColumn<128, 2, 4, ARCH, 8>;
using AliasS2H192 = dx::AliasColumn<192, 2, 4, ARCH, 12>;
using AliasS2H200 = dx::AliasColumn<200, 2, 4, ARCH, 10>;
using AliasS2H256 = dx::AliasColumn<256, 2, 4, ARCH, 8>;
using AliasS2H384 = dx::AliasColumn<384, 2, 4, ARCH, 12>;
using AliasS2H512 = dx::AliasColumn<512, 2, 4, ARCH, 16>;
using AliasS2H768 = dx::AliasColumn<768, 2, 4, ARCH, 24>;
using AliasS2H1024 = dx::AliasColumn<1024, 2, 4, ARCH, 16>;

using AliasS3H27 = dx::AliasColumn<27, 3, 4, ARCH, 9>;
using AliasS3H30 = dx::AliasColumn<30, 3, 8, ARCH, 6>;
using AliasS3H48 = dx::AliasColumn<48, 3, 4, ARCH, 6>;
using AliasS3H96 = dx::AliasColumn<96, 3, 4, ARCH, 6>;
using AliasS3H108 = dx::AliasColumn<108, 3, 4, ARCH, 12>;
using AliasS3H144 = dx::AliasColumn<144, 3, 4, ARCH, 12>;
using AliasS3H192 = dx::AliasColumn<192, 3, 4, ARCH, 12>;
using AliasS3H288 = dx::AliasColumn<288, 3, 4, ARCH, 12>;
using AliasS3H300 = dx::AliasColumn<300, 3, 4, ARCH, 12>;
using AliasS3H384 = dx::AliasColumn<384, 3, 4, ARCH, 12>;
using AliasS3H576 = dx::AliasColumn<576, 3, 4, ARCH, 24>;
using AliasS3H768 = dx::AliasColumn<768, 3, 4, ARCH, 24>;
using AliasS3H1152 = dx::AliasColumn<1152, 3, 2, ARCH, 24>;
using AliasS3H1536 = dx::AliasColumn<1536, 3, 2, ARCH, 24>;

template <class P, int KH, bool NEAREST>
cudaError_t launch_alias_col_kh(void *z, const void *fy, int64_t planes,
                                int64_t channels, int64_t h, int64_t w,
                                bool batch_kernels, int64_t plane_offset,
                                cudaStream_t stream, const TapTables &taps,
                                int dev, bool use_pdl) {
    if (planes < 0)
        return cudaErrorInvalidValue;
    if (planes == 0)
        return cudaSuccess;
    const int64_t hs = h * P::S, ws = w * P::S, p = pitch(ws);
    dx::AliasColArgs a{};
    a.tab = static_cast<const float2 *>(taps.tab);
    a.twid = static_cast<const float2 *>(taps.twid);
    a.uz = static_cast<const float2 *>(taps.uz);
    a.lamv = taps.lamv;
    a.pitch = static_cast<unsigned>(p);
    a.H = static_cast<unsigned>(h);
    a.W = static_cast<unsigned>(w);
    a.lr_half = static_cast<unsigned>(w / 2 + 1);
    a.hr_half = static_cast<unsigned>(ws / 2 + 1);
    a.channels = static_cast<unsigned>(channels);
    a.inv_hw = static_cast<float>(1.0 / (static_cast<double>(hs) * static_cast<double>(ws)));
    a.batch_kernels = batch_kernels;
    const unsigned groups = (a.lr_half + P::G_ - 1) / P::G_;
    auto *z_base = static_cast<float2 *>(z);
    auto *fy_base = static_cast<const float2 *>(fy);

    int64_t done = 0;
    if constexpr (TmaAliasTraits<P>::supported) {
        using TmaP = typename TmaAliasTraits<P>::TmaP;
        constexpr unsigned tma_smem = NEAREST ? TmaP::nearest_smem_1buf : TmaP::smem_1buf;
        constexpr auto k_nopdl = alias_column_taps_tma_1buf_kernel<TmaP, KH, NEAREST, false>;
        constexpr auto k_pdl = alias_column_taps_tma_1buf_kernel<TmaP, KH, NEAREST, true>;
        if (w >= static_cast<int64_t>(2u * P::G_) &&
            (reinterpret_cast<uintptr_t>(z) & 15u) == 0u &&
            tma::tma_3d_ready<k_nopdl>(dev)) {
            const bool run_pdl = use_pdl && tma::pdl_ready<k_pdl>(dev);
            const cudaError_t cfg_err = run_pdl
                ? dx::configure_smem<k_pdl>(tma_smem, stream, dev)
                : dx::configure_smem<k_nopdl>(tma_smem, stream, dev);
            if (cfg_err == cudaSuccess) {
                for (; done < planes; done += kMaxGridY) {
                    const int64_t step = std::min(kMaxGridY, planes - done);
                    auto *z_step = z_base + done * hs * p;
                    CUtensorMap tmap{}, tmap_pad{};
                    if (tma::make_complex_3d_tmap(
                            tmap, z_step, a.hr_half, a.pitch, static_cast<unsigned>(hs),
                            static_cast<unsigned>(step), TmaP::G_, TmaP::CHUNK_H,
                            tma::tma_swizzle_enum<TmaP::SWIZZLE>()) != CUDA_SUCCESS ||
                        tma::make_complex_3d_tmap(
                            tmap_pad, z_step, a.hr_half, a.pitch, static_cast<unsigned>(hs),
                            static_cast<unsigned>(step), TmaP::G_PAD, TmaP::CHUNK_H,
                            CU_TENSOR_MAP_SWIZZLE_NONE) != CUDA_SUCCESS) {
                        break;
                    }
                    a.z = z_step;
                    a.fy = fy_base + done * h * a.lr_half;
                    a.plane_offset = static_cast<unsigned>(plane_offset + done);
                    if constexpr (!NEAREST && dx::column_fft_factor(TmaP::height) == 0u &&
                                  TmaP::EPT_ < 24u) {
                        const unsigned items = groups * static_cast<unsigned>(step);
                        const unsigned persistent = run_pdl
                            ? tma::pipe2_grid<TmaP, k_pdl>(dev, items)
                            : tma::pipe2_grid<TmaP, k_nopdl>(dev, items);
                        if (persistent) {
                            constexpr auto k0 = alias_column_taps_tma_pipe2_kernel<TmaP, KH, false>;
                            constexpr auto k1 = alias_column_taps_tma_pipe2_kernel<TmaP, KH, true>;
                            const auto cfg = run_pdl
                                ? dx::configure_smem<k1>(TmaP::smem_pipe2, stream, dev)
                                : dx::configure_smem<k0>(TmaP::smem_pipe2, stream, dev);
                            if (cfg == cudaSuccess) {
                                const auto err = tma::launch_optional_pdl(
                                    run_pdl ? k1 : k0, dim3(persistent), TmaP::block_dim,
                                    TmaP::smem_pipe2, stream, run_pdl, tmap, tmap_pad, a, groups, items);
                                if (err)
                                    return err;
                                continue;
                            }
                            cudaGetLastError();
                        }
                    }
                    const dim3 grid(groups, static_cast<unsigned>(step));
                    const cudaError_t err = run_pdl
                        ? tma::launch_optional_pdl(k_pdl, grid, TmaP::block_dim,
                                                   tma_smem, stream, true, tmap, tmap_pad, a)
                        : tma::launch_optional_pdl(k_nopdl, grid, TmaP::block_dim,
                                                   tma_smem, stream, false, tmap, tmap_pad, a);
                    if (err)
                        return err;
                }
                if (done == planes)
                    return cudaSuccess;
            }
            if (cfg_err == cudaErrorStreamCaptureUnsupported)
                return cfg_err;
            cudaGetLastError();
        }
    }

    constexpr unsigned smem = NEAREST ? P::nearest_smem_bytes : P::smem_bytes;
    cudaError_t error;
    const auto kernel = [&] {
        if constexpr (NEAREST)
            return dx::configure_kernel<dx::alias_nearest_column_taps<P, KH>>(error, smem, stream, dev);
        else
            return dx::configure_kernel<dx::alias_column_taps<P, KH>>(error, smem, stream, dev);
    }();
    if (error)
        return error;
    for (; done < planes; done += kMaxGridY) {
        const int64_t step = std::min(kMaxGridY, planes - done);
        a.z = z_base + done * hs * p;
        a.fy = fy_base + done * h * a.lr_half;
        a.plane_offset = static_cast<unsigned>(plane_offset + done);
        const dim3 grid(groups, static_cast<unsigned>(step));
        kernel<<<grid, P::block_dim, smem, stream>>>(a);
        if (const cudaError_t err = cudaGetLastError())
            return err;
    }
    return cudaSuccess;
}

template <class P, bool NEAREST>
cudaError_t launch_alias_col(void *z, const void *fy, int64_t planes,
                             int64_t channels, int64_t h, int64_t w,
                             bool batch_kernels, int64_t plane_offset,
                             cudaStream_t stream, const TapTables &taps,
                             int dev, bool use_pdl) {
    switch (taps.kh) {
    case 3: return launch_alias_col_kh<P, 3, NEAREST>(z, fy, planes, channels, h, w, batch_kernels, plane_offset, stream, taps, dev, use_pdl);
    case 5: return launch_alias_col_kh<P, 5, NEAREST>(z, fy, planes, channels, h, w, batch_kernels, plane_offset, stream, taps, dev, use_pdl);
    case 7: return launch_alias_col_kh<P, 7, NEAREST>(z, fy, planes, channels, h, w, batch_kernels, plane_offset, stream, taps, dev, use_pdl);
    default: return cudaErrorInvalidValue;
    }
}

template <bool NEAREST, class Result, class Visitor>
Result visit_alias_column(int64_t Hs, int64_t scale, Result fallback, Visitor visit) {
    if (scale == 2) {
        switch (Hs) {
        case 16: return visit(AliasS2H16{});
        case 32: return visit(AliasS2H32{});
        case 48: return visit(AliasS2H48{});
        case 64: return visit(AliasS2H64{});
        case 96: return visit(AliasS2H96{});
        case 128: return visit(AliasS2H128{});
        case 192: return visit(AliasS2H192{});
        case 200: return visit(AliasS2H200{});
        case 256: return visit(AliasS2H256{});
        case 384: return visit(AliasS2H384{});
        case 512: return visit(AliasS2H512{});
        case 768: return visit(AliasS2H768{});
        case 1024: return visit(AliasS2H1024{});
        }
    }
    if (scale == 3) {
        if constexpr (NEAREST) {
            switch (Hs) {
            case 108: return visit(AliasS3H108{});
            case 1152: return visit(AliasS3H1152{});
            case 1536: return visit(AliasS3H1536{});
            }
        }
        switch (Hs) {
        case 27: return visit(AliasS3H27{});
        case 30: return visit(AliasS3H30{});
        case 48: return visit(AliasS3H48{});
        case 96: return visit(AliasS3H96{});
        case 144: return visit(AliasS3H144{});
        case 192: return visit(AliasS3H192{});
        case 288: return visit(AliasS3H288{});
        case 300: return visit(AliasS3H300{});
        case 384: return visit(AliasS3H384{});
        case 576: return visit(AliasS3H576{});
        case 768: return visit(AliasS3H768{});
        }
    }
    return fallback;
}
} // namespace

bool alias_supported(int64_t hs, int64_t ws, int64_t scale, bool nearest) {
    return alias_smem(hs, ws, scale, nearest) > 0;
}

int64_t alias_smem(int64_t hs, int64_t ws, int64_t scale, bool nearest) {
    if ((scale != 2 && scale != 3) || ws < 2 * scale || hs % scale != 0 || ws % scale != 0)
        return 0;
    if (nearest)
        return visit_alias_column<true>(hs, scale, int64_t{0}, [](auto shape) {
            return static_cast<int64_t>(decltype(shape)::nearest_smem_bytes);
        });
    return visit_alias_column<false>(hs, scale, int64_t{0}, [](auto shape) {
        return static_cast<int64_t>(decltype(shape)::smem_bytes);
    });
}

int64_t alias_groups(int64_t hs, int64_t ws, int64_t scale, bool nearest) {
    if ((scale != 2 && scale != 3) || ws < 2 * scale || hs % scale != 0 || ws % scale != 0)
        return 0;
    const auto groups = [ws, scale](auto shape) {
        constexpr int64_t G = decltype(shape)::G_;
        return (ws / scale / 2 + G) / G;
    };
    return nearest ? visit_alias_column<true>(hs, scale, int64_t{0}, groups)
                   : visit_alias_column<false>(hs, scale, int64_t{0}, groups);
}

cudaError_t launch_alias_column(void *z, const void *fy, int64_t planes,
                                int64_t channels, int64_t h, int64_t w,
                                int64_t scale, bool batch_kernels,
                                int64_t plane_offset, cudaStream_t stream,
                                const TapTables &taps, int dev, bool use_pdl) {
    const int64_t hs = h * scale;
    if (taps.uz)
        return visit_alias_column<true>(hs, scale, cudaErrorInvalidValue, [&](auto shape) {
            return launch_alias_col<decltype(shape), true>(
                z, fy, planes, channels, h, w, batch_kernels, plane_offset, stream, taps, dev, use_pdl);
        });
    return visit_alias_column<false>(hs, scale, cudaErrorInvalidValue, [&](auto shape) {
        return launch_alias_col<decltype(shape), false>(
            z, fy, planes, channels, h, w, batch_kernels, plane_offset, stream, taps, dev, use_pdl);
    });
}
} // namespace converse2d::fixed_filter
#else
namespace converse2d::fixed_filter {
bool alias_supported(int64_t, int64_t, int64_t, bool) { return false; }
int64_t alias_smem(int64_t, int64_t, int64_t, bool) { return 0; }
int64_t alias_groups(int64_t, int64_t, int64_t, bool) { return 0; }
cudaError_t launch_alias_column(void *, const void *, int64_t, int64_t, int64_t,
                                int64_t, int64_t, bool, int64_t, cudaStream_t,
                                const TapTables &, int, bool) {
    return cudaErrorNotSupported;
}
} // namespace converse2d::fixed_filter
#endif
