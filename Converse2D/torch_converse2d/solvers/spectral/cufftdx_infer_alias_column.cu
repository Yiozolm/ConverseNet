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
#include <type_traits>

#ifdef CONVERSE2D_WITH_CUFFTDX
#include "../../runtime/config.h"
#include "../../runtime/cufftdx_alias.cuh"
#include "../../runtime/cufftdx_tma.cuh"
#include "../../math/spectrum_storage.cuh"

#ifndef CONVERSE2D_DX_ARCH
#define CONVERSE2D_DX_ARCH 800
#endif

namespace converse2d::fixed_filter {
namespace {
namespace dx = converse2d::dx;
namespace tma = converse2d::tma;
constexpr unsigned ARCH = CONVERSE2D_DX_ARCH;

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

using dx::alias_load_taps_smem;
using dx::alias_spectral_solve;

template <class P, int KH, bool USE_PDL>
#ifdef __CUDA_ARCH__
__global__ void __launch_bounds__(P::threads, P::min_blocks_1buf(__CUDA_ARCH__))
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
    alias_load_taps_smem<P, KH, false>(a, stab, nullptr, tid, gplane, w0);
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

    alias_spectral_solve<P, KH, false>(reg, stab, stwid, nullptr, fy_smem, part_smem,
                                       a, tx, f_lane, g_lane, c, active,
                                       plane + a.plane_offset, w0);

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
                if (!clean_nxt)
                    tma::tma_fence_proxy_shared();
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
                                              a, tx, f_lane, g_lane, c, active,
                                              plane_cur + a.plane_offset, w0_cur);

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
                    tma::tma_fence_proxy_shared();
                    __syncthreads();
                }
            } else {
                __syncthreads();
                alias_scalar_store_tile<P>(b_cur, zp, tid, w0_cur, a.W, a.lr_half, a.pitch);
                tma::tma_fence_proxy_shared();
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

struct AliasHalfArgs {
    dx::AliasColArgs filter;
    __half2 *z;
    const float *scale_row;
    float *scale_col;
    unsigned groups, items;
};

template <class P>
struct PortableAliasHalf : P {
    static constexpr unsigned SWIZZLE = 0u;
    static constexpr unsigned G_PAD = P::G_;
    static constexpr unsigned slab_elems = P::height * P::G_;
    static constexpr unsigned buf_bytes = tma::round128(dx::umax(
        dx::umax(P::work_bytes, P::stage2_bytes), P::height * P::F * sizeof(__half2)));
    static constexpr unsigned metadata = P::tap_bytes + P::twid_bytes;
    template <bool NEAREST>
    static constexpr unsigned smem = buf_bytes + metadata +
        (NEAREST ? P::uz_bytes : P::height * sizeof(float));
};

struct AliasHalfColumn {
    unsigned stored;
    bool mirrored;
    bool owned;
};

template <class P>
__device__ __forceinline__ AliasHalfColumn map_alias_half(unsigned w, unsigned b, unsigned W) {
    const unsigned full = w + b * W, Ws = W * P::S;
    const bool mirrored = full > Ws / 2u;
    return {mirrored ? Ws - full : full, mirrored, !mirrored || (w > 0u && 2u * w < W)};
}

template <class P, bool STORE>
__device__ __forceinline__ void alias_half_transfer(__half2 *tile, __half2 *z,
    const dx::AliasColArgs &a, unsigned tid, unsigned w0) {
    constexpr unsigned G = P::G_;
#pragma unroll 1
    for (unsigned e = tid; e < P::height * P::F; e += P::threads) {
        const unsigned row = e / P::F, b = (e % P::F) / G, g = e % G;
        const unsigned w = w0 + g;
        if (w < a.lr_half) {
            const auto col = map_alias_half<P>(w, b, a.W);
            auto &shared = tma::tma_h2_ref<P::SWIZZLE, G>(tile + b * P::slab_elems, row, g);
            auto &global = z[size_t(row) * a.pitch + col.stored];
            if constexpr (STORE) {
                if (col.owned)
                    global = shared;
            } else {
                shared = global;
            }
        }
    }
}

template <class P, bool TMA>
__device__ __forceinline__ void alias_half_forward(
    typename P::complex_type (&reg)[P::storage], __half2 *tile, const float *scales,
    unsigned tx, unsigned b, unsigned g, bool active, bool mirrored, bool clean, unsigned pad) {
    using C = typename P::complex_type;
    using Storage = dx::SpectrumStorageTraits<__half2>;
    constexpr unsigned G = P::G_;
    const auto *slab = tile + b * P::slab_elems;
    const unsigned lane = clean && mirrored ? G - 1u - g : g;
#pragma unroll
    for (unsigned i = 0; i < P::EPT_; ++i) {
        const unsigned row = tx + i * P::TX;
        C value{0.f, 0.f};
        if (active) {
            const __half2 packed = TMA && pad != 0u
                ? slab[row * P::G_PAD + lane + pad]
                : tma::tma_h2_cref<P::SWIZZLE, G>(slab, row, lane);
            value = Storage::template unpack<C>(packed, scales[row]);
            if (mirrored)
                value.y = -value.y;
        }
        reg[i] = value;
    }
    __syncthreads();
    typename P::ColF().execute(reg, tile);
    __syncthreads();
}

template <class P, int KH, bool NEAREST>
__device__ __forceinline__ void alias_half_solve(typename P::complex_type (&reg)[P::storage],
    unsigned char *work, const float2 *stab, const float2 *stwid, const float2 *suz,
    const AliasHalfArgs &a, unsigned plane, unsigned w0, unsigned tid, bool active) {
    constexpr unsigned G = P::G_;
    const auto *fy = a.filter.fy + size_t(plane) * P::H_LR * a.filter.lr_half;
    auto *fy_smem = reinterpret_cast<float2 *>(work + P::part_bytes);
    for (unsigned e = tid; e < P::H_LR * G; e += P::threads) {
        const unsigned row = e / G, g = e % G;
        if (w0 + g < a.filter.lr_half)
            fy_smem[row * P::PADG + g] = __ldg(fy + size_t(row) * a.filter.lr_half + w0 + g);
    }
    __syncthreads();
    const unsigned lane = tid / P::TX;
    alias_spectral_solve<P, KH, NEAREST>(reg, stab, stwid, suz, fy_smem,
        reinterpret_cast<dx::Part3 *>(work), a.filter, tid % P::TX, lane, lane % G,
        (plane + a.filter.plane_offset) % a.filter.channels, active,
        plane + a.filter.plane_offset, w0);
    typename P::ColI().execute(reg, work);
    __syncthreads();
}

template <class P, bool TMA>
__device__ __forceinline__ void alias_half_pack(const typename P::complex_type (&reg)[P::storage],
    __half2 *tile, const AliasHalfArgs &a, unsigned plane, unsigned w0, unsigned tid,
    bool active, bool clean, unsigned last_pad) {
    using Storage = dx::SpectrumStorageTraits<__half2>;
    constexpr unsigned G = P::G_;
    const unsigned tx = tid % P::TX, lane = tid / P::TX, b = lane / G, g = lane % G;
    const auto col = map_alias_half<P>(w0 + g, b, a.filter.W);
    // The same owner writes both the packed column and its single scale.
    const float inv = dx::spectrum_inv_scale<P::TX, P::F, P::EPT_>(
        reg, P::height, tx, lane, reinterpret_cast<float *>(tile),
        active && col.owned ? a.scale_col + size_t(plane) * a.filter.hr_half + col.stored : nullptr);
    if constexpr (dx::spectrum_peak_count<P::TX, P::F> != 0u)
        __syncthreads();
    if (active && col.owned) {
        auto *slab = tile + b * P::slab_elems;
        const unsigned g_smem = clean && col.mirrored ? G - 1u - g : g;
#pragma unroll
        for (unsigned i = 0; i < P::EPT_; ++i) {
            const unsigned row = tx + i * P::TX;
            auto value = reg[i];
            if (col.mirrored)
                value.y = -value.y;
            const __half2 packed = Storage::pack(value, inv);
            if (TMA && b == P::S - 1u && last_pad != 0u)
                slab[row * G + g_smem] = packed;
            else
                tma::tma_h2_ref<P::SWIZZLE, G>(slab, row, g_smem) = packed;
        }
    }
}

template <class P, int KH, bool NEAREST>
__global__ void __launch_bounds__(P::threads, 1)
alias_column_half_portable_kernel(const AliasHalfArgs a, bool pdl) {
    extern __shared__ __align__(128) unsigned char smem[];
    constexpr unsigned G = P::G_;
    auto *tile = reinterpret_cast<__half2 *>(smem);
    auto *stab = reinterpret_cast<float2 *>(smem + P::buf_bytes);
    auto *stwid = reinterpret_cast<float2 *>(smem + P::buf_bytes + P::tap_bytes);
    auto *aux = smem + P::buf_bytes + P::metadata;
    auto *suz = NEAREST ? reinterpret_cast<float2 *>(aux) : nullptr;
    const unsigned tid = dx::column_tid<typename P::ColF>();
    const unsigned lane = tid / P::TX, plane = blockIdx.y, w0 = blockIdx.x * G;
    const unsigned global_plane = plane + a.filter.plane_offset;
    const unsigned gplane = a.filter.batch_kernels ? global_plane : global_plane % a.filter.channels;
    const bool active = w0 + lane % G < a.filter.lr_half;
    auto *z = a.z + size_t(plane) * P::height * a.filter.pitch;

    alias_load_taps_smem<P, KH, NEAREST>(a.filter, stab, suz, tid, gplane, w0);
    for (unsigned e = tid; e < P::TW_N; e += P::threads)
        stwid[e] = __ldg(a.filter.twid + e);

    typename P::complex_type reg[P::storage]{};
    if constexpr (!NEAREST) {
        auto *scales = reinterpret_cast<float *>(aux);
        for (unsigned row = tid; row < P::height; row += P::threads)
            scales[row] = a.scale_row[size_t(plane) * P::height + row];
        alias_half_transfer<P, false>(tile, z, a.filter, tid, w0);
        __syncthreads();
        const bool mirrored = map_alias_half<P>(w0 + lane % G, lane / G, a.filter.W).mirrored;
        alias_half_forward<P, false>(reg, tile, scales, tid % P::TX, lane / G, lane % G,
            active, mirrored, false, 0u);
    }
    alias_half_solve<P, KH, NEAREST>(reg, smem, stab, stwid, suz, a, plane, w0, tid, active);
    alias_half_pack<P, false>(reg, tile, a, plane, w0, tid, active, false, 0u);
    __syncthreads();
    alias_half_transfer<P, true>(tile, z, a.filter, tid, w0);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    if (pdl)
        cudaTriggerProgrammaticLaunchCompletion();
#endif
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
template <class P, int KH, bool PIPE2>
__device__ __forceinline__ void alias_half_tma_body(const CUtensorMap *map, const CUtensorMap *map_pad,
    const AliasHalfArgs &a, bool pdl, unsigned char *smem) {
    constexpr unsigned S = P::S, G = P::G_, buffers = PIPE2 ? 2u : 1u;
    auto *stab = reinterpret_cast<float2 *>(smem + buffers * P::buf_bytes);
    auto *stwid = reinterpret_cast<float2 *>(smem + buffers * P::buf_bytes + P::tap_bytes);
    auto *bar = reinterpret_cast<uint64_t *>(smem + buffers * P::buf_bytes + P::tap_bytes + P::twid_bytes);
    auto *scales = reinterpret_cast<float *>(reinterpret_cast<unsigned char *>(bar) + P::bar_bytes);
    const unsigned tid = dx::column_tid<typename P::ColF>();
    const unsigned lane = tid / P::TX, b = lane / G, g = lane % G;
    for (unsigned e = tid; e < P::TW_N; e += P::threads)
        stwid[e] = __ldg(a.filter.twid + e);
    if (tid == 0u) {
        tma::tma_init_mbar(bar, 1u);
        if constexpr (PIPE2)
            tma::tma_init_mbar(bar + 1, 1u);
        tma::tma_fence_mbar_init();
    }
    if (pdl)
        cudaGridDependencySynchronize();

    const unsigned first = PIPE2 ? blockIdx.x : blockIdx.y * a.groups + blockIdx.x;
    const unsigned end = PIPE2 ? a.items : first + 1u;
    const unsigned step = PIPE2 ? gridDim.x : 1u;
    unsigned prev_plane = ~0u;
    uint64_t token = 0;
    if (tid == 0u) {
        const unsigned w0 = (first % a.groups) * G;
        const bool clean = tma::alias_half_group_is_tma_clean<S, G>(w0, a.filter.W, a.filter.lr_half);
        tma::issue_alias_half_g2s<P>(reinterpret_cast<__half2 *>(smem), map, map_pad, w0,
            first / a.groups, a.filter.W, clean, bar, token);
    }

    unsigned cur = 0u;
#pragma unroll 1
    for (unsigned item = first; item < end; item += step, cur ^= 1u) {
        const unsigned plane = item / a.groups, w0 = (item % a.groups) * G;
        auto *tile = reinterpret_cast<__half2 *>(smem + cur * P::buf_bytes);
        const bool clean = tma::alias_half_group_is_tma_clean<S, G>(w0, a.filter.W, a.filter.lr_half);
        if (tid == 0u) {
            tma::tma_wait_mbar(bar + cur, token);
            if constexpr (PIPE2) {
                const unsigned next = item + step;
                if (next < end) {
                    const unsigned next_w0 = (next % a.groups) * G;
                    const bool next_clean = tma::alias_half_group_is_tma_clean<S, G>(
                        next_w0, a.filter.W, a.filter.lr_half);
                    tma::tma_wait_s2g_read<0>();
                    if (!next_clean)
                        tma::tma_fence_proxy_shared();
                    tma::issue_alias_half_g2s<P>(
                        reinterpret_cast<__half2 *>(smem + (cur ^ 1u) * P::buf_bytes), map, map_pad,
                        next_w0, next / a.groups, a.filter.W, next_clean, bar + (cur ^ 1u), token);
                }
            }
        }

        const unsigned global_plane = plane + a.filter.plane_offset;
        const unsigned gplane = a.filter.batch_kernels ? global_plane : global_plane % a.filter.channels;
        const bool active = w0 + g < a.filter.lr_half;
        auto *z = a.z + size_t(plane) * P::height * a.filter.pitch;
        if (!clean)
            alias_half_transfer<P, false>(tile, z, a.filter, tid, w0);
        alias_load_taps_smem<P, KH, false>(a.filter, stab, nullptr, tid, gplane, w0);
        if (plane != prev_plane) {
            for (unsigned row = tid; row < P::height; row += P::threads)
                scales[row] = a.scale_row[size_t(plane) * P::height + row];
        }
        prev_plane = plane;
        __syncthreads();

        const unsigned last_x = tma::alias_half_x_start<S, G>(w0, a.filter.W, S - 1u);
        const unsigned last_pad = clean ? last_x & 3u : 0u;
        const bool mirrored = map_alias_half<P>(w0 + g, b, a.filter.W).mirrored;
        typename P::complex_type reg[P::storage];
        alias_half_forward<P, true>(reg, tile, scales, tid % P::TX, b, g,
            active, mirrored, clean, b == S - 1u ? last_pad : 0u);
        alias_half_solve<P, KH, false>(reg, reinterpret_cast<unsigned char *>(tile),
            stab, stwid, nullptr, a, plane, w0, tid, active);
        alias_half_pack<P, true>(reg, tile, a, plane, w0, tid, active, clean, last_pad);

        if (clean)
            tma::tma_fence_proxy_shared();
        __syncthreads();
        if (clean) {
            if (tid == 0u)
                tma::issue_alias_half_s2g<P>(tile, map, w0, plane, a.filter.W);
            if (last_pad)
                tma::alias_half_store_unaligned_branch<P>(
                    tile + (S - 1u) * P::slab_elems, z, tid, last_x, a.filter.pitch);
        } else {
            alias_half_transfer<P, true>(tile, z, a.filter, tid, w0);
        }
        if constexpr (PIPE2) {
            if (!clean || last_pad)
                tma::tma_fence_proxy_shared();
            __syncthreads();
        }
    }
    if (tid == 0u)
        tma::tma_wait_s2g_read<0>();
    if (pdl)
        cudaTriggerProgrammaticLaunchCompletion();
}
#endif

template <class P, int KH>
__global__ void __launch_bounds__(P::threads, 1)
alias_column_half_tma_1buf_kernel(const __grid_constant__ CUtensorMap map,
    const __grid_constant__ CUtensorMap map_pad, const AliasHalfArgs a, bool pdl) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    extern __shared__ __align__(256) unsigned char half_smem[];
    alias_half_tma_body<P, KH, false>(&map, &map_pad, a, pdl, half_smem);
#endif
}

template <class P, int KH>
__global__ void __launch_bounds__(P::threads, 1)
alias_column_half_tma_pipe2_kernel(const __grid_constant__ CUtensorMap map,
    const __grid_constant__ CUtensorMap map_pad, const AliasHalfArgs a, bool pdl) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    extern __shared__ __align__(256) unsigned char half_smem[];
    alias_half_tma_body<P, KH, true>(&map, &map_pad, a, pdl, half_smem);
#endif
}

template <class P, int KH, bool NEAREST>
cudaError_t launch_alias_half_kh(void *z, const float *scale_row, float *scale_col,
    const void *fy, int64_t planes, int64_t channels, int64_t h, int64_t w,
    bool batch_kernels, int64_t offset, cudaStream_t stream, const TapTables &taps, int dev, bool pdl) {
    constexpr unsigned H = P::height, G = P::G_;
    constexpr unsigned SWZ = G == 4u ? 0u : 32u;
    using Portable = PortableAliasHalf<P>;
    constexpr auto portable = alias_column_half_portable_kernel<Portable, KH, NEAREST>;
    AliasHalfArgs a{};
    const int64_t ws = w * P::S;
    a.filter.tab = static_cast<const float2 *>(taps.tab);
    a.filter.twid = static_cast<const float2 *>(taps.twid);
    a.filter.uz = static_cast<const float2 *>(taps.uz);
    a.filter.lamv = taps.lamv;
    a.filter.fb_exact = static_cast<const float2 *>(taps.fb_exact);
    a.filter.needs_df64 = taps.needs_df64;
    a.filter.kc = static_cast<unsigned>(taps.kc > 0 ? taps.kc : 0);
    a.filter.pitch = static_cast<unsigned>(pitch(ws));
    a.filter.H = static_cast<unsigned>(h);
    a.filter.W = static_cast<unsigned>(w);
    a.filter.lr_half = static_cast<unsigned>(w / 2 + 1);
    a.filter.hr_half = static_cast<unsigned>(ws / 2 + 1);
    a.filter.channels = static_cast<unsigned>(channels);
    a.filter.inv_hw = static_cast<float>(1.0 / (double(H) * ws));
    a.filter.batch_kernels = batch_kernels;
    a.groups = (a.filter.lr_half + G - 1u) / G;

    for (int64_t done = 0; done < planes; done += kMaxGridY) {
        const unsigned step = static_cast<unsigned>(std::min(kMaxGridY, planes - done));
        a.z = static_cast<__half2 *>(z) + done * H * a.filter.pitch;
        a.scale_row = NEAREST ? nullptr : scale_row + done * H;
        a.scale_col = scale_col + done * a.filter.hr_half;
        a.filter.fy = static_cast<const float2 *>(fy) + done * h * a.filter.lr_half;
        a.filter.plane_offset = static_cast<unsigned>(offset + done);
        a.items = a.groups * step;
        const dim3 grid(a.groups, step);
        if constexpr (!NEAREST) {
            using Tma = tma::TmaAliasColumnHalf<H, P::S, G, tma::kTmaDxArch, P::EPT_, SWZ>;
            constexpr auto one = alias_column_half_tma_1buf_kernel<Tma, KH>;
            CUtensorMap map{}, pad{};
            if (w >= 2u * G &&
                Tma::smem_1buf <= tma::device_attribute<cudaDevAttrMaxSharedMemoryPerBlockOptin>(dev) &&
                tma::tma_3d_ready<one>(dev) &&
                tma::make_half2_3d_tmap(map, a.z, a.filter.hr_half, a.filter.pitch, H, step,
                    G, Tma::CHUNK_H, tma::tma_swizzle_enum<SWZ>()) == CUDA_SUCCESS &&
                tma::make_half2_3d_tmap(pad, a.z, a.filter.hr_half, a.filter.pitch, H, step,
                    Tma::G_PAD, Tma::CHUNK_H, CU_TENSOR_MAP_SWIZZLE_NONE) == CUDA_SUCCESS) {
                auto cfg = dx::configure_smem<one>(Tma::smem_1buf, stream, dev);
                if (cfg == cudaSuccess) {
                    unsigned persistent = 0u;
                    auto kernel = one;
                    // At s=3, the large 24-element FFT plans exhaust the register
                    // budget with two buffers. Use the single-buffer TMA path.
                    if constexpr (Tma::S != 3u || Tma::EPT_ < 24u) {
                        constexpr auto two = alias_column_half_tma_pipe2_kernel<Tma, KH>;
                        persistent = tma::pipe2_grid<Tma, one>(dev, a.items);
                        if (persistent) {
                            cfg = dx::configure_smem<two>(Tma::smem_pipe2, stream, dev);
                            kernel = two;
                        }
                    }
                    if (cfg == cudaSuccess) {
                        if (const auto err = tma::launch_optional_pdl(kernel,
                                persistent ? dim3(persistent) : grid, Tma::block_dim,
                                persistent ? Tma::smem_pipe2 : Tma::smem_1buf, stream, pdl, map, pad, a, pdl))
                            return err;
                        continue;
                    }
                }
                cudaGetLastError();
            }
        }
        constexpr unsigned smem = Portable::template smem<NEAREST>;
        if (const auto err = dx::configure_smem<portable>(smem, stream, dev))
            return err;
        portable<<<grid, P::block_dim, smem, stream>>>(a, pdl);
        if (const auto err = cudaGetLastError())
            return err;
    }
    return cudaSuccess;
}

template <class R, class Visitor>
R visit_alias_column_half(int64_t hs, int64_t scale, R fallback, Visitor visit) {
    if (scale == 2) {
        switch (hs) {
        case 128: return visit(AliasS2H128{});
        case 192: return visit(AliasS2H192{});
        case 256: return visit(AliasS2H256{});
        case 384: return visit(AliasS2H384{});
        case 512: return visit(AliasS2H512{});
        case 768: return visit(AliasS2H768{});
        case 1024: return visit(AliasS2H1024{});
        }
    } else if (scale == 3) {
        switch (hs) {
        case 192: return visit(AliasS3H192{});
        case 288: return visit(AliasS3H288{});
        case 384: return visit(AliasS3H384{});
        case 576: return visit(AliasS3H576{});
        case 768: return visit(AliasS3H768{});
        }
    }
    return fallback;
}

template <class P, bool NEAREST>
cudaError_t dispatch_alias_half(void *z, const float *scale_row, float *scale_col, const void *fy,
    int64_t planes, int64_t channels, int64_t h, int64_t w, bool batch_kernels,
    int64_t offset, cudaStream_t stream, const TapTables &taps, int dev, bool pdl) {
    const auto launch = [&](auto kh) {
        return launch_alias_half_kh<P, decltype(kh)::value, NEAREST>(
            z, scale_row, scale_col, fy, planes, channels, h, w, batch_kernels, offset,
            stream, taps, dev, pdl);
    };
    switch (taps.kh) {
    case 3: return launch(std::integral_constant<int, 3>{});
    case 5: return launch(std::integral_constant<int, 5>{});
    case 7: return launch(std::integral_constant<int, 7>{});
    default: return cudaErrorInvalidValue;
    }
}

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
    a.fb_exact = static_cast<const float2 *>(taps.fb_exact);
    a.needs_df64 = taps.needs_df64;
    a.kc = static_cast<unsigned>(taps.kc > 0 ? taps.kc : 0);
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
    // Nearest-prior alias columns never load z from global memory (write-only):
    // skip 3D TMA staging & host CUtensorMap setup so the higher-occupancy
    // direct-store column path handles s=2/s=3 nearest while keeping row C2R.
    if constexpr (!NEAREST && TmaAliasTraits<P>::supported) {
        using TmaP = typename TmaAliasTraits<P>::TmaP;
        constexpr unsigned tma_smem = TmaP::smem_1buf;
        constexpr auto k_nopdl = alias_column_taps_tma_1buf_kernel<TmaP, KH, false>;
        constexpr auto k_pdl = alias_column_taps_tma_1buf_kernel<TmaP, KH, true>;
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
        if constexpr (NEAREST) {
            return dx::configure_kernel<dx::alias_nearest_column_taps<P, KH>>(error, smem, stream, dev);
        } else {
            return dx::configure_kernel<dx::alias_column_taps<P, KH>>(error, smem, stream, dev);
        }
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

template <class P, int KH, bool NEAREST>
KernelStageAttrs alias_col_stage_attrs_kh(int dev, int64_t w, bool use_pdl,
                                          int optin, bool p2_off, bool p2_force) {
    if constexpr (!NEAREST && TmaAliasTraits<P>::supported) {
        using TmaP = typename TmaAliasTraits<P>::TmaP;
        constexpr auto k_nopdl = alias_column_taps_tma_1buf_kernel<TmaP, KH, false>;
        constexpr auto k_pdl = alias_column_taps_tma_1buf_kernel<TmaP, KH, true>;
        if (w >= static_cast<int64_t>(2u * P::G_) &&
            tma::tma_3d_ready<k_nopdl>(dev) &&
            static_cast<int>(TmaP::smem_1buf) <= optin) {
            const bool run_pdl = use_pdl && tma::pdl_ready<k_pdl>(dev);
            const bool can_p2 =
                dx::column_fft_factor(TmaP::height) == 0u && TmaP::EPT_ < 24u &&
                !p2_off && static_cast<int>(TmaP::smem_pipe2) <= optin;
            return run_pdl
                ? dx::query_stage_attrs<k_pdl>(static_cast<int>(TmaP::threads), TmaP::smem_1buf,
                                               static_cast<int>(P::F), true, can_p2, p2_force)
                : dx::query_stage_attrs<k_nopdl>(static_cast<int>(TmaP::threads), TmaP::smem_1buf,
                                                 static_cast<int>(P::F), true, can_p2, p2_force);
        }
    }
    constexpr unsigned smem = NEAREST ? P::nearest_smem_bytes : P::smem_bytes;
    if constexpr (NEAREST) {
        return dx::query_stage_attrs<dx::alias_nearest_column_taps<P, KH>>(
            static_cast<int>(P::threads), smem, static_cast<int>(P::F), false);
    } else {
        return dx::query_stage_attrs<dx::alias_column_taps<P, KH>>(
            static_cast<int>(P::threads), smem, static_cast<int>(P::F), false);
    }
}

template <class P, bool NEAREST>
KernelStageAttrs alias_col_stage_attrs_for(int dev, int64_t w, int kh, bool use_pdl,
                                           int optin, bool p2_off, bool p2_force) {
    switch (kh) {
    case 3: return alias_col_stage_attrs_kh<P, 3, NEAREST>(dev, w, use_pdl, optin, p2_off, p2_force);
    case 5: return alias_col_stage_attrs_kh<P, 5, NEAREST>(dev, w, use_pdl, optin, p2_off, p2_force);
    case 7: return alias_col_stage_attrs_kh<P, 7, NEAREST>(dev, w, use_pdl, optin, p2_off, p2_force);
    default: return {};
    }
}

template <class P, int KH, bool NEAREST>
KernelStageAttrs alias_half_stage_attrs_kh(int dev, int64_t w, int optin,
                                           bool p2_off, bool p2_force) {
    if constexpr (!NEAREST) {
        constexpr unsigned SWZ = P::G_ == 4u ? 0u : 32u;
        using Tma = tma::TmaAliasColumnHalf<P::height, P::S, P::G_, tma::kTmaDxArch, P::EPT_, SWZ>;
        constexpr auto one = alias_column_half_tma_1buf_kernel<Tma, KH>;
        if (w >= static_cast<int64_t>(2u * P::G_) &&
            static_cast<int>(Tma::smem_1buf) <= optin &&
            tma::tma_3d_ready<one>(dev)) {
            const bool can_p2 =
                (Tma::S != 3u || Tma::EPT_ < 24u) &&
                !p2_off && static_cast<int>(Tma::smem_pipe2) <= optin;
            return dx::query_stage_attrs<one>(
                static_cast<int>(Tma::threads), Tma::smem_1buf,
                static_cast<int>(P::F), true, can_p2, p2_force);
        }
    }
    using Portable = PortableAliasHalf<P>;
    constexpr auto portable = alias_column_half_portable_kernel<Portable, KH, NEAREST>;
    return dx::query_stage_attrs<portable>(
        static_cast<int>(P::threads), Portable::template smem<NEAREST>,
        static_cast<int>(P::F), false);
}

template <class P, bool NEAREST>
KernelStageAttrs alias_half_stage_attrs_for(int dev, int64_t w, int kh, int optin,
                                            bool p2_off, bool p2_force) {
    switch (kh) {
    case 3: return alias_half_stage_attrs_kh<P, 3, NEAREST>(dev, w, optin, p2_off, p2_force);
    case 5: return alias_half_stage_attrs_kh<P, 5, NEAREST>(dev, w, optin, p2_off, p2_force);
    case 7: return alias_half_stage_attrs_kh<P, 7, NEAREST>(dev, w, optin, p2_off, p2_force);
    default: return {};
    }
}
} // namespace

int64_t alias_column_half_smem(int64_t hs, int64_t ws, int64_t scale, bool nearest) {
    if ((scale != 2 && scale != 3) || ws < 2 * scale || hs % scale != 0 || ws % scale != 0)
        return 0;
    return visit_alias_column_half(hs, scale, int64_t{0}, [nearest](auto shape) {
        using P = PortableAliasHalf<decltype(shape)>;
        return static_cast<int64_t>(nearest ? P::template smem<true> : P::template smem<false>);
    });
}

bool alias_column_half_supported(int64_t hs, int64_t ws, int64_t scale, bool nearest) {
    return alias_column_half_smem(hs, ws, scale, nearest) > 0;
}

cudaError_t launch_alias_column_half(void *z_h2, const float *scale_row, float *scale_col,
    const void *fy, int64_t planes, int64_t channels, int64_t h, int64_t w, int64_t scale,
    bool batch_kernels, int64_t plane_offset, cudaStream_t stream, const TapTables &taps,
    int dev, bool use_pdl) {
    if (planes < 0 || (scale_row == nullptr) != (taps.uz != nullptr))
        return cudaErrorInvalidValue;
    return visit_alias_column_half(h * scale, scale, cudaErrorInvalidValue, [&](auto shape) {
        using P = decltype(shape);
        const auto launch = taps.uz ? dispatch_alias_half<P, true> : dispatch_alias_half<P, false>;
        return launch(z_h2, scale_row, scale_col, fy, planes, channels, h, w, batch_kernels,
            plane_offset, stream, taps, dev, use_pdl);
    });
}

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

KernelStageAttrs alias_column_stage_attrs(int dev, int64_t hs, int64_t w,
                                          int64_t scale, bool nearest,
                                          int kh, bool use_pdl) {
    if ((scale != 2 && scale != 3) || w < 2 || hs % scale != 0)
        return {};
    const auto p2_mode = converse2d::config::tma_pipe2_mode();
    const bool p2_off = p2_mode == converse2d::config::TmaPipe2Mode::Off;
    const bool p2_force = p2_mode == converse2d::config::TmaPipe2Mode::Force;
    const int optin = tma::device_attribute<cudaDevAttrMaxSharedMemoryPerBlockOptin>(dev);
    if (nearest) {
        return visit_alias_column<true>(hs, scale, KernelStageAttrs{}, [&](auto shape) {
            return alias_col_stage_attrs_for<decltype(shape), true>(
                dev, w, kh, use_pdl, optin, p2_off, p2_force);
        });
    }
    return visit_alias_column<false>(hs, scale, KernelStageAttrs{}, [&](auto shape) {
        return alias_col_stage_attrs_for<decltype(shape), false>(
            dev, w, kh, use_pdl, optin, p2_off, p2_force);
    });
}

KernelStageAttrs alias_column_half_stage_attrs(int dev, int64_t hs, int64_t w,
                                               int64_t scale, bool nearest,
                                               int kh) {
    if ((scale != 2 && scale != 3) || w < 2 || hs % scale != 0)
        return {};
    const auto p2_mode = converse2d::config::tma_pipe2_mode();
    const bool p2_off = p2_mode == converse2d::config::TmaPipe2Mode::Off;
    const bool p2_force = p2_mode == converse2d::config::TmaPipe2Mode::Force;
    const int optin = tma::device_attribute<cudaDevAttrMaxSharedMemoryPerBlockOptin>(dev);
    return visit_alias_column_half(hs, scale, KernelStageAttrs{}, [&](auto shape) {
        if (nearest)
            return alias_half_stage_attrs_for<decltype(shape), true>(dev, w, kh, optin, p2_off, p2_force);
        return alias_half_stage_attrs_for<decltype(shape), false>(dev, w, kh, optin, p2_off, p2_force);
    });
}
} // namespace converse2d::fixed_filter
#else
namespace converse2d::fixed_filter {
int64_t alias_column_half_smem(int64_t, int64_t, int64_t, bool) { return 0; }
bool alias_column_half_supported(int64_t, int64_t, int64_t, bool) { return false; }
cudaError_t launch_alias_column_half(void *, const float *, float *, const void *, int64_t,
    int64_t, int64_t, int64_t, int64_t, bool, int64_t, cudaStream_t,
    const TapTables &, int, bool) { return cudaErrorNotSupported; }
bool alias_supported(int64_t, int64_t, int64_t, bool) { return false; }
int64_t alias_smem(int64_t, int64_t, int64_t, bool) { return 0; }
int64_t alias_groups(int64_t, int64_t, int64_t, bool) { return 0; }
KernelStageAttrs alias_column_stage_attrs(int, int64_t, int64_t, int64_t, bool, int, bool) { return {}; }
KernelStageAttrs alias_column_half_stage_attrs(int, int64_t, int64_t, int64_t, bool, int) { return {}; }
cudaError_t launch_alias_column(void *, const void *, int64_t, int64_t, int64_t,
                                int64_t, int64_t, bool, int64_t, cudaStream_t,
                                const TapTables &, int, bool) {
    return cudaErrorNotSupported;
}
} // namespace converse2d::fixed_filter
#endif
