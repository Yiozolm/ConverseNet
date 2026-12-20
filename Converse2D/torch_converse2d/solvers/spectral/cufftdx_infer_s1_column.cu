// Column-pass launches and compiled-plane table of the s=1 fixed filter
// (fixed_filter_launch.h). Supports separable taps (kh in {3, 5, 7}, SMEM tap
// preload, float4 vector I/O, 90/180-deg twid symmetry), cached G^T, FactorizedColumnFFT,
// and chunked L2 tiling via plane_offset. No ATen headers; see fixed_filter_launch.h.
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#include "cufftdx_infer.h"

#include <algorithm>
#include <type_traits>

#ifdef CONVERSE2D_WITH_CUFFTDX
#include "../../runtime/config.h"
#include "../../runtime/cufftdx_s1.cuh"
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

template <class P, int KH, bool USE_PDL>
#ifdef __CUDA_ARCH__
__global__ void __launch_bounds__(P::threads, P::min_blocks_1buf(__CUDA_ARCH__))
#else
__global__ void __launch_bounds__(P::threads, 1)
#endif
    column_taps_tma_1buf_kernel(const __grid_constant__ CUtensorMap tmap,
                                const dx::PipeArgs a) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    using ColF = typename P::ColF;
    using ColI = typename P::ColI;
    using C = typename P::complex_type;
    constexpr unsigned H = P::height;
    constexpr unsigned F = P::FF;
    constexpr unsigned EPT = P::EPT_;

    extern __shared__ __align__(128) unsigned char smem[];
    C *tile = reinterpret_cast<C *>(smem);
    float2 *stab = reinterpret_cast<float2 *>(smem + P::buf_bytes);
    uint64_t *mbar = reinterpret_cast<uint64_t *>(smem + P::buf_bytes + P::tap_bytes);

    const unsigned tid = dx::column_tid<ColF>();
    const unsigned tx = tid % P::TX, f_lane = tid / P::TX;
    const unsigned plane = blockIdx.y;
    const unsigned v0 = blockIdx.x * F;
    const unsigned v = v0 + f_lane;
    const bool active = v < a.half;
    const unsigned gplane = a.batch_kernels
                                ? (plane + a.plane_offset)
                                : (plane + a.plane_offset) % a.channels;
    const unsigned valid_f = (v0 + F <= a.half) ? F : (v0 < a.half ? a.half - v0 : 0u);

    if (tid == 0u) {
        tma::tma_init_mbar(mbar, 1u);
        tma::tma_fence_mbar_init();
    }
    const float2 *gtab = a.tab + (static_cast<size_t>(gplane) * a.half + v0) * KH;
    for (unsigned e = tid; e < valid_f * static_cast<unsigned>(KH); e += P::threads)
        stab[e] = __ldg(gtab + e);
    __syncthreads();

    if constexpr (USE_PDL) {
        cudaGridDependencySynchronize();
    }

    if (tid == 0u) {
        uint64_t tok = 0;
        tma::issue_s1_g2s<P>(tile, &tmap, v0, plane, mbar, tok);
        tma::tma_wait_mbar(mbar, tok);
    }
    __syncthreads();

    C reg[P::storage];
#pragma unroll
    for (unsigned i = 0; i < EPT; ++i)
        reg[i] = active ? tma::tma_c_cref<P::SWIZZLE, F>(tile, tx + i * ColF::stride, f_lane)
                        : C{0.f, 0.f};
    __syncthreads();

    ColF().execute(reg, tile);
    if (active) {
        const unsigned global_plane = plane + a.plane_offset;
        const float lam = a.lamv ? __ldg(a.lamv + (global_plane % a.channels)) : a.lam;
        const float2 *fb_col = dx::resolve_s1_fb_col(
            a.fb_exact, a.needs_df64, global_plane, a.channels, a.kc,
            a.batch_kernels, H, a.half, v);
        dx::apply_taps_column<H, EPT, ColF::stride, KH>(
            reg, stab + f_lane * KH, a.twid, lam, a.inv_hw, tx, fb_col, a.half);
    }
    ColI().execute(reg, tile);
    __syncthreads();

#pragma unroll
    for (unsigned i = 0; i < EPT; ++i)
        tma::tma_c_ref<P::SWIZZLE, F>(tile, tx + i * ColI::stride, f_lane) = reg[i];
    tma::tma_fence_proxy_shared();
    __syncthreads();

    if (tid == 0u) {
        tma::issue_s1_s2g<P>(tile, &tmap, v0, plane);
        tma::tma_wait_s2g_read<0>();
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
    column_taps_tma_pipe2_kernel(const __grid_constant__ CUtensorMap tmap, const dx::PipeArgs a) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    using ColF = typename P::ColF;
    using ColI = typename P::ColI;
    using C = typename P::complex_type;
    constexpr unsigned H = P::height;
    constexpr unsigned F = P::FF;
    constexpr unsigned EPT = P::EPT_;

    extern __shared__ __align__(128) unsigned char smem[];
    C *buf0 = reinterpret_cast<C *>(smem);
    C *buf1 = reinterpret_cast<C *>(smem + P::buf_bytes);
    float2 *stab = reinterpret_cast<float2 *>(smem + 2u * P::buf_bytes);
    uint64_t *mbar = reinterpret_cast<uint64_t *>(
        smem + 2u * P::buf_bytes + P::tap_bytes);

    const unsigned tid = dx::column_tid<ColF>();
    const unsigned tx = tid % P::TX, f_lane = tid / P::TX;

    if (tid == 0u) {
        tma::tma_init_mbar(&mbar[0], 1u);
        tma::tma_init_mbar(&mbar[1], 1u);
        tma::tma_fence_mbar_init();
    }
    __syncthreads();

    auto decode = [&](unsigned item, unsigned &plane, unsigned &v0) {
        plane = item / a.groups;
        v0 = (item - plane * a.groups) * F;
    };

    const unsigned total_items = a.items;
    unsigned item = blockIdx.x;
    uint64_t tok0 = 0, tok1 = 0;
    unsigned plane_cur, v0_cur;
    decode(item, plane_cur, v0_cur);
    if constexpr (USE_PDL)
        cudaGridDependencySynchronize();
    if (tid == 0u)
        tma::issue_s1_g2s<P>(buf0, &tmap, v0_cur, plane_cur, &mbar[0], tok0);

    unsigned cur = 0u;
    bool has_s2g_in_flight = false;

    for (; item < total_items; item += gridDim.x, cur ^= 1u) {
        C *b_cur = cur ? buf1 : buf0;
        C *b_nxt = cur ? buf0 : buf1;
        uint64_t *bar_cur = cur ? &mbar[1] : &mbar[0];
        uint64_t *bar_nxt = cur ? &mbar[0] : &mbar[1];
        decode(item, plane_cur, v0_cur);
        const unsigned next_item = item + gridDim.x;
        const bool has_next = next_item < total_items;
        unsigned plane_nxt = 0u, v0_nxt = 0u;
        if (has_next)
            decode(next_item, plane_nxt, v0_nxt);

        const unsigned v = v0_cur + f_lane;
        const bool active = v < a.half;
        const unsigned gplane = a.batch_kernels
                                    ? (plane_cur + a.plane_offset)
                                    : (plane_cur + a.plane_offset) % a.channels;
        const unsigned valid_f =
            (v0_cur + F <= a.half) ? F : (v0_cur < a.half ? a.half - v0_cur : 0u);

        // Wait for current tile's TMA G2S.
        if (tid == 0u)
            tma::tma_wait_mbar(bar_cur, cur ? tok1 : tok0);
        __syncthreads();

        // Load tile from SMEM into registers + preload taps for current tile.
        const float2 *gtab = a.tab + (static_cast<size_t>(gplane) * a.half + v0_cur) * KH;
        for (unsigned e = tid; e < valid_f * static_cast<unsigned>(KH); e += P::threads)
            stab[e] = __ldg(gtab + e);

        C reg[P::storage];
#pragma unroll
        for (unsigned i = 0; i < EPT; ++i)
            reg[i] = active ? tma::tma_c_cref<P::SWIZZLE, F>(b_cur, tx + i * ColF::stride, f_lane)
                            : C{0.f, 0.f};
        __syncthreads(); // b_cur is now free as cuFFTDx workspace, and stab is ready

        ColF().execute(reg, b_cur);

        // The alternate buffer is reusable once its previous S2G has read it.
        if (has_next && tid == 0u) {
            if (has_s2g_in_flight)
                tma::tma_wait_s2g_read<0>();
            uint64_t t_new = 0;
            tma::issue_s1_g2s<P>(b_nxt, &tmap, v0_nxt, plane_nxt, bar_nxt, t_new);
            if (cur) tok0 = t_new; else tok1 = t_new;
        }

        if (active) {
            const unsigned global_plane = plane_cur + a.plane_offset;
            const float lam = a.lamv ? __ldg(a.lamv + (global_plane % a.channels)) : a.lam;
            const float2 *fb_col = dx::resolve_s1_fb_col(
                a.fb_exact, a.needs_df64, global_plane, a.channels, a.kc,
                a.batch_kernels, H, a.half, v);
            dx::apply_taps_column<H, EPT, ColF::stride, KH>(
                reg, stab + f_lane * KH, a.twid, lam, a.inv_hw, tx, fb_col, a.half);
        }
        ColI().execute(reg, b_cur);
        __syncthreads();

#pragma unroll
        for (unsigned i = 0; i < EPT; ++i)
            tma::tma_c_ref<P::SWIZZLE, F>(b_cur, tx + i * ColI::stride, f_lane) = reg[i];
        tma::tma_fence_proxy_shared();
        __syncthreads();

        if (tid == 0u) {
            tma::issue_s1_s2g<P>(b_cur, &tmap, v0_cur, plane_cur);
            has_s2g_in_flight = true;
        }
    }

    if (tid == 0u && has_s2g_in_flight)
        tma::tma_wait_s2g_read<0>();
    if constexpr (USE_PDL)
        cudaTriggerProgrammaticLaunchCompletion();
#endif
}


template <class P>
struct TmaColTraits {
    static constexpr bool supported = false;
};

template <unsigned H, unsigned EPT, unsigned F, unsigned A, bool PG, bool VIO>
struct TmaColTraits<dx::Column<H, EPT, F, A, PG, VIO>> {
    static constexpr unsigned swz = (F == 4u) ? 32u : (F == 8u) ? 64u : (F == 16u) ? 128u : 0u;
    static constexpr bool supported = H >= 64u && tma::tma_swizzle_compatible(H, F, swz);
    using TmaP = tma::TmaColumn<H, EPT, F, tma::kTmaDxArch, supported ? swz : 0u>;
};

using Col9 = dx::Column<9, 9, 32, ARCH>;
using Col16 = dx::Column<16, 4, 32, ARCH>;
using Col32 = dx::Column<32, 8, 16, ARCH>;
using Col33 = dx::Column<33, 33, 32, ARCH>;
using Col48 = dx::Column<48, 6, 16, ARCH>;
using Col64 = dx::Column<64, 8, 16, ARCH>;
using Col96 = dx::Column<96, 6, 8, ARCH>;
using Col100 = dx::Column<100, 10, 8, ARCH>;
using Col128 = dx::Column<128, 8, 8, ARCH, true>;
using Col144 = dx::Column<144, 12, 8, ARCH>;
using Col192 = dx::Column<192, 12, 8, ARCH>;
using Col200 = dx::Column<200, 10, 8, ARCH>;
using Col256 = dx::Column<256, 8, 8, ARCH, true>;
using Col288 = dx::Column<288, 12, 8, ARCH>;
using Col300 = dx::Column<300, 12, 8, ARCH>;
using Col384 = dx::Column<384, 12, 8, ARCH>;
using Col512 = dx::Column<512, 8, 4, ARCH>;
using Col576 = dx::Column<576, 24, 8, ARCH>;
using Col768 = dx::Column<768, 24, 8, ARCH>;
using Col1024 = dx::Column<1024, 16, 4, ARCH>;
using Col1536 = dx::Column<1536, 24, 2, ARCH>;
using Col2048 = dx::Column<2048, 16, 2, ARCH>;

struct ColumnHalfArgs {
    dx::PipeArgs filter;
    __half2 *z;
    const float *scale_row;
    float *scale_col;
};

template <class P, unsigned F>
struct PortableColumnHalf : P {
    static constexpr unsigned FF = F;
    static constexpr unsigned buf_bytes = tma::round128(dx::umax(
        P::work_bytes, P::height * (F + 1u) * sizeof(__half2)));
    static constexpr unsigned tap_bytes = tma::round128(F * 7u * sizeof(float2));
    static constexpr unsigned smem = buf_bytes + tap_bytes + P::height * sizeof(float);
};

template <class P, int KH>
__device__ __forceinline__ void load_half_column_taps(const dx::PipeArgs &a, float2 *stab,
    unsigned tid, unsigned v0, unsigned plane) {
    const unsigned global_plane = plane + a.plane_offset;
    const unsigned gplane = a.batch_kernels ? global_plane : global_plane % a.channels;
    const auto *tab = a.tab + (size_t(gplane) * a.half + v0) * KH;
    const unsigned valid = min(P::FF, a.half - v0);
    for (unsigned e = tid; e < valid * KH; e += P::threads)
        stab[e] = __ldg(tab + e);
}

template <class P, int KH, bool TMA>
__device__ __forceinline__ void column_half_finish(
    typename P::complex_type (&reg)[P::storage], __half2 *tile, const float2 *stab,
    const ColumnHalfArgs &a, unsigned tx, unsigned lane, unsigned plane, unsigned v) {
    using FFT = typename P::ColI;
    using Storage = dx::SpectrumStorageTraits<__half2>;
    const bool active = v < a.filter.half;
    if (active) {
        const unsigned global_plane = plane + a.filter.plane_offset;
        const float lam = __ldg(a.filter.lamv + global_plane % a.filter.channels);
        const float2 *fb_col = dx::resolve_s1_fb_col(
            a.filter.fb_exact, a.filter.needs_df64, global_plane, a.filter.channels,
            a.filter.kc, a.filter.batch_kernels, P::height, a.filter.half, v);
        dx::apply_taps_column<P::height, FFT::elements_per_thread, P::TX, KH>(
            reg, stab + lane * KH, a.filter.twid, lam, a.filter.inv_hw, tx,
            fb_col, a.filter.half);
    }
    FFT().execute(reg, tile);
    __syncthreads();
    const float inv = dx::spectrum_inv_scale<P::TX, P::FF, FFT::elements_per_thread>(
        reg, P::height, tx, lane, reinterpret_cast<float *>(tile),
        active ? a.scale_col + size_t(plane) * a.filter.half + v : nullptr);
    // The reduction aliases the output tile.
    if constexpr (dx::spectrum_peak_count<P::TX, P::FF> != 0u)
        __syncthreads();
    if (active) {
#pragma unroll
        for (unsigned i = 0; i < FFT::elements_per_thread; ++i) {
            const unsigned row = tx + i * P::TX;
            if constexpr (TMA)
                tma::tma_h2_ref<P::SWIZZLE, P::FF>(tile, row, lane) = Storage::pack(reg[i], inv);
            else
                tile[row * (P::FF + 1u) + lane] = Storage::pack(reg[i], inv);
        }
    }
}

template <class P, int KH, bool TMA>
__device__ __forceinline__ void column_half_forward(
    typename P::complex_type (&reg)[P::storage], __half2 *tile, const float *scales,
    unsigned tx, unsigned lane, bool active) {
    using FFT = typename P::ColF;
    using C = typename P::complex_type;
    using Storage = dx::SpectrumStorageTraits<__half2>;
#pragma unroll
    for (unsigned i = 0; i < FFT::elements_per_thread; ++i) {
        const unsigned row = tx + i * P::TX;
        C value{0.f, 0.f};
        if (active) {
            __half2 packed;
            if constexpr (TMA)
                packed = tma::tma_h2_cref<P::SWIZZLE, P::FF>(tile, row, lane);
            else
                packed = tile[row * (P::FF + 1u) + lane];
            value = Storage::template unpack<C>(packed, scales[row]);
        }
        reg[i] = value;
    }
    __syncthreads();
    FFT().execute(reg, tile);
}

template <class P, int KH>
__global__ void __launch_bounds__(P::threads, 1)
column_half_taps_portable_kernel(const ColumnHalfArgs a) {
    extern __shared__ __align__(128) unsigned char smem[];
    auto *tile = reinterpret_cast<__half2 *>(smem);
    auto *stab = reinterpret_cast<float2 *>(smem + P::buf_bytes);
    auto *scales = reinterpret_cast<float *>(smem + P::buf_bytes + P::tap_bytes);
    const unsigned tid = dx::column_tid<typename P::ColF>();
    const unsigned tx = tid % P::TX, lane = tid / P::TX;
    const unsigned plane = blockIdx.y, v0 = blockIdx.x * P::FF;
    auto *z = a.z + size_t(plane) * P::height * a.filter.pitch;

    load_half_column_taps<P, KH>(a.filter, stab, tid, v0, plane);
    for (unsigned row = tid; row < P::height; row += P::threads)
        scales[row] = a.scale_row[size_t(plane) * P::height + row];
    dx::transfer_column_tile<false, P::height, P::FF, P::threads>(
        tile, z, tid, a.filter.pitch, a.filter.half, v0);
    __syncthreads();

    typename P::complex_type reg[P::storage];
    column_half_forward<P, KH, false>(reg, tile, scales, tx, lane, v0 + lane < a.filter.half);
    column_half_finish<P, KH, false>(reg, tile, stab, a, tx, lane, plane, v0 + lane);
    __syncthreads();
    dx::transfer_column_tile<true, P::height, P::FF, P::threads>(
        tile, z, tid, a.filter.pitch, a.filter.half, v0);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
template <class P, int KH, bool PIPE2>
__device__ __forceinline__ void column_half_tma_body(const CUtensorMap *map,
    const ColumnHalfArgs &a, bool pdl, unsigned char *smem) {
    constexpr unsigned buffers = PIPE2 ? 2u : 1u;
    auto *stab = reinterpret_cast<float2 *>(smem + buffers * P::buf_bytes);
    auto *bar = reinterpret_cast<uint64_t *>(smem + buffers * P::buf_bytes + P::tap_bytes);
    auto *scales = reinterpret_cast<float *>(smem + buffers * P::buf_bytes + P::tap_bytes + P::bar_bytes);
    const unsigned tid = dx::column_tid<typename P::ColF>();
    const unsigned tx = tid % P::TX, lane = tid / P::TX;
    if (tid == 0u) {
        tma::tma_init_mbar(bar, 1u);
        if constexpr (PIPE2)
            tma::tma_init_mbar(bar + 1, 1u);
        tma::tma_fence_mbar_init();
    }
    if (pdl)
        cudaGridDependencySynchronize();

    const unsigned first = PIPE2 ? blockIdx.x : blockIdx.y * a.filter.groups + blockIdx.x;
    const unsigned end = PIPE2 ? a.filter.items : first + 1u;
    const unsigned step = PIPE2 ? gridDim.x : 1u;
    unsigned prev_plane = ~0u;
    uint64_t token = 0;
    if (tid == 0u)
        tma::issue_s1_half_g2s<P>(reinterpret_cast<__half2 *>(smem), map,
            (first % a.filter.groups) * P::FF, first / a.filter.groups, bar, token);

    unsigned cur = 0u;
#pragma unroll 1
    for (unsigned item = first; item < end; item += step, cur ^= 1u) {
        const unsigned plane = item / a.filter.groups;
        const unsigned v0 = (item % a.filter.groups) * P::FF;
        auto *tile = reinterpret_cast<__half2 *>(smem + cur * P::buf_bytes);
        if (tid == 0u) {
            tma::tma_wait_mbar(bar + cur, token);
            if constexpr (PIPE2) {
                const unsigned next = item + step;
                if (next < end) {
                    tma::tma_wait_s2g_read<0>();
                    tma::issue_s1_half_g2s<P>(
                        reinterpret_cast<__half2 *>(smem + (cur ^ 1u) * P::buf_bytes), map,
                        (next % a.filter.groups) * P::FF, next / a.filter.groups, bar + (cur ^ 1u), token);
                }
            }
        }
        load_half_column_taps<P, KH>(a.filter, stab, tid, v0, plane);
        if (plane != prev_plane) {
            for (unsigned row = tid; row < P::height; row += P::threads)
                scales[row] = a.scale_row[size_t(plane) * P::height + row];
        }
        prev_plane = plane;
        __syncthreads();

        typename P::complex_type reg[P::storage];
        column_half_forward<P, KH, true>(reg, tile, scales, tx, lane, v0 + lane < a.filter.half);
        column_half_finish<P, KH, true>(reg, tile, stab, a, tx, lane, plane, v0 + lane);
        tma::tma_fence_proxy_shared();
        __syncthreads();
        if (tid == 0u)
            tma::issue_s1_half_s2g<P>(tile, map, v0, plane);
    }
    if (tid == 0u)
        tma::tma_wait_s2g_read<0>();
    if (pdl)
        cudaTriggerProgrammaticLaunchCompletion();
}
#endif

template <class P, int KH>
__global__ void __launch_bounds__(P::threads, 1)
column_half_taps_tma_1buf_kernel(const __grid_constant__ CUtensorMap map, const ColumnHalfArgs a, bool pdl) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    extern __shared__ __align__(512) unsigned char half_smem[];
    column_half_tma_body<P, KH, false>(&map, a, pdl, half_smem);
#endif
}

template <class P, int KH>
__global__ void __launch_bounds__(P::threads, 1)
column_half_taps_tma_pipe2_kernel(const __grid_constant__ CUtensorMap map, const ColumnHalfArgs a, bool pdl) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    extern __shared__ __align__(512) unsigned char half_smem[];
    column_half_tma_body<P, KH, true>(&map, a, pdl, half_smem);
#endif
}

template <class P, int KH>
cudaError_t launch_column_half_kh(void *z, const float *scale_row, float *scale_col, int64_t planes,
    int64_t channels, int64_t w, bool batch_kernels, int64_t offset,
    cudaStream_t stream, const TapTables &taps, int dev, bool pdl) {
    constexpr unsigned H = P::height, F = P::ColF::ffts_per_block;
    constexpr unsigned SWZ = F == 4u ? 0u : F * 4u;
    using Portable = PortableColumnHalf<P, F>;
    using Tma = tma::TmaColumnHalf<H, P::ColF::elements_per_thread, F, tma::kTmaDxArch, SWZ>;
    constexpr auto one = column_half_taps_tma_1buf_kernel<Tma, KH>;
    constexpr auto two = column_half_taps_tma_pipe2_kernel<Tma, KH>;
    constexpr auto portable = column_half_taps_portable_kernel<Portable, KH>;
    const bool use_tma = tma::tma_3d_ready<one>(dev) &&
        Tma::smem_1buf <= tma::device_attribute<cudaDevAttrMaxSharedMemoryPerBlockOptin>(dev) &&
        (reinterpret_cast<uintptr_t>(z) & 15u) == 0u;
    ColumnHalfArgs a{};
    a.filter.tab = static_cast<const float2 *>(taps.tab);
    a.filter.twid = static_cast<const float2 *>(taps.twid);
    a.filter.lamv = taps.lamv;
    a.filter.fb_exact = static_cast<const float2 *>(taps.fb_exact);
    a.filter.needs_df64 = taps.needs_df64;
    a.filter.kc = static_cast<unsigned>(taps.kc > 0 ? taps.kc : 0);
    a.filter.half = static_cast<unsigned>(w / 2 + 1);
    a.filter.pitch = static_cast<unsigned>(pitch(w));
    a.filter.channels = static_cast<unsigned>(channels);
    a.filter.groups = (a.filter.half + F - 1u) / F;
    a.filter.inv_hw = static_cast<float>(1.0 / (double(H) * w));
    a.filter.batch_kernels = batch_kernels;

    for (int64_t done = 0; done < planes; done += kMaxGridY) {
        const unsigned step = static_cast<unsigned>(std::min(kMaxGridY, planes - done));
        a.z = static_cast<__half2 *>(z) + done * H * a.filter.pitch;
        a.scale_row = scale_row + done * H;
        a.scale_col = scale_col + done * a.filter.half;
        a.filter.items = a.filter.groups * step;
        a.filter.plane_offset = static_cast<unsigned>(offset + done);
        const dim3 grid(a.filter.groups, step);
        CUtensorMap map{};
        if (use_tma && tma::make_half2_3d_tmap(map, a.z, a.filter.half, a.filter.pitch, H, step,
                F, Tma::CHUNK_H, tma::tma_swizzle_enum<SWZ>()) == CUDA_SUCCESS) {
            if (dx::configure_smem<one>(Tma::smem_1buf, stream, dev) == cudaSuccess) {
                const unsigned persistent = tma::pipe2_grid<Tma, one>(dev, a.filter.items);
                if (!persistent || dx::configure_smem<two>(Tma::smem_pipe2, stream, dev) == cudaSuccess) {
                    if (const auto err = tma::launch_optional_pdl(persistent ? two : one,
                            persistent ? dim3(persistent) : grid, Tma::block_dim,
                            persistent ? Tma::smem_pipe2 : Tma::smem_1buf, stream, pdl, map, a, pdl))
                        return err;
                    continue;
                }
            }
            cudaGetLastError();
        }
        if (const auto err = dx::configure_smem<portable>(Portable::smem, stream, dev))
            return err;
        portable<<<grid, P::block_dim, Portable::smem, stream>>>(a);
        if (const auto err = cudaGetLastError())
            return err;
    }
    return cudaSuccess;
}

template <class Result, class Visitor>
Result visit_column_half(int64_t H, Result fallback, Visitor visit) {
    switch (H) {
    case 128: return visit(Col128{});
    case 192: return visit(Col192{});
    case 200: return visit(Col200{});
    case 256: return visit(Col256{});
    case 384: return visit(Col384{});
    case 512: return visit(Col512{});
    case 768: return visit(Col768{});
    case 1024: return visit(Col1024{});
    default: return fallback;
    }
}

template <class Result, class Visitor>
Result visit_column(int64_t H, Result fallback, Visitor visit) {
    switch (H) {
    case 9: return visit(Col9{});
    case 16: return visit(Col16{});
    case 32: return visit(Col32{});
    case 33: return visit(Col33{});
    case 48: return visit(Col48{});
    case 64: return visit(Col64{});
    case 96: return visit(Col96{});
    case 100: return visit(Col100{});
    case 128: return visit(Col128{});
    case 144: return visit(Col144{});
    case 192: return visit(Col192{});
    case 200: return visit(Col200{});
    case 256: return visit(Col256{});
    case 288: return visit(Col288{});
    case 300: return visit(Col300{});
    case 384: return visit(Col384{});
    case 512: return visit(Col512{});
    case 576: return visit(Col576{});
    case 768: return visit(Col768{});
    case 1024: return visit(Col1024{});
    case 1536: return visit(Col1536{});
    case 2048: return visit(Col2048{});
    default: return fallback;
    }
}

template <class P>
cudaError_t column_gt(void *z, const void *gt, int64_t planes, int64_t channels,
                      int64_t w, bool batch_kernels, int64_t plane_offset,
                      cudaStream_t stream, int dev) {
    if (planes < 0)
        return cudaErrorInvalidValue;
    if (planes == 0)
        return cudaSuccess;
    cudaError_t error;
    auto kernel = batch_kernels
        ? dx::configure_kernel<dx::column_filter<P, true>>(error, P::smem_bytes, stream, dev)
        : dx::configure_kernel<dx::column_filter<P, false>>(error, P::smem_bytes, stream, dev);
    if (error)
        return error;
    constexpr unsigned F = P::ColF::ffts_per_block;
    const unsigned half = static_cast<unsigned>(w / 2 + 1);
    const int64_t p = pitch(w);
    const unsigned gx = (half + F - 1) / F;
    auto *zp = static_cast<float2 *>(z);
    for (int64_t done = 0; done < planes; done += kMaxGridY) {
        const int64_t step = std::min(kMaxGridY, planes - done);
        const dim3 grid(gx, static_cast<unsigned>(step));
        kernel<<<grid, P::block_dim, P::smem_bytes, stream>>>(
            zp + done * static_cast<int64_t>(P::height) * p,
            static_cast<const float2 *>(gt), static_cast<unsigned>(p), half,
            static_cast<unsigned>(channels),
            static_cast<unsigned>(plane_offset + done), 1u);
        if (const cudaError_t err = cudaGetLastError())
            return err;
    }
    return cudaSuccess;
}

template <class P, int KH>
cudaError_t column_taps_kh(void *z, int64_t planes, int64_t channels, int64_t w,
                           bool batch_kernels, int64_t plane_offset,
                           cudaStream_t stream, const TapTables &taps, int dev,
                           bool use_pdl) {
    if (planes < 0)
        return cudaErrorInvalidValue;
    if (planes == 0)
        return cudaSuccess;
    constexpr unsigned F = P::ColF::ffts_per_block;
    dx::PipeArgs a{};
    a.tab = static_cast<const float2 *>(taps.tab);
    a.twid = static_cast<const float2 *>(taps.twid);
    a.lamv = taps.lamv;
    a.fb_exact = static_cast<const float2 *>(taps.fb_exact);
    a.needs_df64 = taps.needs_df64;
    a.kc = static_cast<unsigned>(taps.kc > 0 ? taps.kc : 0);
    a.pitch = static_cast<unsigned>(pitch(w));
    a.half = static_cast<unsigned>(w / 2 + 1);
    a.batches = 1u;
    a.channels = static_cast<unsigned>(channels);
    a.groups = (a.half + F - 1) / F;
    a.inv_hw = static_cast<float>(1.0 / (static_cast<double>(P::height) * static_cast<double>(w)));
    a.batch_kernels = batch_kernels;
    auto *zp = static_cast<float2 *>(z);

    int64_t done = 0;
    if constexpr (TmaColTraits<P>::supported) {
        using TmaP = typename TmaColTraits<P>::TmaP;
        constexpr auto k_nopdl = column_taps_tma_1buf_kernel<TmaP, KH, false>;
        constexpr auto k_pdl = column_taps_tma_1buf_kernel<TmaP, KH, true>;
        if ((reinterpret_cast<uintptr_t>(z) & 15u) == 0u &&
            tma::tma_3d_ready<k_nopdl>(dev)) {
            const bool run_pdl = use_pdl && tma::pdl_ready<k_pdl>(dev);
            const cudaError_t cfg_err = run_pdl
                ? dx::configure_smem<k_pdl>(TmaP::smem_1buf, stream, dev)
                : dx::configure_smem<k_nopdl>(TmaP::smem_1buf, stream, dev);
            if (cfg_err == cudaSuccess) {
                for (; done < planes; done += kMaxGridY) {
                    const int64_t step = std::min(kMaxGridY, planes - done);
                    auto *z_step = zp + done * static_cast<int64_t>(P::height) * a.pitch;
                    CUtensorMap tmap{};
                    if (tma::make_complex_3d_tmap(
                            tmap, z_step, a.half, a.pitch, P::height,
                            static_cast<unsigned>(step), TmaP::FF, TmaP::CHUNK_H,
                            tma::tma_swizzle_enum<TmaP::SWIZZLE>()) != CUDA_SUCCESS) {
                        break;
                    }
                    a.z = z_step;
                    a.items = a.groups * static_cast<unsigned>(step);
                    a.plane_offset = static_cast<unsigned>(plane_offset + done);
                    const unsigned persistent = run_pdl
                        ? tma::pipe2_grid<TmaP, k_pdl>(dev, a.items)
                        : tma::pipe2_grid<TmaP, k_nopdl>(dev, a.items);
                    if (persistent) {
                        constexpr auto k0 = column_taps_tma_pipe2_kernel<TmaP, KH, false>;
                        constexpr auto k1 = column_taps_tma_pipe2_kernel<TmaP, KH, true>;
                        const auto cfg = run_pdl
                            ? dx::configure_smem<k1>(TmaP::smem_pipe2, stream, dev)
                            : dx::configure_smem<k0>(TmaP::smem_pipe2, stream, dev);
                        if (cfg == cudaSuccess) {
                            const auto err = tma::launch_optional_pdl(
                                run_pdl ? k1 : k0, dim3(persistent), TmaP::block_dim,
                                TmaP::smem_pipe2, stream, run_pdl, tmap, a);
                            if (err)
                                return err;
                            continue;
                        }
                        cudaGetLastError();
                    }
                    const dim3 grid(a.groups, static_cast<unsigned>(step));
                    const cudaError_t err = run_pdl
                        ? tma::launch_optional_pdl(k_pdl, grid, TmaP::block_dim,
                                                   TmaP::smem_1buf, stream, true, tmap, a)
                        : tma::launch_optional_pdl(k_nopdl, grid, TmaP::block_dim,
                                                   TmaP::smem_1buf, stream, false, tmap, a);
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

    if (const cudaError_t error =
            dx::configure_smem<dx::column_taps<P, KH>>(P::taps_smem_bytes, stream, dev))
        return error;
    for (; done < planes; done += kMaxGridY) {
        const int64_t step = std::min(kMaxGridY, planes - done);
        a.z = zp + done * static_cast<int64_t>(P::height) * a.pitch;
        a.items = a.groups * static_cast<unsigned>(step);
        a.plane_offset = static_cast<unsigned>(plane_offset + done);
        const dim3 grid(a.groups, static_cast<unsigned>(step));
        dx::column_taps<P, KH><<<grid, P::block_dim, P::taps_smem_bytes, stream>>>(a);
        if (const cudaError_t err = cudaGetLastError())
            return err;
    }
    return cudaSuccess;
}

template <class P>
cudaError_t dispatch_column(void *z, const void *gt, int64_t planes,
                            int64_t channels, int64_t w, bool batch_kernels,
                            int64_t plane_offset, cudaStream_t stream,
                            const TapTables *taps, int dev, bool use_pdl) {
    if (!taps)
        return column_gt<P>(z, gt, planes, channels, w, batch_kernels,
                            plane_offset, stream, dev);
    switch (taps->kh) {
    case 3: return column_taps_kh<P, 3>(z, planes, channels, w, batch_kernels, plane_offset, stream, *taps, dev, use_pdl);
    case 5: return column_taps_kh<P, 5>(z, planes, channels, w, batch_kernels, plane_offset, stream, *taps, dev, use_pdl);
    case 7: return column_taps_kh<P, 7>(z, planes, channels, w, batch_kernels, plane_offset, stream, *taps, dev, use_pdl);
    default: return cudaErrorInvalidValue;
    }
}
} // namespace

bool column_half_supported(int64_t h) {
    return column_half_smem(h) > 0;
}

int64_t column_half_smem(int64_t h) {
    return visit_column_half(h, int64_t{0}, [](auto col) {
        using P = decltype(col);
        return static_cast<int64_t>(PortableColumnHalf<P, P::ColF::ffts_per_block>::smem);
    });
}

cudaError_t launch_column_half(void *z_h2, const float *scale_row, float *scale_col,
    int64_t planes, int64_t channels, int64_t h, int64_t w, bool batch_kernels,
    int64_t plane_offset, cudaStream_t stream, const TapTables &taps, int dev, bool use_pdl) {
    if (planes < 0)
        return cudaErrorInvalidValue;
    return visit_column_half(h, cudaErrorInvalidValue, [&](auto col) {
        using P = decltype(col);
        const auto launch = [&](auto kh) {
            return launch_column_half_kh<P, decltype(kh)::value>(z_h2, scale_row, scale_col,
                planes, channels, w, batch_kernels, plane_offset, stream, taps, dev, use_pdl);
        };
        switch (taps.kh) {
        case 3: return launch(std::integral_constant<int, 3>{});
        case 5: return launch(std::integral_constant<int, 5>{});
        case 7: return launch(std::integral_constant<int, 7>{});
        default: return cudaErrorInvalidValue;
        }
    });
}

Kind kind(int64_t h, int64_t w) {
    if (fused_smem(h, w, true) > 0)
        return FUSED;
    if (w >= 2 && visit_column(h, false, [](auto) { return true; }))
        return COLUMN;
    if (fused_gen_smem(h, w) > 0)
        return FUSED_GEN;
    return NONE;
}

int64_t column_groups(int64_t h, int64_t w) {
    if (w < 2)
        return 0;
    return visit_column(h, int64_t{0}, [w](auto col) {
        constexpr int64_t F = decltype(col)::ColF::ffts_per_block;
        return (w / 2 + F) / F;
    });
}

int64_t column_smem(int64_t h, bool use_taps) {
    return visit_column(h, int64_t{0}, [use_taps](auto col) {
        using P = decltype(col);
        return static_cast<int64_t>(use_taps ? P::taps_smem_bytes : P::smem_bytes);
    });
}

KernelStageAttrs column_stage_attrs(int dev, int64_t h, bool use_taps, int kh,
                                    bool batch_kernels, bool use_pdl) {
    const auto p2_mode = converse2d::config::tma_pipe2_mode();
    const bool p2_off = p2_mode == converse2d::config::TmaPipe2Mode::Off;
    const bool p2_force = p2_mode == converse2d::config::TmaPipe2Mode::Force;
    const int optin = tma::device_attribute<cudaDevAttrMaxSharedMemoryPerBlockOptin>(dev);
    return visit_column(h, KernelStageAttrs{}, [&](auto col) -> KernelStageAttrs {
        using P = decltype(col);
        constexpr int F = static_cast<int>(P::ColF::ffts_per_block);
        const int p_threads = static_cast<int>(P::block_dim.x * P::block_dim.y * P::block_dim.z);
        if (!use_taps) {
            return batch_kernels
                ? dx::query_stage_attrs<dx::column_filter<P, true>>(p_threads, P::smem_bytes, F, false)
                : dx::query_stage_attrs<dx::column_filter<P, false>>(p_threads, P::smem_bytes, F, false);
        }
        auto q_kh = [&](auto kh_tag) -> KernelStageAttrs {
            constexpr int KH = decltype(kh_tag)::value;
            if constexpr (TmaColTraits<P>::supported) {
                using TmaP = typename TmaColTraits<P>::TmaP;
                constexpr auto k_nopdl = column_taps_tma_1buf_kernel<TmaP, KH, false>;
                constexpr auto k_pdl = column_taps_tma_1buf_kernel<TmaP, KH, true>;
                if (tma::tma_3d_ready<k_nopdl>(dev) &&
                    static_cast<int>(TmaP::smem_1buf) <= optin) {
                    const bool run_pdl = use_pdl && tma::pdl_ready<k_pdl>(dev);
                    const bool can_p2 = !p2_off && static_cast<int>(TmaP::smem_pipe2) <= optin;
                    const int t_threads = static_cast<int>(TmaP::block_dim.x * TmaP::block_dim.y * TmaP::block_dim.z);
                    return run_pdl
                        ? dx::query_stage_attrs<k_pdl>(t_threads, TmaP::smem_1buf, F, true, can_p2, p2_force)
                        : dx::query_stage_attrs<k_nopdl>(t_threads, TmaP::smem_1buf, F, true, can_p2, p2_force);
                }
            }
            return dx::query_stage_attrs<dx::column_taps<P, KH>>(p_threads, P::taps_smem_bytes, F, false);
        };
        switch (kh) {
        case 3: return q_kh(std::integral_constant<int, 3>{});
        case 5: return q_kh(std::integral_constant<int, 5>{});
        case 7: return q_kh(std::integral_constant<int, 7>{});
        default: return {};
        }
    });
}

KernelStageAttrs column_half_stage_attrs(int dev, int64_t h, int kh) {
    const auto p2_mode = converse2d::config::tma_pipe2_mode();
    const bool p2_off = p2_mode == converse2d::config::TmaPipe2Mode::Off;
    const bool p2_force = p2_mode == converse2d::config::TmaPipe2Mode::Force;
    const int optin = tma::device_attribute<cudaDevAttrMaxSharedMemoryPerBlockOptin>(dev);
    return visit_column_half(h, KernelStageAttrs{}, [&](auto col) -> KernelStageAttrs {
        using P = decltype(col);
        constexpr unsigned H = P::height, F = P::ColF::ffts_per_block;
        constexpr unsigned SWZ = F == 4u ? 0u : F * 4u;
        using Portable = PortableColumnHalf<P, F>;
        using Tma = tma::TmaColumnHalf<H, P::ColF::elements_per_thread, F, tma::kTmaDxArch, SWZ>;
        auto q_kh = [&](auto kh_tag) -> KernelStageAttrs {
            constexpr int KH = decltype(kh_tag)::value;
            constexpr auto one = column_half_taps_tma_1buf_kernel<Tma, KH>;
            constexpr auto portable = column_half_taps_portable_kernel<Portable, KH>;
            if (tma::tma_3d_ready<one>(dev) && static_cast<int>(Tma::smem_1buf) <= optin) {
                const bool can_p2 = !p2_off && static_cast<int>(Tma::smem_pipe2) <= optin;
                const int t_threads = static_cast<int>(Tma::block_dim.x * Tma::block_dim.y * Tma::block_dim.z);
                return dx::query_stage_attrs<one>(t_threads, Tma::smem_1buf, static_cast<int>(F), true, can_p2, p2_force);
            }
            const int p_threads = static_cast<int>(P::block_dim.x * P::block_dim.y * P::block_dim.z);
            return dx::query_stage_attrs<portable>(p_threads, Portable::smem, static_cast<int>(F), false);
        };
        switch (kh) {
        case 3: return q_kh(std::integral_constant<int, 3>{});
        case 5: return q_kh(std::integral_constant<int, 5>{});
        case 7: return q_kh(std::integral_constant<int, 7>{});
        default: return {};
        }
    });
}

cudaError_t launch_column(void *z, const void *gt, int64_t planes,
                          int64_t channels, int64_t h, int64_t w,
                          bool batch_kernels, int64_t plane_offset,
                          cudaStream_t stream, const TapTables *taps, int dev,
                          bool use_pdl) {
    return visit_column(h, cudaErrorInvalidValue, [&](auto col) {
        return dispatch_column<decltype(col)>(z, gt, planes, channels, w,
                                              batch_kernels, plane_offset,
                                              stream, taps, dev, use_pdl);
    });
}
} // namespace converse2d::fixed_filter
#else
namespace converse2d::fixed_filter {
bool column_half_supported(int64_t) { return false; }
int64_t column_half_smem(int64_t) { return 0; }
cudaError_t launch_column_half(void *, const float *, float *, int64_t, int64_t, int64_t, int64_t,
    bool, int64_t, cudaStream_t, const TapTables &, int, bool) { return cudaErrorNotSupported; }
Kind kind(int64_t, int64_t) { return NONE; }
int64_t column_groups(int64_t, int64_t) { return 0; }
int64_t column_smem(int64_t, bool) { return 0; }
KernelStageAttrs column_stage_attrs(int, int64_t, bool, int, bool, bool) { return {}; }
KernelStageAttrs column_half_stage_attrs(int, int64_t, int) { return {}; }
cudaError_t launch_column(void *, const void *, int64_t, int64_t, int64_t, int64_t,
                          bool, int64_t, cudaStream_t, const TapTables *, int, bool) {
    return cudaErrorNotSupported;
}
} // namespace converse2d::fixed_filter
#endif

namespace converse2d::fixed_filter {
int64_t pitch(int64_t w) { return (w / 2 + 1 + 7) / 8 * 8; }
} // namespace converse2d::fixed_filter
