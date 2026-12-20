// Mixed-precision (FP16/BF16 spatial I/O + FP32 on-chip cuFFTDx spectrum)
// and fused padded s=1 single-pass inference launches.
// Pure standard C++ CUDA + official cuFFTDx Block API: zero inline PTX,
// zero spinlocks, zero undocumented macros, zero register spills.
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#include "cufftdx_infer.h"

#include <climits>
#include <cstdint>
#include <type_traits>

#ifdef CONVERSE2D_WITH_CUFFTDX
#include "../../runtime/cufftdx_s1.cuh"
#include "../../runtime/mixed_io.cuh"

#ifndef CONVERSE2D_DX_ARCH
#define CONVERSE2D_DX_ARCH 800
#endif

namespace converse2d::fixed_filter {
namespace {
namespace dx = converse2d::dx;
constexpr unsigned ARCH = CONVERSE2D_DX_ARCH;

template <class FusedBase, unsigned PS, unsigned SM_CC = CONVERSE2D_DX_ARCH>
struct FusedZSplitMixed : FusedBase {
    static constexpr unsigned PS_ = PS;
    static constexpr unsigned HH = cufftdx::size_of<typename FusedBase::ColF>::value;
    static constexpr unsigned WW = cufftdx::size_of<typename FusedBase::RowF>::value;
    static_assert(PS >= FusedBase::WH && 2 * PS >= WW, "Z rows must fit two pitches");
    static_assert(FusedBase::TX % 2 == 0, "row parity must be threadIdx.x parity");
    static constexpr unsigned buf_bytes =
        dx::round16(dx::umax(dx::umax(HH * PS * 8u, HH * WW * 4u), FusedBase::work_bytes));
    static constexpr unsigned tap_bytes = dx::round16(FusedBase::WH * 7u * 8u);
    static constexpr unsigned total_bytes = buf_bytes + tap_bytes;

    __host__ __device__ static constexpr unsigned sub_part_warps(unsigned blocks, unsigned warps) {
        return (blocks * warps + 3u) / 4u;
    }
    __host__ __device__ static constexpr unsigned min_blocks_for(unsigned sm_cc, bool taps) {
        constexpr unsigned warps = (FusedBase::threads + 31u) / 32u;
        const unsigned smem = taps ? total_bytes : buf_bytes;
        const unsigned fit_smem = dx::arch_optin_smem(sm_cc) / smem;
        const unsigned fit_thr = dx::arch_max_threads_per_sm(sm_cc) / (warps * 32u);
        const unsigned est_regs = 40u + 2u * FusedBase::storage + (taps ? 0u : 8u);
        const unsigned regs_per_warp = ((est_regs + 7u) / 8u) * 256u;
        if (fit_smem >= 3u && fit_thr >= 3u &&
            sub_part_warps(3u, warps) * regs_per_warp <= 16384u)
            return 3u;
        if (fit_smem >= 2u && fit_thr >= 2u &&
            sub_part_warps(2u, warps) * regs_per_warp <= 16384u)
            return 2u;
        return 1u;
    }
    [[maybe_unused]] static constexpr unsigned sm_cc = SM_CC;
};

template <class P, typename IoT, bool BATCH_KERNELS, bool TAPS, int KH = 3>
__device__ __forceinline__ void
    fused_zsplit_mixed_impl(const IoT *__restrict__ x, const float2 *__restrict__ gt,
                            IoT *__restrict__ out, unsigned channels,
                            unsigned H0, unsigned W0, unsigned pad, int pad_mode,
                            const dx::FusedTaps tp) {
    using RowF = typename P::RowF;
    using RowI = typename P::RowI;
    using ColF = typename P::ColF;
    using ColI = typename P::ColI;
    using C = typename P::complex_type;
    using Traits = converse2d::IoTraits<IoT>;
    constexpr unsigned H = cufftdx::size_of<ColF>::value;
    constexpr unsigned W = cufftdx::size_of<RowF>::value;
    constexpr unsigned WH = P::WH, TX = P::TX, PS = P::PS_;

    extern __shared__ __align__(16) unsigned char smem[];
    C *spectrum = reinterpret_cast<C *>(smem);
    float *real = reinterpret_cast<float *>(smem);
    void *work = smem;

    const unsigned plane = blockIdx.x;
    const unsigned gplane = BATCH_KERNELS ? plane : plane % channels;
    const IoT *xp = x + static_cast<size_t>(plane) * H0 * W0;
    IoT *op = out + static_cast<size_t>(plane) * H0 * W0;
    const unsigned t = threadIdx.x, j = threadIdx.y, tid = t + j * TX;
    C reg[P::storage];

    if constexpr (TAPS) {
        float2 *stab = reinterpret_cast<float2 *>(smem + P::buf_bytes);
        const float2 *gtab = tp.tab + static_cast<size_t>(gplane) * WH * KH;
        for (unsigned e = tid; e < WH * static_cast<unsigned>(KH); e += P::threads)
            stab[e] = __ldg(gtab + e);
    }

    converse2d::load_padded_plane_vec<IoT, H, W, P::threads>(
        real, xp, tid, H0, W0, pad, pad_mode);
    __syncthreads();

    const bool pair = j < P::PAIRS;
    for (unsigned i = 0; i < RowF::elements_per_thread; ++i) {
        const unsigned w = t + i * TX;
        reg[i] = pair ? C{real[2 * j * W + w], real[(2 * j + 1) * W + w]} : C{0.f, 0.f};
    }
    __syncthreads();
    RowF().execute(reg, work);
    __syncthreads();
    C *zrow = spectrum + 2 * j * PS;
    if (pair)
        for (unsigned i = 0; i < RowF::elements_per_thread; ++i)
            zrow[t + i * TX] = reg[i];
    __syncthreads();

    const bool column = j < WH;
    const unsigned mv = j == 0 ? 0 : W - j;
    const bool odd = t & 1u;
    const C *zp = spectrum + (t >> 1) * 2 * PS;
    for (unsigned i = 0; i < ColF::elements_per_thread; ++i) {
        C z{0.f, 0.f};
        if (column) {
            const C *zr = zp + i * TX * PS;
            const C a = zr[j], b = zr[mv];
            const float p1 = odd ? a.y : a.x, q1 = odd ? b.y : b.x;
            const float p2 = odd ? b.x : a.y, q2 = odd ? a.x : b.y;
            z = C{0.5f * (p1 + q1), 0.5f * (p2 - q2)};
        }
        reg[i] = z;
    }
    __syncthreads();
    ColF().execute(reg, work);
    if (column) {
        if constexpr (TAPS) {
            const float2 *stab = reinterpret_cast<const float2 *>(smem + P::buf_bytes);
            const float lam = __ldg(tp.lamv + (gplane % channels));
            const float2 *fb_col = dx::resolve_s1_fb_col(
                tp.fb_exact, tp.needs_df64, plane, channels, tp.kc, BATCH_KERNELS, H, WH, j);
            dx::apply_taps_column<H, ColF::elements_per_thread, TX, KH>(
                reg, stab + j * KH, tp.twid, lam, tp.inv_hw, t, fb_col, WH);
        } else {
            const C *g = reinterpret_cast<const C *>(gt) +
                         (static_cast<size_t>(gplane) * WH + j) * H;
            for (unsigned i = 0; i < ColF::elements_per_thread; ++i)
                reg[i] = dx::cmul(reg[i], g[t + i * TX]);
        }
    }
    ColI().execute(reg, work);
    __syncthreads();
    if (column)
        for (unsigned i = 0; i < ColI::elements_per_thread; ++i)
            spectrum[(t + i * TX) * PS + j] = reg[i];
    __syncthreads();

    for (unsigned i = 0; i < RowI::elements_per_thread; ++i) {
        const unsigned k = t + i * TX;
        C z{0.f, 0.f};
        if (pair) {
            if (k <= W / 2) {
                C a = zrow[k], b = zrow[PS + k];
                if (k == 0 || k == W / 2)
                    a.y = b.y = 0.f;
                z = C{a.x - b.y, a.y + b.x};
            } else {
                const C a = zrow[W - k], b = zrow[PS + W - k];
                z = C{a.x + b.y, b.x - a.y};
            }
        }
        reg[i] = z;
    }
    __syncthreads();
    RowI().execute(reg, work);
    __syncthreads();
    if (pair)
        for (unsigned i = 0; i < RowI::elements_per_thread; ++i) {
            const unsigned w = t + i * TX;
            real[2 * j * W + w] = reg[i].x;
            real[(2 * j + 1) * W + w] = reg[i].y;
        }
    __syncthreads();

    converse2d::store_cropped_plane_vec<IoT, H, W, P::threads>(
        op, real, tid, H0, W0, pad);
}

template <class P, typename IoT, bool BATCH_KERNELS, bool TAPS, int KH = 3>
#ifdef __CUDA_ARCH__
__global__ void __launch_bounds__(P::threads, P::min_blocks_for(__CUDA_ARCH__, TAPS))
#else
__global__ void __launch_bounds__(P::threads, P::min_blocks_for(P::sm_cc, TAPS))
#endif
    fused_zsplit_mixed_kernel(const IoT *__restrict__ x, const float2 *__restrict__ gt,
                              IoT *__restrict__ out, unsigned channels,
                              unsigned H0, unsigned W0, unsigned pad, int pad_mode,
                              const dx::FusedTaps tp) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    if constexpr (std::is_same_v<IoT, __nv_bfloat16>) return;
    else
#endif
    fused_zsplit_mixed_impl<P, IoT, BATCH_KERNELS, TAPS, KH>(
        x, gt, out, channels, H0, W0, pad, pad_mode, tp);
}

template <class P, typename IoT, bool BATCH_KERNELS, int KH = 3>
__device__ __forceinline__ void
    fused_gen_mixed_impl(const IoT *__restrict__ x, IoT *__restrict__ out,
                         unsigned channels, const dx::FusedTaps tp) {
    using RowF = typename P::RowF;
    using RowI = typename P::RowI;
    using ColF = typename P::ColF;
    using ColI = typename P::ColI;
    using C = typename P::complex_type;
    using Traits = converse2d::IoTraits<IoT>;
    constexpr unsigned H = cufftdx::size_of<ColF>::value;
    constexpr unsigned W = cufftdx::size_of<RowF>::value;
    constexpr unsigned WH = P::WH;
    constexpr unsigned FPB = ColF::ffts_per_block;
    extern __shared__ __align__(16) unsigned char smem[];
    C *spectrum = reinterpret_cast<C *>(smem);
    void *work = smem + P::spectrum_bytes;
    const unsigned plane = blockIdx.x;
    const unsigned gplane = BATCH_KERNELS ? plane : plane % channels;
    const IoT *xp = x + static_cast<size_t>(plane) * H * W;
    IoT *op = out + static_cast<size_t>(plane) * H * W;
    C reg[P::storage];

    for (unsigned u0 = 0; u0 < H; u0 += FPB) {
        const unsigned u = u0 + threadIdx.y;
        const bool active = u < H;
        auto *in = reinterpret_cast<typename RowF::input_type *>(reg);
        for (unsigned i = 0; i < RowF::input_ept; ++i) {
            const unsigned w = threadIdx.x + i * RowF::stride;
            if (w < RowF::input_length)
                in[i] = active ? Traits::load(xp, static_cast<size_t>(u) * W + w) : 0.f;
        }
        RowF().execute(reg, work);
        const auto *res = reinterpret_cast<const typename RowF::output_type *>(reg);
        for (unsigned i = 0; i < RowF::output_ept; ++i) {
            const unsigned k = threadIdx.x + i * RowF::stride;
            if (active && k < RowF::output_length)
                spectrum[u * WH + k] = res[i];
        }
    }
    __syncthreads();

    for (unsigned v0 = 0; v0 < WH; v0 += FPB) {
        const unsigned v = v0 + threadIdx.y;
        const bool active = v < WH;
        for (unsigned i = 0; i < ColF::elements_per_thread; ++i) {
            const unsigned u = threadIdx.x + i * ColF::stride;
            reg[i] = active ? spectrum[u * WH + v] : C{0.f, 0.f};
        }
        ColF().execute(reg, work);
        if (active) {
            const float2 *fb_col = dx::resolve_s1_fb_col(
                tp.fb_exact, tp.needs_df64, plane, channels, tp.kc, BATCH_KERNELS, H, WH, v);
            float2 ctab[KH];
            if (!fb_col) {
                const size_t col = static_cast<size_t>(gplane) * WH + v;
#pragma unroll
                for (int k = 0; k < KH; ++k)
                    ctab[k] = tp.tab[col * KH + k];
            }
            const float lam = tp.lamv[gplane % channels];
            dx::apply_taps_column<H, ColF::elements_per_thread, ColF::stride, KH>(
                reg, ctab, tp.twid, lam, tp.inv_hw, threadIdx.x, fb_col, WH);
        }
        ColI().execute(reg, work);
        if (active)
            for (unsigned i = 0; i < ColI::elements_per_thread; ++i)
                spectrum[(threadIdx.x + i * ColI::stride) * WH + v] = reg[i];
    }
    __syncthreads();

    for (unsigned u0 = 0; u0 < H; u0 += FPB) {
        const unsigned u = u0 + threadIdx.y;
        const bool active = u < H;
        for (unsigned i = 0; i < RowI::input_ept; ++i) {
            const unsigned k = threadIdx.x + i * RowI::stride;
            if (k < RowI::input_length)
                reg[i] = active ? spectrum[u * WH + k] : C{0.f, 0.f};
        }
        RowI().execute(reg, work);
        const auto *res = reinterpret_cast<const typename RowI::output_type *>(reg);
        for (unsigned i = 0; i < RowI::output_ept; ++i) {
            const unsigned w = threadIdx.x + i * RowI::stride;
            if (active && w < RowI::output_length)
                Traits::store(op, static_cast<size_t>(u) * W + w, res[i]);
        }
    }
}

template <class P, typename IoT, bool BATCH_KERNELS, int KH = 3>
__global__ void __launch_bounds__(P::threads, 1)
    fused_gen_mixed_kernel(const IoT *__restrict__ x, IoT *__restrict__ out,
                           unsigned channels, const dx::FusedTaps tp) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    if constexpr (std::is_same_v<IoT, __nv_bfloat16>) return;
    else
#endif
    fused_gen_mixed_impl<P, IoT, BATCH_KERNELS, KH>(x, out, channels, tp);
}

using Z36 = FusedZSplitMixed<dx::FusedPairs<36, 36, 6, 6, 19, ARCH>, 21>;
using Z32x40 = FusedZSplitMixed<dx::FusedPairs<32, 40, 8, 10, 21, ARCH>, 23>;
using Z64 = FusedZSplitMixed<dx::FusedPairs<64, 64, 8, 8, 33, ARCH>, 35>;
using Z64x96 = FusedZSplitMixed<dx::FusedPairs<64, 96, 8, 12, 49, ARCH>, 51>;
using Z64x128 = FusedZSplitMixed<dx::FusedPairs<64, 128, 8, 16, 65, ARCH>, 67>;
using Z80 = FusedZSplitMixed<dx::FusedPairs<80, 80, 10, 10, 41, ARCH>, 43>;
using Z96x64 = FusedZSplitMixed<dx::FusedPairs<96, 64, 12, 8, 48, ARCH>, 35>;
using Z96 = FusedZSplitMixed<dx::FusedPairs<96, 96, 12, 12, 49, ARCH>, 51>;
using Z96x128 = FusedZSplitMixed<dx::FusedPairs<96, 128, 12, 16, 65, ARCH>, 67>;
using Z100 = FusedZSplitMixed<dx::FusedPairs<100, 100, 10, 10, 51, ARCH>, 53>;
using Z128x64 = FusedZSplitMixed<dx::FusedPairs<128, 64, 16, 8, 64, ARCH>, 35>;
using Z128x96 = FusedZSplitMixed<dx::FusedPairs<128, 96, 16, 12, 64, ARCH>, 51>;
using Z128 = FusedZSplitMixed<dx::FusedPairs<128, 128, 16, 16, 65, ARCH>, 67>;

template <class Result, class Visitor>
Result visit_zsplit_all(int64_t H, int64_t W, Result fallback, Visitor visit) {
    if (H == 36 && W == 36) return visit(Z36{});
    if (H == 32 && W == 40) return visit(Z32x40{});
    if (H == 64 && W == 64) return visit(Z64{});
    if (H == 64 && W == 96) return visit(Z64x96{});
    if (H == 64 && W == 128) return visit(Z64x128{});
    if (H == 80 && W == 80) return visit(Z80{});
    if (H == 96 && W == 64) return visit(Z96x64{});
    if (H == 96 && W == 96) return visit(Z96{});
    if (H == 96 && W == 128) return visit(Z96x128{});
    if (H == 100 && W == 100) return visit(Z100{});
    if (H == 128 && W == 64) return visit(Z128x64{});
    if (H == 128 && W == 96) return visit(Z128x96{});
    if (H == 128 && W == 128) return visit(Z128{});
    return fallback;
}

template <class P, typename IoT, int KH>
cudaError_t launch_zsplit_mixed_kh(const IoT *x, const void *gt, IoT *out,
                                   int64_t planes, int64_t channels,
                                   int64_t H0, int64_t W0, int64_t pad, int pad_mode,
                                   bool batch_kernels, cudaStream_t stream,
                                   const TapTables *taps, int dev) {
    if (planes < 0 || planes > INT_MAX)
        return cudaErrorInvalidValue;
    if (planes == 0)
        return cudaSuccess;
    const int64_t H = H0 + 2 * pad, W = W0 + 2 * pad;
    dx::FusedTaps tp;
    if (taps) {
        tp.tab = static_cast<const float2 *>(taps->tab);
        tp.twid = static_cast<const float2 *>(taps->twid);
        tp.lamv = taps->lamv;
        tp.fb_exact = static_cast<const float2 *>(taps->fb_exact);
        tp.needs_df64 = taps->needs_df64;
        tp.kc = static_cast<unsigned>(taps->kc > 0 ? taps->kc : 0);
        tp.inv_hw = static_cast<float>(1.0 / (static_cast<double>(H) * static_cast<double>(W)));
    }
    const unsigned smem = taps ? P::total_bytes : P::buf_bytes;
    cudaError_t error;
    auto kernel = taps
        ? (batch_kernels
               ? dx::configure_kernel<fused_zsplit_mixed_kernel<P, IoT, true, true, KH>>(error, smem, stream, dev)
               : dx::configure_kernel<fused_zsplit_mixed_kernel<P, IoT, false, true, KH>>(error, smem, stream, dev))
        : (batch_kernels
               ? dx::configure_kernel<fused_zsplit_mixed_kernel<P, IoT, true, false, 3>>(error, smem, stream, dev)
               : dx::configure_kernel<fused_zsplit_mixed_kernel<P, IoT, false, false, 3>>(error, smem, stream, dev));
    if (error)
        return error;
    kernel<<<static_cast<unsigned>(planes), dim3(P::TX, P::ColF::ffts_per_block),
             smem, stream>>>(x, static_cast<const float2 *>(gt), out,
                             static_cast<unsigned>(channels),
                             static_cast<unsigned>(H0), static_cast<unsigned>(W0),
                             static_cast<unsigned>(pad), pad_mode, tp);
    return cudaGetLastError();
}

template <class P, typename IoT>
cudaError_t launch_zsplit_mixed_io(const IoT *x, const void *gt, IoT *out,
                                   int64_t planes, int64_t channels,
                                   int64_t H0, int64_t W0, int64_t pad, int pad_mode,
                                   bool batch_kernels, cudaStream_t stream,
                                   const TapTables *taps, int dev) {
    const int kh = taps ? taps->kh : 3;
    switch (kh) {
    case 3:
        return launch_zsplit_mixed_kh<P, IoT, 3>(
            x, gt, out, planes, channels, H0, W0, pad, pad_mode, batch_kernels, stream, taps, dev);
    case 5:
        return launch_zsplit_mixed_kh<P, IoT, 5>(
            x, gt, out, planes, channels, H0, W0, pad, pad_mode, batch_kernels, stream, taps, dev);
    case 7:
        return launch_zsplit_mixed_kh<P, IoT, 7>(
            x, gt, out, planes, channels, H0, W0, pad, pad_mode, batch_kernels, stream, taps, dev);
    default:
        return cudaErrorInvalidValue;
    }
}

template <class P, typename IoT, int KH>
cudaError_t launch_gen_mixed_kh(const IoT *x, IoT *out, int64_t planes,
                                       int64_t h, int64_t w,
                                       int64_t channels, bool batch_kernels,
                                       cudaStream_t stream, const TapTables *taps, int dev) {
    if (planes < 0 || planes > INT_MAX)
        return cudaErrorInvalidValue;
    if (planes == 0)
        return cudaSuccess;
    if (!taps)
        return cudaErrorInvalidValue;
    dx::FusedTaps tp;
    tp.tab = static_cast<const float2 *>(taps->tab);
    tp.twid = static_cast<const float2 *>(taps->twid);
    tp.lamv = taps->lamv;
    tp.fb_exact = static_cast<const float2 *>(taps->fb_exact);
    tp.needs_df64 = taps->needs_df64;
    tp.kc = static_cast<unsigned>(taps->kc > 0 ? taps->kc : 0);
    tp.inv_hw = static_cast<float>(1.0 / (static_cast<double>(h) * static_cast<double>(w)));
    cudaError_t error;
    auto kernel = batch_kernels
        ? dx::configure_kernel<fused_gen_mixed_kernel<P, IoT, true, KH>>(
              error, P::smem_bytes, stream, dev)
        : dx::configure_kernel<fused_gen_mixed_kernel<P, IoT, false, KH>>(
              error, P::smem_bytes, stream, dev);
    if (error)
        return error;
    kernel<<<static_cast<unsigned>(planes),
             dim3(P::TX, P::ColF::ffts_per_block),
             P::smem_bytes, stream>>>(
        x, out, static_cast<unsigned>(channels), tp);
    return cudaGetLastError();
}

} // namespace

int64_t fused_mixed_smem(int64_t h, int64_t w, bool use_taps) {
    return visit_zsplit_all(h, w, int64_t{0}, [use_taps](auto shape) {
        using P = decltype(shape);
        return static_cast<int64_t>(use_taps ? P::total_bytes : P::buf_bytes);
    });
}

KernelStageAttrs fused_mixed_stage_attrs(int64_t h, int64_t w, MixedDtype dtype,
                                         bool use_taps, int kh, bool batch_kernels) {
    return visit_zsplit_all(h, w, KernelStageAttrs{}, [&](auto shape) -> KernelStageAttrs {
        using P = decltype(shape);
        const int threads = static_cast<int>(P::TX * P::ColF::ffts_per_block);
        const unsigned smem = use_taps ? P::total_bytes : P::buf_bytes;
        auto q_io = [&](auto tag) -> KernelStageAttrs {
            using IoT = decltype(tag);
            if (!use_taps) {
                return batch_kernels
                    ? dx::query_stage_attrs<fused_zsplit_mixed_kernel<P, IoT, true, false, 3>>(threads, smem)
                    : dx::query_stage_attrs<fused_zsplit_mixed_kernel<P, IoT, false, false, 3>>(threads, smem);
            }
            auto q_kh = [&](auto kh_tag) -> KernelStageAttrs {
                constexpr int KH = decltype(kh_tag)::value;
                return batch_kernels
                    ? dx::query_stage_attrs<fused_zsplit_mixed_kernel<P, IoT, true, true, KH>>(threads, smem)
                    : dx::query_stage_attrs<fused_zsplit_mixed_kernel<P, IoT, false, true, KH>>(threads, smem);
            };
            switch (kh) {
            case 3: return q_kh(std::integral_constant<int, 3>{});
            case 5: return q_kh(std::integral_constant<int, 5>{});
            case 7: return q_kh(std::integral_constant<int, 7>{});
            default: return {};
            }
        };
        switch (dtype) {
        case MixedDtype::Float32:  return q_io(float{});
        case MixedDtype::Float16:  return q_io(__half{});
        case MixedDtype::BFloat16: return q_io(__nv_bfloat16{});
        default: return {};
        }
    });
}

KernelStageAttrs fused_gen_mixed_stage_attrs(int64_t h, int64_t w, MixedDtype dtype,
                                             int kh, bool batch_kernels) {
    return dx::visit_fused_gen<ARCH>(h, w, KernelStageAttrs{}, [&](auto shape) -> KernelStageAttrs {
        using P = decltype(shape);
        const int threads = static_cast<int>(P::TX * P::ColF::ffts_per_block);
        auto q_io = [&](auto tag) -> KernelStageAttrs {
            using IoT = decltype(tag);
            auto q_kh = [&](auto kh_tag) -> KernelStageAttrs {
                constexpr int KH = decltype(kh_tag)::value;
                return batch_kernels
                    ? dx::query_stage_attrs<fused_gen_mixed_kernel<P, IoT, true, KH>>(threads, P::smem_bytes)
                    : dx::query_stage_attrs<fused_gen_mixed_kernel<P, IoT, false, KH>>(threads, P::smem_bytes);
            };
            switch (kh) {
            case 3: return q_kh(std::integral_constant<int, 3>{});
            case 5: return q_kh(std::integral_constant<int, 5>{});
            case 7: return q_kh(std::integral_constant<int, 7>{});
            default: return {};
            }
        };
        switch (dtype) {
        case MixedDtype::Float16:  return q_io(__half{});
        case MixedDtype::BFloat16: return q_io(__nv_bfloat16{});
        default: return {};
        }
    });
}

cudaError_t launch_fused_mixed(const void *x, const void *gt, void *out,
                               int64_t planes, int64_t channels,
                               int64_t h0, int64_t w0, int64_t pad, int pad_mode,
                               MixedDtype dtype, bool batch_kernels,
                               cudaStream_t stream, const TapTables *taps, int dev) {
    const int64_t H = h0 + 2 * pad, W = w0 + 2 * pad;
    return visit_zsplit_all(H, W, cudaErrorInvalidValue, [&](auto shape) {
        using P = decltype(shape);
        switch (dtype) {
        case MixedDtype::Float32:
            return launch_zsplit_mixed_io<P, float>(
                static_cast<const float *>(x), gt, static_cast<float *>(out),
                planes, channels, h0, w0, pad, pad_mode, batch_kernels, stream, taps, dev);
        case MixedDtype::Float16:
            return launch_zsplit_mixed_io<P, __half>(
                static_cast<const __half *>(x), gt, static_cast<__half *>(out),
                planes, channels, h0, w0, pad, pad_mode, batch_kernels, stream, taps, dev);
        case MixedDtype::BFloat16:
            return launch_zsplit_mixed_io<P, __nv_bfloat16>(
                static_cast<const __nv_bfloat16 *>(x), gt, static_cast<__nv_bfloat16 *>(out),
                planes, channels, h0, w0, pad, pad_mode, batch_kernels, stream, taps, dev);
        default:
            return cudaErrorInvalidValue;
        }
    });
}

cudaError_t launch_fused_gen_mixed(const void *x, void *out, int64_t planes,
                                   int64_t channels, int64_t h, int64_t w, MixedDtype dtype,
                                   bool batch_kernels, cudaStream_t stream,
                                   const TapTables *taps, int dev) {
    if (!taps)
        return cudaErrorInvalidValue;
    return dx::visit_fused_gen<ARCH>(h, w, cudaErrorInvalidValue, [&](auto shape) {
        using P = decltype(shape);
        const auto dispatch_kh = [&](auto *xp, auto *op) {
            using IoT = std::remove_pointer_t<decltype(op)>;
            switch (taps->kh) {
            case 3:
                return launch_gen_mixed_kh<P, IoT, 3>(xp, op, planes, h, w, channels, batch_kernels, stream, taps, dev);
            case 5:
                return launch_gen_mixed_kh<P, IoT, 5>(xp, op, planes, h, w, channels, batch_kernels, stream, taps, dev);
            case 7:
                return launch_gen_mixed_kh<P, IoT, 7>(xp, op, planes, h, w, channels, batch_kernels, stream, taps, dev);
            default:
                return cudaErrorInvalidValue;
            }
        };
        switch (dtype) {
        case MixedDtype::Float16:
            return dispatch_kh(static_cast<const __half *>(x), static_cast<__half *>(out));
        case MixedDtype::BFloat16:
            return dispatch_kh(static_cast<const __nv_bfloat16 *>(x), static_cast<__nv_bfloat16 *>(out));
        default:
            return cudaErrorInvalidValue;
        }
    });
}

} // namespace converse2d::fixed_filter
#else
namespace converse2d::fixed_filter {
int64_t fused_mixed_smem(int64_t, int64_t, bool) { return 0; }
KernelStageAttrs fused_mixed_stage_attrs(int64_t, int64_t, MixedDtype, bool, int, bool) { return {}; }
KernelStageAttrs fused_gen_mixed_stage_attrs(int64_t, int64_t, MixedDtype, int, bool) { return {}; }
cudaError_t launch_fused_mixed(const void *, const void *, void *, int64_t,
                               int64_t, int64_t, int64_t, int64_t, int,
                               MixedDtype, bool, cudaStream_t,
                               const TapTables *, int) {
    return cudaErrorNotSupported;
}
cudaError_t launch_fused_gen_mixed(const void *, void *, int64_t, int64_t,
                                   int64_t, int64_t, MixedDtype, bool, cudaStream_t,
                                   const TapTables *, int) {
    return cudaErrorNotSupported;
}
} // namespace converse2d::fixed_filter
#endif
