// Padded/large mixed-precision s=1 cuFFTDx inference kernels:
//   1. LoopHalf: row/column-scaled __half2 (4 B/complex) SMEM spectrum
//      staging with strictly FP32 cuFFTDx butterflies and deconvolution solve,
//      enabling single-CTA 1-Pass execution across the SMEM capacity cliff
//      (128x256, 256x128, 192x192, 196x196, 200x200, 256x256).
//   2. ColumnFloat / ColumnHalf: fused pad/R2C + column solve + C2R/crop
//      with float2 or row/column-scaled half2 spectra for large square grids.
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#include "cufftdx_infer.h"

#include <algorithm>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <type_traits>

#ifdef CONVERSE2D_WITH_CUFFTDX
#include "../../runtime/cufftdx_s1.cuh"
#include "../../math/spectrum_storage.cuh"
#include "../../runtime/mixed_io.cuh"

#ifndef CONVERSE2D_DX_ARCH
#define CONVERSE2D_DX_ARCH 800
#endif

namespace converse2d::fixed_filter {
namespace {
namespace dx = converse2d::dx;
constexpr unsigned ARCH = CONVERSE2D_DX_ARCH;

struct PaddedImage {
    int h, w, pad, mode;
};

struct ScaledTables {
    const float2* taps;
    const float2* twiddle;
    const float* lambda;
    const float2* fb_exact;
    const int* needs_df64;
    int kh, channels, kc;
    bool batched;
    float inv_area;
};

__device__ __forceinline__ float load_value(const void* x, size_t index, MixedDtype io) {
    if (io == MixedDtype::Float32)
        return IoTraits<float>::load(static_cast<const float*>(x), index);
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
    if (io == MixedDtype::BFloat16)
        return IoTraits<__nv_bfloat16>::load(static_cast<const __nv_bfloat16*>(x), index);
#endif
    return IoTraits<__half>::load(static_cast<const __half*>(x), index);
}

__device__ __forceinline__ void store_value(void* x, size_t index, float value, MixedDtype io) {
    if (io == MixedDtype::Float32) {
        IoTraits<float>::store(static_cast<float*>(x), index, value);
        return;
    }
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
    if (io == MixedDtype::BFloat16) {
        IoTraits<__nv_bfloat16>::store(static_cast<__nv_bfloat16*>(x), index, value);
        return;
    }
#endif
    IoTraits<__half>::store(static_cast<__half*>(x), index, value);
}

__device__ __forceinline__ int mapped(int p, int n, int mode) {
    if (mode == 0)
        return p < 0 ? p + n : p >= n ? p - n : p;
    if (mode == 1)
        return max(0, min(n - 1, p));
    if (mode == 2)
        return p < 0 ? -p : p >= n ? 2 * (n - 1) - p : p;
    return p;
}

__device__ __forceinline__ float padded_load(const void* x, size_t base, PaddedImage im,
                                             int r, int c, MixedDtype io) {
    r -= im.pad;
    c -= im.pad;
    if (im.pad && (unsigned(r) >= unsigned(im.h) || unsigned(c) >= unsigned(im.w))) {
        if (im.mode == 3)
            return 0.f;
        r = mapped(r, im.h, im.mode);
        c = mapped(c, im.w, im.mode);
    }
    return load_value(x, base + size_t(r) * im.w + c, io);
}

__device__ __forceinline__ void cropped_store(void* out, size_t base, PaddedImage im,
                                              int r, int c, float value, MixedDtype io) {
    r -= im.pad;
    c -= im.pad;
    if (unsigned(r) < unsigned(im.h) && unsigned(c) < unsigned(im.w))
        store_value(out, base + size_t(r) * im.w + c, value, io);
}

__device__ __forceinline__ unsigned table_plane(ScaledTables taps, unsigned plane) {
    return taps.batched ? plane : plane % taps.channels;
}

template <unsigned H, class FFT, class C>
__device__ __forceinline__ void solve_column(
    C* reg, const float2* tab, ScaledTables tp, float lambda,
    unsigned plane, unsigned wh, unsigned v, unsigned tx = threadIdx.x) {
    constexpr unsigned Ept = FFT::elements_per_thread, Stride = FFT::stride;
    const float2* fb_col = dx::resolve_s1_fb_col(
        tp.fb_exact, tp.needs_df64, plane, static_cast<unsigned>(tp.channels),
        static_cast<unsigned>(tp.kc > 0 ? tp.kc : 0), tp.batched, H, wh, v);
    float2 ctab[7];
    if (!fb_col) {
#pragma unroll
        for (int i = 0; i < 7; ++i)
            ctab[i] = i < tp.kh ? tab[i] : make_float2(0.f, 0.f);
    }
    dx::apply_taps_column<H, Ept, Stride, 7>(
        reg, ctab, tp.twiddle, lambda, tp.inv_area, tx, fb_col, 1u);
}

template <class P>
struct LoopHalfMemory {
    static constexpr unsigned H = cufftdx::size_of<typename P::ColF>::value;
    static constexpr unsigned W = cufftdx::size_of<typename P::RowF>::value;
    static constexpr unsigned WH_STRIDE = P::WH | 1u;
    static constexpr unsigned FPB = P::ColF::ffts_per_block;
    static constexpr unsigned spectrum = dx::round16(H * WH_STRIDE * sizeof(__half2));
    static constexpr unsigned scale_row = dx::round16(H * sizeof(float));
    static constexpr unsigned scale_col = dx::round16(P::WH * sizeof(float));
    static constexpr unsigned peaks = dx::round16(dx::spectrum_peak_count<P::TX, FPB> * sizeof(float));
    static constexpr unsigned bytes = spectrum + P::work_bytes + scale_row + scale_col + peaks;
    static_assert(bytes <= (H == 256 && W == 256 ? 164u : 99u) * 1024u);
};

template <class P>
__global__ void __launch_bounds__(P::threads, 1)
fused_loop_half_spectrum(const void* x, void* out, PaddedImage im, ScaledTables tp, MixedDtype io) {
    using RowF = typename P::RowF;
    using RowI = typename P::RowI;
    using ColF = typename P::ColF;
    using ColI = typename P::ColI;
    using C = typename P::complex_type;
    using Storage = dx::SpectrumStorageTraits<__half2>;
    using M = LoopHalfMemory<P>;
    constexpr unsigned H = M::H, W = M::W, WH = P::WH, FPB = M::FPB;
    constexpr unsigned WH_STRIDE = M::WH_STRIDE;
    extern __shared__ __align__(16) unsigned char smem[];
    auto* spectrum = reinterpret_cast<__half2*>(smem);
    void* work = smem + M::spectrum;
    auto* scale_row = reinterpret_cast<float*>(smem + M::spectrum + P::work_bytes);
    auto* scale_col = scale_row + M::scale_row / sizeof(float);
    auto* peaks = scale_col + M::scale_col / sizeof(float);
    const unsigned plane = blockIdx.x;
    const size_t base = size_t(plane) * im.h * im.w;
    const unsigned tx = threadIdx.x, fft_lane = threadIdx.y;
    C reg[P::storage];

    // All lanes, including the tail rows, participate in the scale reduction.
    for (unsigned r0 = 0; r0 < H; r0 += FPB) {
        const unsigned r = r0 + fft_lane;
        auto* in = reinterpret_cast<typename RowF::input_type*>(reg);
#pragma unroll
        for (unsigned i = 0; i < RowF::input_ept; ++i) {
            const unsigned w = threadIdx.x + i * RowF::stride;
            if (w < W)
                in[i] = r < H ? padded_load(x, base, im, r, w, io) : 0.f;
        }
        RowF().execute(reg, work);
        const auto* res = reinterpret_cast<const typename RowF::output_type*>(reg);
        const float inv_scale = dx::spectrum_inv_scale<P::TX, FPB, RowF::output_ept>(
            res, WH, tx, fft_lane, peaks, r < H ? scale_row + r : nullptr);
#pragma unroll
        for (unsigned i = 0; i < RowF::output_ept; ++i) {
            const unsigned v = threadIdx.x + i * RowF::stride;
            if (r < H && v < WH)
                spectrum[r * WH_STRIDE + v] = Storage::pack(res[i], inv_scale);
        }
        if constexpr (M::peaks > 0)
            __syncthreads();  // Complete reads of the scale broadcast before reusing peaks.
    }
    __syncthreads();

    const float lambda = __ldg(tp.lambda + plane % tp.channels);
    const float2* tap_plane = tp.taps + size_t(table_plane(tp, plane)) * WH * tp.kh;
    for (unsigned v0 = 0; v0 < WH; v0 += FPB) {
        const unsigned v = v0 + fft_lane;
#pragma unroll
        for (unsigned i = 0; i < ColF::elements_per_thread; ++i) {
            const unsigned r = threadIdx.x + i * ColF::stride;
            reg[i] = v < WH ? Storage::unpack<C>(spectrum[r * WH_STRIDE + v], scale_row[r]) : C{0.f, 0.f};
        }
        ColF().execute(reg, work);
        if (v < WH)
            solve_column<H, ColF>(reg, tap_plane + v * tp.kh, tp, lambda, plane, WH, v);
        ColI().execute(reg, work);
        const float inv_scale = dx::spectrum_inv_scale<P::TX, FPB, ColI::elements_per_thread>(
            reg, H, tx, fft_lane, peaks, v < WH ? scale_col + v : nullptr);
        if (v < WH)
#pragma unroll
            for (unsigned i = 0; i < ColI::elements_per_thread; ++i) {
                const unsigned r = tx + i * ColI::stride;
                spectrum[r * WH_STRIDE + v] = Storage::pack(reg[i], inv_scale);
            }
        if constexpr (M::peaks > 0)
            __syncthreads();
    }
    __syncthreads();

    for (unsigned r0 = 0; r0 < H; r0 += FPB) {
        const unsigned r = r0 + threadIdx.y;
#pragma unroll
        for (unsigned i = 0; i < RowI::input_ept; ++i) {
            const unsigned v = threadIdx.x + i * RowI::stride;
            if (v < WH) {
                C z = r < H ? Storage::unpack<C>(spectrum[r * WH_STRIDE + v], scale_col[v]) : C{0.f, 0.f};
                if (v == 0 || v == W / 2)
                    z.y = 0.f;
                reg[i] = z;
            }
        }
        RowI().execute(reg, work);
        const auto* res = reinterpret_cast<const typename RowI::output_type*>(reg);
        if (r < H)
#pragma unroll
            for (unsigned i = 0; i < RowI::output_ept; ++i) {
                const unsigned w = threadIdx.x + i * RowI::stride;
                if (w < W)
                    cropped_store(out, base, im, r, w, res[i], io);
            }
    }
}

template <unsigned W, unsigned EPT, unsigned Rows>
struct PaddedRowPlan {
    static constexpr bool is_half_c2c = false;
    using Base = decltype(cufftdx::Block() + cufftdx::Precision<float>() + cufftdx::SM<ARCH>() +
        cufftdx::Size<W>() + cufftdx::FFTsPerBlock<Rows>() + cufftdx::ElementsPerThread<EPT>() +
        cufftdx::RealFFTOptions<cufftdx::complex_layout::natural, cufftdx::real_mode::normal>());
    using Forward = decltype(Base() + cufftdx::Type<cufftdx::fft_type::r2c>());
    using Inverse = decltype(Base() + cufftdx::Type<cufftdx::fft_type::c2r>());
    static constexpr unsigned width = W, half = W / 2 + 1, rows = Rows;
    static constexpr unsigned pitch = (half + 7u) & ~7u;
    static constexpr unsigned threads = Forward::stride * Rows;
};

template <unsigned W>
__device__ __forceinline__ float2 half_row_twiddle_neg(unsigned v) {
    constexpr int width = static_cast<int>(W);
    const int phase = 4 * static_cast<int>(v);
    const int quadrant = (phase + width / 2) / width;
    const int reduced = phase - quadrant * width;
    float sn, cs;
    sincospif(static_cast<float>(reduced) / static_cast<float>(2 * width), &sn, &cs);
    if (quadrant & 1) {
        const float real = cs;
        cs = -sn;
        sn = real;
    }
    if (quadrant & 2) {
        cs = -cs;
        sn = -sn;
    }
    return make_float2(cs, -sn);
}

// General even-length R2C / C2R row plan via half-size C2C (M = W / 2), covering
// composite widths whose native 1-pass cuFFTDx r2c/c2r layout is absent.
template <unsigned W, unsigned EPT_M, unsigned Rows>
struct HalfC2CRowPlan {
    static_assert(W % 2u == 0u, "HalfC2CRowPlan requires even W");
    static constexpr bool is_half_c2c = true;
    static constexpr unsigned M = W / 2u;
    using Forward = typename dx::ColumnFFT<M, EPT_M, Rows, ARCH, cufftdx::fft_direction::forward>::type;
    using Inverse = typename dx::ColumnFFT<M, EPT_M, Rows, ARCH, cufftdx::fft_direction::inverse>::type;
    static constexpr unsigned width = W, half = M + 1u, rows = Rows;
    static constexpr unsigned pitch = (half + 7u) & ~7u;
    static constexpr unsigned stride = M / EPT_M;
    static constexpr unsigned threads = stride * Rows;
    static constexpr unsigned z_stride = half + 1u;
    static constexpr unsigned fft_work_bytes =
        dx::round16(dx::umax(Forward::shared_memory_size, Inverse::shared_memory_size));
    static constexpr unsigned z_buf_bytes = dx::round16(Rows * z_stride * sizeof(float2));
    static constexpr unsigned base_bytes = dx::umax(fft_work_bytes, z_buf_bytes);
    template <bool Scaled>
    static constexpr unsigned smem_bytes() {
        return base_bytes + (Scaled
            ? dx::round16(dx::umax(half, dx::spectrum_peak_count<stride, Rows>) * sizeof(float))
            : 0u);
    }
};

using dx::SpectrumStorageTraits;
using dx::spectrum_inv_scale;
using dx::transfer_column_tile;

template <class P, bool Inverse, class SpecT>
__global__ void __launch_bounds__(P::threads, 1)
half_c2c_padded_rows(const void* x, void* out, SpecT* spectrum, float* scales,
                     PaddedImage im, unsigned h, unsigned offset, MixedDtype io) {
    using Storage = SpectrumStorageTraits<SpecT>;
    using FFT = std::conditional_t<Inverse, typename P::Inverse, typename P::Forward>;
    using C = typename FFT::value_type;
    constexpr unsigned W = P::width, M = P::M, HALF = P::half, STRIDE = P::stride;
    constexpr unsigned EPT_M = M / STRIDE;
    constexpr unsigned EPT_OUT = EPT_M + 1u;
    extern __shared__ __align__(16) unsigned char smem[];
    auto* z_buf = reinterpret_cast<float2*>(smem);
    auto* aux = reinterpret_cast<float*>(smem + P::base_bytes);

    const unsigned tid = threadIdx.x + threadIdx.y * blockDim.x;
    const unsigned tx = tid % STRIDE, f_lane = tid / STRIDE;
    const unsigned r = blockIdx.x * P::rows + f_lane;
    const size_t base = (size_t(offset) + blockIdx.y) * im.h * im.w;
    const size_t row = size_t(blockIdx.y) * h + r;
    auto* z_global = spectrum + row * P::pitch;
    float2* z_row = z_buf + f_lane * P::z_stride;
    C reg[FFT::storage_size];

    if constexpr (Inverse) {
        if constexpr (Storage::scaled) {
            for (unsigned v = tid; v < HALF; v += P::threads)
                aux[v] = scales[size_t(blockIdx.y) * HALF + v];
            __syncthreads();
        }
        for (unsigned j = 0; j < EPT_OUT; ++j) {
            const unsigned v = tx + j * STRIDE;
            if (v < HALF) {
                const float sc = Storage::scaled ? aux[v] : 1.f;
                C val = (r < h) ? Storage::template unpack<C>(z_global[v], sc) : C{0.f, 0.f};
                if (v == 0u || v == M)
                    val.y = 0.f;
                z_row[v] = make_float2(val.x, val.y);
            }
        }
        __syncthreads();
        auto inv_unpack = [&](unsigned idx, unsigned m, float2 wn) {
            const float2 xm = z_row[m];
            const float2 xk = z_row[M - m];
            const float two_er = xm.x + xk.x;
            const float two_ei = xm.y - xk.y;
            const float dr = xm.x - xk.x;
            const float di = xm.y + xk.y;
            const float cs = wn.x, sn = -wn.y;
            const float two_or = fmaf(cs, dr, -sn * di);
            const float two_oi = fmaf(cs, di, sn * dr);
            reg[idx] = C{two_er - two_oi, two_ei + two_or};
        };
        if constexpr (M % 2u == 0u && EPT_M % 2u == 0u) {
            // Quarter-period identity for W = 2*M divisible by 4:
            // exp(-2*pi*i*(m + M/2)/W) = -i * exp(-2*pi*i*m/W) = (Im w_m, -Re w_m).
            constexpr unsigned Q = EPT_M / 2u;
#pragma unroll
            for (unsigned i = 0; i < Q; ++i) {
                const unsigned m = tx + i * STRIDE;
                if (m == 0u) {
                    const float x0 = z_row[0].x;
                    const float xm = z_row[M].x;
                    reg[0] = C{x0 + xm, x0 - xm};
                    inv_unpack(Q, M / 2u, half_row_twiddle_neg<W>(M / 2u));
                } else {
                    const float2 wn = half_row_twiddle_neg<W>(m);
                    inv_unpack(i, m, wn);
                    inv_unpack(i + Q, m + M / 2u, make_float2(wn.y, -wn.x));
                }
            }
        } else {
#pragma unroll
            for (unsigned i = 0; i < EPT_M; ++i) {
                const unsigned m = tx + i * STRIDE;
                if (m == 0u) {
                    const float x0 = z_row[0].x;
                    const float xm = z_row[M].x;
                    reg[i] = C{x0 + xm, x0 - xm};
                } else {
                    inv_unpack(i, m, half_row_twiddle_neg<W>(m));
                }
            }
        }
        __syncthreads();
        FFT().execute(reg, smem);
        if (r < h) {
#pragma unroll
            for (unsigned i = 0; i < EPT_M; ++i) {
                const unsigned m = tx + i * STRIDE;
                cropped_store(out, base, im, r, 2u * m, reg[i].x, io);
                cropped_store(out, base, im, r, 2u * m + 1u, reg[i].y, io);
            }
        }
    } else {
#pragma unroll
        for (unsigned i = 0; i < EPT_M; ++i) {
            const unsigned m = tx + i * STRIDE;
            const float re = (r < h) ? padded_load(x, base, im, r, 2u * m, io) : 0.f;
            const float im_v = (r < h) ? padded_load(x, base, im, r, 2u * m + 1u, io) : 0.f;
            reg[i] = C{re, im_v};
        }
        FFT().execute(reg, smem);
        __syncthreads();
#pragma unroll
        for (unsigned i = 0; i < EPT_M; ++i) {
            const unsigned m = tx + i * STRIDE;
            z_row[m] = make_float2(reg[i].x, reg[i].y);
        }
        __syncthreads();

        float2 out_bins[EPT_OUT];
        auto fwd_pack = [&](unsigned idx, unsigned v, float2 wn) {
            const float2 zv = z_row[v];
            const float2 zm = z_row[M - v];
            const float er = 0.5f * (zv.x + zm.x);
            const float ei = 0.5f * (zv.y - zm.y);
            const float or_v = 0.5f * (zv.y + zm.y);
            const float oi_v = -0.5f * (zv.x - zm.x);
            out_bins[idx] = make_float2(
                er + fmaf(wn.x, or_v, -wn.y * oi_v),
                ei + fmaf(wn.x, oi_v, wn.y * or_v));
        };
        if constexpr (M % 2u == 0u && EPT_M % 2u == 0u) {
            constexpr unsigned Q = EPT_M / 2u;
#pragma unroll
            for (unsigned j = 0; j < Q; ++j) {
                const unsigned v = tx + j * STRIDE;
                if (v == 0u) {
                    const float2 z0 = z_row[0];
                    out_bins[0] = make_float2(z0.x + z0.y, 0.f);
                    fwd_pack(Q, M / 2u, half_row_twiddle_neg<W>(M / 2u));
                } else {
                    const float2 wn = half_row_twiddle_neg<W>(v);
                    fwd_pack(j, v, wn);
                    fwd_pack(j + Q, v + M / 2u, make_float2(wn.y, -wn.x));
                }
            }
            if (tx == 0u) {
                const float2 z0 = z_row[0];
                out_bins[EPT_M] = make_float2(z0.x - z0.y, 0.f);
            } else {
                out_bins[EPT_M] = make_float2(0.f, 0.f);
            }
        } else {
#pragma unroll
            for (unsigned j = 0; j < EPT_OUT; ++j) {
                const unsigned v = tx + j * STRIDE;
                if (v == 0u) {
                    const float2 z0 = z_row[0];
                    out_bins[j] = make_float2(z0.x + z0.y, 0.f);
                } else if (v == M) {
                    const float2 z0 = z_row[0];
                    out_bins[j] = make_float2(z0.x - z0.y, 0.f);
                } else if (v < M) {
                    fwd_pack(j, v, half_row_twiddle_neg<W>(v));
                } else {
                    out_bins[j] = make_float2(0.f, 0.f);
                }
            }
        }
        float inv_scale = 1.f;
        if constexpr (Storage::scaled) {
            inv_scale = spectrum_inv_scale<STRIDE, P::rows, EPT_OUT>(
                out_bins, HALF, tx, f_lane, aux, (r < h) ? (scales + row) : nullptr);
        }
        if (r < h) {
#pragma unroll
            for (unsigned j = 0; j < EPT_OUT; ++j) {
                const unsigned v = tx + j * STRIDE;
                if (v < HALF)
                    z_global[v] = Storage::pack(out_bins[j], inv_scale);
            }
        }
    }
}

template <class P, bool Inverse, class SpecT>
__global__ void __launch_bounds__(P::threads, 1)
padded_rows(const void* x, void* out, SpecT* spectrum, float* scales,
            PaddedImage im, unsigned h, unsigned offset, MixedDtype io) {
    using Storage = SpectrumStorageTraits<SpecT>;
    using FFT = std::conditional_t<Inverse, typename P::Inverse, typename P::Forward>;
    using C = typename FFT::value_type;
    static_assert(FFT::block_dim.x == FFT::stride && FFT::block_dim.y == P::rows);
    extern __shared__ __align__(16) unsigned char work[];
    const unsigned r = blockIdx.x * P::rows + threadIdx.y;
    const size_t base = (size_t(offset) + blockIdx.y) * im.h * im.w;
    const size_t row = size_t(blockIdx.y) * h + r;
    auto* z = spectrum + row * P::pitch;
    C reg[FFT::storage_size];
    if constexpr (Inverse) {
        auto* col_scales = reinterpret_cast<float*>(work);
        if constexpr (Storage::scaled) {
            for (unsigned v = dx::column_tid<FFT>(); v < P::half; v += P::threads)
                col_scales[v] = scales[size_t(blockIdx.y) * P::half + v];
            __syncthreads();
        }
#pragma unroll
        for (unsigned i = 0; i < FFT::input_ept; ++i) {
            const unsigned v = threadIdx.x + i * FFT::stride;
            if (v < P::half) {
                float scale = 1.f;
                if constexpr (Storage::scaled)
                    scale = col_scales[v];
                C value = r < h ? Storage::template unpack<C>(z[v], scale) : C{0.f, 0.f};
                if (v == 0 || v == P::width / 2)
                    value.y = 0.f;
                reg[i] = value;
            }
        }
        if constexpr (Storage::scaled)
            __syncthreads(); // The inverse FFT reuses the scale array's storage.
        FFT().execute(reg, work);
        const auto* res = reinterpret_cast<const typename FFT::output_type*>(reg);
        if (r < h)
#pragma unroll
            for (unsigned i = 0; i < FFT::output_ept; ++i) {
                const unsigned w = threadIdx.x + i * FFT::stride;
                if (w < P::width)
                    cropped_store(out, base, im, r, w, res[i], io);
            }
    } else {
        auto* in = reinterpret_cast<typename FFT::input_type*>(reg);
#pragma unroll
        for (unsigned i = 0; i < FFT::input_ept; ++i) {
            const unsigned w = threadIdx.x + i * FFT::stride;
            if (w < P::width)
                in[i] = r < h ? padded_load(x, base, im, r, w, io) : 0.f;
        }
        FFT().execute(reg, work);
        const auto* res = reinterpret_cast<const typename FFT::output_type*>(reg);
        float inv_scale = 1.f;
        if constexpr (Storage::scaled) {
            auto* peaks = reinterpret_cast<float*>(work + dx::round16(FFT::shared_memory_size));
            inv_scale = spectrum_inv_scale<FFT::stride, P::rows, FFT::output_ept>(
                res, P::half, threadIdx.x, threadIdx.y, peaks, r < h ? scales + row : nullptr);
        }
        if (r < h)
#pragma unroll
            for (unsigned i = 0; i < FFT::output_ept; ++i) {
                const unsigned v = threadIdx.x + i * FFT::stride;
                if (v < P::half)
                    z[v] = Storage::pack(res[i], inv_scale);
            }
    }
}

template <class P, unsigned F, class SpecT>
struct PaddedColumnMemory {
    static constexpr unsigned tile_bytes = dx::round16(P::height * (F + 1) * sizeof(SpecT));
    static constexpr unsigned scale_bytes = SpectrumStorageTraits<SpecT>::scaled
        ? dx::round16(dx::umax(P::height, dx::spectrum_peak_count<P::TX, F>) * sizeof(float)) : 0;
    static constexpr unsigned bytes = dx::umax(P::work_bytes, tile_bytes + scale_bytes);
};

template <class P, unsigned F, class SpecT>
__global__ void __launch_bounds__(P::threads, 1)
padded_columns(SpecT* spectrum, const float* scale_row, float* scale_col,
               ScaledTables tp, unsigned pitch, unsigned half, unsigned offset) {
    using Storage = SpectrumStorageTraits<SpecT>;
    using Forward = typename P::ColF;
    using Inverse = typename P::ColI;
    using C = typename P::complex_type;
    constexpr unsigned H = P::height;
    static_assert(P::block_dim.x * P::block_dim.y == P::TX * F);
    extern __shared__ __align__(16) unsigned char smem[];
    auto* tile = reinterpret_cast<SpecT*>(smem);
    auto* row_scales = reinterpret_cast<float*>(smem + PaddedColumnMemory<P, F, SpecT>::tile_bytes);
    const unsigned tid = dx::column_tid<Forward>();
    const unsigned tx = tid % P::TX, f_lane = tid / P::TX;
    const unsigned v0 = blockIdx.x * F;
    const unsigned v = v0 + f_lane;
    const unsigned plane = blockIdx.y + offset;
    auto* z = spectrum + size_t(blockIdx.y) * H * pitch;
    transfer_column_tile<false, H, F, P::threads>(tile, z, tid, pitch, half, v0);
    if constexpr (Storage::scaled) {
        for (unsigned row = tid; row < H; row += P::threads)
            row_scales[row] = scale_row[size_t(blockIdx.y) * H + row];
    }
    __syncthreads();
    C reg[P::storage];
#pragma unroll
    for (unsigned i = 0; i < Forward::elements_per_thread; ++i) {
        const unsigned row = tx + i * P::TX;
        float scale = 1.f;
        if constexpr (Storage::scaled)
            scale = row_scales[row];
        reg[i] = v < half ? Storage::template unpack<C>(tile[row * (F + 1) + f_lane], scale)
                          : C{0.f, 0.f};
    }
    __syncthreads();
    Forward().execute(reg, smem);
    if (v < half) {
        const auto* tap = tp.taps + (size_t(table_plane(tp, plane)) * half + v) * tp.kh;
        solve_column<H, Forward>(reg, tap, tp, __ldg(tp.lambda + plane % tp.channels),
                                 plane, half, v, tx);
    }
    Inverse().execute(reg, smem);
    __syncthreads();
    float inv_scale = 1.f;
    if constexpr (Storage::scaled) {
        static_assert(PaddedColumnMemory<P, F, SpecT>::scale_bytes >=
                      dx::spectrum_peak_count<P::TX, F> * sizeof(float));
        inv_scale = spectrum_inv_scale<P::TX, F, Inverse::elements_per_thread>(
            reg, H, tx, f_lane, row_scales, v < half ? scale_col + size_t(blockIdx.y) * half + v : nullptr);
    }
    if (v < half)
#pragma unroll
        for (unsigned i = 0; i < Inverse::elements_per_thread; ++i)
            tile[(tx + i * P::TX) * (F + 1) + f_lane] = Storage::pack(reg[i], inv_scale);
    __syncthreads();
    transfer_column_tile<true, H, F, P::threads>(tile, z, tid, pitch, half, v0);
}

template <class R, class Visitor>
R visit_loop_half(int64_t h, int64_t w, R fallback, Visitor visit) {
    if (h == 256 && w == 256)
        return visit(dx::Fused<256, 256, 16, 16, 8, ARCH>{});
    return dx::visit_fused_gen<ARCH>(h, w, fallback, visit);
}

template <class P>
cudaError_t launch_loop_half_impl(const void* x, void* out, int64_t planes,
                                  PaddedImage im, ScaledTables tp, MixedDtype io,
                                  cudaStream_t stream, int dev) {
    constexpr unsigned bytes = LoopHalfMemory<P>::bytes;
    if (auto err = dx::configure_smem<fused_loop_half_spectrum<P>>(bytes, stream, dev))
        return err;
    fused_loop_half_spectrum<P><<<static_cast<unsigned>(planes), P::ColF::block_dim, bytes, stream>>>(
        x, out, im, tp, io);
    return cudaGetLastError();
}

template <class Row, class Col, unsigned F, class SpecT, bool HalfRow = Row::is_half_c2c>
struct PaddedPassMemory {
    using RowF = typename Row::Forward;
    using RowI = typename Row::Inverse;
    static constexpr bool scaled = SpectrumStorageTraits<SpecT>::scaled;
    static constexpr unsigned fwd_bytes = scaled && RowF::stride == 64
        ? dx::round16(RowF::shared_memory_size) + Row::rows * 2 * sizeof(float)
        : RowF::shared_memory_size;
    static constexpr unsigned inv_bytes = scaled
        ? dx::umax(RowI::shared_memory_size, dx::round16(Row::half * sizeof(float)))
        : RowI::shared_memory_size;
    static constexpr unsigned col_bytes = PaddedColumnMemory<Col, F, SpecT>::bytes;
};

template <class Row, class Col, unsigned F, class SpecT>
struct PaddedPassMemory<Row, Col, F, SpecT, true> {
    static constexpr bool scaled = SpectrumStorageTraits<SpecT>::scaled;
    static constexpr unsigned fwd_bytes = Row::template smem_bytes<scaled>();
    static constexpr unsigned inv_bytes = Row::template smem_bytes<scaled>();
    static constexpr unsigned col_bytes = PaddedColumnMemory<Col, F, SpecT>::bytes;
};

template <class R, class Visitor>
R visit_padded_column(int64_t h, R fallback, Visitor visit) {
    switch (h) {
    case 132:  return visit(HalfC2CRowPlan<132, 6, 8>{},  dx::Column<132, 12, 8, ARCH>{});
    case 144:  return visit(HalfC2CRowPlan<144, 9, 8>{},  dx::Column<144, 12, 8, ARCH>{});
    case 192:  return visit(PaddedRowPlan<192, 12, 8>{},  dx::Column<192, 12, 8, ARCH>{});
    case 196:  return visit(PaddedRowPlan<196, 14, 8>{},  dx::Column<196, 14, 8, ARCH>{});
    case 200:  return visit(PaddedRowPlan<200, 10, 8>{},  dx::Column<200, 10, 8, ARCH>{});
    case 256:  return visit(PaddedRowPlan<256, 8, 8>{},   dx::Column<256, 8, 8, ARCH>{});
    case 260:  return visit(HalfC2CRowPlan<260, 10, 8>{}, dx::Column<260, 20, 8, ARCH>{});
    case 264:  return visit(HalfC2CRowPlan<264, 12, 8>{}, dx::Column<264, 12, 8, ARCH>{});
    case 288:  return visit(HalfC2CRowPlan<288, 12, 8>{}, dx::Column<288, 12, 8, ARCH>{});
    case 300:  return visit(HalfC2CRowPlan<300, 6, 8>{},  dx::Column<300, 12, 8, ARCH>{});
    case 384:  return visit(PaddedRowPlan<384, 12, 8>{},  dx::Column<384, 12, 8, ARCH>{});
    case 512:  return visit(PaddedRowPlan<512, 8, 4>{},   dx::Column<512, 8, 8, ARCH>{});
    case 516:  return visit(HalfC2CRowPlan<516, 6, 4>{},  dx::Column<516, 12, 4, ARCH>{});
    case 520:  return visit(HalfC2CRowPlan<520, 20, 4>{}, dx::Column<520, 20, 4, ARCH>{});
    case 576:  return visit(HalfC2CRowPlan<576, 12, 4>{}, dx::Column<576, 24, 4, ARCH>{});
    case 768:  return visit(HalfC2CRowPlan<768, 12, 4>{}, dx::Column<768, 24, 4, ARCH>{});
    case 1024: return visit(PaddedRowPlan<1024, 16, 4>{}, dx::Column<1024, 16, 4, ARCH>{});
    default:   return fallback;
    }
}

template <class Row, class Col, unsigned F, class SpecT>
cudaError_t launch_padded_col_impl(const void* x, void* out, SpecT* z,
                                  float* scale_row, float* scale_col,
                                  int64_t planes, int64_t chunk_size,
                                  PaddedImage im, ScaledTables tp, MixedDtype io,
                                  cudaStream_t stream, int dev) {
    using RowF = typename Row::Forward;
    using RowI = typename Row::Inverse;
    constexpr unsigned H = Col::height;
    using Memory = PaddedPassMemory<Row, Col, F, SpecT>;
    constexpr unsigned fwd_bytes = Memory::fwd_bytes;
    constexpr unsigned inv_bytes = Memory::inv_bytes;
    constexpr unsigned col_bytes = Memory::col_bytes;
    if constexpr (Row::is_half_c2c) {
        if (auto err = dx::configure_smem<half_c2c_padded_rows<Row, false, SpecT>>(fwd_bytes, stream, dev))
            return err;
        if (auto err = dx::configure_smem<half_c2c_padded_rows<Row, true, SpecT>>(inv_bytes, stream, dev))
            return err;
    }
    if (auto err = dx::configure_smem<padded_columns<Col, F, SpecT>>(col_bytes, stream, dev))
        return err;
    for (int64_t start = 0; start < planes; start += chunk_size) {
        const unsigned chunk = static_cast<unsigned>(std::min<int64_t>(chunk_size, planes - start));
        const dim3 rows((H + Row::rows - 1u) / Row::rows, chunk);
        const dim3 cols((Row::half + F - 1u) / F, chunk);
        if constexpr (Row::is_half_c2c) {
            half_c2c_padded_rows<Row, false, SpecT><<<rows, RowF::block_dim, fwd_bytes, stream>>>(
                x, nullptr, z, scale_row, im, H, static_cast<unsigned>(start), io);
        } else {
            padded_rows<Row, false, SpecT><<<rows, RowF::block_dim, fwd_bytes, stream>>>(
                x, nullptr, z, scale_row, im, H, static_cast<unsigned>(start), io);
        }
        padded_columns<Col, F, SpecT><<<cols, Col::block_dim, col_bytes, stream>>>(
            z, scale_row, scale_col, tp, Row::pitch, Row::half, static_cast<unsigned>(start));
        if constexpr (Row::is_half_c2c) {
            half_c2c_padded_rows<Row, true, SpecT><<<rows, RowI::block_dim, inv_bytes, stream>>>(
                nullptr, out, z, scale_col, im, H, static_cast<unsigned>(start), io);
        } else {
            padded_rows<Row, true, SpecT><<<rows, RowI::block_dim, inv_bytes, stream>>>(
                nullptr, out, z, scale_col, im, H, static_cast<unsigned>(start), io);
        }
        if (const auto err = cudaGetLastError())
            return err;
    }
    return cudaSuccess;
}

template <class SpecT>
cudaError_t launch_padded_column(const void* x, void* out, SpecT* z,
                                 float* scale_row, float* scale_col, int64_t planes,
                                 int64_t chunk, int64_t channels, int64_t h0, int64_t w0,
                                 int64_t pad, int pad_mode, MixedDtype dtype, bool batch_kernels,
                                 cudaStream_t stream, const TapTables& taps, int dev) {
    if (h0 != w0 || chunk <= 0)
        return cudaErrorInvalidValue;
    const int64_t h = h0 + 2 * pad;
    const PaddedImage im{static_cast<int>(h0), static_cast<int>(w0), static_cast<int>(pad), pad_mode};
    const ScaledTables tp{
        static_cast<const float2*>(taps.tab), static_cast<const float2*>(taps.twid),
        taps.lamv, static_cast<const float2*>(taps.fb_exact), taps.needs_df64,
        taps.kh, static_cast<int>(channels), taps.kc, batch_kernels,
        1.f / (static_cast<float>(h) * static_cast<float>(h)),
    };
    return visit_padded_column(h, cudaErrorInvalidValue, [&](auto row, auto col) {
        using Col = decltype(col);
        return launch_padded_col_impl<decltype(row), Col, Col::ColF::ffts_per_block>(
            x, out, z, scale_row, scale_col, planes, chunk, im, tp, dtype, stream, dev);
    });
}

} // namespace

int64_t loop_half_smem(int64_t h, int64_t w) {
    return visit_loop_half(h, w, int64_t{0}, [](auto plan) {
        return static_cast<int64_t>(LoopHalfMemory<decltype(plan)>::bytes);
    });
}

KernelStageAttrs loop_half_stage_attrs(int64_t h, int64_t w) {
    return visit_loop_half(h, w, KernelStageAttrs{}, [](auto plan) -> KernelStageAttrs {
        using P = decltype(plan);
        const int threads = static_cast<int>(P::ColF::block_dim.x * P::ColF::block_dim.y * P::ColF::block_dim.z);
        return dx::query_stage_attrs<fused_loop_half_spectrum<P>>(threads, LoopHalfMemory<P>::bytes);
    });
}

PaddedColStageAttrs padded_column_stage_attrs(int64_t h, int64_t w, bool scaled) {
    if (h != w)
        return {};
    return visit_padded_column(h, PaddedColStageAttrs{}, [scaled](auto row, auto col) -> PaddedColStageAttrs {
        using Row = decltype(row);
        using Col = decltype(col);
        auto q_spec = [](auto tag) -> PaddedColStageAttrs {
            using SpecT = decltype(tag);
            constexpr unsigned F = Col::ColF::ffts_per_block;
            using Memory = PaddedPassMemory<Row, Col, F, SpecT>;
            const int r_f_thr = static_cast<int>(Row::Forward::block_dim.x * Row::Forward::block_dim.y * Row::Forward::block_dim.z);
            const int r_i_thr = static_cast<int>(Row::Inverse::block_dim.x * Row::Inverse::block_dim.y * Row::Inverse::block_dim.z);
            const int c_thr = static_cast<int>(Col::block_dim.x * Col::block_dim.y * Col::block_dim.z);
            PaddedColStageAttrs out{};
            if constexpr (Row::is_half_c2c) {
                out.row_r2c = dx::query_stage_attrs<half_c2c_padded_rows<Row, false, SpecT>>(r_f_thr, Memory::fwd_bytes, static_cast<int>(Row::rows));
                out.row_c2r = dx::query_stage_attrs<half_c2c_padded_rows<Row, true, SpecT>>(r_i_thr, Memory::inv_bytes, static_cast<int>(Row::rows));
            } else {
                out.row_r2c = dx::query_stage_attrs<padded_rows<Row, false, SpecT>>(r_f_thr, Memory::fwd_bytes, static_cast<int>(Row::rows));
                out.row_c2r = dx::query_stage_attrs<padded_rows<Row, true, SpecT>>(r_i_thr, Memory::inv_bytes, static_cast<int>(Row::rows));
            }
            out.col = dx::query_stage_attrs<padded_columns<Col, F, SpecT>>(c_thr, Memory::col_bytes, static_cast<int>(F));
            out.col_groups = static_cast<int64_t>((Row::half + F - 1u) / F);
            return out;
        };
        return scaled ? q_spec(__half2{}) : q_spec(float2{});
    });
}

cudaError_t launch_padded_loop_half(const void* x, void* out, int64_t planes,
                                    int64_t channels, int64_t h0, int64_t w0,
                                    int64_t pad, int pad_mode, MixedDtype dtype,
                                    bool batch_kernels, cudaStream_t stream,
                                    const TapTables& taps, int dev) {
    if (dtype == MixedDtype::Float32)
        return cudaErrorInvalidValue;
    const int64_t h = h0 + 2 * pad, w = w0 + 2 * pad;
    const PaddedImage im{static_cast<int>(h0), static_cast<int>(w0),
                         static_cast<int>(pad), pad_mode};
    const ScaledTables tp{
        static_cast<const float2*>(taps.tab),
        static_cast<const float2*>(taps.twid),
        taps.lamv,
        static_cast<const float2*>(taps.fb_exact),
        taps.needs_df64,
        taps.kh,
        static_cast<int>(channels),
        taps.kc,
        batch_kernels,
        1.f / (static_cast<float>(h) * static_cast<float>(w)),
    };
    return visit_loop_half(h, w, cudaErrorInvalidValue, [&](auto plan) {
        return launch_loop_half_impl<decltype(plan)>(x, out, planes, im, tp, dtype, stream, dev);
    });
}

bool padded_column_float_supported(int64_t h, int64_t w) {
    if (h != w)
        return false;
    return visit_padded_column(h, false, [](auto, auto) { return true; });
}

bool padded_column_half_supported(int64_t h, int64_t w) {
    return padded_column_half_smem(h, w) > 0;
}

int64_t padded_column_half_smem(int64_t h, int64_t w) {
    if (h != w)
        return 0;
    return visit_padded_column(h, int64_t{0}, [](auto row, auto col) {
        using Col = decltype(col);
        using Memory = PaddedPassMemory<decltype(row), Col, Col::ColF::ffts_per_block, __half2>;
        return static_cast<int64_t>(std::max({Memory::fwd_bytes, Memory::inv_bytes, Memory::col_bytes}));
    });
}

cudaError_t launch_padded_column_float(const void* x, void* out, void* spectrum,
                                       int64_t planes, int64_t chunk,
                                       int64_t channels, int64_t h0, int64_t w0,
                                       int64_t pad, int pad_mode, MixedDtype dtype,
                                       bool batch_kernels, cudaStream_t stream,
                                       const TapTables& taps, int dev) {
    return launch_padded_column(x, out, static_cast<float2*>(spectrum), nullptr, nullptr,
                                planes, chunk, channels, h0, w0, pad, pad_mode, dtype,
                                batch_kernels, stream, taps, dev);
}

cudaError_t launch_padded_column_half(const void* x, void* out, void* spectrum_h2,
                                      float* scale_row, float* scale_col,
                                      int64_t planes, int64_t chunk,
                                      int64_t channels, int64_t h0, int64_t w0,
                                      int64_t pad, int pad_mode, MixedDtype dtype,
                                      bool batch_kernels, cudaStream_t stream,
                                      const TapTables& taps, int dev) {
    if (dtype == MixedDtype::Float32 || !scale_row || !scale_col)
        return cudaErrorInvalidValue;
    return launch_padded_column(x, out, static_cast<__half2*>(spectrum_h2), scale_row, scale_col,
                                planes, chunk, channels, h0, w0, pad, pad_mode, dtype,
                                batch_kernels, stream, taps, dev);
}

} // namespace converse2d::fixed_filter

#else
namespace converse2d::fixed_filter {
int64_t loop_half_smem(int64_t, int64_t) { return 0; }
KernelStageAttrs loop_half_stage_attrs(int64_t, int64_t) { return {}; }
PaddedColStageAttrs padded_column_stage_attrs(int64_t, int64_t, bool) { return {}; }
cudaError_t launch_padded_loop_half(const void*, void*, int64_t, int64_t, int64_t, int64_t,
                                    int64_t, int, MixedDtype, bool, cudaStream_t,
                                    const TapTables&, int) {
    return cudaErrorNotSupported;
}
bool padded_column_float_supported(int64_t, int64_t) { return false; }
bool padded_column_half_supported(int64_t, int64_t) { return false; }
int64_t padded_column_half_smem(int64_t, int64_t) { return 0; }
cudaError_t launch_padded_column_float(const void*, void*, void*, int64_t, int64_t, int64_t,
                                       int64_t, int64_t, int64_t, int, MixedDtype, bool,
                                       cudaStream_t, const TapTables&, int) {
    return cudaErrorNotSupported;
}
cudaError_t launch_padded_column_half(const void*, void*, void*, float*, float*,
                                      int64_t, int64_t, int64_t, int64_t, int64_t,
                                      int64_t, int, MixedDtype, bool, cudaStream_t,
                                      const TapTables&, int) {
    return cudaErrorNotSupported;
}
} // namespace converse2d::fixed_filter
#endif
