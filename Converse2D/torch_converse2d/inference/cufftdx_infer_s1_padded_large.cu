// Padded/large mixed-precision s=1 cuFFTDx inference kernels:
//   1. LoopHalf: power-of-2 plane-scaled __half2 (4 B/complex) SMEM spectrum
//      staging with strictly FP32 cuFFTDx butterflies and deconvolution solve,
//      enabling single-CTA 1-Pass execution across the SMEM capacity cliff
//      (128x256, 256x128, 192x192, 196x196, 200x200, 256x256).
//   2. ColumnFloat: fused pad/R2C + column solve + C2R/crop 3-Pass in FP32
//      spectrum for large padded square grids (256^2, 384^2, 512^2, 1024^2).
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
#include "../core/cufftdx_s1.cuh"

#ifndef CONVERSE2D_DX_ARCH
#ifdef CONVERSE2D_FIXED_FILTER_SM
#define CONVERSE2D_DX_ARCH CONVERSE2D_FIXED_FILTER_SM
#else
#define CONVERSE2D_DX_ARCH 800
#endif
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
    int kh, channels;
    bool batched;
    float inv_area;
};

__device__ __forceinline__ float load_value(const void* x, size_t index, MixedDtype io) {
    if (io == MixedDtype::Float32)
        return static_cast<const float*>(x)[index];
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
    if (io == MixedDtype::BFloat16)
        return __bfloat162float(static_cast<const __nv_bfloat16*>(x)[index]);
#endif
    return __half2float(static_cast<const __half*>(x)[index]);
}

__device__ __forceinline__ void store_value(void* x, size_t index, float value, MixedDtype io) {
    if (io == MixedDtype::Float32) {
        static_cast<float*>(x)[index] = value;
        return;
    }
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
    if (io == MixedDtype::BFloat16) {
        static_cast<__nv_bfloat16*>(x)[index] = __float2bfloat16_rn(value);
        return;
    }
#endif
    static_cast<__half*>(x)[index] = __float2half_rn(value);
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

// Exact power-of-2 plane exponent scaling: places peak in [0.5, 1) without
// mantissa rounding, clamped to normal FP32 exponent range so extreme BF16
// inputs near FLT_MAX never overflow the FP16 staging buffer.
__device__ __forceinline__ int scale_exponent(float peak) {
    const int field = int(__float_as_uint(peak) >> 23);
    if (field == 255 || peak == 0.f)
        return 0;
    return min(127, field - 126);
}

__device__ __forceinline__ float pow2_f32(int exponent) {
    return __uint_as_float(exponent == -127 ? 0x00400000u : unsigned(exponent + 127) << 23);
}

template <unsigned Threads>
__device__ __forceinline__ void warp_peaks(float peak, float* scratch, unsigned tid) {
    constexpr unsigned tail = Threads % 32;
    const unsigned mask = tail && tid >= Threads - tail ? (1u << tail) - 1u : 0xffffffffu;
#pragma unroll
    for (unsigned offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_xor_sync(mask, peak, offset);
        if (((tid & 31u) ^ offset) < min(32u, Threads - (tid & ~31u)))
            peak = fmaxf(peak, other);
    }
    if ((tid & 31u) == 0)
        scratch[tid / 32] = peak;
}

template <unsigned Threads>
__device__ __forceinline__ int finish_exponent(const float* scratch) {
    float peak = 0.f;
#pragma unroll 4
    for (unsigned i = 0; i < (Threads + 31) / 32; ++i)
        peak = fmaxf(peak, scratch[i]);
    return scale_exponent(peak);
}

template <unsigned Threads>
__device__ __forceinline__ int plane_exponent(const void* x, size_t base, unsigned size,
                                              MixedDtype io, float* peaks, unsigned tid) {
    float peak = 0.f;
    for (unsigned i = tid; i < size; i += Threads)
        peak = fmaxf(peak, fabsf(load_value(x, base + i, io)));
    warp_peaks<Threads>(peak, peaks, tid);
    __syncthreads();
    return finish_exponent<Threads>(peaks);
}

template <class S, class C>
__device__ __forceinline__ S pack_complex(C z) {
    const float2 value = make_float2(z.x, z.y);
    if constexpr (std::is_same_v<S, __half2>)
        return __float22half2_rn(value);
    else
        return value;
}

template <class C, class S>
__device__ __forceinline__ C unpack_complex(S z) {
    if constexpr (std::is_same_v<S, __half2>) {
        const float2 value = __half22float2(z);
        return C{value.x, value.y};
    } else {
        return C{z.x, z.y};
    }
}

__device__ __forceinline__ unsigned table_plane(ScaledTables taps, unsigned plane) {
    return taps.batched ? plane : plane % taps.channels;
}

template <unsigned H, class FFT, class C>
__device__ __forceinline__ void solve_column(C* reg, const float2* tab, ScaledTables tp, float lambda) {
    constexpr unsigned Ept = FFT::elements_per_thread, Stride = FFT::stride;
    float2 ctab[7];
#pragma unroll
    for (int i = 0; i < 7; ++i)
        ctab[i] = i < tp.kh ? tab[i] : make_float2(0.f, 0.f);
    dx::apply_taps_column<H, Ept, Stride, 7>(reg, ctab, tp.twiddle, lambda, tp.inv_area);
}

template <class P>
struct LoopHalfMemory {
    static constexpr unsigned H = cufftdx::size_of<typename P::ColF>::value;
    static constexpr unsigned W = cufftdx::size_of<typename P::RowF>::value;
    static constexpr unsigned spectrum = dx::round16(H * P::WH * sizeof(__half2));
    static constexpr unsigned bytes = spectrum + P::work_bytes + 32u * sizeof(float);
};

template <class P>
__global__ void __launch_bounds__(P::threads, 1)
fused_loop_half_spectrum(const void* x, void* out, PaddedImage im, ScaledTables tp, MixedDtype io) {
    using RowF = typename P::RowF;
    using RowI = typename P::RowI;
    using ColF = typename P::ColF;
    using ColI = typename P::ColI;
    using C = typename P::complex_type;
    using M = LoopHalfMemory<P>;
    constexpr unsigned H = M::H, W = M::W, WH = P::WH, FPB = ColF::ffts_per_block;
    extern __shared__ __align__(16) unsigned char smem[];
    auto* spectrum = reinterpret_cast<__half2*>(smem);
    void* work = smem + M::spectrum;
    auto* peaks = reinterpret_cast<float*>(smem + M::spectrum + P::work_bytes);
    const unsigned plane = blockIdx.x;
    const size_t base = size_t(plane) * im.h * im.w;
    const int exponent = plane_exponent<P::threads>(
        x, base, unsigned(im.h * im.w), io, peaks, threadIdx.x + threadIdx.y * P::TX);
    const float inv = pow2_f32(-exponent), scale = pow2_f32(exponent);
    C reg[P::storage];

    for (unsigned r0 = 0; r0 < H; r0 += FPB) {
        const unsigned r = r0 + threadIdx.y;
        auto* in = reinterpret_cast<typename RowF::input_type*>(reg);
#pragma unroll
        for (unsigned i = 0; i < RowF::input_ept; ++i) {
            const unsigned w = threadIdx.x + i * RowF::stride;
            if (w < W)
                in[i] = r < H ? padded_load(x, base, im, r, w, io) * inv : 0.f;
        }
        RowF().execute(reg, work);
        const auto* res = reinterpret_cast<const typename RowF::output_type*>(reg);
#pragma unroll
        for (unsigned i = 0; i < RowF::output_ept; ++i) {
            const unsigned v = threadIdx.x + i * RowF::stride;
            if (r < H && v < WH)
                spectrum[r * WH + v] = pack_complex<__half2>(res[i]);
        }
    }
    __syncthreads();

    const float lambda = __ldg(tp.lambda + plane % tp.channels);
    const float2* tap_plane = tp.taps + size_t(table_plane(tp, plane)) * WH * tp.kh;
    for (unsigned v0 = 0; v0 < WH; v0 += FPB) {
        const unsigned v = v0 + threadIdx.y;
#pragma unroll
        for (unsigned i = 0; i < ColF::elements_per_thread; ++i) {
            const unsigned r = threadIdx.x + i * ColF::stride;
            reg[i] = v < WH ? unpack_complex<C>(spectrum[r * WH + v]) : C{0.f, 0.f};
        }
        ColF().execute(reg, work);
        if (v < WH)
            solve_column<H, ColF>(reg, tap_plane + v * tp.kh, tp, lambda);
        ColI().execute(reg, work);
        if (v < WH)
#pragma unroll
            for (unsigned i = 0; i < ColI::elements_per_thread; ++i)
                spectrum[(threadIdx.x + i * ColI::stride) * WH + v] = pack_complex<__half2>(reg[i]);
    }
    __syncthreads();

    for (unsigned r0 = 0; r0 < H; r0 += FPB) {
        const unsigned r = r0 + threadIdx.y;
#pragma unroll
        for (unsigned i = 0; i < RowI::input_ept; ++i) {
            const unsigned v = threadIdx.x + i * RowI::stride;
            if (v < WH) {
                C z = r < H ? unpack_complex<C>(spectrum[r * WH + v]) : C{0.f, 0.f};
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
                    cropped_store(out, base, im, r, w, res[i] * scale, io);
            }
    }
}

template <unsigned W, unsigned EPT, unsigned Rows>
struct PaddedRowPlan {
    using Base = decltype(cufftdx::Block() + cufftdx::Precision<float>() + cufftdx::SM<ARCH>() +
        cufftdx::Size<W>() + cufftdx::FFTsPerBlock<Rows>() + cufftdx::ElementsPerThread<EPT>() +
        cufftdx::RealFFTOptions<cufftdx::complex_layout::natural, cufftdx::real_mode::normal>());
    using Forward = decltype(Base() + cufftdx::Type<cufftdx::fft_type::r2c>());
    using Inverse = decltype(Base() + cufftdx::Type<cufftdx::fft_type::c2r>());
    static constexpr unsigned width = W, half = W / 2 + 1, rows = Rows;
    static constexpr unsigned pitch = (half + 7u) & ~7u;
    static constexpr unsigned threads = Forward::stride * Rows;
};

template <class P, bool Inverse>
__global__ void __launch_bounds__(P::threads, 1)
padded_float_rows(const void* x, void* out, float2* spectrum,
                  PaddedImage im, unsigned h, unsigned offset, MixedDtype io) {
    using FFT = std::conditional_t<Inverse, typename P::Inverse, typename P::Forward>;
    using C = typename FFT::value_type;
    extern __shared__ __align__(16) unsigned char work[];
    const unsigned r = blockIdx.x * P::rows + threadIdx.y;
    const size_t base = (size_t(offset) + blockIdx.y) * im.h * im.w;
    auto* z = spectrum + (size_t(blockIdx.y) * h + r) * P::pitch;
    C reg[FFT::storage_size];
    if constexpr (Inverse) {
#pragma unroll
        for (unsigned i = 0; i < FFT::input_ept; ++i) {
            const unsigned v = threadIdx.x + i * FFT::stride;
            if (v < P::half) {
                C value = r < h ? unpack_complex<C>(z[v]) : C{0.f, 0.f};
                if (v == 0 || v == P::width / 2)
                    value.y = 0.f;
                reg[i] = value;
            }
        }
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
        if (r < h)
#pragma unroll
            for (unsigned i = 0; i < FFT::output_ept; ++i) {
                const unsigned v = threadIdx.x + i * FFT::stride;
                if (v < P::half)
                    z[v] = pack_complex<float2>(res[i]);
            }
    }
}

template <class P, unsigned F>
__global__ void __launch_bounds__(P::threads, 1)
padded_float_columns(float2* spectrum, ScaledTables tp, unsigned pitch, unsigned half, unsigned offset) {
    using Forward = typename P::ColF;
    using Inverse = typename P::ColI;
    using C = typename P::complex_type;
    constexpr unsigned H = P::height;
    extern __shared__ __align__(16) unsigned char smem[];
    auto* tile = reinterpret_cast<float2*>(smem);
    const unsigned tid = dx::column_tid<Forward>();
    const unsigned v0 = blockIdx.x * F;
    const unsigned v = v0 + threadIdx.y;
    const unsigned plane = blockIdx.y + offset;
    auto* z = spectrum + size_t(blockIdx.y) * H * pitch;
    for (unsigned e = tid; e < H * F; e += P::threads) {
        const unsigned col = v0 + e % F;
        if (col < half)
            tile[(e / F) * (F + 1) + e % F] = z[(e / F) * pitch + col];
    }
    __syncthreads();
    C reg[P::storage];
#pragma unroll
    for (unsigned i = 0; i < Forward::elements_per_thread; ++i)
        reg[i] = v < half ? unpack_complex<C>(tile[(threadIdx.x + i * P::TX) * (F + 1) + threadIdx.y])
                          : C{0.f, 0.f};
    __syncthreads();
    Forward().execute(reg, smem);
    if (v < half) {
        const auto* tap = tp.taps + (size_t(table_plane(tp, plane)) * half + v) * tp.kh;
        solve_column<H, Forward>(reg, tap, tp, __ldg(tp.lambda + plane % tp.channels));
    }
    Inverse().execute(reg, smem);
    __syncthreads();
    if (v < half)
#pragma unroll
        for (unsigned i = 0; i < Inverse::elements_per_thread; ++i)
            tile[(threadIdx.x + i * P::TX) * (F + 1) + threadIdx.y] = pack_complex<float2>(reg[i]);
    __syncthreads();
    for (unsigned e = tid; e < H * F; e += P::threads) {
        const unsigned col = v0 + e % F;
        if (col < half)
            z[(e / F) * pitch + col] = tile[(e / F) * (F + 1) + e % F];
    }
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

template <class Row, class Col, unsigned F>
cudaError_t launch_padded_col_impl(const void* x, void* out, float2* z,
                                   int64_t planes, int64_t chunk_size,
                                   PaddedImage im, ScaledTables tp, MixedDtype io,
                                   cudaStream_t stream, int dev) {
    using RowF = typename Row::Forward;
    using RowI = typename Row::Inverse;
    constexpr unsigned H = Col::height;
    constexpr unsigned bytes = dx::umax(Col::work_bytes, H * (F + 1u) * static_cast<unsigned>(sizeof(float2)));
    if (auto err = dx::configure_smem<padded_float_columns<Col, F>>(bytes, stream, dev))
        return err;
    for (int64_t start = 0; start < planes; start += chunk_size) {
        const unsigned chunk = static_cast<unsigned>(std::min<int64_t>(chunk_size, planes - start));
        const dim3 rows((H + Row::rows - 1u) / Row::rows, chunk);
        const dim3 cols((Row::half + F - 1u) / F, chunk);
        padded_float_rows<Row, false><<<rows, RowF::block_dim, RowF::shared_memory_size, stream>>>(
            x, nullptr, z, im, H, static_cast<unsigned>(start), io);
        padded_float_columns<Col, F><<<cols, Col::block_dim, bytes, stream>>>(
            z, tp, Row::pitch, Row::half, static_cast<unsigned>(start));
        padded_float_rows<Row, true><<<rows, RowI::block_dim, RowI::shared_memory_size, stream>>>(
            nullptr, out, z, im, H, static_cast<unsigned>(start), io);
        if (const auto err = cudaGetLastError())
            return err;
    }
    return cudaSuccess;
}

} // namespace

int64_t loop_half_smem(int64_t h, int64_t w) {
    return visit_loop_half(h, w, int64_t{0}, [](auto plan) {
        return static_cast<int64_t>(LoopHalfMemory<decltype(plan)>::bytes);
    });
}

cudaError_t launch_padded_loop_half(const void* x, void* out, int64_t planes,
                                    int64_t channels, int64_t h0, int64_t w0,
                                    int64_t pad, int pad_mode, MixedDtype dtype,
                                    bool batch_kernels, cudaStream_t stream,
                                    const TapTables& taps, int dev) {
    const int64_t h = h0 + 2 * pad, w = w0 + 2 * pad;
    const PaddedImage im{static_cast<int>(h0), static_cast<int>(w0),
                         static_cast<int>(pad), pad_mode};
    const ScaledTables tp{
        static_cast<const float2*>(taps.tab),
        static_cast<const float2*>(taps.twid),
        taps.lamv,
        taps.kh,
        static_cast<int>(channels),
        batch_kernels,
        1.f / (static_cast<float>(h) * static_cast<float>(w)),
    };
    return visit_loop_half(h, w, cudaErrorInvalidValue, [&](auto plan) {
        return launch_loop_half_impl<decltype(plan)>(x, out, planes, im, tp, dtype, stream, dev);
    });
}

bool padded_column_float_supported(int64_t h, int64_t w) {
    return h == w && (h == 256 || h == 384 || h == 512 || h == 1024);
}

cudaError_t launch_padded_column_float(const void* x, void* out, void* spectrum,
                                       int64_t planes, int64_t chunk,
                                       int64_t channels, int64_t h0, int64_t w0,
                                       int64_t pad, int pad_mode, MixedDtype dtype,
                                       bool batch_kernels, cudaStream_t stream,
                                       const TapTables& taps, int dev) {
    const int64_t h = h0 + 2 * pad, w = w0 + 2 * pad;
    if (h != w)
        return cudaErrorInvalidValue;
    const PaddedImage im{static_cast<int>(h0), static_cast<int>(w0),
                         static_cast<int>(pad), pad_mode};
    const ScaledTables tp{
        static_cast<const float2*>(taps.tab),
        static_cast<const float2*>(taps.twid),
        taps.lamv,
        taps.kh,
        static_cast<int>(channels),
        batch_kernels,
        1.f / (static_cast<float>(h) * static_cast<float>(w)),
    };
    auto* z = static_cast<float2*>(spectrum);
    switch (h) {
    case 256:  return launch_padded_col_impl<PaddedRowPlan<256, 8, 8>, dx::Column<256, 8, 8, ARCH>, 8>(x, out, z, planes, chunk, im, tp, dtype, stream, dev);
    case 384:  return launch_padded_col_impl<PaddedRowPlan<384, 12, 8>, dx::Column<384, 12, 8, ARCH>, 8>(x, out, z, planes, chunk, im, tp, dtype, stream, dev);
    case 512:  return launch_padded_col_impl<PaddedRowPlan<512, 8, 4>, dx::Column<512, 8, 8, ARCH>, 8>(x, out, z, planes, chunk, im, tp, dtype, stream, dev);
    case 1024: return launch_padded_col_impl<PaddedRowPlan<1024, 16, 4>, dx::Column<1024, 16, 4, ARCH>, 4>(x, out, z, planes, chunk, im, tp, dtype, stream, dev);
    default:   return cudaErrorInvalidValue;
    }
}

} // namespace converse2d::fixed_filter

#else
namespace converse2d::fixed_filter {
int64_t loop_half_smem(int64_t, int64_t) { return 0; }
cudaError_t launch_padded_loop_half(const void*, void*, int64_t, int64_t, int64_t, int64_t,
                                    int64_t, int, MixedDtype, bool, cudaStream_t,
                                    const TapTables&, int) {
    return cudaErrorNotSupported;
}
bool padded_column_float_supported(int64_t, int64_t) { return false; }
cudaError_t launch_padded_column_float(const void*, void*, void*, int64_t, int64_t, int64_t,
                                       int64_t, int64_t, int64_t, int, MixedDtype, bool,
                                       cudaStream_t, const TapTables&, int) {
    return cudaErrorNotSupported;
}
} // namespace converse2d::fixed_filter
#endif
