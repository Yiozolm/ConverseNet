// Register-direct cuFFTDx row transforms and optional 1D TMA bulk I/O.
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#include "cufftdx_row_tma.h"

#ifdef CONVERSE2D_WITH_CUFFTDX
#include "config.h"
#include "cufftdx_tma.cuh"
#include "mixed_io.cuh"
#include "../math/spectrum_storage.cuh"

#include <algorithm>
#include <type_traits>

namespace converse2d::row_tma {
namespace {

namespace dx = converse2d::dx;
namespace tma = converse2d::tma;

template <unsigned W, unsigned EPT, unsigned ROWS, unsigned ARCH>
struct RowPlan {
    static constexpr unsigned WW = W;
    static constexpr unsigned WH = W / 2u + 1u;
    static constexpr unsigned PITCH = (WH + 7u) & ~7u;
    static constexpr unsigned ROWS_PER_BLK = ROWS;

    using RealOpt = cufftdx::RealFFTOptions<cufftdx::complex_layout::natural,
                                            cufftdx::real_mode::normal>;
    using Base = decltype(cufftdx::Block() + cufftdx::Precision<float>() +
                          cufftdx::SM<ARCH>() + cufftdx::FFTsPerBlock<ROWS>() +
                          cufftdx::Size<W>() + RealOpt() +
                          cufftdx::ElementsPerThread<EPT>());
    using RowF = decltype(Base() + cufftdx::Type<cufftdx::fft_type::r2c>());
    using RowI = decltype(Base() + cufftdx::Type<cufftdx::fft_type::c2r>());
    using C = typename RowF::value_type;
    static constexpr unsigned TX = RowF::stride;
    static constexpr unsigned THREADS = TX * ROWS;
    static constexpr dim3 block_dim = RowF::block_dim;
    [[maybe_unused]] static constexpr unsigned storage = dx::umax(RowF::storage_size, RowI::storage_size);
    static_assert(RowI::stride == TX && RowI::block_dim.x == TX && RowI::block_dim.y == ROWS,
                  "R2C and C2R row plans must share block shape");
    static_assert(!RowF::requires_workspace && !RowI::requires_workspace,
                  "Bluestein widths are not supported here");

    static constexpr unsigned z_bytes = tma::round128(ROWS * PITCH * 8u);
    static constexpr unsigned work_bytes =
        tma::round128(dx::umax(RowF::shared_memory_size, RowI::shared_memory_size));
    template <typename IoT>
    static constexpr unsigned r2c_buf_bytes =
        dx::umax(tma::round128(ROWS * W * sizeof(IoT)), work_bytes);
    static constexpr unsigned buf_bytes = dx::umax(dx::umax(tma::round128(ROWS * W * 4u), z_bytes), work_bytes);
    static constexpr unsigned smem_bytes = buf_bytes + 128u;

    __host__ __device__ static constexpr unsigned min_blocks_for(unsigned sm_cc, unsigned bytes) {
        const unsigned warps = (THREADS + 31u) / 32u;
        const unsigned fit_s = dx::arch_optin_smem(sm_cc) / bytes;
        const unsigned fit_t = dx::arch_max_threads_per_sm(sm_cc) / (warps * 32u);
        const unsigned fit = fit_s < fit_t ? fit_s : fit_t;
        return fit >= 4u ? 4u : (fit >= 2u ? 2u : 1u);
    }
};

template <class P, typename IoT>
#ifdef __CUDA_ARCH__
__global__ void __launch_bounds__(P::THREADS, P::min_blocks_for(__CUDA_ARCH__, P::work_bytes))
#else
__global__ void __launch_bounds__(P::THREADS, 1)
#endif
    row_r2c_portable_kernel(const IoT *__restrict__ x, float2 *__restrict__ z,
                            unsigned H, unsigned pitch) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    if constexpr (std::is_same_v<IoT, __nv_bfloat16>) return;
    else
#endif
    {
        using RowF = typename P::RowF;
        using Tr = IoTraits<IoT>;
        extern __shared__ __align__(128) unsigned char smem[];
        const size_t row = static_cast<size_t>(blockIdx.y) * H +
                           blockIdx.x * P::ROWS_PER_BLK + threadIdx.y;
        const IoT *x_row = x + row * P::WW;
        float2 *z_row = z + row * pitch;
        typename P::C reg[P::storage];
        auto *in = reinterpret_cast<typename RowF::input_type *>(reg);
#pragma unroll
        for (unsigned i = 0; i < RowF::input_ept; ++i) {
            const unsigned w = threadIdx.x + i * RowF::stride;
            if (w < RowF::input_length)
                in[i] = Tr::load(x_row, w);
        }
        RowF().execute(reg, smem);
        const auto *res = reinterpret_cast<const typename RowF::output_type *>(reg);
#pragma unroll
        for (unsigned i = 0; i < RowF::output_ept; ++i) {
            const unsigned k = threadIdx.x + i * RowF::stride;
            if (k < RowF::output_length)
                z_row[k] = make_float2(res[i].x, res[i].y);
        }
    }
}

template <class P, typename IoT>
#ifdef __CUDA_ARCH__
__global__ void __launch_bounds__(P::THREADS, P::min_blocks_for(__CUDA_ARCH__, P::work_bytes))
#else
__global__ void __launch_bounds__(P::THREADS, 1)
#endif
    row_c2r_portable_kernel(const float2 *__restrict__ z, IoT *__restrict__ out,
                            unsigned H, unsigned pitch) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    if constexpr (std::is_same_v<IoT, __nv_bfloat16>) return;
    else
#endif
    {
        using RowI = typename P::RowI;
        using Tr = IoTraits<IoT>;
        extern __shared__ __align__(128) unsigned char smem[];
        const size_t row = static_cast<size_t>(blockIdx.y) * H +
                           blockIdx.x * P::ROWS_PER_BLK + threadIdx.y;
        const float2 *z_row = z + row * pitch;
        IoT *out_row = out + row * P::WW;
        typename P::C reg[P::storage];
#pragma unroll
        for (unsigned i = 0; i < RowI::input_ept; ++i) {
            const unsigned k = threadIdx.x + i * RowI::stride;
            if (k < RowI::input_length) {
                const float2 v = z_row[k];
                reg[i] = typename P::C{v.x, (k == 0u || k == P::WW / 2u) ? 0.f : v.y};
            }
        }
        RowI().execute(reg, smem);
        const auto *res = reinterpret_cast<const typename RowI::output_type *>(reg);
#pragma unroll
        for (unsigned i = 0; i < RowI::output_ept; ++i) {
            const unsigned w = threadIdx.x + i * RowI::stride;
            if (w < RowI::output_length)
                Tr::store(out_row, w, res[i]);
        }
    }
}

template <class P, typename IoT, bool USE_PDL>
#ifdef __CUDA_ARCH__
__global__ void __launch_bounds__(P::THREADS, P::min_blocks_for(__CUDA_ARCH__, P::template r2c_buf_bytes<IoT> + 128u))
#else
__global__ void __launch_bounds__(P::THREADS, 1)
#endif
    row_r2c_tma_kernel(const IoT *__restrict__ x, float2 *__restrict__ z,
                       unsigned H, unsigned pitch) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    using RowF = typename P::RowF;
    using C = typename P::C;
    using Tr = converse2d::IoTraits<IoT>;
    constexpr unsigned W = P::WW, TX = P::TX, ROWS = P::ROWS_PER_BLK;

    extern __shared__ __align__(128) unsigned char smem[];
    IoT *s_in = reinterpret_cast<IoT *>(smem);
    uint64_t *mbar = reinterpret_cast<uint64_t *>(smem + P::template r2c_buf_bytes<IoT>);

    const unsigned tx = threadIdx.x, row_idx = threadIdx.y, tid = tx + row_idx * TX;
    const unsigned r0 = blockIdx.x * ROWS;
    const unsigned plane = blockIdx.y;

    if (tid == 0u) {
        tma::tma_init_mbar(mbar, 1u);
        tma::tma_fence_mbar_init();
    }
    __syncthreads();

    const IoT *x_ptr = x + (static_cast<size_t>(plane) * H + r0) * W;
    if (tid == 0u) {
        constexpr uint32_t bytes = ROWS * W * sizeof(IoT);
        const uint64_t tok = tma::tma_arrive_expect_tx(mbar, bytes);
        tma::bulk_g2s_cta(s_in, x_ptr, bytes, mbar);
        tma::tma_wait_mbar(mbar, tok);
    }
    __syncthreads();

    C reg[P::storage];
    auto *in = reinterpret_cast<typename RowF::input_type *>(reg);
    const IoT *s_row = s_in + row_idx * W;
#pragma unroll
    for (unsigned i = 0; i < RowF::input_ept; ++i) {
        const unsigned w = tx + i * RowF::stride;
        if (w < RowF::input_length)
            in[i] = Tr::to_float(s_row[w]);
    }
    __syncthreads();

    RowF().execute(reg, smem);

    // Direct coalesced half-spectrum store straight from registers (no SMEM repack).
    float2 *z_row = z + (static_cast<size_t>(plane) * H + r0 + row_idx) * pitch;
    const auto *res = reinterpret_cast<const typename RowF::output_type *>(reg);
#pragma unroll
    for (unsigned i = 0; i < RowF::output_ept; ++i) {
        const unsigned k = tx + i * RowF::stride;
        if (k < RowF::output_length)
            z_row[k] = make_float2(res[i].x, res[i].y);
    }
    if constexpr (USE_PDL) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

template <class P, typename IoT, bool USE_PDL>
#ifdef __CUDA_ARCH__
__global__ void __launch_bounds__(P::THREADS, P::min_blocks_for(__CUDA_ARCH__, P::smem_bytes))
#else
__global__ void __launch_bounds__(P::THREADS, 1)
#endif
    row_c2r_tma_kernel(const float2 *__restrict__ z, IoT *__restrict__ out,
                       unsigned H, unsigned pitch) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    using RowI = typename P::RowI;
    using C = typename P::C;
    using Tr = converse2d::IoTraits<IoT>;
    constexpr unsigned W = P::WW, TX = P::TX, ROWS = P::ROWS_PER_BLK;

    extern __shared__ __align__(128) unsigned char smem[];
    C *s_z = reinterpret_cast<C *>(smem);
    IoT *s_out = reinterpret_cast<IoT *>(smem);
    uint64_t *mbar = reinterpret_cast<uint64_t *>(smem + P::buf_bytes);

    const unsigned tx = threadIdx.x, row_idx = threadIdx.y, tid = tx + row_idx * TX;
    const unsigned r0 = blockIdx.x * ROWS;
    const unsigned plane = blockIdx.y;

    if (tid == 0u) {
        tma::tma_init_mbar(mbar, 1u);
        tma::tma_fence_mbar_init();
    }
    __syncthreads();

    if constexpr (USE_PDL) {
        cudaGridDependencySynchronize();
    }

    const float2 *z_ptr = z + (static_cast<size_t>(plane) * H + r0) * pitch;
    if (tid == 0u) {
        const uint32_t bytes = ROWS * pitch * sizeof(float2);
        const uint64_t tok = tma::tma_arrive_expect_tx(mbar, bytes);
        tma::bulk_g2s_cta(s_z, z_ptr, bytes, mbar);
        tma::tma_wait_mbar(mbar, tok);
    }
    __syncthreads();

    C reg[P::storage];
    const C *z_row = s_z + row_idx * pitch;
#pragma unroll
    for (unsigned i = 0; i < RowI::input_ept; ++i) {
        const unsigned k = tx + i * RowI::stride;
        if (k < RowI::input_length) {
            C v = z_row[k];
            if (k == 0u || k == W / 2u)
                v.y = 0.f;
            reg[i] = v;
        }
    }
    __syncthreads();

    RowI().execute(reg, smem);
    __syncthreads();

    IoT *o_row = s_out + row_idx * W;
    const auto *res = reinterpret_cast<const typename RowI::output_type *>(reg);
#pragma unroll
    for (unsigned i = 0; i < RowI::output_ept; ++i) {
        const unsigned w = tx + i * RowI::stride;
        if (w < RowI::output_length)
            o_row[w] = Tr::from_float(res[i]);
    }
    tma::tma_fence_proxy_shared();
    __syncthreads();

    if (tid == 0u) {
        IoT *out_ptr = out + (static_cast<size_t>(plane) * H + r0) * W;
        tma::bulk_s2g_cta(out_ptr, s_out, ROWS * W * sizeof(IoT));
        tma::tma_commit_s2g();
        tma::tma_wait_s2g_read<0>();
    }
#endif
}

template <class P>
struct HalfRowMemory {
    static constexpr unsigned reduction = dx::spectrum_peak_count<P::TX, P::ROWS_PER_BLK> * 4u;
    static constexpr unsigned work = dx::umax(P::work_bytes, reduction);
    static constexpr unsigned c2r_buf = dx::umax(P::work_bytes,
        tma::round128(P::ROWS_PER_BLK * P::PITCH * sizeof(__half2)));
    static constexpr unsigned scales = tma::round128(P::WH * sizeof(float));
};

template <class P, class IoT, bool TMA>
__device__ __forceinline__ void row_r2c_half(const IoT *input, __half2 *z, float *scale_row,
    unsigned H, unsigned pitch, unsigned char *smem) {
    using FFT = typename P::RowF;
    using Tr = IoTraits<IoT>;
    const unsigned tx = threadIdx.x, lane = threadIdx.y, r0 = blockIdx.x * P::ROWS_PER_BLK;
    const size_t first = size_t(blockIdx.y) * H + r0;
    const size_t row = first + lane;
    const IoT *src = input + row * P::WW;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    if constexpr (TMA) {
        auto *bar = reinterpret_cast<uint64_t *>(smem + P::template r2c_buf_bytes<IoT>);
        if (tx == 0u && lane == 0u) {
            tma::tma_init_mbar(bar, 1u);
            tma::tma_fence_mbar_init();
            constexpr unsigned bytes = P::ROWS_PER_BLK * P::WW * sizeof(IoT);
            const auto token = tma::tma_arrive_expect_tx(bar, bytes);
            tma::bulk_g2s_cta(smem, input + first * P::WW, bytes, bar);
            tma::tma_wait_mbar(bar, token);
        }
        __syncthreads();
        src = reinterpret_cast<const IoT *>(smem) + lane * P::WW;
    }
#endif
    typename P::C reg[P::storage];
    auto *in = reinterpret_cast<typename FFT::input_type *>(reg);
#pragma unroll
    for (unsigned i = 0; i < FFT::input_ept; ++i) {
        const unsigned w = tx + i * P::TX;
        if (w < FFT::input_length)
            in[i] = Tr::load(src, w);
    }
    if constexpr (TMA)
        __syncthreads();
    FFT().execute(reg, smem);
    if constexpr (HalfRowMemory<P>::reduction != 0u)
        __syncthreads();
    const auto *res = reinterpret_cast<const typename FFT::output_type *>(reg);
    const float inv = dx::spectrum_inv_scale<P::TX, P::ROWS_PER_BLK, FFT::output_ept>(
        res, FFT::output_length, tx, lane, reinterpret_cast<float *>(smem), scale_row + row);
#pragma unroll
    for (unsigned i = 0; i < FFT::output_ept; ++i) {
        const unsigned k = tx + i * P::TX;
        if (k < FFT::output_length)
            z[row * pitch + k] = dx::SpectrumStorageTraits<__half2>::pack(res[i], inv);
    }
}

template <class P, class IoT, bool TMA>
__device__ __forceinline__ void row_c2r_half(const __half2 *z, const float *scale_col, IoT *out,
    unsigned H, unsigned pitch, bool pdl, unsigned char *smem) {
    using FFT = typename P::RowI;
    using Tr = IoTraits<IoT>;
    using C = typename P::C;
    const unsigned tx = threadIdx.x, lane = threadIdx.y, tid = tx + lane * P::TX;
    const size_t first = size_t(blockIdx.y) * H + blockIdx.x * P::ROWS_PER_BLK;
    const size_t row = first + lane;
    const __half2 *src = z + row * pitch;
    constexpr unsigned buf = TMA ? HalfRowMemory<P>::c2r_buf : P::work_bytes;
    auto *scales = reinterpret_cast<float *>(smem + buf);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    if constexpr (TMA) {
        auto *bar = reinterpret_cast<uint64_t *>(smem + buf + HalfRowMemory<P>::scales);
        if (tid == 0u) {
            tma::tma_init_mbar(bar, 1u);
            tma::tma_fence_mbar_init();
        }
        if (pdl)
            cudaGridDependencySynchronize();
        if (tid == 0u) {
            const unsigned bytes = P::ROWS_PER_BLK * pitch * sizeof(__half2);
            const auto token = tma::tma_arrive_expect_tx(bar, bytes);
            tma::bulk_g2s_cta(smem, z + first * pitch, bytes, bar);
            tma::tma_wait_mbar(bar, token);
        }
        src = reinterpret_cast<const __half2 *>(smem) + lane * pitch;
    }
#endif
    for (unsigned k = tid; k < P::WH; k += P::THREADS)
        scales[k] = scale_col[size_t(blockIdx.y) * P::WH + k];
    __syncthreads();

    C reg[P::storage];
#pragma unroll
    for (unsigned i = 0; i < FFT::input_ept; ++i) {
        const unsigned k = tx + i * P::TX;
        if (k < FFT::input_length) {
            C v = dx::SpectrumStorageTraits<__half2>::unpack<C>(src[k], scales[k]);
            if (k == 0u || k == P::WW / 2u)
                v.y = 0.f;
            reg[i] = v;
        }
    }
    if constexpr (TMA)
        __syncthreads();
    FFT().execute(reg, smem);

    auto *dst = out + row * P::WW;
    if constexpr (TMA) {
        __syncthreads();
        dst = reinterpret_cast<IoT *>(smem) + lane * P::WW;
    }
    const auto *res = reinterpret_cast<const typename FFT::output_type *>(reg);
#pragma unroll
    for (unsigned i = 0; i < FFT::output_ept; ++i) {
        const unsigned w = tx + i * P::TX;
        if (w < FFT::output_length)
            Tr::store(dst, w, res[i]);
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    if constexpr (TMA) {
        tma::tma_fence_proxy_shared();
        __syncthreads();
        if (tid == 0u) {
            tma::bulk_s2g_cta(out + first * P::WW, smem, P::ROWS_PER_BLK * P::WW * sizeof(IoT));
            tma::tma_commit_s2g();
            tma::tma_wait_s2g_read<0>();
        }
    }
#endif
}

template <class P, class IoT>
__global__ void __launch_bounds__(P::THREADS, 1)
row_r2c_half_portable_kernel(const IoT *x, __half2 *z, float *scales, unsigned H, unsigned pitch, bool) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
    constexpr bool supported = true;
#else
    constexpr bool supported = !std::is_same_v<IoT, __nv_bfloat16>;
#endif
    if constexpr (supported) {
        extern __shared__ __align__(128) unsigned char smem[];
        row_r2c_half<P, IoT, false>(x, z, scales, H, pitch, smem);
    }
}

template <class P, class IoT>
__global__ void __launch_bounds__(P::THREADS, 1)
row_c2r_half_portable_kernel(const __half2 *z, const float *scales, IoT *out, unsigned H, unsigned pitch, bool) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
    constexpr bool supported = true;
#else
    constexpr bool supported = !std::is_same_v<IoT, __nv_bfloat16>;
#endif
    if constexpr (supported) {
        extern __shared__ __align__(128) unsigned char smem[];
        row_c2r_half<P, IoT, false>(z, scales, out, H, pitch, false, smem);
    }
}

template <class P, class IoT>
__global__ void __launch_bounds__(P::THREADS, 1)
row_r2c_half_tma_kernel(const IoT *x, __half2 *z, float *scales, unsigned H, unsigned pitch, bool pdl) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    extern __shared__ __align__(128) unsigned char smem[];
    row_r2c_half<P, IoT, true>(x, z, scales, H, pitch, smem);
    if (pdl)
        cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <class P, class IoT>
__global__ void __launch_bounds__(P::THREADS, 1)
row_c2r_half_tma_kernel(const __half2 *z, const float *scales, IoT *out, unsigned H, unsigned pitch, bool pdl) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    extern __shared__ __align__(128) unsigned char smem[];
    row_c2r_half<P, IoT, true>(z, scales, out, H, pitch, pdl, smem);
#endif
}

template <unsigned ARCH, class Result, class Visitor>
Result visit_row_width(int64_t W, Result fallback, Visitor visit) {
    switch (W) {
    case 128: return visit(RowPlan<128, 8, 16, ARCH>{});
    case 192: return visit(RowPlan<192, 12, 16, ARCH>{});
    case 256: return visit(RowPlan<256, 8, 8, ARCH>{});
    case 384: return visit(RowPlan<384, 12, 8, ARCH>{});
    case 512: return visit(RowPlan<512, 8, 4, ARCH>{});
    case 1024: return visit(RowPlan<1024, 16, 4, ARCH>{});
    default: return fallback;
    }
}

template <class P, typename IoT, bool USE_TMA, bool USE_PDL>
cudaError_t launch_r2c_typed(const IoT *x, float2 *z, int64_t planes,
                             int64_t H, int64_t pitch,
                             cudaStream_t stream, int dev) {
    if (planes < 0)
        return cudaErrorInvalidValue;
    if (planes == 0)
        return cudaSuccess;
    constexpr auto k = [] {
        if constexpr (USE_TMA) return row_r2c_tma_kernel<P, IoT, USE_PDL>;
        else return row_r2c_portable_kernel<P, IoT>;
    }();
    constexpr unsigned smem = USE_TMA ? P::template r2c_buf_bytes<IoT> + 128u : P::work_bytes;
    if (const auto err = dx::configure_smem<k>(smem, stream, dev))
        return err;
    const unsigned gx = static_cast<unsigned>(H / P::ROWS_PER_BLK);
    for (int64_t done = 0; done < planes; done += kMaxGridY) {
        const int64_t step = std::min(kMaxGridY, planes - done);
        const dim3 grid(gx, static_cast<unsigned>(step));
        // Producer-only kernel: triggers programmatic launch completion for the
        // following column pass, but must wait for any prior chunk to finish
        // before overwriting shared L2 scratch z.
        k<<<grid, P::block_dim, smem, stream>>>(
            x + done * H * P::WW, z + done * H * pitch,
            static_cast<unsigned>(H), static_cast<unsigned>(pitch));
        if (const auto err = cudaGetLastError())
            return err;
    }
    return cudaSuccess;
}

template <class P, typename IoT, bool USE_TMA, bool USE_PDL>
cudaError_t launch_c2r_typed(const float2 *z, IoT *out, int64_t planes,
                             int64_t H, int64_t pitch,
                             cudaStream_t stream, int dev) {
    if (planes < 0)
        return cudaErrorInvalidValue;
    if (planes == 0)
        return cudaSuccess;
    constexpr auto k = [] {
        if constexpr (USE_TMA) return row_c2r_tma_kernel<P, IoT, USE_PDL>;
        else return row_c2r_portable_kernel<P, IoT>;
    }();
    constexpr unsigned smem = USE_TMA ? P::smem_bytes : P::work_bytes;
    if (const auto err = dx::configure_smem<k>(smem, stream, dev))
        return err;
    const unsigned gx = static_cast<unsigned>(H / P::ROWS_PER_BLK);
    for (int64_t done = 0; done < planes; done += kMaxGridY) {
        const int64_t step = std::min(kMaxGridY, planes - done);
        const dim3 grid(gx, static_cast<unsigned>(step));
        if (const auto err = tma::launch_optional_pdl(
                k, grid, P::block_dim, smem, stream, USE_PDL,
                z + done * H * pitch, out + done * H * P::WW,
                static_cast<unsigned>(H), static_cast<unsigned>(pitch)))
            return err;
    }
    return cudaSuccess;
}

template <class P, bool USE_TMA, bool USE_PDL>
cudaError_t dispatch_r2c_dtype(const void *x, void *z, int64_t planes,
                               int64_t H, int64_t pitch, MixedDtype dtype,
                               cudaStream_t stream, int dev) {
    switch (dtype) {
    case MixedDtype::Float32:
        return launch_r2c_typed<P, float, USE_TMA, USE_PDL>(
            static_cast<const float *>(x), static_cast<float2 *>(z),
            planes, H, pitch, stream, dev);
    case MixedDtype::Float16:
        return launch_r2c_typed<P, __half, USE_TMA, USE_PDL>(
            static_cast<const __half *>(x), static_cast<float2 *>(z),
            planes, H, pitch, stream, dev);
    case MixedDtype::BFloat16:
        return launch_r2c_typed<P, __nv_bfloat16, USE_TMA, USE_PDL>(
            static_cast<const __nv_bfloat16 *>(x), static_cast<float2 *>(z),
            planes, H, pitch, stream, dev);
    default:
        return cudaErrorInvalidValue;
    }
}

template <class P, bool USE_TMA, bool USE_PDL>
cudaError_t dispatch_c2r_dtype(const void *z, void *out, int64_t planes,
                               int64_t H, int64_t pitch, MixedDtype dtype,
                               cudaStream_t stream, int dev) {
    switch (dtype) {
    case MixedDtype::Float32:
        return launch_c2r_typed<P, float, USE_TMA, USE_PDL>(
            static_cast<const float2 *>(z), static_cast<float *>(out),
            planes, H, pitch, stream, dev);
    case MixedDtype::Float16:
        return launch_c2r_typed<P, __half, USE_TMA, USE_PDL>(
            static_cast<const float2 *>(z), static_cast<__half *>(out),
            planes, H, pitch, stream, dev);
    case MixedDtype::BFloat16:
        return launch_c2r_typed<P, __nv_bfloat16, USE_TMA, USE_PDL>(
            static_cast<const float2 *>(z), static_cast<__nv_bfloat16 *>(out),
            planes, H, pitch, stream, dev);
    default:
        return cudaErrorInvalidValue;
    }
}

template <class P, class IoT, bool TMA, bool INVERSE, class ScalePtr>
cudaError_t launch_half_typed(const void *src, void *dst, ScalePtr scales, int64_t planes,
    int64_t H, int64_t pitch, bool pdl, cudaStream_t stream, int dev) {
    constexpr auto kernel = [] {
        if constexpr (INVERSE)
            return TMA ? row_c2r_half_tma_kernel<P, IoT> : row_c2r_half_portable_kernel<P, IoT>;
        else
            return TMA ? row_r2c_half_tma_kernel<P, IoT> : row_r2c_half_portable_kernel<P, IoT>;
    }();
    constexpr unsigned smem = INVERSE
        ? (TMA ? HalfRowMemory<P>::c2r_buf + 128u : P::work_bytes) + HalfRowMemory<P>::scales
        : (TMA ? P::template r2c_buf_bytes<IoT> + 128u : HalfRowMemory<P>::work);
    if (const auto err = dx::configure_smem<kernel>(smem, stream, dev))
        return err;
    for (int64_t done = 0; done < planes; done += kMaxGridY) {
        const dim3 grid(static_cast<unsigned>(H / P::ROWS_PER_BLK),
                        static_cast<unsigned>(std::min(kMaxGridY, planes - done)));
        cudaError_t err;
        if constexpr (INVERSE) {
            err = tma::launch_optional_pdl(kernel, grid, P::block_dim, smem, stream, TMA && pdl,
                static_cast<const __half2 *>(src) + done * H * pitch, scales + done * P::WH,
                static_cast<IoT *>(dst) + done * H * P::WW,
                static_cast<unsigned>(H), static_cast<unsigned>(pitch), pdl);
        } else {
            // Scratch can still be in use by the previous chunk's inverse pass.
            kernel<<<grid, P::block_dim, smem, stream>>>(
                static_cast<const IoT *>(src) + done * H * P::WW,
                static_cast<__half2 *>(dst) + done * H * pitch, scales + done * H,
                static_cast<unsigned>(H), static_cast<unsigned>(pitch), TMA && pdl);
            err = cudaGetLastError();
        }
        if (err)
            return err;
    }
    return cudaSuccess;
}

template <unsigned Arch, bool TMA, bool INVERSE, class ScalePtr>
cudaError_t visit_half_row(const void *src, void *dst, ScalePtr scales, int64_t planes,
    int64_t H, int64_t W, int64_t pitch, MixedDtype dtype, bool pdl, cudaStream_t stream, int dev) {
    return visit_row_width<Arch>(W, cudaErrorInvalidValue, [&](auto plan) {
        using P = decltype(plan);
        if (H <= 0 || H % P::ROWS_PER_BLK != 0 || pitch != P::PITCH || planes < 0)
            return cudaErrorInvalidValue;
        if (planes == 0)
            return cudaSuccess;
        if (dtype == MixedDtype::Float16)
            return launch_half_typed<P, __half, TMA, INVERSE>(src, dst, scales, planes, H, pitch, pdl, stream, dev);
        if (dtype == MixedDtype::BFloat16 && tma::device_cc(dev) >= 800)
            return launch_half_typed<P, __nv_bfloat16, TMA, INVERSE>(src, dst, scales, planes, H, pitch, pdl, stream, dev);
        return cudaErrorInvalidValue;
    });
}

using TmaProbe = RowPlan<256, 8, 8, tma::kTmaDxArch>;

bool use_tma(int dev) {
    if (converse2d::config::row_cufftdx_mode() == converse2d::config::RowCufftdxMode::Portable)
        return false;
    constexpr auto probe = row_r2c_tma_kernel<TmaProbe, float, false>;
    return tma::tma_1d_ready<probe>(dev);
}

} // namespace

bool supported(int dev, int64_t H, int64_t W, MixedDtype dtype,
               const void *spatial_ptr) {
    const auto mode = converse2d::config::row_cufftdx_mode();
    const int cc = tma::device_cc(dev);
    if (cc < 750 || !sm_supports_mixed_dtype(cc / 10, dtype) ||
        mode == converse2d::config::RowCufftdxMode::Off)
        return false;
    const bool tma_ready = use_tma(dev);
    if (dtype == MixedDtype::Float32 && mode != converse2d::config::RowCufftdxMode::Force &&
        (!tma_ready || W < 256))
        return false;
    if (tma_ready && (reinterpret_cast<uintptr_t>(spatial_ptr) & 15u) != 0u)
        return false;
    return visit_row_width<CONVERSE2D_DX_ARCH>(W, false, [H](auto plan) {
        return H > 0 && H % decltype(plan)::ROWS_PER_BLK == 0;
    });
}

bool pdl_enabled(int dev) {
    constexpr auto probe = row_r2c_tma_kernel<TmaProbe, float, true>;
    return use_tma(dev) && tma::pdl_ready<probe>(dev);
}

namespace {
template <class P, typename IoT, bool USE_TMA>
KernelStageAttrs query_row_float_attrs(bool inverse, bool use_pdl) {
    if (inverse) {
        const unsigned smem = USE_TMA ? P::smem_bytes : P::work_bytes;
        if constexpr (USE_TMA) {
            return use_pdl
                ? dx::query_stage_attrs<row_c2r_tma_kernel<P, IoT, true>>(P::THREADS, smem, P::ROWS_PER_BLK, true)
                : dx::query_stage_attrs<row_c2r_tma_kernel<P, IoT, false>>(P::THREADS, smem, P::ROWS_PER_BLK, true);
        } else {
            return dx::query_stage_attrs<row_c2r_portable_kernel<P, IoT>>(P::THREADS, smem, P::ROWS_PER_BLK, false);
        }
    }
    const unsigned smem = USE_TMA ? P::template r2c_buf_bytes<IoT> + 128u : P::work_bytes;
    if constexpr (USE_TMA) {
        return use_pdl
            ? dx::query_stage_attrs<row_r2c_tma_kernel<P, IoT, true>>(P::THREADS, smem, P::ROWS_PER_BLK, true)
            : dx::query_stage_attrs<row_r2c_tma_kernel<P, IoT, false>>(P::THREADS, smem, P::ROWS_PER_BLK, true);
    } else {
        return dx::query_stage_attrs<row_r2c_portable_kernel<P, IoT>>(P::THREADS, smem, P::ROWS_PER_BLK, false);
    }
}

template <class P, typename IoT, bool USE_TMA>
KernelStageAttrs query_row_half_attrs(bool inverse) {
    if (inverse) {
        constexpr unsigned smem = (USE_TMA ? HalfRowMemory<P>::c2r_buf + 128u : P::work_bytes) + HalfRowMemory<P>::scales;
        if constexpr (USE_TMA)
            return dx::query_stage_attrs<row_c2r_half_tma_kernel<P, IoT>>(P::THREADS, smem, P::ROWS_PER_BLK, true);
        else
            return dx::query_stage_attrs<row_c2r_half_portable_kernel<P, IoT>>(P::THREADS, smem, P::ROWS_PER_BLK, false);
    }
    constexpr unsigned smem = USE_TMA ? P::template r2c_buf_bytes<IoT> + 128u : HalfRowMemory<P>::work;
    if constexpr (USE_TMA)
        return dx::query_stage_attrs<row_r2c_half_tma_kernel<P, IoT>>(P::THREADS, smem, P::ROWS_PER_BLK, true);
    else
        return dx::query_stage_attrs<row_r2c_half_portable_kernel<P, IoT>>(P::THREADS, smem, P::ROWS_PER_BLK, false);
}
} // namespace

KernelStageAttrs stage_attrs(int dev, int64_t H, int64_t W, MixedDtype dtype,
                             bool scaled, bool inverse) {
    const bool tma_on = use_tma(dev);
    const bool pdl_on = tma_on && pdl_enabled(dev);
    auto run = [&](auto plan, auto tma_tag) -> KernelStageAttrs {
        using P = decltype(plan);
        constexpr bool T = decltype(tma_tag)::value;
        if (H <= 0 || H % P::ROWS_PER_BLK != 0)
            return {};
        if (scaled) {
            if (dtype == MixedDtype::Float16)
                return query_row_half_attrs<P, __half, T>(inverse);
            if (dtype == MixedDtype::BFloat16 && tma::device_cc(dev) >= 800)
                return query_row_half_attrs<P, __nv_bfloat16, T>(inverse);
            return {};
        }
        switch (dtype) {
        case MixedDtype::Float32:  return query_row_float_attrs<P, float, T>(inverse, pdl_on);
        case MixedDtype::Float16:  return query_row_float_attrs<P, __half, T>(inverse, pdl_on);
        case MixedDtype::BFloat16: return query_row_float_attrs<P, __nv_bfloat16, T>(inverse, pdl_on);
        default: return {};
        }
    };
    if (tma_on) {
        return visit_row_width<tma::kTmaDxArch>(W, KernelStageAttrs{}, [&](auto plan) {
            return run(plan, std::true_type{});
        });
    }
    return visit_row_width<CONVERSE2D_DX_ARCH>(W, KernelStageAttrs{}, [&](auto plan) {
        return run(plan, std::false_type{});
    });
}

cudaError_t launch_r2c_half(const void *x, void *z_h2, float *scale_row,
    int64_t planes, int64_t H, int64_t W, int64_t pitch, MixedDtype dtype,
    bool use_pdl, cudaStream_t stream, int dev) {
    if (use_tma(dev))
        return visit_half_row<tma::kTmaDxArch, true, false>(x, z_h2, scale_row,
            planes, H, W, pitch, dtype, use_pdl, stream, dev);
    return visit_half_row<CONVERSE2D_DX_ARCH, false, false>(x, z_h2, scale_row,
        planes, H, W, pitch, dtype, false, stream, dev);
}

cudaError_t launch_c2r_half(const void *z_h2, const float *scale_col, void *out,
    int64_t planes, int64_t H, int64_t W, int64_t pitch, MixedDtype dtype,
    bool use_pdl, cudaStream_t stream, int dev) {
    if (use_tma(dev))
        return visit_half_row<tma::kTmaDxArch, true, true>(z_h2, out, scale_col,
            planes, H, W, pitch, dtype, use_pdl, stream, dev);
    return visit_half_row<CONVERSE2D_DX_ARCH, false, true>(z_h2, out, scale_col,
        planes, H, W, pitch, dtype, false, stream, dev);
}

cudaError_t launch_r2c(const void *x, void *z, int64_t planes, int64_t H,
                       int64_t W, int64_t pitch, MixedDtype dtype,
                       bool use_pdl, cudaStream_t stream, int dev) {
    if (use_tma(dev)) {
        return visit_row_width<tma::kTmaDxArch>(W, cudaErrorInvalidValue, [&](auto plan) {
            using P = decltype(plan);
            if (H <= 0 || H % P::ROWS_PER_BLK != 0 || pitch != P::PITCH)
                return cudaErrorInvalidValue;
            return use_pdl
                ? dispatch_r2c_dtype<P, true, true>(x, z, planes, H, pitch, dtype, stream, dev)
                : dispatch_r2c_dtype<P, true, false>(x, z, planes, H, pitch, dtype, stream, dev);
        });
    }
    return visit_row_width<CONVERSE2D_DX_ARCH>(W, cudaErrorInvalidValue, [&](auto plan) {
        using P = decltype(plan);
        if (H <= 0 || H % P::ROWS_PER_BLK != 0 || pitch != P::PITCH)
            return cudaErrorInvalidValue;
        return dispatch_r2c_dtype<P, false, false>(x, z, planes, H, pitch, dtype, stream, dev);
    });
}

cudaError_t launch_c2r(const void *z, void *out, int64_t planes, int64_t H,
                       int64_t W, int64_t pitch, MixedDtype dtype,
                       bool use_pdl, cudaStream_t stream, int dev) {
    if (use_tma(dev)) {
        return visit_row_width<tma::kTmaDxArch>(W, cudaErrorInvalidValue, [&](auto plan) {
            using P = decltype(plan);
            if (H <= 0 || H % P::ROWS_PER_BLK != 0 || pitch != P::PITCH)
                return cudaErrorInvalidValue;
            return use_pdl
                ? dispatch_c2r_dtype<P, true, true>(z, out, planes, H, pitch, dtype, stream, dev)
                : dispatch_c2r_dtype<P, true, false>(z, out, planes, H, pitch, dtype, stream, dev);
        });
    }
    return visit_row_width<CONVERSE2D_DX_ARCH>(W, cudaErrorInvalidValue, [&](auto plan) {
        using P = decltype(plan);
        if (H <= 0 || H % P::ROWS_PER_BLK != 0 || pitch != P::PITCH)
            return cudaErrorInvalidValue;
        return dispatch_c2r_dtype<P, false, false>(z, out, planes, H, pitch, dtype, stream, dev);
    });
}

} // namespace converse2d::row_tma
#else
namespace converse2d::row_tma {
bool supported(int, int64_t, int64_t, MixedDtype, const void *) { return false; }
bool pdl_enabled(int) { return false; }
KernelStageAttrs stage_attrs(int, int64_t, int64_t, MixedDtype, bool, bool) { return {}; }
cudaError_t launch_r2c(const void *, void *, int64_t, int64_t, int64_t,
                       int64_t, MixedDtype, bool, cudaStream_t, int) {
    return cudaErrorNotSupported;
}
cudaError_t launch_c2r(const void *, void *, int64_t, int64_t, int64_t,
                       int64_t, MixedDtype, bool, cudaStream_t, int) {
    return cudaErrorNotSupported;
}
cudaError_t launch_r2c_half(const void *, void *, float *, int64_t, int64_t,
    int64_t, int64_t, MixedDtype, bool, cudaStream_t, int) { return cudaErrorNotSupported; }
cudaError_t launch_c2r_half(const void *, const float *, void *, int64_t, int64_t,
    int64_t, int64_t, MixedDtype, bool, cudaStream_t, int) { return cudaErrorNotSupported; }
} // namespace converse2d::row_tma
#endif
