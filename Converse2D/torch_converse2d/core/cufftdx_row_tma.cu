// Register-direct cuFFTDx row transforms and optional 1D TMA bulk I/O.
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#include "cufftdx_row_tma.h"

#ifdef CONVERSE2D_WITH_CUFFTDX
#include "cufftdx_tma.cuh"
#include "mixed_io.cuh"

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

using TmaProbe = RowPlan<256, 8, 8, tma::kTmaDxArch>;

bool use_tma(int dev) {
    const char *mode = std::getenv("CONVERSE2D_ROW_CUFFTDX");
    if (mode && std::strcmp(mode, "portable") == 0)
        return false;
    constexpr auto probe = row_r2c_tma_kernel<TmaProbe, float, false>;
    return tma::tma_1d_ready<probe>(dev);
}

} // namespace

bool supported(int dev, int64_t H, int64_t W, MixedDtype dtype,
               const void *spatial_ptr) {
    const char *mode = std::getenv("CONVERSE2D_ROW_CUFFTDX");
    const int cc = tma::device_cc(dev);
    if (cc < 750 || !sm_supports_mixed_dtype(cc / 10, dtype) ||
        (mode && std::strcmp(mode, "0") == 0))
        return false;
    const bool tma_ready = use_tma(dev);
    if (dtype == MixedDtype::Float32 && !(mode && std::strcmp(mode, "force") == 0) &&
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
cudaError_t launch_r2c(const void *, void *, int64_t, int64_t, int64_t,
                       int64_t, MixedDtype, bool, cudaStream_t, int) {
    return cudaErrorNotSupported;
}
cudaError_t launch_c2r(const void *, void *, int64_t, int64_t, int64_t,
                       int64_t, MixedDtype, bool, cudaStream_t, int) {
    return cudaErrorNotSupported;
}
} // namespace converse2d::row_tma
#endif
