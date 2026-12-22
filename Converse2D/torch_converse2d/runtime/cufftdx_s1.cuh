#pragma once
// Clean, non-tricky cuFFTDx kernels shared by inference (s=1 fixed filter,
// s in {2, 3} alias-coupled column fusion) and half-spectrum training.
// Standard C++ CUDA + official cuFFTDx Block API only.
#include "../math/fp32_math.cuh"
#include "mixed_io.h"
#ifdef _MSC_VER
#include <iso646.h>
#endif
#include <cufftdx.hpp>
#ifdef _MSC_VER
// MSVC 14.44 rejects __is_base_of on an incomplete derived class when cuFFTDx
// 25.6.0's fft_block_execution::get_storage_size() queries
// check_and_get_fft_implementation_t<this_type> inside its own class body.
namespace commondx::detail {
template <class... Operators>
struct is_description_expression<cufftdx::detail::fft_block_execution<Operators...>>
    : COMMONDX_STL_NAMESPACE::true_type {};
template <class... Operators>
struct is_description_expression<cufftdx::detail::fft_thread_execution<Operators...>>
    : COMMONDX_STL_NAMESPACE::true_type {};
} // namespace commondx::detail
#endif
#include <atomic>
#include <cstdint>
#include <numeric>

namespace converse2d::dx {

using taps_detail::eval_taps;

// The function address is a template argument: kernels with the same C++
// signature must still have independent per-device state. Each entry point
// always requests the same bytes, so concurrent first uses set the same value.
template <auto Kernel>
inline cudaError_t configure_smem(unsigned smem, cudaStream_t stream, int dev = -1) {
    // Static shared memory also counts against the default launch limit.
    if (smem <= 44u * 1024u)
        return cudaSuccess;
    if (dev < 0) {
        if (const auto error = cudaGetDevice(&dev))
            return error;
    }
    static std::atomic<unsigned> configured[64]{};
    const bool cacheable = dev >= 0 && dev < 64;
    if (cacheable && configured[dev].load(std::memory_order_acquire) >= smem)
        return cudaSuccess;

    cudaStreamCaptureStatus capture;
    if (const auto error = cudaStreamIsCapturing(stream, &capture))
        return error;
    if (capture != cudaStreamCaptureStatusNone)
        return cudaErrorStreamCaptureUnsupported;
    const auto error = cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(smem));
    if (error == cudaSuccess && cacheable)
        configured[dev].store(smem, std::memory_order_release);
    return error;
}

template <auto Kernel>
inline auto configure_kernel(cudaError_t &error, unsigned smem, cudaStream_t stream, int dev) {
    error = configure_smem<Kernel>(smem, stream, dev);
    return Kernel;
}

template <auto Kernel>
inline KernelStageAttrs query_stage_attrs(int threads, unsigned dynamic_smem,
                                          int rows_or_cols = 0,
                                          bool uses_tma = false,
                                          bool can_pipe2 = false,
                                          bool force_pipe2 = false) {
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, Kernel) != cudaSuccess) {
        cudaGetLastError();
        return {};
    }
    return KernelStageAttrs{
        threads,
        attr.numRegs,
        static_cast<int>(attr.sharedSizeBytes),
        static_cast<int>(dynamic_smem),
        rows_or_cols,
        uses_tma,
        can_pipe2,
        force_pipe2,
    };
}

__host__ __device__ constexpr unsigned round16(unsigned n) { return (n + 15u) & ~15u; }
__host__ __device__ constexpr unsigned umax(unsigned a, unsigned b) { return a > b ? a : b; }

__host__ __device__ constexpr unsigned arch_optin_smem(unsigned sm_cc) {
    if (sm_cc == 700u)
        return 98304u;  // 96 KiB (Volta V100)
    if (sm_cc == 750u)
        return 65536u;  // 64 KiB (Turing T4)
    if (sm_cc == 800u || sm_cc == 870u)
        return 167936u; // 164 KiB
    if (sm_cc >= 900u && sm_cc < 1200u)
        return 232448u; // 227 KiB (Hopper / Blackwell DC)
    // Conservative 99 KiB fallback for sm_86/89/120 consumer & unknown future SMs.
    return 101376u;
}

__host__ __device__ constexpr unsigned arch_max_threads_per_sm(unsigned sm_cc) {
    if (sm_cc == 750u)
        return 1024u;   // Turing T4
    if (sm_cc == 700u || sm_cc == 800u || sm_cc == 870u ||
        (sm_cc >= 900u && sm_cc < 1200u))
        return 2048u;
    return 1536u;       // sm_86, sm_89, sm_120
}

// Limit the register target using whole warps across the 4 SM warp-scheduler
// sub-partitions (16,384 32-bit registers per sub-partition, allocated in
// 256-register units per warp). Two CTAs are enough to retain launch flexibility.
__host__ __device__ constexpr unsigned column_min_blocks(unsigned sm_cc, unsigned threads,
                                                         unsigned smem, unsigned regs_per_thread) {
    const unsigned warps = (threads + 31u) / 32u;
    const unsigned warps_per_subpart = (2u * warps + 3u) / 4u;
    const unsigned regs_per_warp = ((regs_per_thread + 7u) / 8u) * 256u;
    return arch_optin_smem(sm_cc) / smem >= 2u &&
           arch_max_threads_per_sm(sm_cc) / (warps * 32u) >= 2u &&
           warps_per_subpart * regs_per_warp <= 16384u ? 2u : 1u;
}

template <class T>
__device__ __forceinline__ T cmul(const T &a, const T &b) {
    return T{a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}

// Reconstruct full-height column twiddle from quarter-/half-wave SMEM table.
template <unsigned EPT, unsigned TURNS, unsigned TX>
__device__ __forceinline__ float2 sym_twid(const float2 *stwid, unsigned tx, unsigned i) {
    constexpr unsigned period = EPT / TURNS;
    const float2 tw = stwid[tx + (i % period) * TX];
    if constexpr (TURNS == 4u) {
        switch (i / period) {
        case 1u: return make_float2(tw.y, -tw.x);
        case 2u: return make_float2(-tw.x, -tw.y);
        case 3u: return make_float2(-tw.y, tw.x);
        }
    } else if constexpr (TURNS == 2u) {
        if (i >= period)
            return make_float2(-tw.x, -tw.y);
    }
    return tw;
}

// Factor heights whose cuFFTDx 25.6 layouts are missing or constrained.
// Both native Block FFTs use one lane per transform and the same physical
// block. Shared memory holds the factor permutation and intermediate results.
__host__ __device__ constexpr unsigned column_fft_factor(unsigned height) {
    switch (height) {
    case 30: return 5;
    case 48: return 6;
    case 66: return 6;
    case 72: return 9;
    case 130: return 10;
    case 132: return 11;
    case 150: return 6;
    case 258: return 6;
    case 260: return 13;
    case 264: return 11;
    case 300: return 12;
    case 516: return 12;
    case 520: return 13;
    case 768: return 24;
    case 1152: return 36;
    case 1536: return 32;
    default: return 0;
    }
}

template <unsigned H, unsigned EPT, unsigned F, unsigned ARCH, cufftdx::fft_direction Dir>
struct FactorizedColumnFFT {
    static constexpr unsigned A = column_fft_factor(H);
    static constexpr unsigned B = H / A;
    static_assert(A * B == H && H % EPT == 0 && (H / EPT) * F <= 1024);
    static constexpr bool coprime = std::gcd(A, B) == 1;
    static constexpr unsigned stride = H / EPT;
    static constexpr unsigned elements_per_thread = EPT, storage_size = EPT;
    static constexpr unsigned ffts_per_block = F;
    static constexpr unsigned lanes = stride * F;
    static constexpr dim3 block_dim{1, lanes};
    static constexpr unsigned pitch = F + 1;
    static constexpr unsigned shared_memory_size = H * pitch * 8u;
    static constexpr bool requires_workspace = false;
    using Common = decltype(cufftdx::Block() + cufftdx::Precision<float>() +
                            cufftdx::SM<ARCH>() + cufftdx::Type<cufftdx::fft_type::c2c>() +
                            cufftdx::Direction<Dir>() + cufftdx::FFTsPerBlock<lanes>());
    template <unsigned N>
    using Factor = decltype(Common() + cufftdx::Size<N>() + cufftdx::ElementsPerThread<N>());
    using First = Factor<A>;
    using Second = Factor<B>;
    using value_type = typename First::value_type;
    static_assert(First::block_dim.x == 1 && Second::block_dim.x == 1 &&
                  First::block_dim.y == lanes && Second::block_dim.y == lanes);
    static_assert(First::shared_memory_size == 0 && Second::shared_memory_size == 0);

    __device__ void execute(value_type *reg, void *smem) const {
        auto *tile = static_cast<value_type *>(smem);
        const unsigned tid = threadIdx.y, x = tid % stride, f = tid / stride;
        __syncthreads();
#pragma unroll
        for (unsigned i = 0; i < EPT; ++i)
            tile[(x + i * stride) * pitch + f] = reg[i];
        __syncthreads();

        // Cooley--Tukey uses n = b + B*a and a cross-factor twiddle.
        // Coprime factors use n = (A*b + B*a) mod H, which removes the twiddle;
        // since A*b < H, B*a < H, and col < pitch, (A*b + B*a)*pitch + col < 2*H*pitch
        // wraps with a single pitched subtract without integer division.
        for (unsigned first = tid; first < B * F; first += lanes) {
            const unsigned b = first / F, col = first % F;
            value_type data[First::storage_size];
            if constexpr (coprime) {
                constexpr unsigned HP = H * pitch;
                const unsigned base = (A * b) * pitch + col;
#pragma unroll
                for (unsigned a = 0; a < A; ++a) {
                    const unsigned delta = (B * a) * pitch;
                    const unsigned idx = base + delta;
                    data[a] = tile[(a == 0u || idx < HP) ? idx : (idx - HP)];
                }
                First().execute(data, smem);
#pragma unroll
                for (unsigned k = 0; k < A; ++k) {
                    const unsigned delta = (B * k) * pitch;
                    const unsigned idx = base + delta;
                    tile[(k == 0u || idx < HP) ? idx : (idx - HP)] = data[k];
                }
            } else {
#pragma unroll
                for (unsigned a = 0; a < A; ++a)
                    data[a] = tile[(b + B * a) * pitch + col];
                First().execute(data, smem);
#pragma unroll
                for (unsigned k = 0; k < A; ++k) {
                    // Keep the trigonometric argument in [-pi/4, pi/4].
                    constexpr int height = H;
                    const int phase = 4 * static_cast<int>(b * k);
                    const int quadrant = (phase + height / 2) / height;
                    const int reduced = phase - quadrant * height;
                    float sn, cs;
                    sincospif(static_cast<float>(reduced) / static_cast<float>(2 * height), &sn, &cs);
                    if (quadrant & 1) {
                        const float real = cs;
                        cs = -sn;
                        sn = real;
                    }
                    if (quadrant & 2) {
                        cs = -cs;
                        sn = -sn;
                    }
                    if constexpr (Dir == cufftdx::fft_direction::forward)
                        sn = -sn;
                    tile[(b + B * k) * pitch + col] = cmul(data[k], value_type{cs, sn});
                }
            }
        }
        __syncthreads();

        // Transform b at fixed k. In the coprime case the output coordinates
        // are u modulo A and B. Cooley--Tukey uses u = k + A*q.
        for (unsigned second = tid; second < A * F; second += lanes) {
            const unsigned k = second / F, col = second % F;
            value_type data[Second::storage_size];
            if constexpr (coprime) {
                constexpr unsigned HP = H * pitch;
                const unsigned base = (B * k) * pitch + col;
#pragma unroll
                for (unsigned b = 0; b < B; ++b) {
                    const unsigned delta = (A * b) * pitch;
                    const unsigned idx = base + delta;
                    data[b] = tile[(b == 0u || idx < HP) ? idx : (idx - HP)];
                }
                Second().execute(data, smem);
#pragma unroll
                for (unsigned q = 0; q < B; ++q) {
                    const unsigned delta = (A * q) * pitch;
                    const unsigned idx = base + delta;
                    tile[(q == 0u || idx < HP) ? idx : (idx - HP)] = data[q];
                }
            } else {
#pragma unroll
                for (unsigned b = 0; b < B; ++b)
                    data[b] = tile[(b + B * k) * pitch + col];
                Second().execute(data, smem);
#pragma unroll
                for (unsigned q = 0; q < B; ++q)
                    tile[(q + B * k) * pitch + col] = data[q];
            }
        }
        __syncthreads();
        if constexpr (coprime) {
            // Good--Thomas CRT identity: (A*(u % B) + B*(u % A)) % H == ((A + B)*u) % H.
            // Final readback has no subsequent FFT stage, so constant-offset single-wrap
            // maximizes load ILP without cross-stage CSE register pinning.
            constexpr unsigned HP = H * pitch;
            const unsigned base = (((A + B) * x) % H) * pitch + f;
#pragma unroll
            for (unsigned i = 0; i < EPT; ++i) {
                const unsigned delta = (((A + B) * (i * stride)) % H) * pitch;
                const unsigned idx = base + delta;
                reg[i] = tile[(i == 0u || idx < HP) ? idx : (idx - HP)];
            }
        } else if constexpr (stride % A == 0) {
            // Since x < stride and stride is a multiple of A, u = x + i * stride
            // has invariant u % A = x % A and linear u / A = x / A + i * (stride / A).
            // Hoisting base avoids CSE pinning EPT=24 separate SMEM indices across
            // both Stage-2 FFTs (eliminating Col1536 24 B stack spills on sm_75/80/89).
            const unsigned base = (x / A + B * (x % A)) * pitch + f;
            constexpr unsigned step = (stride / A) * pitch;
#pragma unroll
            for (unsigned i = 0; i < EPT; ++i)
                reg[i] = tile[base + i * step];
        } else {
#pragma unroll
            for (unsigned i = 0; i < EPT; ++i) {
                const unsigned u = x + i * stride;
                reg[i] = tile[(u / A + B * (u % A)) * pitch + f];
            }
        }
    }
};

template <unsigned H, unsigned EPT, unsigned F, unsigned ARCH, cufftdx::fft_direction Dir,
          bool FACTORIZED = (column_fft_factor(H) != 0)>
struct ColumnFFT {
    using type = decltype(cufftdx::Block() + cufftdx::Precision<float>() +
                          cufftdx::SM<ARCH>() + cufftdx::FFTsPerBlock<F>() +
                          cufftdx::Size<H>() + cufftdx::Type<cufftdx::fft_type::c2c>() +
                          cufftdx::Direction<Dir>() + cufftdx::ElementsPerThread<EPT>());
};
template <unsigned H, unsigned EPT, unsigned F, unsigned ARCH, cufftdx::fft_direction Dir>
struct ColumnFFT<H, EPT, F, ARCH, Dir, true> {
    using type = FactorizedColumnFFT<H, EPT, F, ARCH, Dir>;
};

template <class FFT>
__device__ __forceinline__ unsigned column_tid() {
    return threadIdx.x + threadIdx.y * FFT::block_dim.x;
}

// ---------------------------------------------------------------------------
// Generic loop single-pass SMEM fusion (e.g. 128x256): one block per plane.
template <unsigned H, unsigned W, unsigned EPT_C, unsigned EPT_R, unsigned FPB,
          unsigned ARCH>
struct Fused {
    static constexpr unsigned WH = W / 2 + 1;
    using Base = decltype(cufftdx::Block() + cufftdx::Precision<float>() +
                          cufftdx::SM<ARCH>() + cufftdx::FFTsPerBlock<FPB>());
    using RealOpt = cufftdx::RealFFTOptions<cufftdx::complex_layout::natural,
                                            cufftdx::real_mode::normal>;
    using RowF = decltype(Base() + cufftdx::Size<W>() +
                          cufftdx::Type<cufftdx::fft_type::r2c>() + RealOpt() +
                          cufftdx::ElementsPerThread<EPT_R>());
    using RowI = decltype(Base() + cufftdx::Size<W>() +
                          cufftdx::Type<cufftdx::fft_type::c2r>() + RealOpt() +
                          cufftdx::ElementsPerThread<EPT_R>());
    using ColF = decltype(Base() + cufftdx::Size<H>() +
                          cufftdx::Type<cufftdx::fft_type::c2c>() +
                          cufftdx::Direction<cufftdx::fft_direction::forward>() +
                          cufftdx::ElementsPerThread<EPT_C>());
    using ColI = decltype(Base() + cufftdx::Size<H>() +
                          cufftdx::Type<cufftdx::fft_type::c2c>() +
                          cufftdx::Direction<cufftdx::fft_direction::inverse>() +
                          cufftdx::ElementsPerThread<EPT_C>());
    using complex_type = typename ColF::value_type;
    static constexpr unsigned TX = ColF::block_dim.x;
    static_assert(RowF::block_dim.x == TX && RowI::block_dim.x == TX &&
                      ColI::block_dim.x == TX,
                  "row and column FFTs must share blockDim.x");
    static_assert(RowF::block_dim.y == FPB && ColF::block_dim.y == FPB,
                  "FFTsPerBlock must be blockDim.y");
    static_assert(!RowF::requires_workspace && !RowI::requires_workspace &&
                      !ColF::requires_workspace && !ColI::requires_workspace,
                  "Bluestein sizes are not supported here");
    static constexpr unsigned threads = TX * FPB;
    static constexpr unsigned storage =
        umax(umax(RowF::storage_size, RowI::storage_size),
             umax(ColF::storage_size, ColI::storage_size));
    static constexpr unsigned spectrum_bytes = round16(H * WH * 8u);
    static constexpr unsigned work_bytes =
        round16(umax(umax(RowF::shared_memory_size, RowI::shared_memory_size),
                     umax(ColF::shared_memory_size, ColI::shared_memory_size)));
    static constexpr unsigned smem_bytes = spectrum_bytes + work_bytes;
};

template <unsigned ARCH, class Result, class Visitor>
Result visit_fused_gen(int64_t h, int64_t w, Result fallback, Visitor visit) {
    if (h == 128 && w == 256)
        return visit(Fused<128, 256, 8, 16, 16, ARCH>{});
    if (h == 256 && w == 128)
        return visit(Fused<256, 128, 16, 8, 16, ARCH>{});
    if (h == 192 && w == 192)
        return visit(Fused<192, 192, 12, 12, 8, ARCH>{});
    if (h == 196 && w == 196)
        return visit(Fused<196, 196, 14, 14, 8, ARCH>{});
    if (h == 200 && w == 200)
        return visit(Fused<200, 200, 10, 10, 8, ARCH>{});
    return fallback;
}

struct FusedTaps {
    const float2 *tab = nullptr, *twid = nullptr;
    const float *lamv = nullptr;
    const float2 *fb_exact = nullptr;
    const int *needs_df64 = nullptr;
    unsigned kc = 0;
    float inv_hw = 0.f;
};

__device__ __forceinline__ const float2 *resolve_s1_fb_col(
    const float2 *fb_exact, const int *needs_df64, unsigned plane,
    unsigned channels, unsigned kc, bool batch_kernels,
    unsigned H, unsigned WH, unsigned v) {
    if (!fb_exact || (needs_df64 && __ldg(needs_df64) == 0))
        return nullptr;
    const size_t kb_idx = batch_kernels ? static_cast<size_t>(plane / channels) : size_t{0};
    const size_t kc_idx = (kc <= 1u) ? size_t{0} : static_cast<size_t>(plane % channels);
    const size_t fb_plane = kb_idx * (kc ? kc : 1u) + kc_idx;
    return fb_exact + (fb_plane * WH + v) * H;
}

// 90-degree quadrant and 180-degree half-turn symmetry of twid[u] = exp(-2pi i u / H).
template <unsigned H, unsigned EPT, unsigned STRIDE, int KH, class C>
__device__ __forceinline__ void apply_taps_column(
    C *reg, const float2 *ctab, const float2 *__restrict__ twid,
    float lam, float inv_hw, unsigned tx = threadIdx.x,
    const float2 *__restrict__ fb_col = nullptr, [[maybe_unused]] unsigned fb_stride = 1) {
    static_assert(EPT * STRIDE == H, "twiddle symmetry requires EPT * STRIDE == H");
    if (__builtin_expect(fb_col != nullptr, 0)) {
#pragma unroll
        for (unsigned i = 0; i < EPT; ++i) {
            const float2 fb = __ldg(&fb_col[tx + i * STRIDE]);
            const float power = fmaf(fb.x, fb.x, fb.y * fb.y);
            const float inv_den = __fdiv_rn(1.0f, power + lam);
            const float gr = fmaf(fb.x - power, inv_den, 1.0f) * inv_hw;
            const float gi = (-fb.y * inv_den) * inv_hw;
            reg[i] = cmul(reg[i], C{gr, gi});
        }
        return;
    }
    float2 ctab_local[KH];
#pragma unroll
    for (int k = 0; k < KH; ++k)
        ctab_local[k] = ctab[k];
    auto apply_fb = [&](unsigned idx, float2 fb) {
        const float power = fmaf(fb.x, fb.x, fb.y * fb.y);
        const float inv_den = __fdiv_rn(1.0f, power + lam);
        const float gr = fmaf(fb.x - power, inv_den, 1.0f) * inv_hw;
        const float gi = (-fb.y * inv_den) * inv_hw;
        reg[idx] = cmul(reg[idx], C{gr, gi});
    };
    if constexpr (EPT % 4 == 0 && H % 4 == 0 && KH >= 5) {
        constexpr unsigned Q = EPT / 4;
#pragma unroll
        for (unsigned i = 0; i < Q; ++i) {
            float2 fb0, fb1, fb2, fb3;
            taps_detail::eval_taps_quad<KH>(
                ctab_local, __ldg(&twid[tx + i * STRIDE]), fb0, fb1, fb2, fb3);
            apply_fb(i, fb0);
            apply_fb(i + Q, fb1);
            apply_fb(i + 2 * Q, fb2);
            apply_fb(i + 3 * Q, fb3);
        }
    } else if constexpr (EPT % 4 == 0 && H % 4 == 0) {
        constexpr unsigned Q = EPT / 4;
#pragma unroll
        for (unsigned i = 0; i < Q; ++i) {
            const float2 t0 = __ldg(&twid[tx + i * STRIDE]);
            apply_fb(i, eval_taps<KH>(ctab_local, t0));
            apply_fb(i + Q, eval_taps<KH>(ctab_local, make_float2(t0.y, -t0.x)));
            apply_fb(i + 2 * Q, eval_taps<KH>(ctab_local, make_float2(-t0.x, -t0.y)));
            apply_fb(i + 3 * Q, eval_taps<KH>(ctab_local, make_float2(-t0.y, t0.x)));
        }
    } else if constexpr (EPT % 2 == 0 && H % 2 == 0) {
        constexpr unsigned Q = EPT / 2;
#pragma unroll
        for (unsigned i = 0; i < Q; ++i) {
            const float2 t0 = __ldg(&twid[tx + i * STRIDE]);
            apply_fb(i, eval_taps<KH>(ctab_local, t0));
            apply_fb(i + Q, eval_taps<KH>(ctab_local, make_float2(-t0.x, -t0.y)));
        }
    } else {
        for (unsigned i = 0; i < EPT; ++i)
            apply_fb(i, eval_taps<KH>(ctab_local, __ldg(&twid[tx + i * STRIDE])));
    }
}

template <class P, bool BATCH_KERNELS, bool TAPS = false, int KH = 3>
__global__ void __launch_bounds__(P::threads, 1)
    fused_filter(const float *__restrict__ x, const float2 *__restrict__ gt,
                 float *__restrict__ out, unsigned channels,
                 const FusedTaps tp = {}) {
    using RowF = typename P::RowF;
    using RowI = typename P::RowI;
    using ColF = typename P::ColF;
    using ColI = typename P::ColI;
    using C = typename P::complex_type;
    constexpr unsigned H = cufftdx::size_of<ColF>::value;
    constexpr unsigned W = cufftdx::size_of<RowF>::value;
    constexpr unsigned WH = P::WH;
    constexpr unsigned FPB = ColF::ffts_per_block;
    extern __shared__ __align__(16) unsigned char smem[];
    C *spectrum = reinterpret_cast<C *>(smem);
    void *work = smem + P::spectrum_bytes;
    const unsigned plane = blockIdx.x;
    const unsigned chan = plane % channels;
    const unsigned gplane = BATCH_KERNELS ? plane : chan;
    const float *xp = x + static_cast<size_t>(plane) * H * W;
    float *op = out + static_cast<size_t>(plane) * H * W;
    C reg[P::storage];

    // 1. Row R2C: x rows -> spectrum rows.
    for (unsigned u0 = 0; u0 < H; u0 += FPB) {
        const unsigned u = u0 + threadIdx.y;
        const bool active = u < H;
        auto *in = reinterpret_cast<typename RowF::input_type *>(reg);
        for (unsigned i = 0; i < RowF::input_ept; ++i) {
            const unsigned w = threadIdx.x + i * RowF::stride;
            if (w < RowF::input_length)
                in[i] = active ? xp[u * W + w] : 0.f;
        }
        RowF().execute(reg, work);
        __syncthreads();
        const auto *res = reinterpret_cast<const typename RowF::output_type *>(reg);
        for (unsigned i = 0; i < RowF::output_ept; ++i) {
            const unsigned k = threadIdx.x + i * RowF::stride;
            if (active && k < RowF::output_length)
                spectrum[u * WH + k] = res[i];
        }
    }
    __syncthreads();

    // 2. Column C2C forward, * G (from taps or G^T), inverse.
    for (unsigned v0 = 0; v0 < WH; v0 += FPB) {
        const unsigned v = v0 + threadIdx.y;
        const bool active = v < WH;
        for (unsigned i = 0; i < ColF::elements_per_thread; ++i) {
            const unsigned u = threadIdx.x + i * ColF::stride;
            reg[i] = active ? spectrum[u * WH + v] : C{0.f, 0.f};
        }
        ColF().execute(reg, work);
        __syncthreads();
        if (active) {
            if constexpr (TAPS) {
                const size_t col = static_cast<size_t>(gplane) * WH + v;
                const float2 *fb_col = resolve_s1_fb_col(
                    tp.fb_exact, tp.needs_df64, plane, channels, tp.kc, BATCH_KERNELS, H, WH, v);
                apply_taps_column<H, ColF::elements_per_thread, ColF::stride, KH>(
                    reg, tp.tab + col * KH, tp.twid, __ldg(tp.lamv + chan), tp.inv_hw,
                    threadIdx.x, fb_col, WH);
            } else {
                const C *g = reinterpret_cast<const C *>(gt) +
                             (static_cast<size_t>(gplane) * WH + v) * H;
                for (unsigned i = 0; i < ColF::elements_per_thread; ++i)
                    reg[i] = cmul(reg[i], g[threadIdx.x + i * ColF::stride]);
            }
        }
        ColI().execute(reg, work);
        __syncthreads();
        if (active)
            for (unsigned i = 0; i < ColI::elements_per_thread; ++i)
                spectrum[(threadIdx.x + i * ColI::stride) * WH + v] = reg[i];
    }
    __syncthreads();

    // 3. Row C2R: spectrum rows -> output rows.
    for (unsigned u0 = 0; u0 < H; u0 += FPB) {
        const unsigned u = u0 + threadIdx.y;
        const bool active = u < H;
        for (unsigned i = 0; i < RowI::input_ept; ++i) {
            const unsigned k = threadIdx.x + i * RowI::stride;
            if (k < RowI::input_length)
                reg[i] = active ? spectrum[u * WH + k] : C{0.f, 0.f};
        }
        RowI().execute(reg, work);
        __syncthreads();
        const auto *res = reinterpret_cast<const typename RowI::output_type *>(reg);
        for (unsigned i = 0; i < RowI::output_ept; ++i) {
            const unsigned w = threadIdx.x + i * RowI::stride;
            if (active && w < RowI::output_length)
                op[u * W + w] = res[i];
        }
    }
}

// ---------------------------------------------------------------------------
// Single-pass packed-row-pair SMEM fusion descriptors (used by ZSplit inference
// and ZSplitS1Train).
template <unsigned H, unsigned W, unsigned EPT_C, unsigned EPT_R, unsigned FPB,
          unsigned ARCH>
struct FusedPairs {
    static constexpr unsigned WH = W / 2 + 1, PAIRS = H / 2;
    static_assert(H % 2 == 0 && W % 2 == 0 && (H * W) % 4 == 0, "even planes only");
    static_assert(FPB >= PAIRS && FPB >= WH, "one pass per phase");
    using Base = decltype(cufftdx::Block() + cufftdx::Precision<float>() +
                          cufftdx::SM<ARCH>() + cufftdx::FFTsPerBlock<FPB>() +
                          cufftdx::Type<cufftdx::fft_type::c2c>());
    using RowF = decltype(Base() + cufftdx::Size<W>() +
                          cufftdx::Direction<cufftdx::fft_direction::forward>() +
                          cufftdx::ElementsPerThread<EPT_R>());
    using RowI = decltype(Base() + cufftdx::Size<W>() +
                          cufftdx::Direction<cufftdx::fft_direction::inverse>() +
                          cufftdx::ElementsPerThread<EPT_R>());
    using ColF = decltype(Base() + cufftdx::Size<H>() +
                          cufftdx::Direction<cufftdx::fft_direction::forward>() +
                          cufftdx::ElementsPerThread<EPT_C>());
    using ColI = decltype(Base() + cufftdx::Size<H>() +
                          cufftdx::Direction<cufftdx::fft_direction::inverse>() +
                          cufftdx::ElementsPerThread<EPT_C>());
    using complex_type = typename ColF::value_type;
    static constexpr unsigned TX = ColF::block_dim.x;
    static_assert(RowF::block_dim.x == TX && RowI::block_dim.x == TX &&
                      ColI::block_dim.x == TX,
                  "row and column FFTs must share blockDim.x");
    static_assert(!RowF::requires_workspace && !ColF::requires_workspace,
                  "Bluestein sizes are not supported here");
    static constexpr unsigned threads = TX * FPB;
    static constexpr unsigned KEPT = (WH + TX - 1) / TX;
    static constexpr unsigned storage =
        umax(umax(RowF::storage_size, RowI::storage_size),
             umax(ColF::storage_size, ColI::storage_size));
    static constexpr unsigned spectrum_bytes = round16(H * WH * 8u);
    static constexpr unsigned work_bytes =
        round16(umax(umax(RowF::shared_memory_size, RowI::shared_memory_size),
                     umax(ColF::shared_memory_size, ColI::shared_memory_size)));
    static constexpr unsigned smem_bytes = spectrum_bytes + work_bytes;
};

// ---------------------------------------------------------------------------
// Three-pass s=1 column filter (used by fixed_filter_column.cu and ColumnS1Train).
template <unsigned H, unsigned EPT, unsigned F, unsigned ARCH,
          bool PREFETCH_G = false, bool VEC_IO = false>
struct Column {
    static constexpr bool PREFETCH = PREFETCH_G, VEC = VEC_IO;
    static_assert(!VEC_IO || (F % 2 == 0 && 8 % F == 0), "VEC needs F in {2, 4, 8}");
    using ColF = typename ColumnFFT<H, EPT, F, ARCH, cufftdx::fft_direction::forward>::type;
    using ColI = typename ColumnFFT<H, EPT, F, ARCH, cufftdx::fft_direction::inverse>::type;
    using complex_type = typename ColF::value_type;
    static constexpr unsigned height = H;
    static constexpr unsigned TX = ColF::stride;
    static constexpr dim3 block_dim = ColF::block_dim;
    static_assert(ColI::stride == TX && block_dim.x * block_dim.y == TX * F,
                  "unexpected block shape");
    static_assert(!ColF::requires_workspace, "Bluestein sizes are not supported");
    static constexpr unsigned threads = TX * F;
    static constexpr unsigned PADF = F + 1; // conflict-free column reads
    static constexpr unsigned tile_bytes = round16(H * PADF * 8u);
    static constexpr unsigned work_bytes =
        round16(umax(ColF::shared_memory_size, ColI::shared_memory_size));
    static constexpr unsigned smem_bytes = umax(tile_bytes, work_bytes);
    static constexpr unsigned taps_smem_bytes = smem_bytes + round16(F * 7u * 8u);
    static constexpr unsigned storage = umax(ColF::storage_size, ColI::storage_size);
    __host__ __device__ static constexpr unsigned min_blocks_for(unsigned sm_cc) {
        return column_min_blocks(sm_cc, threads, taps_smem_bytes, 48u + 4u * storage);
    }
    static constexpr unsigned MINB = min_blocks_for(ARCH);
};

template <class P, bool BATCH_KERNELS, bool CM = false>
__global__ void __launch_bounds__(P::threads)
    column_filter(float2 *__restrict__ z, const float2 *__restrict__ gt,
                  unsigned pitch, unsigned half, unsigned channels,
                  unsigned plane_offset, unsigned batches) {
    using ColF = typename P::ColF;
    using ColI = typename P::ColI;
    using C = typename P::complex_type;
    constexpr unsigned H = P::height;
    constexpr unsigned F = ColF::ffts_per_block;
    constexpr unsigned PADF = P::PADF;
    extern __shared__ __align__(16) unsigned char smem[];
    C *tile = reinterpret_cast<C *>(smem);
    unsigned plane = blockIdx.y;
    if constexpr (CM) {
        const unsigned c = blockIdx.y / batches;
        plane = (blockIdx.y - c * batches) * channels + c;
    }
    const unsigned gplane =
        BATCH_KERNELS ? plane + plane_offset : (plane + plane_offset) % channels;
    const unsigned v0 = blockIdx.x * F;
    C *zp = reinterpret_cast<C *>(z) + static_cast<size_t>(plane) * H * pitch;
    const unsigned tid = column_tid<ColF>();
    const unsigned tx = tid % P::TX, f_lane = tid / P::TX;
    const unsigned v = v0 + f_lane;
    const bool active = v < half;
    const C *g = reinterpret_cast<const C *>(gt) +
                 (static_cast<size_t>(gplane) * half + (active ? v : 0)) * H;
    constexpr unsigned EPT = ColF::elements_per_thread;
    [[maybe_unused]] C gv[P::PREFETCH ? EPT : 1];
    if constexpr (P::PREFETCH) {
        for (unsigned i = 0; i < EPT; ++i)
            gv[i] = active ? g[tx + i * ColF::stride] : C{0.f, 0.f};
    }

    if constexpr (P::VEC) {
        for (unsigned e = tid; e < H * F / 2; e += P::threads) {
            const unsigned u = e / (F / 2), f = 2 * (e % (F / 2));
            if (v0 + f < half) {
                const float4 pair = *reinterpret_cast<const float4 *>(
                    zp + static_cast<size_t>(u) * pitch + v0 + f);
                tile[u * PADF + f] = C{pair.x, pair.y};
                tile[u * PADF + f + 1] = C{pair.z, pair.w};
            }
        }
    } else {
        for (unsigned e = tid; e < H * F; e += P::threads) {
            const unsigned u = e / F, f = e % F;
            if (v0 + f < half)
                tile[u * PADF + f] = zp[static_cast<size_t>(u) * pitch + v0 + f];
        }
    }
    __syncthreads();
    C reg[P::storage];
    for (unsigned i = 0; i < EPT; ++i)
        reg[i] = active ? tile[(tx + i * ColF::stride) * PADF + f_lane]
                        : C{0.f, 0.f};
    __syncthreads();
    ColF().execute(reg, smem);
    if (active) {
        for (unsigned i = 0; i < EPT; ++i) {
            if constexpr (P::PREFETCH)
                reg[i] = cmul(reg[i], gv[i]);
            else
                reg[i] = cmul(reg[i], g[tx + i * ColF::stride]);
        }
    }
    ColI().execute(reg, smem);
    __syncthreads();
    for (unsigned i = 0; i < ColI::elements_per_thread; ++i)
        tile[(tx + i * ColI::stride) * PADF + f_lane] = reg[i];
    __syncthreads();
    if constexpr (P::VEC) {
        for (unsigned e = tid; e < H * F / 2; e += P::threads) {
            const unsigned u = e / (F / 2), f = 2 * (e % (F / 2));
            if (v0 + f < half) {
                const C a = tile[u * PADF + f], b = tile[u * PADF + f + 1];
                *reinterpret_cast<float4 *>(zp + static_cast<size_t>(u) * pitch + v0 + f) =
                    make_float4(a.x, a.y, b.x, b.y);
            }
        }
    } else {
        for (unsigned e = tid; e < H * F; e += P::threads) {
            const unsigned u = e / F, f = e % F;
            if (v0 + f < half)
                zp[static_cast<size_t>(u) * pitch + v0 + f] = tile[u * PADF + f];
        }
    }
}

struct PipeArgs {
    float2 *z;
    const float2 *gt;
    const float2 *tab;
    const float2 *twid;
    const float *lamv;
    const float2 *fb_exact = nullptr;
    const int *needs_df64 = nullptr;
    unsigned kc = 0;
    unsigned pitch, half, batches, channels, groups, items;
    unsigned plane_offset = 0;
    float lam, inv_hw;
    bool batch_kernels;
};

// Three-pass column pass with G formed from separable taps (kh in {3, 5, 7},
// arbitrary kw) + SMEM tap preload + float4 vector I/O + 90/180-deg twid symmetry.
template <class P, int KH = 3>
#ifdef __CUDA_ARCH__
__global__ void __launch_bounds__(P::threads, P::min_blocks_for(__CUDA_ARCH__))
#else
__global__ void __launch_bounds__(P::threads, P::MINB)
#endif
    column_taps(const PipeArgs a) {
    using ColF = typename P::ColF;
    using ColI = typename P::ColI;
    using C = typename P::complex_type;
    constexpr unsigned H = P::height;
    constexpr unsigned F = ColF::ffts_per_block;
    constexpr unsigned PADF = P::PADF;
    constexpr unsigned EPT = ColF::elements_per_thread;
    extern __shared__ __align__(16) unsigned char smem[];
    C *tile = reinterpret_cast<C *>(smem);
    float2 *stab = reinterpret_cast<float2 *>(smem + P::smem_bytes);
    const unsigned plane = blockIdx.y, v0 = blockIdx.x * F;
    const unsigned gplane = a.batch_kernels
                                ? (plane + a.plane_offset)
                                : (plane + a.plane_offset) % a.channels;
    C *zp = reinterpret_cast<C *>(a.z) + static_cast<size_t>(plane) * H * a.pitch;
    const unsigned tid = column_tid<ColF>();
    const unsigned tx = tid % P::TX, f_lane = tid / P::TX;
    const unsigned v = v0 + f_lane;
    const bool active = v < a.half;
    const bool full_group = (v0 + F <= a.half);
    constexpr unsigned F2 = F / 2;
    const bool vector_io = F % 2 == 0 && full_group &&
                           (reinterpret_cast<uintptr_t>(zp) & 15u) == 0u;
    const unsigned valid_f = full_group ? F : (v0 < a.half ? a.half - v0 : 0u);
    const float2 *gtab = a.tab + (static_cast<size_t>(gplane) * a.half + v0) * KH;
    for (unsigned e = tid; e < valid_f * KH; e += P::threads)
        stab[e] = __ldg(gtab + e);
    if (vector_io) {
#pragma unroll
        for (unsigned e = tid; e < H * F2; e += P::threads) {
            const unsigned u = e / F2, f = 2 * (e % F2);
            const float4 pair = *reinterpret_cast<const float4 *>(
                zp + static_cast<size_t>(u) * a.pitch + v0 + f);
            tile[u * PADF + f] = C{pair.x, pair.y};
            tile[u * PADF + f + 1] = C{pair.z, pair.w};
        }
    } else {
        for (unsigned e = tid; e < H * F; e += P::threads) {
            const unsigned u = e / F, f = e % F;
            if (f < valid_f)
                tile[u * PADF + f] = zp[static_cast<size_t>(u) * a.pitch + v0 + f];
        }
    }
    __syncthreads();
    C reg[P::storage];
    for (unsigned i = 0; i < EPT; ++i)
        reg[i] = active ? tile[(tx + i * ColF::stride) * PADF + f_lane]
                        : C{0.f, 0.f};
    __syncthreads();
    ColF().execute(reg, smem);
    if (active) {
        const unsigned global_plane = plane + a.plane_offset;
        const float lam = a.lamv ? __ldg(a.lamv + (global_plane % a.channels)) : a.lam;
        const float2 *fb_col = resolve_s1_fb_col(
            a.fb_exact, a.needs_df64, global_plane, a.channels, a.kc,
            a.batch_kernels, H, a.half, v);
        apply_taps_column<H, EPT, ColF::stride, KH>(
            reg, stab + f_lane * KH, a.twid, lam, a.inv_hw, tx, fb_col, a.half);
    }
    ColI().execute(reg, smem);
    __syncthreads();
    for (unsigned i = 0; i < EPT; ++i)
        tile[(tx + i * ColI::stride) * PADF + f_lane] = reg[i];
    __syncthreads();
    if (vector_io) {
#pragma unroll
        for (unsigned e = tid; e < H * F2; e += P::threads) {
            const unsigned u = e / F2, f = 2 * (e % F2);
            const C first = tile[u * PADF + f], second = tile[u * PADF + f + 1];
            *reinterpret_cast<float4 *>(zp + static_cast<size_t>(u) * a.pitch + v0 + f) =
                make_float4(first.x, first.y, second.x, second.y);
        }
    } else {
        for (unsigned e = tid; e < H * F; e += P::threads) {
            const unsigned u = e / F, f = e % F;
            if (f < valid_f)
                zp[static_cast<size_t>(u) * a.pitch + v0 + f] = tile[u * PADF + f];
        }
    }
}

} // namespace converse2d::dx
