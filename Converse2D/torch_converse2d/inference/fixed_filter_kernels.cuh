#pragma once
// Clean, non-tricky cuFFTDx kernels for Converse2D inference (s=1 fixed filter
// and s in {2, 3} alias-coupled three-pass fusion), using standard cuFFTDx
// default XY transposition (no undocumented X-only macros, no PTX spinlocks).
//
// cuFFTDx description types appear only inside device code: MSVC cannot
// instantiate them in host code. Launch shapes are therefore plain integers,
// tied to cuFFTDx by static_asserts that the device pass evaluates.
#include <iso646.h> // MSVC: cuFFTDx spells `not`
#include <cufftdx.hpp>

#include <array>
#include <mutex>
#include <unordered_map>

namespace converse2d::fixed_filter {
__host__ __device__ constexpr unsigned round16(unsigned n) { return (n + 15u) & ~15u; }
__host__ __device__ constexpr unsigned umax(unsigned a, unsigned b) { return a > b ? a : b; }

// Architecture hardware limits used by per-SM __launch_bounds__ on packed
// single-pass kernels so multi-arch fatbinaries remain valid on sm_75..sm_121.
__host__ __device__ constexpr unsigned arch_optin_smem(unsigned sm_cc) {
    if (sm_cc == 700u)
        return 98304u;
    if (sm_cc == 750u)
        return 65536u;
    if (sm_cc == 800u || sm_cc == 870u)
        return 167936u;
    if (sm_cc >= 900u && sm_cc < 1200u)
        return 232448u;
    return 101376u; // sm_86, sm_89, sm_120, sm_121
}

__host__ __device__ constexpr unsigned arch_max_threads_per_sm(unsigned sm_cc) {
    if (sm_cc == 750u)
        return 1024u;
    if (sm_cc == 700u || sm_cc == 800u || sm_cc == 870u ||
        (sm_cc >= 900u && sm_cc < 1200u))
        return 2048u;
    return 1536u; // sm_86, sm_89, sm_120, sm_121
}

// Configure extended dynamic shared memory once per (kernel, device). The
// 44 KiB fast-return threshold leaves headroom for static SMEM (e.g. sm_120's
// 1 KiB cuFFTDx scratch) so kernels in the 44..48 KiB range still opt in.
inline cudaError_t configure_smem_ptr(const void *fn, unsigned smem) {
    constexpr unsigned kOptinThreshold = 44u * 1024u;
    if (smem <= kOptinThreshold)
        return cudaSuccess;
    int dev = 0;
    if (const cudaError_t err = cudaGetDevice(&dev))
        return err;
    static std::mutex mu;
    static std::unordered_map<const void *, std::array<unsigned, 64>> configured;
    if (dev >= 0 && dev < 64) {
        std::lock_guard<std::mutex> lock(mu);
        auto &slots = configured[fn];
        if (slots[dev] >= smem)
            return cudaSuccess;
        const cudaError_t err = cudaFuncSetAttribute(
            fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem));
        if (err == cudaSuccess)
            slots[dev] = smem;
        return err;
    }
    return cudaFuncSetAttribute(
        fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem));
}

template <class T>
__device__ __forceinline__ T cmul(const T &a, const T &b) {
    return T{a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}

template <unsigned N, unsigned EPT, unsigned FPB, unsigned ARCH> struct Transforms {
    using Base = decltype(cufftdx::Block() + cufftdx::Precision<float>() +
                          cufftdx::SM<ARCH>() + cufftdx::FFTsPerBlock<FPB>() +
                          cufftdx::Type<cufftdx::fft_type::c2c>() +
                          cufftdx::Size<N>() + cufftdx::ElementsPerThread<EPT>());
    using Forward = decltype(Base() + cufftdx::Direction<cufftdx::fft_direction::forward>());
    using Inverse = decltype(Base() + cufftdx::Direction<cufftdx::fft_direction::inverse>());
};

// Separable tap evaluation for odd kh in {3, 5, 7} and arbitrary kw:
//   H(u, v) = S_c(v) + sum_{k=1..c} (cos(k theta_u) A_k(v) - sin(k theta_u) D_k(v))
// with exact harmonic twiddles t_k = twid[(k * u) % H] = (cos(k theta_u), -sin(k theta_u))
// rounded once from two-component FP32 (zero Chebyshev recurrence drift).
struct FusedTaps {
    const float2 *tab = nullptr;
    const float2 *twid = nullptr;
    const float *lamv = nullptr;
    float inv_hw = 0.f;
};

template <int KH>
__device__ __forceinline__ float2 eval_taps(const float2 *ctab, float2 t1,
                                            float2 t2 = make_float2(0.f, 0.f),
                                            float2 t3 = make_float2(0.f, 0.f)) {
    float fr = ctab[0].x, fi = ctab[0].y;
    if constexpr (KH >= 3) {
        const float2 a1 = ctab[1], d1 = ctab[2];
        fr = fmaf(t1.y, d1.x, fmaf(t1.x, a1.x, fr));
        fi = fmaf(t1.y, d1.y, fmaf(t1.x, a1.y, fi));
    }
    if constexpr (KH >= 5) {
        const float2 a2 = ctab[3], d2 = ctab[4];
        fr = fmaf(t2.y, d2.x, fmaf(t2.x, a2.x, fr));
        fi = fmaf(t2.y, d2.y, fmaf(t2.x, a2.y, fi));
        if constexpr (KH >= 7) {
            const float2 a3 = ctab[5], d3 = ctab[6];
            fr = fmaf(t3.y, d3.x, fmaf(t3.x, a3.x, fr));
            fi = fmaf(t3.y, d3.y, fmaf(t3.x, a3.y, fi));
        }
    }
    return make_float2(fr, fi);
}

// Exact 90-degree quadrant rotation symmetry of twid[u] = exp(-2 pi i u / H):
// when EPT % 4 == 0 and H % 4 == 0, advancing u by H/4 multiplies harmonic k
// by (-i)^k (k=1: -i, k=2: -1, k=3: +i), pure sign flip + swap with zero
// rounding error and 4x fewer twid reads. Uses the cancellation-free form
// G = (1 + (Re FB - |FB|^2 - i Im FB) / (|FB|^2 + lam)) / (H W).
template <unsigned H, unsigned EPT, unsigned STRIDE, int KH, class C>
__device__ __forceinline__ void apply_taps_column(C *reg,
                                                  const float2 *__restrict__ ctab,
                                                  const float2 *__restrict__ twid,
                                                  float lam, float inv_hw) {
    static_assert(EPT * STRIDE == H, "twiddle symmetry requires EPT * STRIDE == H");
    auto apply_one = [&](unsigned idx, float2 t1, float2 t2, float2 t3) {
        const float2 fb = eval_taps<KH>(ctab, t1, t2, t3);
        const float p = fmaf(fb.x, fb.x, fb.y * fb.y);
        const float den = p + lam;
        const float gr = (1.0f + (fb.x - p) / den) * inv_hw;
        const float gi = (-fb.y / den) * inv_hw;
        reg[idx] = cmul(reg[idx], C{gr, gi});
    };
    if constexpr (EPT % 4 == 0 && H % 4 == 0) {
        constexpr unsigned Q = EPT / 4;
#pragma unroll
        for (unsigned i = 0; i < Q; ++i) {
            const unsigned u = threadIdx.x + i * STRIDE;
            const float2 t1 = twid[u];
            float2 t2 = make_float2(0.f, 0.f), t3 = make_float2(0.f, 0.f);
            if constexpr (KH >= 5) {
                unsigned u2 = u + u;
                if (u2 >= H) u2 -= H;
                t2 = twid[u2];
                if constexpr (KH >= 7) {
                    unsigned u3 = u2 + u;
                    if (u3 >= H) u3 -= H;
                    t3 = twid[u3];
                }
            }
            apply_one(i, t1, t2, t3);
            apply_one(i + Q, make_float2(t1.y, -t1.x),
                      make_float2(-t2.x, -t2.y), make_float2(-t3.y, t3.x));
            apply_one(i + 2 * Q, make_float2(-t1.x, -t1.y),
                      t2, make_float2(-t3.x, -t3.y));
            apply_one(i + 3 * Q, make_float2(-t1.y, t1.x),
                      make_float2(-t2.x, -t2.y), make_float2(t3.y, -t3.x));
        }
    } else {
        for (unsigned i = 0; i < EPT; ++i) {
            const unsigned u = threadIdx.x + i * STRIDE;
            const float2 t1 = twid[u];
            float2 t2 = make_float2(0.f, 0.f), t3 = make_float2(0.f, 0.f);
            if constexpr (KH >= 5) {
                unsigned u2 = u + u;
                if (u2 >= H) u2 -= H;
                t2 = twid[u2];
                if constexpr (KH >= 7) {
                    unsigned u3 = u2 + u;
                    if (u3 >= H) u3 -= H;
                    t3 = twid[u3];
                }
            }
            apply_one(i, t1, t2, t3);
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Clean single-pass packed-row-pair SMEM fusion (N in {36, 64, 100}) with
//    Hermitian split fused into the column load, aliased workspace, padded row
//    pitch PS = N/2 + 3, and default cuFFTDx XY transposition.
template <unsigned N, unsigned EPT, unsigned FPB, unsigned PS>
struct FusedZSplitShape {
    static_assert(N % 2 == 0 && N % 4 == 0 && N % EPT == 0, "even N divisible by EPT");
    static constexpr unsigned WH = N / 2 + 1, PAIRS = N / 2, TX = N / EPT;
    static_assert(TX % 2 == 0, "row parity must be threadIdx.x parity");
    static_assert(FPB >= PAIRS && FPB >= WH, "one pass per phase");
    static_assert(PS >= WH && 2 * PS >= N, "Z rows must fit two pitches");
    static constexpr unsigned threads = TX * FPB;
    // XY transposition workspace is at most 8 bytes per element * FPB;
    // aliased with the N * PS complex spectrum buffer (which exceeds it).
    static constexpr unsigned smem_bytes =
        round16(umax(umax(N * PS * 8u, N * N * 4u), 8u * N * FPB));
    __host__ __device__ static constexpr unsigned min_blocks_for(unsigned sm_cc) {
        const unsigned fit_smem = arch_optin_smem(sm_cc) / smem_bytes;
        const unsigned fit_thr = arch_max_threads_per_sm(sm_cc) / threads;
        const unsigned est_regs = 36u + 2u * EPT;
        const unsigned fit_reg = 65536u / (threads * est_regs);
        const unsigned fit_st = fit_smem < fit_thr ? fit_smem : fit_thr;
        const unsigned fit = fit_st < fit_reg ? fit_st : fit_reg;
        const unsigned capped = fit < 3u ? fit : 3u;
        return capped > 0u ? capped : 1u;
    }
};

template <unsigned N, unsigned EPT, unsigned FPB, unsigned PS,
          unsigned ARCH, bool BATCH_KERNELS, bool TAPS, int KH = 3>
#ifdef __CUDA_ARCH__
__global__ void __launch_bounds__(
    N / EPT * FPB, FusedZSplitShape<N, EPT, FPB, PS>::min_blocks_for(__CUDA_ARCH__))
#else
__global__ void __launch_bounds__(
    N / EPT * FPB, FusedZSplitShape<N, EPT, FPB, PS>::min_blocks_for(ARCH))
#endif
    fused_pairs_zsplit(const float *__restrict__ x, const float2 *__restrict__ gt,
                       float *__restrict__ out, unsigned channels,
                       const FusedTaps tp) {
    using S = FusedZSplitShape<N, EPT, FPB, PS>;
    using Forward = typename Transforms<N, EPT, FPB, ARCH>::Forward;
    using Inverse = typename Transforms<N, EPT, FPB, ARCH>::Inverse;
    using C = typename Forward::value_type;
    static_assert(Forward::block_dim.x == S::TX && Forward::block_dim.y == FPB &&
                      Inverse::block_dim.x == S::TX,
                  "block shape differs from FusedZSplitShape");
    static_assert(Forward::shared_memory_size <= S::smem_bytes &&
                      Inverse::shared_memory_size <= S::smem_bytes,
                  "cuFFTDx workspace exceeds FusedZSplitShape::smem_bytes");
    static_assert(!Forward::requires_workspace && !Inverse::requires_workspace,
                  "Bluestein sizes are not supported");
    static_assert(Forward::elements_per_thread == EPT, "elements per thread");
    constexpr unsigned WH = S::WH, TX = S::TX;
    constexpr unsigned STORAGE = umax(Forward::storage_size, Inverse::storage_size);
    extern __shared__ __align__(16) unsigned char smem[];
    C *spectrum = reinterpret_cast<C *>(smem);
    float *real = reinterpret_cast<float *>(smem);
    void *work = smem;
    const unsigned plane = blockIdx.x;
    const unsigned chan = plane % channels;
    const unsigned gplane = BATCH_KERNELS ? plane : chan;
    const float4 *xp = reinterpret_cast<const float4 *>(x + static_cast<size_t>(plane) * N * N);
    float4 *op = reinterpret_cast<float4 *>(out + static_cast<size_t>(plane) * N * N);
    const unsigned t = threadIdx.x, j = threadIdx.y, tid = t + j * TX;
    C reg[STORAGE];

    // 0. Coalesced staging of x into shared memory.
    for (unsigned e = tid; e < N * N / 4; e += S::threads)
        reinterpret_cast<float4 *>(real)[e] = xp[e];
    __syncthreads();

    // 1. Packed real row pairs: Z_j = FFT(x[2j] + i x[2j+1]), stored unsplit.
    const bool pair = j < S::PAIRS;
    for (unsigned i = 0; i < EPT; ++i) {
        const unsigned w = t + i * TX;
        reg[i] = pair ? C{real[2 * j * N + w], real[(2 * j + 1) * N + w]} : C{0.f, 0.f};
    }
    __syncthreads();
    Forward().execute(reg, work);
    __syncthreads();
    C *zrow = spectrum + 2 * j * PS;
    if (pair)
        for (unsigned i = 0; i < EPT; ++i)
            zrow[t + i * TX] = reg[i];
    __syncthreads();

    // 2. Columns with Hermitian split fused into load.
    const bool column = j < WH;
    const unsigned mv = j == 0 ? 0 : N - j;
    const bool odd = t & 1u;
    const C *zp = spectrum + (t >> 1) * 2 * PS;
    for (unsigned i = 0; i < EPT; ++i) {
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
    Forward().execute(reg, work);
    if (column) {
        if constexpr (TAPS) {
            const size_t col = static_cast<size_t>(gplane) * WH + j;
            const float lam = tp.lamv[chan];
            apply_taps_column<N, EPT, TX, KH>(reg, tp.tab + col * KH, tp.twid, lam, tp.inv_hw);
        } else {
            const C *g = reinterpret_cast<const C *>(gt) +
                         (static_cast<size_t>(gplane) * WH + j) * N;
            for (unsigned i = 0; i < EPT; ++i)
                reg[i] = cmul(reg[i], g[t + i * TX]);
        }
    }
    Inverse().execute(reg, work);
    __syncthreads();
    if (column)
        for (unsigned i = 0; i < EPT; ++i)
            spectrum[(t + i * TX) * PS + j] = reg[i];
    __syncthreads();

    // 3. Inverse row pairs: merge X0 + i X1, IFFT, coalesced store.
    for (unsigned i = 0; i < EPT; ++i) {
        const unsigned k = t + i * TX;
        C z{0.f, 0.f};
        if (pair) {
            if (k <= N / 2) {
                C a = zrow[k], b = zrow[PS + k];
                if (k == 0 || k == N / 2)
                    a.y = b.y = 0.f;
                z = C{a.x - b.y, a.y + b.x};
            } else {
                const C a = zrow[N - k], b = zrow[PS + N - k];
                z = C{a.x + b.y, b.x - a.y};
            }
        }
        reg[i] = z;
    }
    __syncthreads();
    Inverse().execute(reg, work);
    __syncthreads();
    if (pair)
        for (unsigned i = 0; i < EPT; ++i) {
            const unsigned w = t + i * TX;
            real[2 * j * N + w] = reg[i].x;
            real[(2 * j + 1) * N + w] = reg[i].y;
        }
    __syncthreads();
    for (unsigned e = tid; e < N * N / 4; e += S::threads)
        op[e] = reinterpret_cast<const float4 *>(real)[e];
}

// ---------------------------------------------------------------------------
// 2. Generic loop single-pass SMEM fusion (96x96, 128x128, 128x256):
//    loops over FPB rows/columns at a time so arbitrary rectangular and
//    power-of-two planes where S_half + S_work <= M_SMEM stay in one pass.
template <unsigned H, unsigned W, unsigned EPT_C, unsigned EPT_R, unsigned FPB>
struct FusedGenShape {
    static_assert(H % EPT_C == 0 && W % EPT_R == 0, "EPT must divide side");
    static_assert(H / EPT_C == W / EPT_R, "row and column FFTs must share TX");
    static constexpr unsigned WH = W / 2 + 1, TX = H / EPT_C;
    static constexpr unsigned threads = TX * FPB;
    static constexpr unsigned spectrum_bytes = round16(H * WH * 8u);
    // For R2C/C2R of size W (4 bytes/real) and C2C of size H (8 bytes/complex):
    static constexpr unsigned work_bytes = round16(umax(8u * H * FPB, 4u * W * FPB));
    static constexpr unsigned smem_bytes = spectrum_bytes + work_bytes;
    __host__ __device__ static constexpr unsigned min_blocks_for(unsigned sm_cc) {
        const unsigned fit_smem = arch_optin_smem(sm_cc) / smem_bytes;
        const unsigned fit_thr = arch_max_threads_per_sm(sm_cc) / threads;
        const unsigned fit = fit_smem < fit_thr ? fit_smem : fit_thr;
        return fit > 0u ? fit : 1u;
    }
};

template <unsigned H, unsigned W, unsigned EPT_C, unsigned EPT_R, unsigned FPB,
          unsigned ARCH, bool BATCH_KERNELS, bool TAPS, int KH = 3>
#ifdef __CUDA_ARCH__
__global__ void __launch_bounds__(
    H / EPT_C * FPB, FusedGenShape<H, W, EPT_C, EPT_R, FPB>::min_blocks_for(__CUDA_ARCH__))
#else
__global__ void __launch_bounds__(
    H / EPT_C * FPB, FusedGenShape<H, W, EPT_C, EPT_R, FPB>::min_blocks_for(ARCH))
#endif
    fused_gen_filter(const float *__restrict__ x, const float2 *__restrict__ gt,
                     float *__restrict__ out, unsigned channels,
                     const FusedTaps tp) {
    using S = FusedGenShape<H, W, EPT_C, EPT_R, FPB>;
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
    using C = typename ColF::value_type;
    static_assert(ColF::block_dim.x == S::TX && RowF::block_dim.x == S::TX &&
                      RowI::block_dim.x == S::TX && ColI::block_dim.x == S::TX &&
                      ColF::block_dim.y == FPB && RowF::block_dim.y == FPB,
                  "block shape differs from FusedGenShape");
    static_assert(RowF::shared_memory_size <= S::work_bytes &&
                      RowI::shared_memory_size <= S::work_bytes &&
                      ColF::shared_memory_size <= S::work_bytes &&
                      ColI::shared_memory_size <= S::work_bytes,
                  "cuFFTDx workspace exceeds FusedGenShape::work_bytes");
    static_assert(!RowF::requires_workspace && !RowI::requires_workspace &&
                      !ColF::requires_workspace && !ColI::requires_workspace,
                  "Bluestein sizes are not supported");
    constexpr unsigned WH = S::WH;
    constexpr unsigned STORAGE = umax(umax(RowF::storage_size, RowI::storage_size),
                                      umax(ColF::storage_size, ColI::storage_size));
    extern __shared__ __align__(16) unsigned char smem[];
    C *spectrum = reinterpret_cast<C *>(smem);
    void *work = smem + S::spectrum_bytes;
    const unsigned plane = blockIdx.x;
    const unsigned chan = plane % channels;
    const unsigned gplane = BATCH_KERNELS ? plane : chan;
    const float *xp = x + static_cast<size_t>(plane) * H * W;
    float *op = out + static_cast<size_t>(plane) * H * W;
    const C *gp = TAPS ? nullptr
                       : reinterpret_cast<const C *>(gt) +
                             static_cast<size_t>(gplane) * WH * H;
    C reg[STORAGE];

    // 1. Row R2C.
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

    // 2. Column C2C forward, filter (taps or G^T), inverse.
    const float lam = TAPS ? tp.lamv[chan] : 0.f;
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
                apply_taps_column<H, ColF::elements_per_thread, ColF::stride, KH>(
                    reg, tp.tab + col * KH, tp.twid, lam, tp.inv_hw);
            } else {
                const C *g = gp + static_cast<size_t>(v) * H;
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

    // 3. Row C2R.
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
// 3. Three-pass s=1 column filter (both cached G^T and separable taps with
//    90-degree twid symmetry; supports whole tensors and L2-tiled chunks).
template <unsigned H, unsigned EPT, unsigned F> struct ColumnShape {
    static_assert(H % EPT == 0, "EPT must divide H");
    static constexpr unsigned TX = H / EPT, threads = TX * F, PADF = F + 1;
    // Any cuFFTDx workspace (at most 8 bytes per element and FFT) fits the tile.
    static constexpr unsigned smem_bytes = round16(H * PADF * 8u);
};

template <unsigned H, unsigned EPT, unsigned F, unsigned ARCH, bool PREFETCH,
          bool BATCH_KERNELS>
__global__ void __launch_bounds__(H / EPT * F)
    column_filter(float2 *__restrict__ z, const float2 *__restrict__ gt,
                  unsigned pitch, unsigned half, unsigned channels,
                  unsigned plane_offset) {
    using S = ColumnShape<H, EPT, F>;
    using Forward = typename Transforms<H, EPT, F, ARCH>::Forward;
    using Inverse = typename Transforms<H, EPT, F, ARCH>::Inverse;
    using C = typename Forward::value_type;
    static_assert(Forward::block_dim.x == S::TX && Forward::block_dim.y == F &&
                      Inverse::block_dim.x == S::TX,
                  "block shape differs from ColumnShape");
    static_assert(Forward::shared_memory_size <= S::smem_bytes &&
                      Inverse::shared_memory_size <= S::smem_bytes,
                  "cuFFTDx workspace exceeds the tile");
    static_assert(!Forward::requires_workspace, "Bluestein sizes are not supported");
    static_assert(Forward::elements_per_thread == EPT, "elements per thread");
    constexpr unsigned PADF = S::PADF, TX = S::TX;
    constexpr unsigned STORAGE = umax(Forward::storage_size, Inverse::storage_size);
    extern __shared__ __align__(16) unsigned char smem[];
    C *tile = reinterpret_cast<C *>(smem);
    const unsigned plane = blockIdx.y;
    const unsigned gplane = BATCH_KERNELS ? (plane + plane_offset)
                                          : (plane + plane_offset) % channels;
    const unsigned v0 = blockIdx.x * F;
    C *zp = reinterpret_cast<C *>(z) + static_cast<size_t>(plane) * H * pitch;
    const unsigned tid = threadIdx.x + threadIdx.y * TX;
    const unsigned v = v0 + threadIdx.y;
    const bool active = v < half;
    const C *g = reinterpret_cast<const C *>(gt) +
                 (static_cast<size_t>(gplane) * half + (active ? v : 0)) * H;
    C gv[PREFETCH ? EPT : 1];
    if constexpr (PREFETCH) {
        for (unsigned i = 0; i < EPT; ++i)
            gv[i] = active ? g[threadIdx.x + i * TX] : C{0.f, 0.f};
    }
    for (unsigned e = tid; e < H * F; e += S::threads) {
        const unsigned u = e / F, f = e % F;
        if (v0 + f < half)
            tile[u * PADF + f] = zp[static_cast<size_t>(u) * pitch + v0 + f];
    }
    __syncthreads();
    C reg[STORAGE];
    for (unsigned i = 0; i < EPT; ++i)
        reg[i] = active ? tile[(threadIdx.x + i * TX) * PADF + threadIdx.y] : C{0.f, 0.f};
    __syncthreads();
    Forward().execute(reg, smem);
    if (active) {
        for (unsigned i = 0; i < EPT; ++i) {
            if constexpr (PREFETCH)
                reg[i] = cmul(reg[i], gv[i]);
            else
                reg[i] = cmul(reg[i], g[threadIdx.x + i * TX]);
        }
    }
    Inverse().execute(reg, smem);
    __syncthreads();
    for (unsigned i = 0; i < EPT; ++i)
        tile[(threadIdx.x + i * TX) * PADF + threadIdx.y] = reg[i];
    __syncthreads();
    for (unsigned e = tid; e < H * F; e += S::threads) {
        const unsigned u = e / F, f = e % F;
        if (v0 + f < half)
            zp[static_cast<size_t>(u) * pitch + v0 + f] = tile[u * PADF + f];
    }
}

template <unsigned H, unsigned EPT, unsigned F, unsigned ARCH, bool BATCH_KERNELS,
          int KH = 3>
__global__ void __launch_bounds__(H / EPT * F)
    column_taps(float2 *__restrict__ z, const FusedTaps tp, unsigned pitch,
                unsigned half, unsigned channels, unsigned plane_offset) {
    using S = ColumnShape<H, EPT, F>;
    using Forward = typename Transforms<H, EPT, F, ARCH>::Forward;
    using Inverse = typename Transforms<H, EPT, F, ARCH>::Inverse;
    using C = typename Forward::value_type;
    static_assert(Forward::block_dim.x == S::TX && Forward::block_dim.y == F &&
                      Inverse::block_dim.x == S::TX,
                  "block shape differs from ColumnShape");
    static_assert(Forward::shared_memory_size <= S::smem_bytes &&
                      Inverse::shared_memory_size <= S::smem_bytes,
                  "cuFFTDx workspace exceeds the tile");
    static_assert(!Forward::requires_workspace, "Bluestein sizes are not supported");
    static_assert(Forward::elements_per_thread == EPT, "elements per thread");
    constexpr unsigned PADF = S::PADF, TX = S::TX;
    constexpr unsigned STORAGE = umax(Forward::storage_size, Inverse::storage_size);
    extern __shared__ __align__(16) unsigned char smem[];
    C *tile = reinterpret_cast<C *>(smem);
    const unsigned plane = blockIdx.y, v0 = blockIdx.x * F;
    const unsigned gplane = BATCH_KERNELS ? (plane + plane_offset)
                                          : (plane + plane_offset) % channels;
    C *zp = reinterpret_cast<C *>(z) + static_cast<size_t>(plane) * H * pitch;
    const unsigned tid = threadIdx.x + threadIdx.y * TX;
    const unsigned v = v0 + threadIdx.y;
    const bool active = v < half;
    const size_t col = static_cast<size_t>(gplane) * half + (active ? v : 0);
    for (unsigned e = tid; e < H * F; e += S::threads) {
        const unsigned u = e / F, f = e % F;
        if (v0 + f < half)
            tile[u * PADF + f] = zp[static_cast<size_t>(u) * pitch + v0 + f];
    }
    __syncthreads();
    C reg[STORAGE];
    for (unsigned i = 0; i < EPT; ++i)
        reg[i] = active ? tile[(threadIdx.x + i * TX) * PADF + threadIdx.y] : C{0.f, 0.f};
    __syncthreads();
    Forward().execute(reg, smem);
    if (active) {
        const float lam = tp.lamv[gplane % channels];
        apply_taps_column<H, EPT, TX, KH>(reg, tp.tab + col * KH, tp.twid, lam, tp.inv_hw);
    }
    Inverse().execute(reg, smem);
    __syncthreads();
    for (unsigned i = 0; i < EPT; ++i)
        tile[(threadIdx.x + i * TX) * PADF + threadIdx.y] = reg[i];
    __syncthreads();
    for (unsigned e = tid; e < H * F; e += S::threads) {
        const unsigned u = e / F, f = e % F;
        if (v0 + f < half)
            zp[static_cast<size_t>(u) * pitch + v0 + f] = tile[u * PADF + f];
    }
}

// ---------------------------------------------------------------------------
// 4. Alias-coupled three-pass cuFFTDx column fusion for s in {2, 3}.
//    Each block loads s coupled groups of G HR columns (mirror-conjugating
//    v_full > Ws/2), executes ColF, solves all s^2 aliased frequencies on chip
//    with separable taps, executes ColI, and writes back each owned HR column.
template <unsigned HS, unsigned SCALE, unsigned G, unsigned EPT>
struct AliasColumnShape {
    static_assert(SCALE == 2 || SCALE == 3, "supported strides: 2, 3");
    static_assert(HS % SCALE == 0 && HS % EPT == 0, "HS must be divisible by scale and EPT");
    static constexpr unsigned S = SCALE, G_ = G, F = SCALE * G, H_LR = HS / SCALE;
    static constexpr unsigned TX = HS / EPT, threads = TX * F, PADF = F + 1;
    static constexpr unsigned main_bytes = round16(HS * PADF * 8u);
    static constexpr unsigned max_kh = 7;
    static constexpr unsigned tap_bytes = round16(F * max_kh * 8u);
    static constexpr unsigned smem_bytes = main_bytes + tap_bytes;
};

struct AliasColArgs {
    float2 *z;
    const float2 *fy;
    const float2 *tab;
    const float2 *twid;
    const float *lamv;
    unsigned pitch, H, W, lr_half, hr_half, channels, plane_offset;
    float inv_hw;
    bool batch_kernels;
};

template <unsigned HS, unsigned SCALE, unsigned G, unsigned EPT, unsigned ARCH,
          int KH = 3>
__global__ void __launch_bounds__(HS / EPT * (SCALE * G))
    alias_column_taps(const AliasColArgs a) {
    using Sh = AliasColumnShape<HS, SCALE, G, EPT>;
    using Forward = typename Transforms<HS, EPT, Sh::F, ARCH>::Forward;
    using Inverse = typename Transforms<HS, EPT, Sh::F, ARCH>::Inverse;
    using C = typename Forward::value_type;
    static_assert(Forward::block_dim.x == Sh::TX && Forward::block_dim.y == Sh::F &&
                      Inverse::block_dim.x == Sh::TX,
                  "block shape differs from AliasColumnShape");
    static_assert(Forward::shared_memory_size <= Sh::main_bytes &&
                      Inverse::shared_memory_size <= Sh::main_bytes,
                  "cuFFTDx workspace exceeds AliasColumnShape::main_bytes");
    static_assert(!Forward::requires_workspace && !Inverse::requires_workspace,
                  "Bluestein sizes are not supported");
    static_assert(Forward::elements_per_thread == EPT, "elements per thread");
    static_assert(EPT * Sh::TX == HS, "column stride invariant");
    constexpr unsigned S = Sh::S, F = Sh::F, H = Sh::H_LR, PADF = Sh::PADF, TX = Sh::TX;
    constexpr unsigned STORAGE = umax(Forward::storage_size, Inverse::storage_size);

    extern __shared__ __align__(16) unsigned char smem[];
    C *tile = reinterpret_cast<C *>(smem);
    float2 *stab = reinterpret_cast<float2 *>(smem + Sh::main_bytes);

    const unsigned plane = blockIdx.y;
    const unsigned gplane = a.batch_kernels
                                ? (plane + a.plane_offset)
                                : (plane + a.plane_offset) % a.channels;
    const unsigned c = (plane + a.plane_offset) % a.channels;
    const unsigned w0 = blockIdx.x * G;
    const unsigned Ws = a.W * S;
    const unsigned Ws_half = Ws / 2;
    const unsigned tid = threadIdx.x + threadIdx.y * TX;

    C *zp = reinterpret_cast<C *>(a.z) + static_cast<size_t>(plane) * HS * a.pitch;
    const C *fyp = reinterpret_cast<const C *>(a.fy) +
                   static_cast<size_t>(plane + a.plane_offset) * H * a.lr_half;

    // 0a. Pre-load the F columns' separable taps into SMEM (conjugating mirrored).
    if (tid < F) {
        const unsigned b = tid / G, g = tid - b * G;
        const unsigned w = w0 + g;
        if (w < a.lr_half) {
            const unsigned v_full = w + b * a.W;
            const bool mirrored = v_full > Ws_half;
            const unsigned v_stored = mirrored ? (Ws - v_full) : v_full;
            const size_t col = static_cast<size_t>(gplane) * a.hr_half + v_stored;
            float2 sc = a.tab[col * KH];
            if (mirrored)
                sc.y = -sc.y;
            stab[tid * KH] = sc;
#pragma unroll
            for (int k = 1; k <= KH / 2; ++k) {
                float2 ak = a.tab[col * KH + 2 * k - 1];
                float2 dk = a.tab[col * KH + 2 * k];
                if (mirrored) {
                    ak.y = -ak.y;
                    dk.x = -dk.x;
                }
                stab[tid * KH + 2 * k - 1] = ak;
                stab[tid * KH + 2 * k] = dk;
            }
        }
    }

    // 0b. Coalesced load of the s coupled column groups from global z -> SMEM.
    for (unsigned e = tid; e < HS * F; e += Sh::threads) {
        const unsigned u = e / F, f = e - u * F;
        const unsigned b = f / G, g = f - b * G;
        const unsigned w = w0 + g;
        if (w < a.lr_half) {
            const unsigned v_full = w + b * a.W;
            const bool mirrored = v_full > Ws_half;
            const unsigned v_stored = mirrored ? (Ws - v_full) : v_full;
            C val = zp[static_cast<size_t>(u) * a.pitch + v_stored];
            if (mirrored)
                val.y = -val.y;
            tile[u * PADF + f] = val;
        }
    }
    __syncthreads();

    // 1. Forward column C2C FFT along HS.
    const unsigned f_lane = threadIdx.y;
    const unsigned g_lane = f_lane % G;
    const bool active = (w0 + g_lane) < a.lr_half;
    C reg[STORAGE];
    for (unsigned i = 0; i < EPT; ++i)
        reg[i] = active ? tile[(threadIdx.x + i * TX) * PADF + f_lane] : C{0.f, 0.f};
    __syncthreads();
    Forward().execute(reg, smem);
    __syncthreads();
    if (active)
        for (unsigned i = 0; i < EPT; ++i)
            tile[(threadIdx.x + i * TX) * PADF + f_lane] = reg[i];
    __syncthreads();

    // 2. On-chip alias-coupled spectral solve (1 thread per LR frequency).
    const float lam = a.lamv[c];
    for (unsigned idx = tid; idx < H * G; idx += Sh::threads) {
        const unsigned h = idx / G, g = idx - h * G;
        const unsigned w = w0 + g;
        if (w >= a.lr_half)
            continue;
        const C fy = fyp[static_cast<size_t>(h) * a.lr_half + w];
        C x0v[S * S];
        float2 fbv[S * S];
        float sum_r = 0.f, sum_i = 0.f, power = 0.f;
#pragma unroll
        for (unsigned di = 0; di < S; ++di) {
            const unsigned u = h + di * H;
            const float2 t1 = a.twid[u];
            float2 t2 = make_float2(0.f, 0.f), t3 = make_float2(0.f, 0.f);
            if constexpr (KH >= 5) {
                unsigned u2 = u + u;
                if (u2 >= HS) u2 -= HS;
                t2 = a.twid[u2];
                if constexpr (KH >= 7) {
                    unsigned u3 = u2 + u;
                    if (u3 >= HS) u3 -= HS;
                    t3 = a.twid[u3];
                }
            }
#pragma unroll
            for (unsigned dj = 0; dj < S; ++dj) {
                const unsigned f = dj * G + g;
                const float2 fb = eval_taps<KH>(stab + f * KH, t1, t2, t3);
                const C x0 = tile[u * PADF + f];
                x0v[di * S + dj] = x0;
                fbv[di * S + dj] = fb;
                sum_r = fmaf(fb.x, x0.x, fmaf(-fb.y, x0.y, sum_r));
                sum_i = fmaf(fb.x, x0.y, fmaf(fb.y, x0.x, sum_i));
                power = fmaf(fb.x, fb.x, fmaf(fb.y, fb.y, power));
            }
        }
        const float s2 = static_cast<float>(S * S);
        const float den = power / s2 + lam;
        const float qr = (fy.x - sum_r / s2) / den;
        const float qi = (fy.y - sum_i / s2) / den;
#pragma unroll
        for (unsigned di = 0; di < S; ++di) {
            const unsigned u = h + di * H;
#pragma unroll
            for (unsigned dj = 0; dj < S; ++dj) {
                const unsigned f = dj * G + g;
                const C x0 = x0v[di * S + dj];
                const float2 fb = fbv[di * S + dj];
                const float vr = x0.x + fmaf(fb.x, qr, fb.y * qi);
                const float vi = x0.y + fmaf(fb.x, qi, -fb.y * qr);
                tile[u * PADF + f] = C{vr * a.inv_hw, vi * a.inv_hw};
            }
        }
    }
    __syncthreads();

    // 3. Inverse column C2C FFT along HS.
    for (unsigned i = 0; i < EPT; ++i)
        reg[i] = active ? tile[(threadIdx.x + i * TX) * PADF + f_lane] : C{0.f, 0.f};
    __syncthreads();
    Inverse().execute(reg, smem);
    __syncthreads();
    if (active)
        for (unsigned i = 0; i < EPT; ++i)
            tile[(threadIdx.x + i * TX) * PADF + f_lane] = reg[i];
    __syncthreads();

    // 4. Coalesced store of unique owned columns back to global z.
    for (unsigned e = tid; e < HS * F; e += Sh::threads) {
        const unsigned u = e / F, f = e - u * F;
        const unsigned b = f / G, g = f - b * G;
        const unsigned w = w0 + g;
        if (w < a.lr_half) {
            const unsigned v_full = w + b * a.W;
            const bool mirrored = v_full > Ws_half;
            if (!mirrored || (w > 0 && 2 * w < a.W)) {
                const unsigned v_stored = mirrored ? (Ws - v_full) : v_full;
                C val = tile[u * PADF + f];
                if (mirrored)
                    val.y = -val.y;
                zp[static_cast<size_t>(u) * a.pitch + v_stored] = val;
            }
        }
    }
}
} // namespace converse2d::fixed_filter
