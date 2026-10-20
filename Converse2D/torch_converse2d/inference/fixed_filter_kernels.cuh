#pragma once
// cuFFTDx kernels of the s=1 fixed filter (fixed_filter.h):
//   out = irfft2(rfft2(x) * G),  G^T[gplane, v, u] already includes 1/(H W),
//   gplane = batch_kernels ? b * C + c : c.
// cuFFTDx description types appear only inside device code: MSVC cannot
// instantiate them in host code. Launch shapes are therefore plain integers,
// tied to cuFFTDx by static_asserts that the device pass evaluates.
#include <iso646.h> // MSVC: cuFFTDx spells `not`
#include <cufftdx.hpp>

namespace converse2d::fixed_filter {
constexpr unsigned round16(unsigned n) { return (n + 15u) & ~15u; }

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

// ---------------------------------------------------------------------------
// Single pass for an N x N plane whose N x (N/2+1) half spectrum fits in
// shared memory; one block per (b, c) plane. Rows are transformed as packed
// real pairs, x[2j] + i x[2j+1] (one C2C(N) per pair, split into the two
// half spectra through shared memory), and every column is in flight at once
// (FPB >= N/2+1). x and the output move through the spectrum buffer with
// coalesced float4 accesses. Requires the X-only cuFFTDx transposition
// (CUFFTDX_DETAIL_BLOCK_FFT_ENFORCE_X_TRANSPOSITION in the including unit).
template <unsigned N, unsigned EPT, unsigned FPB> struct FusedShape {
    static_assert(N % 2 == 0 && N % 4 == 0 && N % EPT == 0, "even N divisible by EPT");
    static constexpr unsigned WH = N / 2 + 1, PAIRS = N / 2, TX = N / EPT;
    static_assert(FPB >= PAIRS && FPB >= WH, "one pass per phase");
    static constexpr unsigned threads = TX * FPB;
    static constexpr unsigned spectrum_bytes = round16(N * WH * 8u);
    // X transposition: one float per element of each in-flight transform.
    static constexpr unsigned work_bytes = round16(4u * N * FPB);
    static constexpr unsigned smem_bytes = spectrum_bytes + work_bytes;
};

template <unsigned N, unsigned EPT, unsigned FPB, unsigned ARCH, bool BATCH_KERNELS>
__global__ void __launch_bounds__(N / EPT * FPB)
    fused_filter(const float *__restrict__ x, const float2 *__restrict__ gt,
                 float *__restrict__ out, unsigned channels) {
    using S = FusedShape<N, EPT, FPB>;
    using Forward = typename Transforms<N, EPT, FPB, ARCH>::Forward;
    using Inverse = typename Transforms<N, EPT, FPB, ARCH>::Inverse;
    using C = typename Forward::value_type;
    static_assert(Forward::block_dim.x == S::TX && Forward::block_dim.y == FPB &&
                      Inverse::block_dim.x == S::TX,
                  "block shape differs from FusedShape");
    static_assert(Forward::shared_memory_size <= S::work_bytes &&
                      Inverse::shared_memory_size <= S::work_bytes,
                  "cuFFTDx workspace exceeds FusedShape::work_bytes");
    static_assert(!Forward::requires_workspace, "Bluestein sizes are not supported");
    static_assert(Forward::elements_per_thread == EPT, "elements per thread");
    constexpr unsigned WH = S::WH, TX = S::TX, KEPT = (WH + TX - 1) / TX;
    constexpr unsigned STORAGE = Forward::storage_size > Inverse::storage_size
                                     ? Forward::storage_size
                                     : Inverse::storage_size;
    extern __shared__ __align__(16) unsigned char smem[];
    C *spectrum = reinterpret_cast<C *>(smem);
    float *real = reinterpret_cast<float *>(smem); // x / output staging
    void *work = smem + S::spectrum_bytes;
    const unsigned plane = blockIdx.x;
    const unsigned gplane = BATCH_KERNELS ? plane : plane % channels;
    const float4 *xp = reinterpret_cast<const float4 *>(x + static_cast<size_t>(plane) * N * N);
    float4 *op = reinterpret_cast<float4 *>(out + static_cast<size_t>(plane) * N * N);
    const C *gp = reinterpret_cast<const C *>(gt) + static_cast<size_t>(gplane) * WH * N;
    const unsigned tid = threadIdx.x + threadIdx.y * TX;
    const unsigned t = threadIdx.x, j = threadIdx.y;
    C reg[STORAGE];

    // 0. Stage the x plane (coalesced).
    for (unsigned e = tid; e < N * N / 4; e += S::threads)
        reinterpret_cast<float4 *>(real)[e] = xp[e];
    __syncthreads();

    // 1. Row pairs: Z_j = FFT(x[2j] + i x[2j+1]) into rows 2j and 2j+1.
    const bool pair = j < S::PAIRS;
    for (unsigned i = 0; i < EPT; ++i) {
        const unsigned w = t + i * TX;
        reg[i] = pair ? C{real[2 * j * N + w], real[(2 * j + 1) * N + w]} : C{0.f, 0.f};
    }
    Forward().execute(reg, work); // its leading barrier orders all staging reads
    C *zrow = spectrum + 2 * j * WH; // 2 * WH = N + 2 >= N slots
    if (pair)
        for (unsigned i = 0; i < EPT; ++i)
            zrow[t + i * TX] = reg[i];
    __syncthreads();
    // Split: X0[k] = (Z[k] + conj Z[N-k]) / 2, X1[k] = (Z[k] - conj Z[N-k]) / 2i.
    C x0[KEPT], x1[KEPT];
    if (pair)
        for (unsigned i = 0; i < KEPT; ++i) {
            const unsigned k = t + i * TX;
            if (k < WH) {
                const C a = zrow[k], b = zrow[k == 0 ? 0 : N - k];
                x0[i] = C{0.5f * (a.x + b.x), 0.5f * (a.y - b.y)};
                x1[i] = C{0.5f * (a.y + b.y), 0.5f * (b.x - a.x)};
            }
        }
    __syncthreads();
    if (pair)
        for (unsigned i = 0; i < KEPT; ++i) {
            const unsigned k = t + i * TX;
            if (k < WH) {
                zrow[k] = x0[i];
                zrow[WH + k] = x1[i];
            }
        }
    __syncthreads();

    // 2. Columns: C2C forward along N, * G, inverse.
    const bool column = j < WH;
    for (unsigned i = 0; i < EPT; ++i)
        reg[i] = column ? spectrum[(t + i * TX) * WH + j] : C{0.f, 0.f};
    Forward().execute(reg, work);
    if (column) {
        const C *g = gp + static_cast<size_t>(j) * N;
        for (unsigned i = 0; i < EPT; ++i)
            reg[i] = cmul(reg[i], g[t + i * TX]);
    }
    Inverse().execute(reg, work);
    if (column)
        for (unsigned i = 0; i < EPT; ++i)
            spectrum[(t + i * TX) * WH + j] = reg[i];
    __syncthreads();

    // 3. Row pairs inverse: Z = X0 + i X1 over the full Hermitian row, then
    //    real -> row 2j, imaginary -> row 2j+1 (DC/Nyquist imaginary dropped).
    for (unsigned i = 0; i < EPT; ++i) {
        const unsigned k = t + i * TX;
        C z{0.f, 0.f};
        if (pair) {
            if (k <= N / 2) {
                C a = zrow[k], b = zrow[WH + k];
                if (k == 0 || k == N / 2)
                    a.y = b.y = 0.f;
                z = C{a.x - b.y, a.y + b.x};
            } else {
                const C a = zrow[N - k], b = zrow[WH + N - k];
                z = C{a.x + b.y, b.x - a.y};
            }
        }
        reg[i] = z;
    }
    Inverse().execute(reg, work); // leading barrier: all spectrum reads are done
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
// Column pass of the three-pass path (row R2C and C2R are cuFFT): z holds
// the half spectra with a row pitch (complex) that is a multiple of 8; each
// block filters F adjacent columns of one plane in place (C2C forward along
// H, * G, inverse) through a padded shared tile aliased with the cuFFTDx
// workspace. PREFETCH loads the block's G values before the forward FFT.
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
                  unsigned pitch, unsigned half, unsigned channels) {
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
    constexpr unsigned STORAGE = Forward::storage_size > Inverse::storage_size
                                     ? Forward::storage_size
                                     : Inverse::storage_size;
    extern __shared__ __align__(16) unsigned char smem[];
    C *tile = reinterpret_cast<C *>(smem);
    const unsigned plane = blockIdx.y;
    const unsigned gplane = BATCH_KERNELS ? plane : plane % channels;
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
    Forward().execute(reg, smem); // synchronizes before reusing the tile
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
} // namespace converse2d::fixed_filter
