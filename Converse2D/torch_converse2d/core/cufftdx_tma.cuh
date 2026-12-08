#pragma once
// Clean, zero-inline-PTX, zero-libcuda TMA & PDL helpers for sm_90+ (Hopper / Blackwell).
// Uses official CUDA 12/13 Runtime APIs (cudaGetDriverEntryPointByVersion, cudaLaunchKernelEx)
// and CCCL <cuda/ptx>. Compiles cleanly for sm_75/80/89/90/120 fatbinaries with automatic
// runtime + PTX-version gating so lower-arch PTX binaries never invoke empty TMA stubs.
#include "cufftdx_s1.cuh"
#include <cuda.h>
#include <cuda_runtime.h>
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
#include <cuda/ptx>
#endif
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#ifndef CONVERSE2D_DX_ARCH
#ifdef CONVERSE2D_FIXED_FILTER_SM
#define CONVERSE2D_DX_ARCH CONVERSE2D_FIXED_FILTER_SM
#else
#define CONVERSE2D_DX_ARCH 800
#endif
#endif

namespace converse2d::tma {

namespace dx = converse2d::dx;

constexpr unsigned kTmaDxArch = CONVERSE2D_DX_ARCH >= 900u ? CONVERSE2D_DX_ARCH : 900u;

__host__ __device__ constexpr unsigned round128(unsigned n) { return (n + 127u) & ~127u; }

// Largest exact divisor of H <= 256 (TMA hardware boxDim limit).
__host__ __device__ constexpr unsigned tma_chunk_h(unsigned H) {
    if (H <= 256u)
        return H;
    for (unsigned d = 256u; d >= 16u; --d) {
        if (H % d == 0u)
            return d;
    }
    return 256u;
}

constexpr bool tma_swizzle_compatible(unsigned height, unsigned lanes, unsigned bytes) {
    if (bytes == 0u)
        return false;
    const unsigned chunk = tma_chunk_h(height);
    return height % chunk == 0u && (chunk == height || (chunk * lanes * 8u) % (bytes * 8u) == 0u);
}

template <unsigned SWIZZLE_BYTES>
constexpr CUtensorMapSwizzle tma_swizzle_enum() {
    if constexpr (SWIZZLE_BYTES == 32u)
        return CU_TENSOR_MAP_SWIZZLE_32B;
    else if constexpr (SWIZZLE_BYTES == 64u)
        return CU_TENSOR_MAP_SWIZZLE_64B;
    else if constexpr (SWIZZLE_BYTES == 128u)
        return CU_TENSOR_MAP_SWIZZLE_128B;
    else
        return CU_TENSOR_MAP_SWIZZLE_NONE;
}

using PfnCuTensorMapEncodeTiled = CUresult(CUDAAPI *)(
    CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *,
    const cuuint64_t *, const cuuint64_t *, const cuuint32_t *,
    const cuuint32_t *, CUtensorMapInterleave, CUtensorMapSwizzle,
    CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

inline PfnCuTensorMapEncodeTiled resolve_tensor_map_encode_tiled() {
    static std::atomic<int> state{0}; // 0=uninit, 1=ok, -1=unavailable
    static PfnCuTensorMapEncodeTiled fn = nullptr;
    const int s = state.load(std::memory_order_acquire);
    if (s != 0)
        return s > 0 ? fn : nullptr;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    void *ptr = nullptr;
    cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
#if CUDART_VERSION >= 12050
    const cudaError_t err = cudaGetDriverEntryPointByVersion(
        "cuTensorMapEncodeTiled", &ptr, 12000u, cudaEnableDefault, &status);
#else
    const cudaError_t err = cudaGetDriverEntryPoint(
        "cuTensorMapEncodeTiled", &ptr, cudaEnableDefault, &status);
#endif
    if (err == cudaSuccess && status == cudaDriverEntryPointSuccess && ptr != nullptr) {
        fn = reinterpret_cast<PfnCuTensorMapEncodeTiled>(ptr);
        state.store(1, std::memory_order_release);
        return fn;
    }
    cudaGetLastError();
#endif
    state.store(-1, std::memory_order_release);
    return nullptr;
}

inline int device_cc(int dev) {
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess)
            return 0;
    }
    static std::atomic<int> cache[64]{};
    const bool ok_idx = dev >= 0 && dev < 64;
    if (ok_idx) {
        const int v = cache[dev].load(std::memory_order_acquire);
        if (v > 0)
            return v;
    }
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    const int cc = major * 100 + minor * 10;
    if (ok_idx && cc > 0)
        cache[dev].store(cc, std::memory_order_release);
    return cc;
}

inline bool env_flag_default_on(const char *name) {
    const char *v = std::getenv(name);
    if (!v || !*v)
        return true;
    return !(v[0] == '0' && v[1] == '\0');
}

inline bool tma_env_enabled() {
    return env_flag_default_on("CONVERSE2D_TMA");
}

inline bool pdl_env_enabled() {
    static const bool enabled = env_flag_default_on("CONVERSE2D_PDL");
    return enabled;
}

template <cudaDeviceAttr Attribute>
inline int device_attribute(int dev) {
    static std::atomic<int> cache[64]{};
    const bool cached = dev >= 0 && dev < 64;
    if (cached) {
        const int value = cache[dev].load(std::memory_order_relaxed);
        if (value > 0)
            return value;
    }
    int value = 0;
    if (cudaDeviceGetAttribute(&value, Attribute, dev) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    if (cached)
        cache[dev].store(value, std::memory_order_relaxed);
    return value;
}

template <auto Kernel>
inline int tma_1buf_active_blocks(int dev, unsigned threads, unsigned smem) {
    // Each kernel specialization has one launch configuration.
    static std::atomic<int> cache[64]{};
    const bool cached = dev >= 0 && dev < 64;
    if (cached) {
        const int blocks = cache[dev].load(std::memory_order_relaxed);
        if (blocks > 0)
            return blocks;
    }
    int blocks = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, Kernel, threads, smem) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    if (cached)
        cache[dev].store(blocks, std::memory_order_relaxed);
    return blocks;
}

template <class P, auto Kernel>
inline unsigned pipe2_grid(int dev, unsigned total_items) {
    const char *mode = std::getenv("CONVERSE2D_TMA_PIPE2");
    if (mode && std::strcmp(mode, "0") == 0)
        return 0;
    const auto sms = static_cast<unsigned>(device_attribute<cudaDevAttrMultiProcessorCount>(dev));
    if (sms == 0 || total_items < 2u * sms ||
        P::smem_pipe2 > static_cast<unsigned>(device_attribute<cudaDevAttrMaxSharedMemoryPerBlockOptin>(dev)))
        return 0;
    if ((mode && std::strcmp(mode, "force") == 0) ||
        tma_1buf_active_blocks<Kernel>(dev, P::threads, P::smem_1buf) == 1)
        return sms;
    return 0;
}

// Verify both hardware SM >= 9.0 AND that the loaded cubin/PTX for `Kernel`
// was actually compiled with __CUDA_ARCH__ >= 900 (prevents launching empty
// stubs when an sm_80+PTX binary is JIT-loaded on sm_90/sm_120).
template <auto Kernel>
inline bool kernel_has_sm90_code(int dev) {
    if (device_cc(dev) < 900)
        return false;
    static std::atomic<int> state[64]{}; // 0=uninit, 1=yes, -1=no
    const bool ok_idx = dev >= 0 && dev < 64;
    if (ok_idx) {
        const int s = state[dev].load(std::memory_order_acquire);
        if (s != 0)
            return s > 0;
    }
    cudaFuncAttributes attr{};
    bool ok = false;
    if (cudaFuncGetAttributes(&attr, Kernel) == cudaSuccess) {
        ok = (attr.ptxVersion >= 90);
    } else {
        cudaGetLastError();
    }
    if (ok_idx)
        state[dev].store(ok ? 1 : -1, std::memory_order_release);
    return ok;
}

template <auto Kernel>
inline bool tma_3d_ready(int dev) {
    return tma_env_enabled() &&
           resolve_tensor_map_encode_tiled() != nullptr &&
           kernel_has_sm90_code<Kernel>(dev);
}

template <auto Kernel>
inline bool tma_1d_ready(int dev) {
    return tma_env_enabled() && kernel_has_sm90_code<Kernel>(dev);
}

template <auto Kernel>
inline bool pdl_ready(int dev) {
    return pdl_env_enabled() && kernel_has_sm90_code<Kernel>(dev);
}

// Build a 3D TMA tensor map viewing complex float2[planes][H][pitch] as
// float[planes][H][2 * pitch], clamped along dim 0 at valid_cols complex elements.
inline CUresult make_complex_3d_tmap(
    CUtensorMap &tmap, void *z_ptr, unsigned valid_cols, unsigned pitch,
    unsigned H, unsigned planes, unsigned box_cols, unsigned box_h,
    CUtensorMapSwizzle swizzle,
    CUtensorMapL2promotion l2_promo = CU_TENSOR_MAP_L2_PROMOTION_L2_128B) {
    const auto fn = resolve_tensor_map_encode_tiled();
    if (!fn)
        return CUDA_ERROR_NOT_SUPPORTED;
    const cuuint64_t global_dim[3] = {
        static_cast<cuuint64_t>(valid_cols) * 2ULL,
        static_cast<cuuint64_t>(H),
        static_cast<cuuint64_t>(planes),
    };
    const cuuint64_t global_strides[2] = {
        static_cast<cuuint64_t>(pitch) * 8ULL,
        static_cast<cuuint64_t>(H) * static_cast<cuuint64_t>(pitch) * 8ULL,
    };
    const cuuint32_t box_dim[3] = {
        static_cast<cuuint32_t>(box_cols * 2u),
        static_cast<cuuint32_t>(box_h),
        1u,
    };
    const cuuint32_t elem_strides[3] = {1u, 1u, 1u};
    return fn(&tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 3u, z_ptr,
              global_dim, global_strides, box_dim, elem_strides,
              CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, l2_promo,
              CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

template <class KernelT, class... Args>
inline cudaError_t launch_optional_pdl(
    KernelT kernel, dim3 grid, dim3 block, unsigned smem,
    cudaStream_t stream, bool use_pdl, Args... args) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    if (use_pdl) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream = stream;
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        return cudaLaunchKernelEx(&cfg, kernel, args...);
    }
#endif
    kernel<<<grid, block, smem, stream>>>(args...);
    return cudaGetLastError();
}

// Compute the swizzled complex-element reference matching Hopper/Blackwell TMA hardware.
template <unsigned SWIZZLE_BYTES, unsigned ROW_COLS, class C>
__device__ __forceinline__ C &tma_c_ref(C *base, unsigned row, unsigned col) {
    static_assert(sizeof(C) == 8u, "complex type must be 8 bytes");
    const unsigned byte_off = (row * ROW_COLS + col) * 8u;
    unsigned swizzled = byte_off;
    if constexpr (SWIZZLE_BYTES == 32u) {
        swizzled = byte_off ^ ((byte_off & 0x80u) >> 3);
    } else if constexpr (SWIZZLE_BYTES == 64u) {
        swizzled = byte_off ^ ((byte_off & 0x180u) >> 3);
    } else if constexpr (SWIZZLE_BYTES == 128u) {
        swizzled = byte_off ^ ((byte_off & 0x380u) >> 3);
    }
    return *reinterpret_cast<C *>(reinterpret_cast<unsigned char *>(base) + swizzled);
}

template <unsigned SWIZZLE_BYTES, unsigned ROW_COLS, class C>
__device__ __forceinline__ const C &tma_c_cref(const C *base, unsigned row, unsigned col) {
    static_assert(sizeof(C) == 8u, "complex type must be 8 bytes");
    const unsigned byte_off = (row * ROW_COLS + col) * 8u;
    unsigned swizzled = byte_off;
    if constexpr (SWIZZLE_BYTES == 32u) {
        swizzled = byte_off ^ ((byte_off & 0x80u) >> 3);
    } else if constexpr (SWIZZLE_BYTES == 64u) {
        swizzled = byte_off ^ ((byte_off & 0x180u) >> 3);
    } else if constexpr (SWIZZLE_BYTES == 128u) {
        swizzled = byte_off ^ ((byte_off & 0x380u) >> 3);
    }
    return *reinterpret_cast<const C *>(reinterpret_cast<const unsigned char *>(base) + swizzled);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
__device__ __forceinline__ void bulk_g2s_cta(void *dst_smem, const void *src_gmem,
                                             uint32_t bytes, uint64_t *mbar) {
#if defined(__cccl_ptx_isa) && (__cccl_ptx_isa >= 860)
    cuda::ptx::cp_async_bulk(cuda::ptx::space_shared, cuda::ptx::space_global,
                             dst_smem, src_gmem, bytes, mbar);
#else
    cuda::ptx::cp_async_bulk(cuda::ptx::space_cluster, cuda::ptx::space_global,
                             dst_smem, src_gmem, bytes, mbar);
#endif
}

__device__ __forceinline__ void bulk_s2g_cta(void *dst_gmem, const void *src_smem, uint32_t bytes) {
    cuda::ptx::cp_async_bulk(cuda::ptx::space_global, cuda::ptx::space_shared,
                             dst_gmem, src_smem, bytes);
}

__device__ __forceinline__ void tma_g2s_3d(void *dst_smem, const CUtensorMap *tmap,
                                           int32_t x_float, int32_t y_row, int32_t z_plane,
                                           uint64_t *mbar) {
    const int32_t coords[3] = {x_float, y_row, z_plane};
#if defined(__cccl_ptx_isa) && (__cccl_ptx_isa >= 860)
    cuda::ptx::cp_async_bulk_tensor(cuda::ptx::space_shared, cuda::ptx::space_global,
                                    dst_smem, tmap, coords, mbar);
#else
    cuda::ptx::cp_async_bulk_tensor(cuda::ptx::space_cluster, cuda::ptx::space_global,
                                    dst_smem, tmap, coords, mbar);
#endif
}

__device__ __forceinline__ void tma_s2g_3d(const CUtensorMap *tmap,
                                           int32_t x_float, int32_t y_row, int32_t z_plane,
                                           const void *src_smem) {
    const int32_t coords[3] = {x_float, y_row, z_plane};
    cuda::ptx::cp_async_bulk_tensor(cuda::ptx::space_global, cuda::ptx::space_shared,
                                    tmap, coords, src_smem);
}

__device__ __forceinline__ void tma_init_mbar(uint64_t *bar, uint32_t count) {
    cuda::ptx::mbarrier_init(bar, count);
}

__device__ __forceinline__ void tma_fence_mbar_init() {
    cuda::ptx::fence_mbarrier_init(cuda::ptx::sem_release, cuda::ptx::scope_cluster);
}

__device__ __forceinline__ uint64_t tma_arrive_expect_tx(uint64_t *bar, uint32_t tx_bytes) {
    return cuda::ptx::mbarrier_arrive_expect_tx(
        cuda::ptx::sem_release, cuda::ptx::scope_cta, cuda::ptx::space_shared, bar, tx_bytes);
}

__device__ __forceinline__ void tma_wait_mbar(uint64_t *bar, uint64_t token) {
    while (!cuda::ptx::mbarrier_try_wait(
               cuda::ptx::sem_acquire, cuda::ptx::scope_cta, bar, token)) {
    }
}

__device__ __forceinline__ void tma_fence_proxy_shared() {
    cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
}

__device__ __forceinline__ void tma_commit_s2g() {
    cuda::ptx::cp_async_bulk_commit_group();
}

template <int Pending = 0>
__device__ __forceinline__ void tma_wait_s2g_read() {
    cuda::ptx::cp_async_bulk_wait_group_read(cuda::ptx::n32_t<Pending>{});
}
#endif

// ---------------------------------------------------------------------------
// Portable s=1 TMA 3D column descriptor & issue helpers
// ---------------------------------------------------------------------------
template <unsigned H, unsigned EPT, unsigned F, unsigned ARCH, unsigned SWIZZLE_BYTES>
struct TmaColumn {
    using ColF = typename dx::ColumnFFT<H, EPT, F, ARCH, cufftdx::fft_direction::forward>::type;
    using ColI = typename dx::ColumnFFT<H, EPT, F, ARCH, cufftdx::fft_direction::inverse>::type;
    using complex_type = typename ColF::value_type;
    static constexpr unsigned height = H;
    static constexpr unsigned FF = F;
    static constexpr unsigned TX = ColF::stride;
    static constexpr dim3 block_dim = ColF::block_dim;
    static constexpr unsigned threads = TX * F;
    static constexpr unsigned EPT_ = ColF::elements_per_thread;
    static constexpr unsigned storage = dx::umax(ColF::storage_size, ColI::storage_size);
    static constexpr unsigned SWIZZLE = SWIZZLE_BYTES;
    static constexpr unsigned CHUNK_H = tma_chunk_h(H);
    static_assert(H % CHUNK_H == 0u, "CHUNK_H must divide H");
    static_assert(SWIZZLE_BYTES == 0u || CHUNK_H == H ||
                      ((CHUNK_H * F * 8u) % (SWIZZLE_BYTES * 8u)) == 0u,
                  "Chunk byte offset must preserve TMA swizzle alignment");
    static_assert(SWIZZLE_BYTES == 0u || (F * 8u == SWIZZLE_BYTES),
                  "Row bytes F*8 must match SWIZZLE_BYTES");

    static constexpr unsigned tile_bytes = round128(H * F * 8u);
    static constexpr unsigned work_bytes =
        round128(dx::umax(ColF::shared_memory_size, ColI::shared_memory_size));
    static constexpr unsigned buf_bytes = dx::umax(tile_bytes, work_bytes);
    static constexpr unsigned tap_bytes = round128(F * 7u * 8u);
    static constexpr unsigned bar_bytes = 128u;
    static constexpr unsigned smem_1buf = buf_bytes + tap_bytes + bar_bytes;
    static constexpr unsigned smem_pipe2 = 2u * buf_bytes + tap_bytes + bar_bytes;

    __host__ __device__ static constexpr unsigned min_blocks_pipe2(unsigned) { return 1u; }

    __host__ __device__ static constexpr unsigned min_blocks_1buf(unsigned sm_cc) {
        return dx::column_min_blocks(sm_cc, threads, smem_1buf, 48u + 4u * storage);
    }
};

template <class P>
__device__ __forceinline__ void issue_s1_g2s(typename P::complex_type *buf,
                                             const CUtensorMap *tmap,
                                             unsigned v0, unsigned plane,
                                             uint64_t *mbar, uint64_t &token) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    constexpr unsigned tx_bytes = P::height * P::FF * 8u;
    token = tma_arrive_expect_tx(mbar, tx_bytes);
#pragma unroll
    for (unsigned u0 = 0; u0 < P::height; u0 += P::CHUNK_H) {
        tma_g2s_3d(buf + u0 * P::FF, tmap,
                   static_cast<int32_t>(2u * v0),
                   static_cast<int32_t>(u0),
                   static_cast<int32_t>(plane), mbar);
    }
#endif
}

template <class P>
__device__ __forceinline__ void issue_s1_s2g(const typename P::complex_type *buf,
                                             const CUtensorMap *tmap,
                                             unsigned v0, unsigned plane) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
#pragma unroll
    for (unsigned u0 = 0; u0 < P::height; u0 += P::CHUNK_H) {
        tma_s2g_3d(tmap,
                   static_cast<int32_t>(2u * v0),
                   static_cast<int32_t>(u0),
                   static_cast<int32_t>(plane),
                   buf + u0 * P::FF);
    }
    tma_commit_s2g();
#endif
}

// ---------------------------------------------------------------------------
// Portable s in {2, 3} TMA 3D alias-coupled column descriptor & helpers
// ---------------------------------------------------------------------------
template <unsigned HS, unsigned SCALE, unsigned G, unsigned ARCH, unsigned EPT,
          unsigned SWIZZLE_BYTES>
struct TmaAliasColumn {
    static_assert(SCALE == 2u || SCALE == 3u, "supported strides: 2, 3");
    static_assert(HS % SCALE == 0u, "HR height must be divisible by stride");
    static constexpr unsigned S = SCALE;
    static constexpr unsigned G_ = G;
    static constexpr unsigned F = SCALE * G;
    static constexpr unsigned H_LR = HS / SCALE;

    using ColF = typename dx::ColumnFFT<HS, EPT, F, ARCH, cufftdx::fft_direction::forward>::type;
    using ColI = typename dx::ColumnFFT<HS, EPT, F, ARCH, cufftdx::fft_direction::inverse>::type;
    using complex_type = typename ColF::value_type;
    static constexpr unsigned height = HS;
    static constexpr unsigned TX = ColF::stride;
    static constexpr dim3 block_dim = ColF::block_dim;
    static constexpr unsigned threads = TX * F;
    static constexpr unsigned EPT_ = ColF::elements_per_thread;
    static constexpr unsigned K_SUB = EPT_ / SCALE;
    static constexpr unsigned SWIZZLE = SWIZZLE_BYTES;
    static constexpr unsigned CHUNK_H = tma_chunk_h(HS);
    static_assert(HS % CHUNK_H == 0u, "CHUNK_H must divide HS");
    static_assert(SWIZZLE_BYTES == 0u || CHUNK_H == HS ||
                      ((CHUNK_H * G * 8u) % (SWIZZLE_BYTES * 8u)) == 0u,
                  "Chunk byte offset must preserve TMA swizzle alignment");
    static_assert(SWIZZLE_BYTES == 0u || (G * 8u == SWIZZLE_BYTES),
                  "Slab row bytes G*8 must match SWIZZLE_BYTES");

    static constexpr unsigned G_PAD = G + 2u;
    static constexpr unsigned slab_elems = HS * G;
    static constexpr unsigned mir_slab_elems = HS * G_PAD;
    static constexpr unsigned tile_bytes =
        round128(((S - 1u) * slab_elems + mir_slab_elems) * 8u);
    static constexpr unsigned work_bytes =
        round128(dx::umax(ColF::shared_memory_size, ColI::shared_memory_size));
    static constexpr unsigned PADG = G + 1u;
    static constexpr unsigned part_bytes =
        dx::round16(K_SUB * F * TX * static_cast<unsigned>(sizeof(float) * 3u));
    static constexpr unsigned fy_bytes = dx::round16(H_LR * PADG * 8u);
    static constexpr unsigned stage2_bytes = round128(part_bytes + fy_bytes);
    static constexpr unsigned buf_bytes =
        dx::umax(dx::umax(tile_bytes, work_bytes), stage2_bytes);

    static constexpr unsigned tap_bytes = round128(F * 7u * 8u);
    static constexpr unsigned TW_N = (EPT_ % 4u == 0u && HS % 4u == 0u) ? (HS / 4u)
                                   : (EPT_ % 2u == 0u && HS % 2u == 0u) ? (HS / 2u) : HS;
    static constexpr unsigned twid_bytes = round128(TW_N * 8u);
    static constexpr unsigned uz_bytes = round128(F * 8u);
    static constexpr unsigned bar_bytes = 128u;
    static constexpr unsigned storage = dx::umax(ColF::storage_size, ColI::storage_size);

    static constexpr unsigned smem_1buf = buf_bytes + tap_bytes + twid_bytes + bar_bytes;
    static constexpr unsigned smem_pipe2 = 2u * buf_bytes + tap_bytes + twid_bytes + bar_bytes;

    __host__ __device__ static constexpr unsigned min_blocks_pipe2(unsigned) { return 1u; }
    static constexpr unsigned nearest_smem_1buf = smem_1buf + uz_bytes;

    __host__ __device__ static constexpr unsigned min_blocks_1buf(unsigned sm_cc) {
        return dx::column_min_blocks(sm_cc, threads, smem_1buf, 56u + 6u * storage);
    }
    __host__ __device__ static constexpr unsigned nearest_min_blocks_1buf(unsigned sm_cc) {
        return dx::column_min_blocks(sm_cc, threads, nearest_smem_1buf, 64u + 7u * storage);
    }
};

template <unsigned S, unsigned G>
__device__ __forceinline__ bool alias_group_is_tma_clean(unsigned w0, unsigned W,
                                                         unsigned lr_half) {
    if (w0 + G > lr_half)
        return false;
    const unsigned Ws = W * S;
    const unsigned Ws_half = Ws / 2u;
#pragma unroll
    for (unsigned b = 0; b < S; ++b) {
        const unsigned v_lo = w0 + b * W;
        const unsigned v_hi = w0 + (G - 1u) + b * W;
        const bool all_unmirrored = (v_hi <= Ws_half);
        const bool all_mirrored_owned =
            (v_lo > Ws_half) && (w0 > 0u) && (2u * (w0 + G - 1u) < W);
        if (!all_unmirrored && !all_mirrored_owned)
            return false;
        const unsigned x_start = all_mirrored_owned ? (Ws - v_hi) : v_lo;
        if ((x_start & 1u) != 0u) {
            if (b != S - 1u || x_start == 0u)
                return false;
        }
    }
    return true;
}

template <class P>
__device__ __forceinline__ void issue_alias_g2s(typename P::complex_type *buf,
                                                const CUtensorMap *tmap,
                                                const CUtensorMap *tmap_pad,
                                                unsigned w0, unsigned plane, unsigned W,
                                                bool clean, uint64_t *mbar, uint64_t &token) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    if (!clean) {
        token = tma_arrive_expect_tx(mbar, 0u);
        return;
    }
    const unsigned Ws = W * P::S;
    const unsigned Ws_half = Ws / 2u;
    const unsigned last_v_lo = w0 + (P::S - 1u) * W;
    const unsigned last_v_hi = last_v_lo + (P::G_ - 1u);
    const unsigned last_x = (last_v_lo > Ws_half) ? (Ws - last_v_hi) : last_v_lo;
    const bool last_odd = (last_x & 1u) != 0u;
    const unsigned tx_bytes =
        ((P::S - 1u) * P::G_ + (last_odd ? P::G_PAD : P::G_)) * P::height * 8u;
    token = tma_arrive_expect_tx(mbar, tx_bytes);
#pragma unroll
    for (unsigned b = 0; b < P::S; ++b) {
        const unsigned v_lo = w0 + b * W;
        const unsigned v_hi = v_lo + (P::G_ - 1u);
        const unsigned x_start = (v_lo > Ws_half) ? (Ws - v_hi) : v_lo;
        auto *slab = buf + b * P::slab_elems;
        if (b == P::S - 1u && last_odd) {
            const unsigned x_aligned = x_start - 1u;
#pragma unroll
            for (unsigned u0 = 0; u0 < P::height; u0 += P::CHUNK_H) {
                tma_g2s_3d(slab + u0 * P::G_PAD, tmap_pad,
                           static_cast<int32_t>(2u * x_aligned),
                           static_cast<int32_t>(u0),
                           static_cast<int32_t>(plane), mbar);
            }
        } else {
#pragma unroll
            for (unsigned u0 = 0; u0 < P::height; u0 += P::CHUNK_H) {
                tma_g2s_3d(slab + u0 * P::G_, tmap,
                           static_cast<int32_t>(2u * x_start),
                           static_cast<int32_t>(u0),
                           static_cast<int32_t>(plane), mbar);
            }
        }
    }
#endif
}

template <class P>
__device__ __forceinline__ void issue_alias_s2g_even(const typename P::complex_type *buf,
                                                     const CUtensorMap *tmap,
                                                     unsigned w0, unsigned plane, unsigned W) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    const unsigned Ws = W * P::S;
    const unsigned Ws_half = Ws / 2u;
#pragma unroll
    for (unsigned b = 0; b < P::S; ++b) {
        const unsigned v_lo = w0 + b * W;
        const unsigned v_hi = v_lo + (P::G_ - 1u);
        const unsigned x_start = (v_lo > Ws_half) ? (Ws - v_hi) : v_lo;
        if ((x_start & 1u) == 0u) {
            const auto *slab = buf + b * P::slab_elems;
#pragma unroll
            for (unsigned u0 = 0; u0 < P::height; u0 += P::CHUNK_H) {
                tma_s2g_3d(tmap,
                           static_cast<int32_t>(2u * x_start),
                           static_cast<int32_t>(u0),
                           static_cast<int32_t>(plane),
                           slab + u0 * P::G_);
            }
        }
    }
    tma_commit_s2g();
#endif
}

template <class P>
__device__ __forceinline__ void alias_store_odd_mirrored_branch(
    const typename P::complex_type *slab, typename P::complex_type *zp,
    unsigned tid, unsigned x_start, unsigned pitch) {
    using C = typename P::complex_type;
    constexpr unsigned G = P::G_;
    for (unsigned u = tid; u < P::height; u += P::threads) {
        C *dst = zp + static_cast<size_t>(u) * pitch + x_start;
        const C *src = slab + u * G;
        dst[0] = src[0];
#pragma unroll
        for (unsigned k = 1u; k + 1u < G; k += 2u) {
            const C a = src[k], b = src[k + 1u];
            *reinterpret_cast<float4 *>(dst + k) = make_float4(a.x, a.y, b.x, b.y);
        }
        dst[G - 1u] = src[G - 1u];
    }
}

} // namespace converse2d::tma
