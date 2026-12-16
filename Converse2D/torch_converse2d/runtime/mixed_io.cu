#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#include "mixed_io.cuh"
#include <algorithm>
#include <atomic>
#include <type_traits>

namespace converse2d {

int device_sm_cc(int dev) {
    static std::atomic<int> cache[64]{};
    if (dev >= 0 && dev < 64) {
        const int v = cache[dev].load(std::memory_order_relaxed);
        if (v > 0) return v;
    }
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
        major <= 0) {
        return 0;
    }
    const int cc = major * 10 + minor;
    if (dev >= 0 && dev < 64) {
        cache[dev].store(cc, std::memory_order_relaxed);
    }
    return cc;
}

bool device_supports_mixed_dtype(int dev, MixedDtype dt) {
    if (dt == MixedDtype::Float32) return true;
    return sm_supports_mixed_dtype(device_sm_cc(dev), dt);
}

namespace {

template <typename IoT, int Width>
__device__ __forceinline__ void cast_to_fp32_vec_impl(
    const IoT *__restrict__ src, float *__restrict__ dst, int64_t nvec, int64_t n) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
         i < nvec; i += stride) {
        const size_t idx4 = static_cast<size_t>(i) * (Width / 4);
        float4 values[Width / 4];
        load_io_vectors<Width>(src, idx4, values);
#pragma unroll
        for (int v = 0; v < Width / 4; ++v)
            reinterpret_cast<float4 *>(dst)[idx4 + v] = values[v];
    }
    const int64_t tail_base = nvec * Width;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (tail_base + tid < n) {
        dst[tail_base + tid] = IoTraits<IoT>::load(src, static_cast<size_t>(tail_base + tid));
    }
}

template <typename IoT, int Width>
__global__ void __launch_bounds__(256) cast_to_fp32_vec_kernel(
    const IoT *__restrict__ src, float *__restrict__ dst, int64_t nvec, int64_t n) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    if constexpr (std::is_same_v<IoT, __nv_bfloat16>) return;
    else
#endif
    cast_to_fp32_vec_impl<IoT, Width>(src, dst, nvec, n);
}

template <typename IoT>
__device__ __forceinline__ void cast_to_fp32_scalar_impl(
    const IoT *__restrict__ src, float *__restrict__ dst, int64_t n) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
         i < n; i += stride) {
        dst[i] = IoTraits<IoT>::load(src, static_cast<size_t>(i));
    }
}

template <typename IoT>
__global__ void __launch_bounds__(256) cast_to_fp32_scalar_kernel(
    const IoT *__restrict__ src, float *__restrict__ dst, int64_t n) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    if constexpr (std::is_same_v<IoT, __nv_bfloat16>) return;
    else
#endif
    cast_to_fp32_scalar_impl<IoT>(src, dst, n);
}

template <typename IoT, int Width>
__device__ __forceinline__ void cast_from_fp32_vec_impl(
    const float *__restrict__ src, IoT *__restrict__ dst, int64_t nvec, int64_t n) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
         i < nvec; i += stride) {
        const size_t idx4 = static_cast<size_t>(i) * (Width / 4);
        float4 values[Width / 4];
#pragma unroll
        for (int v = 0; v < Width / 4; ++v)
            values[v] = reinterpret_cast<const float4 *>(src)[idx4 + v];
        store_io_vectors<Width>(dst, idx4, values);
    }
    const int64_t tail_base = nvec * Width;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (tail_base + tid < n) {
        IoTraits<IoT>::store(dst, static_cast<size_t>(tail_base + tid), src[tail_base + tid]);
    }
}

template <typename IoT, int Width>
__global__ void __launch_bounds__(256) cast_from_fp32_vec_kernel(
    const float *__restrict__ src, IoT *__restrict__ dst, int64_t nvec, int64_t n) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    if constexpr (std::is_same_v<IoT, __nv_bfloat16>) return;
    else
#endif
    cast_from_fp32_vec_impl<IoT, Width>(src, dst, nvec, n);
}

template <typename IoT>
__device__ __forceinline__ void cast_from_fp32_scalar_impl(
    const float *__restrict__ src, IoT *__restrict__ dst, int64_t n) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
         i < n; i += stride) {
        IoTraits<IoT>::store(dst, static_cast<size_t>(i), src[i]);
    }
}

template <typename IoT>
__global__ void __launch_bounds__(256) cast_from_fp32_scalar_kernel(
    const float *__restrict__ src, IoT *__restrict__ dst, int64_t n) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    if constexpr (std::is_same_v<IoT, __nv_bfloat16>) return;
    else
#endif
    cast_from_fp32_scalar_impl<IoT>(src, dst, n);
}

template <typename IoT>
cudaError_t launch_to_fp32_impl(const IoT *src, float *dst, int64_t n, cudaStream_t s) {
    if (n <= 0)
        return cudaSuccess;
    const bool vec_ok = ((reinterpret_cast<uintptr_t>(src) & (IoTraits<IoT>::vec4_align - 1u)) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
    if (vec_ok && n >= 8 && (reinterpret_cast<uintptr_t>(src) & (IoTraits<IoT>::vec8_align - 1u)) == 0u) {
        const int64_t n8 = n / 8;
        const unsigned blocks = static_cast<unsigned>(std::min<int64_t>((n8 + 255) / 256, 4096));
        cast_to_fp32_vec_kernel<IoT, 8><<<blocks, 256, 0, s>>>(src, dst, n8, n);
    } else if (vec_ok && n >= 4) {
        const int64_t nvec = n / 4;
        const unsigned blocks = static_cast<unsigned>(std::min<int64_t>((nvec + 255) / 256, 4096));
        cast_to_fp32_vec_kernel<IoT, 4><<<blocks, 256, 0, s>>>(src, dst, nvec, n);
    } else {
        const unsigned blocks = static_cast<unsigned>(std::min<int64_t>((n + 255) / 256, 4096));
        cast_to_fp32_scalar_kernel<IoT><<<blocks, 256, 0, s>>>(src, dst, n);
    }
    return cudaGetLastError();
}

template <typename IoT>
cudaError_t launch_from_fp32_impl(const float *src, IoT *dst, int64_t n, cudaStream_t s) {
    if (n <= 0)
        return cudaSuccess;
    const bool vec_ok = ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(dst) & (IoTraits<IoT>::vec4_align - 1u)) == 0u);
    if (vec_ok && n >= 8 && (reinterpret_cast<uintptr_t>(dst) & (IoTraits<IoT>::vec8_align - 1u)) == 0u) {
        const int64_t n8 = n / 8;
        const unsigned blocks = static_cast<unsigned>(std::min<int64_t>((n8 + 255) / 256, 4096));
        cast_from_fp32_vec_kernel<IoT, 8><<<blocks, 256, 0, s>>>(src, dst, n8, n);
    } else if (vec_ok && n >= 4) {
        const int64_t nvec = n / 4;
        const unsigned blocks = static_cast<unsigned>(std::min<int64_t>((nvec + 255) / 256, 4096));
        cast_from_fp32_vec_kernel<IoT, 4><<<blocks, 256, 0, s>>>(src, dst, nvec, n);
    } else {
        const unsigned blocks = static_cast<unsigned>(std::min<int64_t>((n + 255) / 256, 4096));
        cast_from_fp32_scalar_kernel<IoT><<<blocks, 256, 0, s>>>(src, dst, n);
    }
    return cudaGetLastError();
}

} // namespace

cudaError_t launch_cast_to_fp32(const void *src, float *dst, int64_t n,
                                MixedDtype dtype, cudaStream_t stream) {
    switch (dtype) {
    case MixedDtype::Float32:
        if (src == dst || n <= 0)
            return cudaSuccess;
        return cudaMemcpyAsync(dst, src, static_cast<size_t>(n) * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream);
    case MixedDtype::Float16:
        return launch_to_fp32_impl(static_cast<const __half *>(src), dst, n, stream);
    case MixedDtype::BFloat16:
        return launch_to_fp32_impl(static_cast<const __nv_bfloat16 *>(src), dst, n, stream);
    default:
        return cudaErrorInvalidValue;
    }
}

cudaError_t launch_cast_from_fp32(const float *src, void *dst, int64_t n,
                                  MixedDtype dtype, cudaStream_t stream) {
    switch (dtype) {
    case MixedDtype::Float32:
        if (src == dst || n <= 0)
            return cudaSuccess;
        return cudaMemcpyAsync(dst, src, static_cast<size_t>(n) * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream);
    case MixedDtype::Float16:
        return launch_from_fp32_impl(src, static_cast<__half *>(dst), n, stream);
    case MixedDtype::BFloat16:
        return launch_from_fp32_impl(src, static_cast<__nv_bfloat16 *>(dst), n, stream);
    default:
        return cudaErrorInvalidValue;
    }
}

} // namespace converse2d
