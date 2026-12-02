#pragma once
#include "mixed_io.h"
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace converse2d {

template <typename IoT>
struct IoTraits;

template <>
struct IoTraits<float> {
    static constexpr uintptr_t vec4_align = 16u;
    __device__ __forceinline__ static float to_float(float v) { return v; }
    __device__ __forceinline__ static float from_float(float v) { return v; }
    __device__ __forceinline__ static float load(const float *p, size_t idx) {
        return p[idx];
    }
    __device__ __forceinline__ static float ldg(const float *p, size_t idx) {
        return __ldg(p + idx);
    }
    __device__ __forceinline__ static void store(float *p, size_t idx, float v) {
        p[idx] = v;
    }
    __device__ __forceinline__ static float4 load4(const float *p, size_t idx4) {
        return reinterpret_cast<const float4 *>(p)[idx4];
    }
    __device__ __forceinline__ static void store4(float *p, size_t idx4, float4 v) {
        reinterpret_cast<float4 *>(p)[idx4] = v;
    }
};

template <>
struct IoTraits<__half> {
    struct __align__(8) Pack4 {
        __half2 lo, hi;
    };
    static constexpr uintptr_t vec4_align = 8u;
    __device__ __forceinline__ static float to_float(__half v) {
        return __half2float(v);
    }
    __device__ __forceinline__ static __half from_float(float v) {
        return __float2half_rn(v);
    }
    __device__ __forceinline__ static float load(const __half *p, size_t idx) {
        return __half2float(p[idx]);
    }
    __device__ __forceinline__ static float ldg(const __half *p, size_t idx) {
        return __half2float(__ldg(p + idx));
    }
    __device__ __forceinline__ static void store(__half *p, size_t idx, float v) {
        p[idx] = __float2half_rn(v);
    }
    __device__ __forceinline__ static float4 load4(const __half *p, size_t idx4) {
        const Pack4 pk = reinterpret_cast<const Pack4 *>(p)[idx4];
        const float2 f0 = __half22float2(pk.lo);
        const float2 f1 = __half22float2(pk.hi);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    }
    __device__ __forceinline__ static void store4(__half *p, size_t idx4, float4 v) {
        Pack4 pk;
        pk.lo = __float22half2_rn(make_float2(v.x, v.y));
        pk.hi = __float22half2_rn(make_float2(v.z, v.w));
        reinterpret_cast<Pack4 *>(p)[idx4] = pk;
    }
};

template <>
struct IoTraits<__nv_bfloat16> {
    struct __align__(8) Pack4 {
        __nv_bfloat16 x, y, z, w;
    };
    static constexpr uintptr_t vec4_align = 8u;
    __device__ __forceinline__ static float to_float(__nv_bfloat16 v) {
        return __bfloat162float(v);
    }
    __device__ __forceinline__ static __nv_bfloat16 from_float(float v) {
        return __float2bfloat16_rn(v);
    }
    __device__ __forceinline__ static float load(const __nv_bfloat16 *p, size_t idx) {
        return __bfloat162float(p[idx]);
    }
    __device__ __forceinline__ static float ldg(const __nv_bfloat16 *p, size_t idx) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
        return __bfloat162float(p[idx]);
#else
        return __bfloat162float(__ldg(p + idx));
#endif
    }
    __device__ __forceinline__ static void store(__nv_bfloat16 *p, size_t idx, float v) {
        p[idx] = __float2bfloat16_rn(v);
    }
    __device__ __forceinline__ static float4 load4(const __nv_bfloat16 *p, size_t idx4) {
        const Pack4 pk = reinterpret_cast<const Pack4 *>(p)[idx4];
        return make_float4(__bfloat162float(pk.x), __bfloat162float(pk.y),
                           __bfloat162float(pk.z), __bfloat162float(pk.w));
    }
    __device__ __forceinline__ static void store4(__nv_bfloat16 *p, size_t idx4, float4 v) {
        Pack4 pk{__float2bfloat16_rn(v.x), __float2bfloat16_rn(v.y),
                 __float2bfloat16_rn(v.z), __float2bfloat16_rn(v.w)};
        reinterpret_cast<Pack4 *>(p)[idx4] = pk;
    }
};

__device__ __forceinline__ int map_pad_coord_io(int s, int n0, int pad_mode) {
    if (s >= 0 && s < n0)
        return s;
    if (pad_mode == 0)
        return s < 0 ? (s + n0) : (s - n0);
    if (pad_mode == 1)
        return s < 0 ? 0 : (n0 - 1);
    return s < 0 ? (-s) : (2 * n0 - 2 - s);
}

template <typename IoT>
__device__ __forceinline__ float load_padded_sample_io(
    const IoT *xp, unsigned r, unsigned c, unsigned H0, unsigned W0,
    unsigned pad, int pad_mode) {
    const int sr = static_cast<int>(r) - static_cast<int>(pad);
    const int sc = static_cast<int>(c) - static_cast<int>(pad);
    if (pad_mode == 3) {
        return (sr >= 0 && sr < static_cast<int>(H0) &&
                sc >= 0 && sc < static_cast<int>(W0))
                   ? IoTraits<IoT>::load(xp, static_cast<size_t>(sr) * W0 + static_cast<unsigned>(sc))
                   : 0.f;
    }
    const int mr = map_pad_coord_io(sr, static_cast<int>(H0), pad_mode);
    const int mc = map_pad_coord_io(sc, static_cast<int>(W0), pad_mode);
    return IoTraits<IoT>::load(xp, static_cast<size_t>(mr) * W0 + static_cast<unsigned>(mc));
}

} // namespace converse2d
