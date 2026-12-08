#pragma once
#include "mixed_io.h"
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace converse2d {

struct Float8 { float4 lo, hi; };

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
    __device__ __forceinline__ static Float8 load8(const float *p, size_t idx8) {
        return {load4(p, 2 * idx8), load4(p, 2 * idx8 + 1)};
    }
    __device__ __forceinline__ static void store8(float *p, size_t idx8, Float8 v) {
        store4(p, 2 * idx8, v.lo);
        store4(p, 2 * idx8 + 1, v.hi);
    }
};

template <>
struct IoTraits<__half> {
    struct __align__(8) Pack4 {
        __half2 lo, hi;
    };
    static constexpr uintptr_t vec4_align = 8u;
    static constexpr uintptr_t vec8_align = 16u;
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
    __device__ __forceinline__ static float2 unpack(unsigned bits) {
        const __half2_raw raw{static_cast<unsigned short>(bits),
                       static_cast<unsigned short>(bits >> 16)};
        return __half22float2(__half2(raw));
    }
    __device__ __forceinline__ static unsigned pack(float x, float y) {
        const __half2_raw raw = __float22half2_rn(make_float2(x, y));
        return static_cast<unsigned>(raw.x) | (static_cast<unsigned>(raw.y) << 16);
    }
    __device__ __forceinline__ static Float8 load8(const __half *p, size_t idx8) {
        const uint4 bits = reinterpret_cast<const uint4 *>(p)[idx8];
        const float2 a = unpack(bits.x), b = unpack(bits.y);
        const float2 c = unpack(bits.z), d = unpack(bits.w);
        return {make_float4(a.x, a.y, b.x, b.y), make_float4(c.x, c.y, d.x, d.y)};
    }
    __device__ __forceinline__ static void store8(__half *p, size_t idx8, Float8 v) {
        reinterpret_cast<uint4 *>(p)[idx8] = make_uint4(
            pack(v.lo.x, v.lo.y), pack(v.lo.z, v.lo.w),
            pack(v.hi.x, v.hi.y), pack(v.hi.z, v.hi.w));
    }
};

template <>
struct IoTraits<__nv_bfloat16> {
    struct __align__(8) Pack4 {
        __nv_bfloat162 lo, hi;
    };
    static constexpr uintptr_t vec4_align = 8u;
    static constexpr uintptr_t vec8_align = 16u;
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
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
        const Pack4 pk = reinterpret_cast<const Pack4 *>(p)[idx4];
        const float2 f0 = __bfloat1622float2(pk.lo);
        const float2 f1 = __bfloat1622float2(pk.hi);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
#else
        return make_float4(0.f, 0.f, 0.f, 0.f);
#endif
    }
    __device__ __forceinline__ static void store4(__nv_bfloat16 *p, size_t idx4, float4 v) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
        Pack4 pk;
        pk.lo = __float22bfloat162_rn(make_float2(v.x, v.y));
        pk.hi = __float22bfloat162_rn(make_float2(v.z, v.w));
        reinterpret_cast<Pack4 *>(p)[idx4] = pk;
#endif
    }
    __device__ __forceinline__ static float2 unpack(unsigned bits) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
        const __nv_bfloat162_raw raw{static_cast<unsigned short>(bits),
                       static_cast<unsigned short>(bits >> 16)};
        return __bfloat1622float2(__nv_bfloat162(raw));
#else
        return {};
#endif
    }
    __device__ __forceinline__ static unsigned pack(float x, float y) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
        const __nv_bfloat162_raw raw = __float22bfloat162_rn(make_float2(x, y));
        return static_cast<unsigned>(raw.x) | (static_cast<unsigned>(raw.y) << 16);
#else
        return 0;
#endif
    }
    __device__ __forceinline__ static Float8 load8(const __nv_bfloat16 *p, size_t idx8) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
        const uint4 bits = reinterpret_cast<const uint4 *>(p)[idx8];
        const float2 a = unpack(bits.x), b = unpack(bits.y);
        const float2 c = unpack(bits.z), d = unpack(bits.w);
        return {make_float4(a.x, a.y, b.x, b.y), make_float4(c.x, c.y, d.x, d.y)};
#else
        return {};
#endif
    }
    __device__ __forceinline__ static void store8(__nv_bfloat16 *p, size_t idx8, Float8 v) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
        reinterpret_cast<uint4 *>(p)[idx8] = make_uint4(
            pack(v.lo.x, v.lo.y), pack(v.lo.z, v.lo.w),
            pack(v.hi.x, v.hi.y), pack(v.hi.z, v.hi.w));
#endif
    }
};

template <int Width, typename T>
__device__ __forceinline__ void load_io_vectors(const T *p, size_t idx4,
                                               float4 (&values)[Width / 4]) {
    if constexpr (Width == 8) {
        const Float8 pair = IoTraits<T>::load8(p, idx4 / 2);
        values[0] = pair.lo;
        values[1] = pair.hi;
    } else {
        static_assert(Width == 4);
        values[0] = IoTraits<T>::load4(p, idx4);
    }
}

template <int Width, typename T>
__device__ __forceinline__ void store_io_vectors(T *p, size_t idx4,
                                                const float4 (&values)[Width / 4]) {
    if constexpr (Width == 8)
        IoTraits<T>::store8(p, idx4 / 2, {values[0], values[1]});
    else {
        static_assert(Width == 4);
        IoTraits<T>::store4(p, idx4, values[0]);
    }
}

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

// Vectorized interior load + pure-SMEM halo fill for 1-pass padded planes.
// Falls back to scalar mapping only for degenerate pad > H0/W0 edge cases.
template <typename IoT, unsigned H, unsigned W, unsigned THREADS>
__device__ __forceinline__ void load_padded_plane_vec(
    float *__restrict__ real, const IoT *__restrict__ xp,
    unsigned tid, unsigned H0, unsigned W0, unsigned pad, int pad_mode) {
    using Tr = IoTraits<IoT>;
    if (pad == 0u) {
        const bool vec_ok =
            ((reinterpret_cast<uintptr_t>(xp) & (Tr::vec4_align - 1u)) == 0u) && (W % 4u == 0u);
        if (vec_ok) {
            float4 *r4 = reinterpret_cast<float4 *>(real);
            for (unsigned e = tid; e < (H * W) / 4u; e += THREADS)
                r4[e] = Tr::load4(xp, e);
        } else {
            for (unsigned e = tid; e < H * W; e += THREADS)
                real[e] = Tr::load(xp, e);
        }
        return;
    }
    if (pad > H0 || pad > W0 || (pad_mode == 2 && (pad >= H0 || pad >= W0))) {
        for (unsigned e = tid; e < H * W; e += THREADS) {
            const unsigned r = e / W, c = e - r * W;
            real[e] = load_padded_sample_io(xp, r, c, H0, W0, pad, pad_mode);
        }
        return;
    }

    const bool vec_ok =
        ((reinterpret_cast<uintptr_t>(xp) & (Tr::vec4_align - 1u)) == 0u) && ((W0 & 3u) == 0u);
    if (vec_ok) {
        const unsigned w0_4 = W0 >> 2;
        const unsigned total4 = H0 * w0_4;
        for (unsigned e = tid; e < total4; e += THREADS) {
            const unsigned r0 = e / w0_4;
            const unsigned c0 = (e - r0 * w0_4) << 2;
            const float4 v = Tr::load4(xp, e);
            float *dst = real + (r0 + pad) * W + (c0 + pad);
            dst[0] = v.x;
            dst[1] = v.y;
            dst[2] = v.z;
            dst[3] = v.w;
        }
    } else {
        const unsigned total = H0 * W0;
        for (unsigned e = tid; e < total; e += THREADS) {
            const unsigned r0 = e / W0;
            const unsigned c0 = e - r0 * W0;
            real[(r0 + pad) * W + (c0 + pad)] = Tr::load(xp, e);
        }
    }
    __syncthreads();

    const unsigned side_elems = H0 * (2u * pad);
    for (unsigned e = tid; e < side_elems; e += THREADS) {
        const unsigned r0 = e / (2u * pad);
        const unsigned k = e - r0 * (2u * pad);
        const unsigned c = (k < pad) ? k : (W0 + pad + (k - pad));
        const unsigned r = r0 + pad;
        if (pad_mode == 3) {
            real[r * W + c] = 0.f;
        } else {
            const int sc = static_cast<int>(c) - static_cast<int>(pad);
            const int mc = map_pad_coord_io(sc, static_cast<int>(W0), pad_mode);
            real[r * W + c] = real[r * W + static_cast<unsigned>(mc) + pad];
        }
    }
    __syncthreads();

    const unsigned tb_elems = (2u * pad) * W;
    for (unsigned e = tid; e < tb_elems; e += THREADS) {
        const unsigned k = e / W;
        const unsigned c = e - k * W;
        const unsigned r = (k < pad) ? k : (H0 + pad + (k - pad));
        if (pad_mode == 3) {
            real[r * W + c] = 0.f;
        } else {
            const int sr = static_cast<int>(r) - static_cast<int>(pad);
            const int mr = map_pad_coord_io(sr, static_cast<int>(H0), pad_mode);
            real[r * W + c] = real[(static_cast<unsigned>(mr) + pad) * W + c];
        }
    }
}

// Vectorized zero-embed load (H0 x W0 -> H x W) for backward grad_out.
template <typename IoT, unsigned H, unsigned W, unsigned THREADS>
__device__ __forceinline__ void load_zero_embed_vec(
    float *__restrict__ real, const IoT *__restrict__ gop,
    unsigned tid, unsigned H0, unsigned W0, unsigned pad) {
    using Tr = IoTraits<IoT>;
    if (pad == 0u) {
        const bool vec_ok =
            ((reinterpret_cast<uintptr_t>(gop) & (Tr::vec4_align - 1u)) == 0u) && (W % 4u == 0u);
        if (vec_ok) {
            float4 *r4 = reinterpret_cast<float4 *>(real);
            for (unsigned e = tid; e < (H * W) / 4u; e += THREADS)
                r4[e] = Tr::load4(gop, e);
        } else {
            for (unsigned e = tid; e < H * W; e += THREADS)
                real[e] = Tr::load(gop, e);
        }
        return;
    }
    const bool vec_ok =
        ((reinterpret_cast<uintptr_t>(gop) & (Tr::vec4_align - 1u)) == 0u) && ((W0 & 3u) == 0u);
    if (vec_ok) {
        const unsigned w0_4 = W0 >> 2;
        const unsigned total4 = H0 * w0_4;
        for (unsigned e = tid; e < total4; e += THREADS) {
            const unsigned r0 = e / w0_4;
            const unsigned c0 = (e - r0 * w0_4) << 2;
            const float4 v = Tr::load4(gop, e);
            float *dst = real + (r0 + pad) * W + (c0 + pad);
            dst[0] = v.x;
            dst[1] = v.y;
            dst[2] = v.z;
            dst[3] = v.w;
        }
    } else {
        const unsigned total = H0 * W0;
        for (unsigned e = tid; e < total; e += THREADS) {
            const unsigned r0 = e / W0;
            const unsigned c0 = e - r0 * W0;
            real[(r0 + pad) * W + (c0 + pad)] = Tr::load(gop, e);
        }
    }
    const unsigned side_elems = H0 * (2u * pad);
    for (unsigned e = tid; e < side_elems; e += THREADS) {
        const unsigned r0 = e / (2u * pad);
        const unsigned k = e - r0 * (2u * pad);
        const unsigned c = (k < pad) ? k : (W0 + pad + (k - pad));
        real[(r0 + pad) * W + c] = 0.f;
    }
    const unsigned tb_elems = (2u * pad) * W;
    for (unsigned e = tid; e < tb_elems; e += THREADS) {
        const unsigned k = e / W;
        const unsigned c = e - k * W;
        const unsigned r = (k < pad) ? k : (H0 + pad + (k - pad));
        real[r * W + c] = 0.f;
    }
}

// Vectorized center crop store (H x W -> H0 x W0).
template <typename IoT, unsigned H, unsigned W, unsigned THREADS>
__device__ __forceinline__ void store_cropped_plane_vec(
    IoT *__restrict__ op, const float *__restrict__ real,
    unsigned tid, unsigned H0, unsigned W0, unsigned pad) {
    using Tr = IoTraits<IoT>;
    if (pad == 0u) {
        const bool vec_ok =
            ((reinterpret_cast<uintptr_t>(op) & (Tr::vec4_align - 1u)) == 0u) && (W % 4u == 0u);
        if (vec_ok) {
            const float4 *r4 = reinterpret_cast<const float4 *>(real);
            for (unsigned e = tid; e < (H * W) / 4u; e += THREADS)
                Tr::store4(op, e, r4[e]);
        } else {
            for (unsigned e = tid; e < H * W; e += THREADS)
                Tr::store(op, e, real[e]);
        }
        return;
    }
    const bool vec_ok =
        ((reinterpret_cast<uintptr_t>(op) & (Tr::vec4_align - 1u)) == 0u) && ((W0 & 3u) == 0u);
    if (vec_ok) {
        const unsigned w0_4 = W0 >> 2;
        const unsigned total4 = H0 * w0_4;
        for (unsigned e = tid; e < total4; e += THREADS) {
            const unsigned r0 = e / w0_4;
            const unsigned c0 = (e - r0 * w0_4) << 2;
            const float *src = real + (r0 + pad) * W + (c0 + pad);
            Tr::store4(op, e, make_float4(src[0], src[1], src[2], src[3]));
        }
    } else {
        const unsigned total = H0 * W0;
        for (unsigned e = tid; e < total; e += THREADS) {
            const unsigned r0 = e / W0;
            const unsigned c0 = e - r0 * W0;
            Tr::store(op, e, real[(r0 + pad) * W + (c0 + pad)]);
        }
    }
}

// Separable pure-SMEM halo fold + vectorized interior store for backward grad_x.
template <typename IoT, unsigned H, unsigned W, unsigned THREADS>
__device__ __forceinline__ void fold_and_store_grad_x_vec(
    IoT *__restrict__ gxp, float *__restrict__ real,
    unsigned tid, unsigned H0, unsigned W0, unsigned pad, int pad_mode) {
    if (pad == 0u || pad_mode == 3) {
        store_cropped_plane_vec<IoT, H, W, THREADS>(gxp, real, tid, H0, W0, pad);
        return;
    }
    if (pad > H0 || pad > W0 || (pad_mode == 2 && (pad >= H0 || pad >= W0))) {
        using Tr = IoTraits<IoT>;
        const unsigned total = H0 * W0;
        for (unsigned e = tid; e < total; e += THREADS) {
            const unsigned r0 = e / W0, c0 = e - r0 * W0;
            auto row_sum = [&](unsigned r_idx) -> float {
                const float *row_p = real + r_idx * W;
                float s = row_p[c0 + pad];
                if (pad_mode == 0) {
                    if (c0 >= W0 - pad) s += row_p[c0 + pad - W0];
                    if (c0 < pad) s += row_p[c0 + pad + W0];
                } else if (pad_mode == 1) {
                    if (c0 == 0u) for (unsigned p = 0; p < pad; ++p) s += row_p[p];
                    if (c0 + 1u == W0) for (unsigned p = 0; p < pad; ++p) s += row_p[W0 + pad + p];
                } else if (pad_mode == 2) {
                    if (c0 >= 1u && c0 <= pad) s += row_p[pad - c0];
                    if (c0 + 2u <= W0 && (W0 - 2u - c0) < pad) s += row_p[2u * W0 + pad - 2u - c0];
                }
                return s;
            };
            float acc = row_sum(r0 + pad);
            if (pad_mode == 0) {
                if (r0 >= H0 - pad) acc += row_sum(r0 + pad - H0);
                if (r0 < pad) acc += row_sum(r0 + pad + H0);
            } else if (pad_mode == 1) {
                if (r0 == 0u) for (unsigned p = 0; p < pad; ++p) acc += row_sum(p);
                if (r0 + 1u == H0) for (unsigned p = 0; p < pad; ++p) acc += row_sum(H0 + pad + p);
            } else if (pad_mode == 2) {
                if (r0 >= 1u && r0 <= pad) acc += row_sum(pad - r0);
                if (r0 + 2u <= H0 && (H0 - 2u - r0) < pad) acc += row_sum(2u * H0 + pad - 2u - r0);
            }
            Tr::store(gxp, e, acc);
        }
        return;
    }

    for (unsigned c = tid; c < W; c += THREADS) {
        if (pad_mode == 0) {
            for (unsigned p = 0; p < pad; ++p) {
                real[(H0 + p) * W + c] += real[p * W + c];
                real[(pad + p) * W + c] += real[(H0 + pad + p) * W + c];
            }
        } else if (pad_mode == 1) {
            float top_s = 0.f, bot_s = 0.f;
            for (unsigned p = 0; p < pad; ++p) {
                top_s += real[p * W + c];
                bot_s += real[(H0 + pad + p) * W + c];
            }
            real[pad * W + c] += top_s;
            real[(H0 + pad - 1u) * W + c] += bot_s;
        } else {
            for (unsigned p = 0; p < pad; ++p) {
                const unsigned top_dst = pad + (pad - p);
                const unsigned bot_dst = pad + H0 - 2u - p;
                real[top_dst * W + c] += real[p * W + c];
                real[bot_dst * W + c] += real[(H0 + pad + p) * W + c];
            }
        }
    }
    __syncthreads();

    for (unsigned r0 = tid; r0 < H0; r0 += THREADS) {
        float *row = real + (r0 + pad) * W;
        if (pad_mode == 0) {
            for (unsigned p = 0; p < pad; ++p) {
                row[W0 + p] += row[p];
                row[pad + p] += row[W0 + pad + p];
            }
        } else if (pad_mode == 1) {
            float l_s = 0.f, r_s = 0.f;
            for (unsigned p = 0; p < pad; ++p) {
                l_s += row[p];
                r_s += row[W0 + pad + p];
            }
            row[pad] += l_s;
            row[W0 + pad - 1u] += r_s;
        } else {
            for (unsigned p = 0; p < pad; ++p) {
                row[pad + (pad - p)] += row[p];
                row[pad + W0 - 2u - p] += row[W0 + pad + p];
            }
        }
    }
    __syncthreads();

    store_cropped_plane_vec<IoT, H, W, THREADS>(gxp, real, tid, H0, W0, pad);
}

} // namespace converse2d
