#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace converse2d::dx {

template <class SpecT>
struct SpectrumStorageTraits;

template <>
struct SpectrumStorageTraits<float2> {
    static constexpr bool scaled = false;

    template <class C>
    __device__ static __forceinline__ float2 pack(C value, float) {
        return make_float2(value.x, value.y);
    }

    template <class C>
    __device__ static __forceinline__ C unpack(float2 value, float) {
        return C{value.x, value.y};
    }
};

template <>
struct SpectrumStorageTraits<__half2> {
    static constexpr bool scaled = true;

    template <class C>
    __device__ static __forceinline__ __half2 pack(C value, float inv_scale) {
        return __floats2half2_rn(value.x * inv_scale, value.y * inv_scale);
    }

    template <class C>
    __device__ static __forceinline__ C unpack(__half2 value, float scale) {
        const float2 z = __half22float2(value);
        return C{z.x * scale, z.y * scale};
    }

    __device__ static __forceinline__ __half2 from_bits(unsigned bits) {
        return __half2(__half2_raw{static_cast<unsigned short>(bits),
                                   static_cast<unsigned short>(bits >> 16)});
    }

    __device__ static __forceinline__ unsigned to_bits(__half2 value) {
        const __half2_raw raw = value;
        return static_cast<unsigned>(raw.x) | (static_cast<unsigned>(raw.y) << 16);
    }
};

template <unsigned TX, unsigned F>
constexpr unsigned spectrum_peak_count = TX == 16u || TX == 32u ? 0u : TX == 64u ? 2u * F : TX * F;

template <unsigned TX, unsigned F, unsigned Elements, class C>
__device__ __forceinline__ float spectrum_inv_scale(const C* values, unsigned length,
                                                     unsigned tx, unsigned f_lane,
                                                     float* peaks, float* scale) {
    constexpr float kHalfSafeMax = 32768.0f;
    constexpr float kMinScale = 1e-30f;
    float peak = 0.f;
#pragma unroll
    for (unsigned i = 0; i < Elements; ++i) {
        if (tx + i * TX < length)
            peak = fmaxf(peak, fmaxf(fabsf(values[i].x), fabsf(values[i].y)));
    }
    if constexpr (TX == 16u || TX == 32u || TX == 64u) {
        // tx is the minor index in the CTA's linear lane order.
        const unsigned mask = TX == 16u && F % 2u != 0u ? __activemask() : 0xffffffffu;
#pragma unroll
        for (unsigned delta = TX == 16u ? 8u : 16u; delta > 0u; delta >>= 1u)
            peak = fmaxf(peak, __shfl_xor_sync(mask, peak, delta));
        if constexpr (TX == 64u) {
            const unsigned group = 2u * f_lane;
            if ((tx & 31u) == 0u)
                peaks[group + tx / 32u] = peak;
            __syncthreads();
            peak = fmaxf(peaks[group], peaks[group + 1u]);
        }
    } else {
        const unsigned group = f_lane * TX;
        peaks[group + tx] = peak;
        __syncthreads();
        if (tx == 0u) {
            peak = 0.f;
#pragma unroll 1
            for (unsigned i = 0u; i < TX; ++i)
                peak = fmaxf(peak, peaks[group + i]);
        }
        // The compact broadcast can alias any group's input peaks.
        __syncthreads();
        if (tx == 0u)
            peaks[f_lane] = peak > kMinScale ? kHalfSafeMax / peak : 0.f;
        __syncthreads();
    }
    if (tx == 0u && scale)
        *scale = peak > kMinScale ? peak / kHalfSafeMax : 1.f;
    if constexpr (TX == 16u || TX == 32u || TX == 64u)
        return peak > kMinScale ? kHalfSafeMax / peak : 0.f;
    else
        return peaks[f_lane];
}

template <bool Store, unsigned H, unsigned F, unsigned Threads, class SpecT>
__device__ __forceinline__ void transfer_column_tile(SpecT* tile, SpecT* z, unsigned tid,
                                                       unsigned pitch, unsigned half, unsigned v0) {
    using Storage = SpectrumStorageTraits<SpecT>;
    if constexpr (Storage::scaled && F % 4 == 0) {
        if (v0 + F <= half && reinterpret_cast<uintptr_t>(z + v0) % alignof(uint4) == 0) {
            constexpr unsigned vectors = F / 4;
#pragma unroll 1
            for (unsigned e = tid; e < H * vectors; e += Threads) {
                const unsigned row = e / vectors, col = 4 * (e % vectors);
                auto* global = reinterpret_cast<uint4*>(z + row * pitch + v0 + col);
                auto* shared = tile + row * (F + 1) + col;
                if constexpr (Store) {
                    *global = make_uint4(Storage::to_bits(shared[0]), Storage::to_bits(shared[1]),
                                         Storage::to_bits(shared[2]), Storage::to_bits(shared[3]));
                } else {
                    const uint4 bits = *global;
                    shared[0] = Storage::from_bits(bits.x);
                    shared[1] = Storage::from_bits(bits.y);
                    shared[2] = Storage::from_bits(bits.z);
                    shared[3] = Storage::from_bits(bits.w);
                }
            }
            return;
        }
    }
#pragma unroll 1
    for (unsigned e = tid; e < H * F; e += Threads) {
        const unsigned row = e / F, col = e % F;
        if (v0 + col < half) {
            if constexpr (Store)
                z[row * pitch + v0 + col] = tile[row * (F + 1) + col];
            else
                tile[row * (F + 1) + col] = z[row * pitch + v0 + col];
        }
    }
}

} // namespace converse2d::dx
