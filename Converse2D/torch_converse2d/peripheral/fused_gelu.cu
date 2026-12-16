#include "fused_gelu.h"
#include "../runtime/mixed_io.cuh"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <type_traits>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

namespace converse2d::peripheral {
namespace {

int device_sm_count(int dev) {
    static std::atomic<int> cache[64]{};
    if (dev >= 0 && dev < 64) {
        const int v = cache[dev].load(std::memory_order_relaxed);
        if (v > 0) return v;
    }
    int sm = 0;
    if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sm <= 0) {
        sm = 32;
    }
    if (dev >= 0 && dev < 64) {
        cache[dev].store(sm, std::memory_order_relaxed);
    }
    return sm;
}

constexpr float kInvSqrt2 = 0.70710678118654752440f;   // 1 / sqrt(2)
constexpr float kInvSqrt2Pi = 0.39894228040143267794f; // 1 / sqrt(2 * pi)

__device__ __forceinline__ void two_sum_accumulate(float& hi, float& lo, float value) {
    const float s = __fadd_rn(hi, value);
    const float bb = __fsub_rn(s, hi);
    const float err = __fadd_rn(__fsub_rn(hi, __fsub_rn(s, bb)), __fsub_rn(value, bb));
    hi = s;
    lo = __fadd_rn(lo, err);
}

__device__ __forceinline__ float gelu_fwd_exact(float x) {
    return 0.5f * x * (1.0f + erff(x * kInvSqrt2));
}

__device__ __forceinline__ float gelu_bwd_exact(float dy, float x) {
    const float cdf = 0.5f * (1.0f + erff(x * kInvSqrt2));
    const float pdf = kInvSqrt2Pi * expf(-0.5f * x * x);
    return dy * (cdf + x * pdf);
}

__global__ void __launch_bounds__(512) reduce_bias_twosum(
    const float* __restrict__ partials, float* __restrict__ out, int slots, int C) {
    __shared__ float s_hi[16][32];
    __shared__ float s_lo[16][32];
    const int x = int(threadIdx.x);
    const int y = int(threadIdx.y);
    const int c = int(blockIdx.x) * 32 + x;
    float hi = 0.f, lo = 0.f;
    if (c < C) {
        for (int s = y; s < slots; s += 16) {
            const size_t base = (size_t(s) * 2) * C + c;
            two_sum_accumulate(hi, lo, partials[base]);
            two_sum_accumulate(hi, lo, partials[base + C]);
        }
    }
    s_hi[y][x] = hi;
    s_lo[y][x] = lo;
    __syncthreads();
    if (y == 0 && c < C) {
        float thi = 0.f, tlo = 0.f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            two_sum_accumulate(thi, tlo, s_hi[r][x]);
            two_sum_accumulate(thi, tlo, s_lo[r][x]);
        }
        out[c] = __fadd_rn(thi, tlo);
    }
}

// Mode 0: NHWC -> NHWC exact GELU backward + fused deterministic TwoSum d_bias.
// Vector paths reduce the same four-pixel groups before the shared-memory merge.
template <typename IoT, int Width>
__global__ void __launch_bounds__(256) gelu_nhwc_bwd_bias_kernel(
    const IoT* __restrict__ dy_nhwc, const IoT* __restrict__ x_nhwc,
    IoT* __restrict__ dx_nhwc, float* __restrict__ partials, int64_t N, int C) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    if constexpr (std::is_same_v<IoT, __nv_bfloat16>) return;
    else
#endif
    {
        using Traits = converse2d::IoTraits<IoT>;
        __shared__ float s_hi[8][32], s_lo[8][32];
        if constexpr (Width > 1) {
            const int x = int(threadIdx.x), y = int(threadIdx.y);
            constexpr int lanes = 32 / Width;
            const int Cvec = C / Width;
            const int cvec = int(blockIdx.y) * lanes + x;
            const int tid = y * lanes + x;
            const bool active_c = (cvec < Cvec);
            float bhi[Width]{};
            float blo[Width]{};
            if (active_c) {
                const int64_t stride = int64_t(gridDim.x) * 32;
                for (int64_t n = int64_t(blockIdx.x) * 32 + y; n < N; n += stride) {
                    const size_t idx4 = (size_t(n) * Cvec + cvec) * (Width / 4);
                    float4 dyv[Width / 4], xv[Width / 4];
                    converse2d::load_io_vectors<Width>(dy_nhwc, idx4, dyv);
                    converse2d::load_io_vectors<Width>(x_nhwc, idx4, xv);
                    #pragma unroll
                    for (int v = 0; v < Width / 4; ++v) {
                        const float4 d = make_float4(
                            gelu_bwd_exact(dyv[v].x, xv[v].x), gelu_bwd_exact(dyv[v].y, xv[v].y),
                            gelu_bwd_exact(dyv[v].z, xv[v].z), gelu_bwd_exact(dyv[v].w, xv[v].w));
                        dyv[v] = d;
                        if (partials) {
                            two_sum_accumulate(bhi[4*v], blo[4*v], d.x);
                            two_sum_accumulate(bhi[4*v+1], blo[4*v+1], d.y);
                            two_sum_accumulate(bhi[4*v+2], blo[4*v+2], d.z);
                            two_sum_accumulate(bhi[4*v+3], blo[4*v+3], d.w);
                        }
                    }
                    converse2d::store_io_vectors<Width>(dx_nhwc, idx4, dyv);
                }
            }
            if (partials) {
                #pragma unroll
                for (int k = 0; k < Width; ++k) {
                    #pragma unroll
                    for (int off = 2 * lanes; off >= lanes; off >>= 1) {
                        const float oh = __shfl_xor_sync(0xffffffffu, bhi[k], off);
                        const float ol = __shfl_xor_sync(0xffffffffu, blo[k], off);
                        two_sum_accumulate(bhi[k], blo[k], oh);
                        blo[k] = __fadd_rn(blo[k], ol);
                    }
                }
                const int warp = y >> 2;
                if ((y & 3) == 0) {
                    #pragma unroll
                    for (int k = 0; k < Width; ++k) {
                        s_hi[warp][x * Width + k] = bhi[k];
                        s_lo[warp][x * Width + k] = blo[k];
                    }
                }
                __syncthreads();
                if (tid < 32) {
                    const int c = int(blockIdx.y) * 32 + tid;
                    if (c < C) {
                        float thi = 0.f, tlo = 0.f;
                        #pragma unroll
                        for (int w = 0; w < 8; ++w) {
                            two_sum_accumulate(thi, tlo, s_hi[w][tid]);
                            two_sum_accumulate(thi, tlo, s_lo[w][tid]);
                        }
                        partials[(size_t(blockIdx.x) * 2 + 0) * C + c] = thi;
                        partials[(size_t(blockIdx.x) * 2 + 1) * C + c] = tlo;
                    }
                }
            }
        } else {
            const int x = int(threadIdx.x), y = int(threadIdx.y);
            const int c = int(blockIdx.y) * 32 + x;
            float hi = 0.f, lo = 0.f;
            if (c < C) {
                const int64_t stride = int64_t(gridDim.x) * 32;
                for (int64_t n0 = int64_t(blockIdx.x) * 32 + y; n0 < N; n0 += stride) {
                    float dyv[4], xv[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int64_t n = n0 + i * 8;
                        const size_t idx = size_t(n) * C + c;
                        dyv[i] = (n < N) ? Traits::load(dy_nhwc, idx) : 0.f;
                        xv[i] = (n < N) ? Traits::load(x_nhwc, idx) : 0.f;
                    }
                    float dxv[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int64_t n = n0 + i * 8;
                        if (n < N) {
                            const float v = gelu_bwd_exact(dyv[i], xv[i]);
                            Traits::store(dx_nhwc, size_t(n) * C + c, v);
                            dxv[i] = v;
                        } else {
                            dxv[i] = 0.f;
                        }
                    }
                    if (partials) {
                        two_sum_accumulate(hi, lo, __fadd_rn(__fadd_rn(dxv[0], dxv[1]), __fadd_rn(dxv[2], dxv[3])));
                    }
                }
            }
            if (partials) {
                s_hi[y][x] = hi;
                s_lo[y][x] = lo;
                __syncthreads();
                if (y == 0 && c < C) {
                    float thi = 0.f, tlo = 0.f;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        two_sum_accumulate(thi, tlo, s_hi[w][x]);
                        two_sum_accumulate(thi, tlo, s_lo[w][x]);
                    }
                    partials[(size_t(blockIdx.x) * 2 + 0) * C + c] = thi;
                    partials[(size_t(blockIdx.x) * 2 + 1) * C + c] = tlo;
                }
            }
        }
    }
}

template <typename IoT, bool Vec4>
__global__ void __launch_bounds__(256) gelu_nhwc_to_nchw_fwd_kernel(
    const IoT* __restrict__ x_nhwc, IoT* __restrict__ y_nchw, int B, int C, int hw) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    if constexpr (std::is_same_v<IoT, __nv_bfloat16>) return;
    else
#endif
    {
        using Traits = converse2d::IoTraits<IoT>;
        __shared__ float tile[32][33];
        const int p0 = int(blockIdx.x) * 32, c0 = int(blockIdx.y) * 32, b = int(blockIdx.z);
        const size_t nb = size_t(b) * hw;
        if constexpr (Vec4) {
            const int tid = int(threadIdx.y) * 32 + int(threadIdx.x);
            const int p_loc = tid >> 3;
            const int c4_loc = tid & 7;
            const int p = p0 + p_loc;
            const int c4 = (c0 >> 2) + c4_loc;
            const int C4 = C >> 2;
            const int c_l = c4_loc * 4;
            if (p < hw && c4 < C4) {
                const float4 v = Traits::load4(x_nhwc, (nb + p) * C4 + c4);
                tile[p_loc][c_l + 0] = gelu_fwd_exact(v.x);
                tile[p_loc][c_l + 1] = gelu_fwd_exact(v.y);
                tile[p_loc][c_l + 2] = gelu_fwd_exact(v.z);
                tile[p_loc][c_l + 3] = gelu_fwd_exact(v.w);
            } else {
                tile[p_loc][c_l + 0] = 0.f;
                tile[p_loc][c_l + 1] = 0.f;
                tile[p_loc][c_l + 2] = 0.f;
                tile[p_loc][c_l + 3] = 0.f;
            }
            __syncthreads();
            const int c_loc = tid >> 3;
            const int p4_loc = tid & 7;
            const int c = c0 + c_loc;
            const int p4 = (p0 >> 2) + p4_loc;
            const int hw4 = hw >> 2;
            if (c < C && p4 < hw4) {
                const float4 ov = make_float4(
                    tile[p4_loc * 4 + 0][c_loc], tile[p4_loc * 4 + 1][c_loc],
                    tile[p4_loc * 4 + 2][c_loc], tile[p4_loc * 4 + 3][c_loc]);
                Traits::store4(y_nchw, (size_t(b) * C + c) * hw4 + p4, ov);
            }
        } else {
            const int x = int(threadIdx.x), y = int(threadIdx.y);
            const int c_in = c0 + x;
            float xv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int p = p0 + y + i * 8;
                xv[i] = (p < hw && c_in < C) ? Traits::load(x_nhwc, (nb + p) * C + c_in) : 0.f;
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = y + i * 8, p = p0 + row;
                tile[row][x] = (p < hw && c_in < C) ? gelu_fwd_exact(xv[i]) : 0.f;
            }
            __syncthreads();
            const int p_out = p0 + x;
            if (p_out < hw) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int row = y + i * 8, c = c0 + row;
                    if (c < C) Traits::store(y_nchw, (size_t(b) * C + c) * hw + p_out, tile[x][row]);
                }
            }
        }
    }
}

template <typename IoT, bool Vec4>
__global__ void __launch_bounds__(256) gelu_nhwc_to_nchw_bwd_kernel(
    const IoT* __restrict__ dy_nchw, const IoT* __restrict__ x_nhwc,
    IoT* __restrict__ dx_nhwc, float* __restrict__ partials, int B, int C, int hw) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    if constexpr (std::is_same_v<IoT, __nv_bfloat16>) return;
    else
#endif
    {
        using Traits = converse2d::IoTraits<IoT>;
        __shared__ float tile[32][33];
        __shared__ float s_hi[8][32], s_lo[8][32];
        const int c0 = int(blockIdx.y) * 32, b = int(blockIdx.z);
        const int num_ptiles = (hw + 31) >> 5;
        const size_t nb = size_t(b) * hw;
        if constexpr (Vec4) {
            const int tid = int(threadIdx.y) * 32 + int(threadIdx.x);
            const int row_loc = tid >> 3;
            const int col4_loc = tid & 7;
            const int C4 = C >> 2;
            const int hw4 = hw >> 2;
            const int c_ld = c0 + row_loc;
            const int c4 = (c0 >> 2) + col4_loc;
            const int c_l = col4_loc * 4;
            float bhi[4] = {0.f, 0.f, 0.f, 0.f};
            float blo[4] = {0.f, 0.f, 0.f, 0.f};
            for (int pt = int(blockIdx.x); pt < num_ptiles; pt += int(gridDim.x)) {
                const int p0 = pt * 32;
                const int p4_ld = (p0 >> 2) + col4_loc;
                float4 din = make_float4(0.f, 0.f, 0.f, 0.f);
                if (c_ld < C && p4_ld < hw4) {
                    din = Traits::load4(dy_nchw, (size_t(b) * C + c_ld) * hw4 + p4_ld);
                }
                tile[row_loc][c_l + 0] = din.x;
                tile[row_loc][c_l + 1] = din.y;
                tile[row_loc][c_l + 2] = din.z;
                tile[row_loc][c_l + 3] = din.w;
                __syncthreads();
                const int p = p0 + row_loc;
                if (p < hw && c4 < C4) {
                    const float4 gv = make_float4(
                        tile[c_l + 0][row_loc], tile[c_l + 1][row_loc],
                        tile[c_l + 2][row_loc], tile[c_l + 3][row_loc]);
                    const size_t idx4 = (nb + p) * C4 + c4;
                    const float4 xv = Traits::load4(x_nhwc, idx4);
                    const float4 dxv = make_float4(
                        gelu_bwd_exact(gv.x, xv.x), gelu_bwd_exact(gv.y, xv.y),
                        gelu_bwd_exact(gv.z, xv.z), gelu_bwd_exact(gv.w, xv.w));
                    Traits::store4(dx_nhwc, idx4, dxv);
                    if (partials) {
                        two_sum_accumulate(bhi[0], blo[0], dxv.x);
                        two_sum_accumulate(bhi[1], blo[1], dxv.y);
                        two_sum_accumulate(bhi[2], blo[2], dxv.z);
                        two_sum_accumulate(bhi[3], blo[3], dxv.w);
                    }
                }
                __syncthreads();
            }
            if (partials) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    #pragma unroll
                    for (int off = 16; off >= 8; off >>= 1) {
                        const float oh = __shfl_xor_sync(0xffffffffu, bhi[k], off);
                        const float ol = __shfl_xor_sync(0xffffffffu, blo[k], off);
                        two_sum_accumulate(bhi[k], blo[k], oh);
                        blo[k] = __fadd_rn(blo[k], ol);
                    }
                }
                const int warp = row_loc >> 2;
                if ((row_loc & 3) == 0) {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        s_hi[warp][c_l + k] = bhi[k];
                        s_lo[warp][c_l + k] = blo[k];
                    }
                }
                __syncthreads();
                if (tid < 32) {
                    const int c = c0 + tid;
                    if (c < C) {
                        float thi = 0.f, tlo = 0.f;
                        #pragma unroll
                        for (int w = 0; w < 8; ++w) {
                            two_sum_accumulate(thi, tlo, s_hi[w][tid]);
                            two_sum_accumulate(thi, tlo, s_lo[w][tid]);
                        }
                        const size_t slot = (size_t(b) * gridDim.x + blockIdx.x) * 2;
                        partials[(slot + 0) * C + c] = thi;
                        partials[(slot + 1) * C + c] = tlo;
                    }
                }
            }
        } else {
            const int x = int(threadIdx.x), y = int(threadIdx.y);
            const int c_in = c0 + x;
            float bhi = 0.f, blo = 0.f;
            for (int pt = int(blockIdx.x); pt < num_ptiles; pt += int(gridDim.x)) {
                const int p0 = pt * 32, p_in = p0 + x;
                float din[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int c = c0 + y + i * 8;
                    din[i] = (p_in < hw && c < C) ? Traits::load(dy_nchw, (size_t(b) * C + c) * hw + p_in) : 0.f;
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    tile[y + i * 8][x] = din[i];
                }
                __syncthreads();
                if (c_in < C) {
                    float gv[4], xv[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int row = y + i * 8, p = p0 + row;
                        gv[i] = tile[x][row];
                        xv[i] = (p < hw) ? Traits::load(x_nhwc, (nb + p) * C + c_in) : 0.f;
                    }
                    float dxv[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int p = p0 + y + i * 8;
                        if (p < hw) {
                            const float v = gelu_bwd_exact(gv[i], xv[i]);
                            Traits::store(dx_nhwc, (nb + p) * C + c_in, v);
                            dxv[i] = v;
                        } else {
                            dxv[i] = 0.f;
                        }
                    }
                    if (partials) {
                        two_sum_accumulate(bhi, blo, __fadd_rn(__fadd_rn(dxv[0], dxv[1]), __fadd_rn(dxv[2], dxv[3])));
                    }
                }
                __syncthreads();
            }
            if (partials) {
                s_hi[y][x] = bhi;
                s_lo[y][x] = blo;
                __syncthreads();
                if (y == 0 && c_in < C) {
                    float thi = 0.f, tlo = 0.f;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        two_sum_accumulate(thi, tlo, s_hi[w][x]);
                        two_sum_accumulate(thi, tlo, s_lo[w][x]);
                    }
                    const size_t slot = (size_t(b) * gridDim.x + blockIdx.x) * 2;
                    partials[(slot + 0) * C + c_in] = thi;
                    partials[(slot + 1) * C + c_in] = tlo;
                }
            }
        }
    }
}

template <typename IoT, bool Vec4>
__global__ void __launch_bounds__(256) gelu_nchw_to_nhwc_fwd_kernel(
    const IoT* __restrict__ x_nchw, IoT* __restrict__ y_nhwc, int B, int C, int hw) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    if constexpr (std::is_same_v<IoT, __nv_bfloat16>) return;
    else
#endif
    {
        using Traits = converse2d::IoTraits<IoT>;
        __shared__ float tile[32][33];
        const int p0 = int(blockIdx.x) * 32, c0 = int(blockIdx.y) * 32, b = int(blockIdx.z);
        const size_t nb = size_t(b) * hw;
        if constexpr (Vec4) {
            const int tid = int(threadIdx.y) * 32 + int(threadIdx.x);
            const int c_loc = tid >> 3;
            const int p4_loc = tid & 7;
            const int c = c0 + c_loc;
            const int p4 = (p0 >> 2) + p4_loc;
            const int hw4 = hw >> 2;
            const int p_l = p4_loc * 4;
            if (c < C && p4 < hw4) {
                const float4 v = Traits::load4(x_nchw, (size_t(b) * C + c) * hw4 + p4);
                tile[c_loc][p_l + 0] = gelu_fwd_exact(v.x);
                tile[c_loc][p_l + 1] = gelu_fwd_exact(v.y);
                tile[c_loc][p_l + 2] = gelu_fwd_exact(v.z);
                tile[c_loc][p_l + 3] = gelu_fwd_exact(v.w);
            } else {
                tile[c_loc][p_l + 0] = 0.f;
                tile[c_loc][p_l + 1] = 0.f;
                tile[c_loc][p_l + 2] = 0.f;
                tile[c_loc][p_l + 3] = 0.f;
            }
            __syncthreads();
            const int p_loc = tid >> 3;
            const int c4_loc = tid & 7;
            const int p = p0 + p_loc;
            const int c4 = (c0 >> 2) + c4_loc;
            const int C4 = C >> 2;
            if (p < hw && c4 < C4) {
                const float4 ov = make_float4(
                    tile[c4_loc * 4 + 0][p_loc], tile[c4_loc * 4 + 1][p_loc],
                    tile[c4_loc * 4 + 2][p_loc], tile[c4_loc * 4 + 3][p_loc]);
                Traits::store4(y_nhwc, (nb + p) * C4 + c4, ov);
            }
        } else {
            const int x = int(threadIdx.x), y = int(threadIdx.y);
            const int p_in = p0 + x;
            float xv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int c = c0 + y + i * 8;
                xv[i] = (p_in < hw && c < C) ? Traits::load(x_nchw, (size_t(b) * C + c) * hw + p_in) : 0.f;
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = y + i * 8, c = c0 + row;
                tile[row][x] = (p_in < hw && c < C) ? gelu_fwd_exact(xv[i]) : 0.f;
            }
            __syncthreads();
            const int c_out = c0 + x;
            if (c_out < C) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int row = y + i * 8, p = p0 + row;
                    if (p < hw) Traits::store(y_nhwc, (nb + p) * C + c_out, tile[x][row]);
                }
            }
        }
    }
}

template <typename IoT, bool Vec4>
__global__ void __launch_bounds__(256) gelu_nchw_to_nhwc_bwd_kernel(
    const IoT* __restrict__ dy_nhwc, const IoT* __restrict__ x_nchw,
    IoT* __restrict__ dx_nchw, int B, int C, int hw) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    if constexpr (std::is_same_v<IoT, __nv_bfloat16>) return;
    else
#endif
    {
        using Traits = converse2d::IoTraits<IoT>;
        __shared__ float tile[32][33];
        const int p0 = int(blockIdx.x) * 32, c0 = int(blockIdx.y) * 32, b = int(blockIdx.z);
        const size_t nb = size_t(b) * hw;
        if constexpr (Vec4) {
            const int tid = int(threadIdx.y) * 32 + int(threadIdx.x);
            const int p_loc = tid >> 3;
            const int c4_loc = tid & 7;
            const int p = p0 + p_loc;
            const int c4 = (c0 >> 2) + c4_loc;
            const int C4 = C >> 2;
            const int c_l = c4_loc * 4;
            float4 din = make_float4(0.f, 0.f, 0.f, 0.f);
            if (p < hw && c4 < C4) {
                din = Traits::load4(dy_nhwc, (nb + p) * C4 + c4);
            }
            tile[p_loc][c_l + 0] = din.x;
            tile[p_loc][c_l + 1] = din.y;
            tile[p_loc][c_l + 2] = din.z;
            tile[p_loc][c_l + 3] = din.w;
            __syncthreads();
            const int c_loc = tid >> 3;
            const int p4_loc = tid & 7;
            const int c = c0 + c_loc;
            const int p4 = (p0 >> 2) + p4_loc;
            const int hw4 = hw >> 2;
            if (c < C && p4 < hw4) {
                const float4 gv = make_float4(
                    tile[p4_loc * 4 + 0][c_loc], tile[p4_loc * 4 + 1][c_loc],
                    tile[p4_loc * 4 + 2][c_loc], tile[p4_loc * 4 + 3][c_loc]);
                const size_t idx4 = (size_t(b) * C + c) * hw4 + p4;
                const float4 xv = Traits::load4(x_nchw, idx4);
                Traits::store4(dx_nchw, idx4, make_float4(
                    gelu_bwd_exact(gv.x, xv.x), gelu_bwd_exact(gv.y, xv.y),
                    gelu_bwd_exact(gv.z, xv.z), gelu_bwd_exact(gv.w, xv.w)));
            }
        } else {
            const int x = int(threadIdx.x), y = int(threadIdx.y);
            const int c_in = c0 + x;
            float din[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int p = p0 + y + i * 8;
                din[i] = (p < hw && c_in < C) ? Traits::load(dy_nhwc, (nb + p) * C + c_in) : 0.f;
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                tile[y + i * 8][x] = din[i];
            }
            __syncthreads();
            const int p_out = p0 + x;
            if (p_out < hw) {
                float gv[4], xv[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int row = y + i * 8, c = c0 + row;
                    gv[i] = tile[x][row];
                    xv[i] = (c < C) ? Traits::load(x_nchw, (size_t(b) * C + c) * hw + p_out) : 0.f;
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int c = c0 + y + i * 8;
                    if (c < C) {
                        Traits::store(dx_nchw, (size_t(b) * C + c) * hw + p_out, gelu_bwd_exact(gv[i], xv[i]));
                    }
                }
            }
        }
    }
}

template <class Fn>
void dispatch_gelu_io(at::ScalarType st, Fn&& fn) {
    if (st == at::kFloat) {
        fn(static_cast<float*>(nullptr));
    } else if (st == at::kHalf) {
        fn(static_cast<__half*>(nullptr));
    } else if (st == at::kBFloat16) {
        fn(static_cast<__nv_bfloat16*>(nullptr));
    } else {
        TORCH_CHECK(false, "Unsupported dtype in fused_gelu");
    }
}

} // namespace

std::tuple<at::Tensor, at::Tensor> fused_gelu_nhwc_bwd_bias_cuda(
    const at::Tensor& dy_nhwc, const at::Tensor& x_nhwc, bool needs_bias) {
    const int64_t N = x_nhwc.size(0);
    const int C = int(x_nhwc.size(1));
    auto dx_nhwc = at::empty(x_nhwc.sizes(), x_nhwc.options());
    const auto fp32_opts = x_nhwc.options().dtype(at::kFloat);
    at::Tensor db;
    if (needs_bias) db = at::zeros({C}, fp32_opts);
    if (x_nhwc.numel() == 0) return {dx_nhwc, db};

    const int ctiles = (C + 31) / 32;
    const int sm = device_sm_count(x_nhwc.get_device());
    const int target_bn = (sm * 12 + ctiles - 1) / std::max(ctiles, 1);
    const int max_bn = std::max(256, std::min(1024, target_bn));
    const int num_ntiles = int((N + 31) / 32);
    const int blocks_n = needs_bias
        ? std::clamp(target_bn, 1, std::min(num_ntiles, max_bn))
        : std::clamp(num_ntiles, 1, 4096);
    at::Tensor partials;
    if (needs_bias) partials = at::empty({blocks_n, 2, C}, fp32_opts);
    const dim3 grid{static_cast<unsigned>(blocks_n), static_cast<unsigned>(ctiles)};
    const auto stream = c10::cuda::getCurrentCUDAStream(x_nhwc.get_device());
    dispatch_gelu_io(x_nhwc.scalar_type(), [&](auto* tag) {
        using IoT = std::remove_pointer_t<decltype(tag)>;
        constexpr uintptr_t mask = converse2d::IoTraits<IoT>::vec4_align - 1u;
        const bool vec4 = (C % 4 == 0) &&
            ((reinterpret_cast<uintptr_t>(dy_nhwc.const_data_ptr()) & mask) == 0u) &&
            ((reinterpret_cast<uintptr_t>(x_nhwc.const_data_ptr()) & mask) == 0u) &&
            ((reinterpret_cast<uintptr_t>(dx_nhwc.data_ptr()) & mask) == 0u);
        const auto launch = [&](auto tag) {
            constexpr int Width = decltype(tag)::value;
            const dim3 block(32 / Width, Width == 1 ? 8 : 32);
            gelu_nhwc_bwd_bias_kernel<IoT, Width><<<grid, block, 0, stream>>>(
                static_cast<const IoT*>(dy_nhwc.const_data_ptr()),
                static_cast<const IoT*>(x_nhwc.const_data_ptr()),
                static_cast<IoT*>(dx_nhwc.data_ptr()),
                needs_bias ? partials.data_ptr<float>() : nullptr, N, C);
        };
        if (vec4) {
            launch(std::integral_constant<int, 4>{});
        } else {
            launch(std::integral_constant<int, 1>{});
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (needs_bias) {
        const dim3 rgrid{static_cast<unsigned>(ctiles)};
        const dim3 rblock(32, 16);
        reduce_bias_twosum<<<rgrid, rblock, 0, stream>>>(
            partials.const_data_ptr<float>(), db.data_ptr<float>(), blocks_n, C);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {dx_nhwc, db};
}

at::Tensor fused_gelu_nhwc_to_nchw_fwd_cuda(
    const at::Tensor& x_nhwc, int64_t B, int64_t H, int64_t W, at::Tensor* out_opt) {
    const int C = int(x_nhwc.size(1));
    auto y_nchw = (out_opt && out_opt->defined()) ? *out_opt : at::empty({B, C, H, W}, x_nhwc.options());
    if (y_nchw.numel() == 0) return y_nchw;
    const int hw = int(H * W);
    const dim3 grid(unsigned((hw + 31) / 32), unsigned((C + 31) / 32), unsigned(B));
    const dim3 block(32, 8);
    const auto stream = c10::cuda::getCurrentCUDAStream(x_nhwc.get_device());
    dispatch_gelu_io(x_nhwc.scalar_type(), [&](auto* tag) {
        using IoT = std::remove_pointer_t<decltype(tag)>;
        constexpr uintptr_t mask = converse2d::IoTraits<IoT>::vec4_align - 1u;
        const bool vec4 = (C % 4 == 0) && (hw % 4 == 0) &&
            ((reinterpret_cast<uintptr_t>(x_nhwc.const_data_ptr()) & mask) == 0u) &&
            ((reinterpret_cast<uintptr_t>(y_nchw.data_ptr()) & mask) == 0u);
        if (vec4) {
            gelu_nhwc_to_nchw_fwd_kernel<IoT, true><<<grid, block, 0, stream>>>(
                static_cast<const IoT*>(x_nhwc.const_data_ptr()),
                static_cast<IoT*>(y_nchw.data_ptr()), int(B), C, hw);
        } else {
            gelu_nhwc_to_nchw_fwd_kernel<IoT, false><<<grid, block, 0, stream>>>(
                static_cast<const IoT*>(x_nhwc.const_data_ptr()),
                static_cast<IoT*>(y_nchw.data_ptr()), int(B), C, hw);
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y_nchw;
}

std::tuple<at::Tensor, at::Tensor> fused_gelu_nhwc_to_nchw_bwd_cuda(
    const at::Tensor& dy_nchw, const at::Tensor& x_nhwc, bool needs_bias) {
    const int B = int(dy_nchw.size(0));
    const int C = int(dy_nchw.size(1));
    const int hw = int(dy_nchw.size(2) * dy_nchw.size(3));
    auto dx_nhwc = at::empty(x_nhwc.sizes(), x_nhwc.options());
    const auto fp32_opts = x_nhwc.options().dtype(at::kFloat);
    at::Tensor db;
    if (needs_bias) db = at::zeros({C}, fp32_opts);
    if (dy_nchw.numel() == 0) return {dx_nhwc, db};

    const int num_ptiles = (hw + 31) / 32;
    const int ctiles = (C + 31) / 32;
    const int sm = device_sm_count(dy_nchw.get_device());
    const int target_bx = (sm * 8 + B * ctiles - 1) / std::max(B * ctiles, 1);
    const int max_bx = std::max(64, std::min(256, target_bx));
    const int blocks_x = needs_bias ? std::clamp(target_bx, 1, std::min(num_ptiles, max_bx)) : num_ptiles;
    const int slots = B * blocks_x;
    at::Tensor partials;
    if (needs_bias) partials = at::empty({slots, 2, C}, fp32_opts);
    const dim3 grid{static_cast<unsigned>(blocks_x), static_cast<unsigned>(ctiles), static_cast<unsigned>(B)};
    const dim3 block(32, 8);
    const auto stream = c10::cuda::getCurrentCUDAStream(dy_nchw.get_device());
    dispatch_gelu_io(x_nhwc.scalar_type(), [&](auto* tag) {
        using IoT = std::remove_pointer_t<decltype(tag)>;
        constexpr uintptr_t mask = converse2d::IoTraits<IoT>::vec4_align - 1u;
        const bool vec4 = (C % 4 == 0) && (hw % 4 == 0) &&
            ((reinterpret_cast<uintptr_t>(dy_nchw.const_data_ptr()) & mask) == 0u) &&
            ((reinterpret_cast<uintptr_t>(x_nhwc.const_data_ptr()) & mask) == 0u) &&
            ((reinterpret_cast<uintptr_t>(dx_nhwc.data_ptr()) & mask) == 0u);
        if (vec4) {
            gelu_nhwc_to_nchw_bwd_kernel<IoT, true><<<grid, block, 0, stream>>>(
                static_cast<const IoT*>(dy_nchw.const_data_ptr()),
                static_cast<const IoT*>(x_nhwc.const_data_ptr()),
                static_cast<IoT*>(dx_nhwc.data_ptr()),
                needs_bias ? partials.data_ptr<float>() : nullptr, B, C, hw);
        } else {
            gelu_nhwc_to_nchw_bwd_kernel<IoT, false><<<grid, block, 0, stream>>>(
                static_cast<const IoT*>(dy_nchw.const_data_ptr()),
                static_cast<const IoT*>(x_nhwc.const_data_ptr()),
                static_cast<IoT*>(dx_nhwc.data_ptr()),
                needs_bias ? partials.data_ptr<float>() : nullptr, B, C, hw);
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (needs_bias) {
        const dim3 rgrid{static_cast<unsigned>(ctiles)};
        const dim3 rblock(32, 16);
        reduce_bias_twosum<<<rgrid, rblock, 0, stream>>>(
            partials.const_data_ptr<float>(), db.data_ptr<float>(), slots, C);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {dx_nhwc, db};
}

at::Tensor fused_gelu_nchw_to_nhwc_fwd_cuda(const at::Tensor& x_nchw) {
    const int B = int(x_nchw.size(0));
    const int C = int(x_nchw.size(1));
    const int hw = int(x_nchw.size(2) * x_nchw.size(3));
    auto y_nhwc = at::empty({int64_t(B) * hw, C}, x_nchw.options());
    if (y_nhwc.numel() == 0) return y_nhwc;
    const dim3 grid(unsigned((hw + 31) / 32), unsigned((C + 31) / 32), unsigned(B));
    const dim3 block(32, 8);
    const auto stream = c10::cuda::getCurrentCUDAStream(x_nchw.get_device());
    dispatch_gelu_io(x_nchw.scalar_type(), [&](auto* tag) {
        using IoT = std::remove_pointer_t<decltype(tag)>;
        constexpr uintptr_t mask = converse2d::IoTraits<IoT>::vec4_align - 1u;
        const bool vec4 = (C % 4 == 0) && (hw % 4 == 0) &&
            ((reinterpret_cast<uintptr_t>(x_nchw.const_data_ptr()) & mask) == 0u) &&
            ((reinterpret_cast<uintptr_t>(y_nhwc.data_ptr()) & mask) == 0u);
        if (vec4) {
            gelu_nchw_to_nhwc_fwd_kernel<IoT, true><<<grid, block, 0, stream>>>(
                static_cast<const IoT*>(x_nchw.const_data_ptr()),
                static_cast<IoT*>(y_nhwc.data_ptr()), B, C, hw);
        } else {
            gelu_nchw_to_nhwc_fwd_kernel<IoT, false><<<grid, block, 0, stream>>>(
                static_cast<const IoT*>(x_nchw.const_data_ptr()),
                static_cast<IoT*>(y_nhwc.data_ptr()), B, C, hw);
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y_nhwc;
}

at::Tensor fused_gelu_nchw_to_nhwc_bwd_cuda(
    const at::Tensor& dy_nhwc, const at::Tensor& x_nchw, at::Tensor* out_opt) {
    const int B = int(x_nchw.size(0));
    const int C = int(x_nchw.size(1));
    const int hw = int(x_nchw.size(2) * x_nchw.size(3));
    auto dx_nchw = (out_opt && out_opt->defined()) ? *out_opt : at::empty(x_nchw.sizes(), x_nchw.options());
    if (dx_nchw.numel() == 0) return dx_nchw;
    const dim3 grid(unsigned((hw + 31) / 32), unsigned((C + 31) / 32), unsigned(B));
    const dim3 block(32, 8);
    const auto stream = c10::cuda::getCurrentCUDAStream(x_nchw.get_device());
    dispatch_gelu_io(x_nchw.scalar_type(), [&](auto* tag) {
        using IoT = std::remove_pointer_t<decltype(tag)>;
        constexpr uintptr_t mask = converse2d::IoTraits<IoT>::vec4_align - 1u;
        const bool vec4 = (C % 4 == 0) && (hw % 4 == 0) &&
            ((reinterpret_cast<uintptr_t>(dy_nhwc.const_data_ptr()) & mask) == 0u) &&
            ((reinterpret_cast<uintptr_t>(x_nchw.const_data_ptr()) & mask) == 0u) &&
            ((reinterpret_cast<uintptr_t>(dx_nchw.data_ptr()) & mask) == 0u);
        if (vec4) {
            gelu_nchw_to_nhwc_bwd_kernel<IoT, true><<<grid, block, 0, stream>>>(
                static_cast<const IoT*>(dy_nhwc.const_data_ptr()),
                static_cast<const IoT*>(x_nchw.const_data_ptr()),
                static_cast<IoT*>(dx_nchw.data_ptr()), B, C, hw);
        } else {
            gelu_nchw_to_nhwc_bwd_kernel<IoT, false><<<grid, block, 0, stream>>>(
                static_cast<const IoT*>(dy_nhwc.const_data_ptr()),
                static_cast<const IoT*>(x_nchw.const_data_ptr()),
                static_cast<IoT*>(dx_nchw.data_ptr()), B, C, hw);
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dx_nchw;
}

} // namespace converse2d::peripheral
