#include "alpha_residual.h"
#include "../core/mixed_io.cuh"
#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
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

__device__ __forceinline__ void two_sum_accumulate(float& hi, float& lo, float value) {
    const float s = __fadd_rn(hi, value);
    const float bb = __fsub_rn(s, hi);
    const float err = __fadd_rn(__fsub_rn(hi, __fsub_rn(s, bb)), __fsub_rn(value, bb));
    hi = s;
    lo = __fadd_rn(lo, err);
}

__global__ void alpha_residual_forward(
    const float* alpha, const float* branch, const float* residual, float* output,
    int64_t total, int64_t channels, int64_t height, int64_t width,
    int64_t stride_n, int64_t stride_c, int64_t stride_h, int64_t stride_w) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += int64_t(blockDim.x) * gridDim.x) {
        const int64_t x = i % width;
        const int64_t y = (i / width) % height;
        const int64_t c = (i / (height * width)) % channels;
        const int64_t n = i / (channels * height * width);
        const int64_t offset = n * stride_n + c * stride_c + y * stride_h + x * stride_w;
        // Both Python operations round to FP32. Explicit intrinsics prevent
        // contraction into an FMA even with the normal optimizing compiler.
        const float product = __fmul_rn(alpha[c], branch[i]);
        output[i] = __fadd_rn(product, residual[offset]);
    }
}

template<bool Vectorized>
__global__ void __launch_bounds__(256) alpha_residual_bwd_nchw(
    const float* __restrict__ g, const float* __restrict__ alpha,
    const float* __restrict__ branch, float* __restrict__ gb,
    float* __restrict__ partials, int C, int hw) {
    __shared__ float s_hi[8], s_lo[8];
    const int c = int(blockIdx.y);
    const int b = int(blockIdx.z);
    const float a = alpha ? alpha[c] : 0.f;
    const int elements = Vectorized ? (hw >> 2) : hw;
    const int tid = int(threadIdx.x);
    const int stride = int(gridDim.x) * 256;
    float hi = 0.f, lo = 0.f;
    const size_t base = (size_t(b) * C + c) * hw;
    if constexpr (Vectorized) {
        const float4* gp = reinterpret_cast<const float4*>(g + base);
        const float4* bp = branch ? reinterpret_cast<const float4*>(branch + base) : nullptr;
        float4* gbp = gb ? reinterpret_cast<float4*>(gb + base) : nullptr;
        for (int j = int(blockIdx.x) * 256 + tid; j < elements; j += stride) {
            const float4 gv = gp[j];
            if (gbp) {
                gbp[j] = make_float4(__fmul_rn(gv.x, a), __fmul_rn(gv.y, a),
                                     __fmul_rn(gv.z, a), __fmul_rn(gv.w, a));
            }
            if (partials) {
                const float4 bv = bp[j];
                const float p0 = __fmul_rn(gv.x, bv.x);
                const float p1 = __fmul_rn(gv.y, bv.y);
                const float p2 = __fmul_rn(gv.z, bv.z);
                const float p3 = __fmul_rn(gv.w, bv.w);
                two_sum_accumulate(hi, lo, __fadd_rn(__fadd_rn(p0, p1), __fadd_rn(p2, p3)));
            }
        }
    } else {
        const float* gp = g + base;
        const float* bp = branch ? (branch + base) : nullptr;
        float* gbp = gb ? (gb + base) : nullptr;
        for (int j = int(blockIdx.x) * 256 + tid; j < elements; j += stride) {
            const float gv = gp[j];
            if (gbp) gbp[j] = __fmul_rn(gv, a);
            if (partials) two_sum_accumulate(hi, lo, __fmul_rn(gv, bp[j]));
        }
    }
    if (partials) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ohi = __shfl_xor_sync(0xffffffffu, hi, off);
            const float olo = __shfl_xor_sync(0xffffffffu, lo, off);
            two_sum_accumulate(hi, lo, ohi);
            lo = __fadd_rn(lo, olo);
        }
        const int lane = tid & 31, warp = tid >> 5;
        if (lane == 0) { s_hi[warp] = hi; s_lo[warp] = lo; }
        __syncthreads();
        if (tid == 0) {
            float thi = 0.f, tlo = 0.f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                two_sum_accumulate(thi, tlo, s_hi[w]);
                two_sum_accumulate(thi, tlo, s_lo[w]);
            }
            const size_t slot = size_t(b) * gridDim.x + blockIdx.x;
            partials[(slot * 2 + 0) * C + c] = thi;
            partials[(slot * 2 + 1) * C + c] = tlo;
        }
    }
}

__global__ void __launch_bounds__(512) reduce_channel_twosum(
    const float* __restrict__ partials, float* __restrict__ out0, float* __restrict__ out1,
    int slots, int C, int num_outputs) {
    __shared__ float s_hi[16][32];
    __shared__ float s_lo[16][32];
    const int k = int(blockIdx.y);
    float* out = (k == 0) ? out0 : out1;
    if (!out) return;
    const int x = int(threadIdx.x);
    const int y = int(threadIdx.y);
    const int c = int(blockIdx.x) * 32 + x;
    float hi = 0.f, lo = 0.f;
    if (c < C) {
        const int stride_slot = num_outputs * 2;
        for (int s = y; s < slots; s += 16) {
            const size_t base = (size_t(s) * stride_slot + k * 2) * C + c;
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

// NHWC-branch -> NCHW-out fused alpha_residual forward (32x32 SMEM tiled transpose,
// SMEM-cached alpha and 4-way register prefetching for memory-level parallelism).
template <typename BranchT, typename ResT>
__device__ __forceinline__ void alpha_res_nhwc_fwd_impl(
    const float* __restrict__ alpha, const BranchT* __restrict__ branch_nhwc,
    const ResT* __restrict__ residual_nchw, ResT* __restrict__ out_nchw,
    int B, int C, int hw) {
    using BTraits = converse2d::IoTraits<BranchT>;
    using RTraits = converse2d::IoTraits<ResT>;
    __shared__ float tile[32][33];
    __shared__ float s_a[32];
    const int x = int(threadIdx.x);
    const int y = int(threadIdx.y);
    const int p0 = int(blockIdx.x) * 32;
    const int c0 = int(blockIdx.y) * 32;
    const int b = int(blockIdx.z);
    const int c_in = c0 + x;
    if (y == 0) s_a[x] = (c_in < C) ? alpha[c_in] : 0.f;
    const size_t nhwc_batch = size_t(b) * hw;
    float bv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int p = p0 + y + i * 8;
        bv[i] = (p < hw && c_in < C) ? BTraits::load(branch_nhwc, (nhwc_batch + p) * C + c_in) : 0.f;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        tile[y + i * 8][x] = bv[i];
    }
    __syncthreads();
    const int p_out = p0 + x;
    if (p_out < hw) {
        float rv[4], tv[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = y + i * 8;
            const int c = c0 + row;
            rv[i] = (c < C) ? RTraits::load(residual_nchw, (size_t(b) * C + c) * hw + p_out) : 0.f;
            tv[i] = tile[x][row];
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = y + i * 8;
            const int c = c0 + row;
            if (c < C) {
                const size_t idx = (size_t(b) * C + c) * hw + p_out;
                RTraits::store(out_nchw, idx, __fadd_rn(__fmul_rn(s_a[row], tv[i]), rv[i]));
            }
        }
    }
}

template <typename BranchT, typename ResT>
__global__ void __launch_bounds__(256) alpha_res_nhwc_fwd_kernel(
    const float* __restrict__ alpha, const BranchT* __restrict__ branch_nhwc,
    const ResT* __restrict__ residual_nchw, ResT* __restrict__ out_nchw,
    int B, int C, int hw) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    if constexpr (std::is_same_v<BranchT, __nv_bfloat16> || std::is_same_v<ResT, __nv_bfloat16>) return;
    else
#endif
    alpha_res_nhwc_fwd_impl<BranchT, ResT>(alpha, branch_nhwc, residual_nchw, out_nchw, B, C, hw);
}

template <typename BranchT, typename GradT>
__device__ __forceinline__ void alpha_res_nhwc_bwd_impl(
    const GradT* __restrict__ g_nchw, const float* __restrict__ alpha,
    const BranchT* __restrict__ branch_nhwc, BranchT* __restrict__ db_nhwc,
    float* __restrict__ partials, int B, int C, int hw,
    bool needs_alpha, bool needs_bias) {
    using BTraits = converse2d::IoTraits<BranchT>;
    using GTraits = converse2d::IoTraits<GradT>;
    __shared__ float tile[32][33];
    __shared__ float s_a[32];
    __shared__ float s_red[4][8][32];
    const int x = int(threadIdx.x), y = int(threadIdx.y);
    const int c0 = int(blockIdx.y) * 32, c_in = c0 + x;
    const int b = int(blockIdx.z);
    if (y == 0) s_a[x] = (c_in < C) ? alpha[c_in] : 0.f;
    __syncthreads();
    const float a = s_a[x];

    float ahi = 0.f, alo = 0.f, bhi = 0.f, blo = 0.f;
    const int num_ptiles = (hw + 31) >> 5;
    const size_t nhwc_batch = size_t(b) * hw;
    for (int pt = int(blockIdx.x); pt < num_ptiles; pt += int(gridDim.x)) {
        const int p0 = pt * 32, p_in = p0 + x;
        float gin[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = c0 + y + i * 8;
            gin[i] = (p_in < hw && c < C) ? GTraits::load(g_nchw, (size_t(b) * C + c) * hw + p_in) : 0.f;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            tile[y + i * 8][x] = gin[i];
        }
        __syncthreads();
        if (c_in < C) {
            float gv[4], bv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = y + i * 8, p = p0 + row;
                gv[i] = tile[x][row];
                bv[i] = (needs_alpha && p < hw) ? BTraits::load(branch_nhwc, (nhwc_batch + p) * C + c_in) : 0.f;
            }
            float pa[4], pb[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int p = p0 + y + i * 8;
                if (p < hw) {
                    const float dbv = __fmul_rn(gv[i], a);
                    if (db_nhwc) BTraits::store(db_nhwc, (nhwc_batch + p) * C + c_in, dbv);
                    pa[i] = needs_alpha ? __fmul_rn(gv[i], bv[i]) : 0.f;
                    pb[i] = needs_bias ? dbv : 0.f;
                } else {
                    pa[i] = 0.f;
                    pb[i] = 0.f;
                }
            }
            if (needs_alpha) {
                two_sum_accumulate(ahi, alo, __fadd_rn(__fadd_rn(pa[0], pa[1]), __fadd_rn(pa[2], pa[3])));
            }
            if (needs_bias) {
                two_sum_accumulate(bhi, blo, __fadd_rn(__fadd_rn(pb[0], pb[1]), __fadd_rn(pb[2], pb[3])));
            }
        }
        __syncthreads();
    }
    if (partials) {
        s_red[0][y][x] = ahi; s_red[1][y][x] = alo;
        s_red[2][y][x] = bhi; s_red[3][y][x] = blo;
        __syncthreads();
        if (y == 0 && c_in < C) {
            float ta_hi = 0.f, ta_lo = 0.f, tb_hi = 0.f, tb_lo = 0.f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (needs_alpha) {
                    two_sum_accumulate(ta_hi, ta_lo, s_red[0][w][x]);
                    two_sum_accumulate(ta_hi, ta_lo, s_red[1][w][x]);
                }
                if (needs_bias) {
                    two_sum_accumulate(tb_hi, tb_lo, s_red[2][w][x]);
                    two_sum_accumulate(tb_hi, tb_lo, s_red[3][w][x]);
                }
            }
            const size_t slot = (size_t(b) * gridDim.x + blockIdx.x) * 4;
            partials[(slot + 0) * C + c_in] = ta_hi;
            partials[(slot + 1) * C + c_in] = ta_lo;
            partials[(slot + 2) * C + c_in] = tb_hi;
            partials[(slot + 3) * C + c_in] = tb_lo;
        }
    }
}

template <typename BranchT, typename GradT>
__global__ void __launch_bounds__(256) alpha_res_nhwc_bwd_kernel(
    const GradT* __restrict__ g_nchw, const float* __restrict__ alpha,
    const BranchT* __restrict__ branch_nhwc, BranchT* __restrict__ db_nhwc,
    float* __restrict__ partials, int B, int C, int hw,
    bool needs_alpha, bool needs_bias) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    if constexpr (std::is_same_v<BranchT, __nv_bfloat16> || std::is_same_v<GradT, __nv_bfloat16>) return;
    else
#endif
    alpha_res_nhwc_bwd_impl<BranchT, GradT>(
        g_nchw, alpha, branch_nhwc, db_nhwc, partials, B, C, hw, needs_alpha, needs_bias);
}

template <typename BranchT, typename ResT, int Width>
__global__ void __launch_bounds__(256) alpha_res_pure_nhwc_fwd_kernel(
    const float* __restrict__ alpha, const BranchT* __restrict__ branch_nhwc,
    const ResT* __restrict__ residual_nhwc, ResT* __restrict__ out_nhwc,
    int64_t pixels, int C) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    if constexpr (std::is_same_v<BranchT, __nv_bfloat16> || std::is_same_v<ResT, __nv_bfloat16>) return;
    else
#endif
    {
        using BTr = converse2d::IoTraits<BranchT>;
        using RTr = converse2d::IoTraits<ResT>;
        if constexpr (Width > 1) {
            constexpr int lanes = 8;
            const int Cvec = C / Width;
            const int cvec = int(blockIdx.y) * lanes + int(threadIdx.x);
            if (cvec >= Cvec) return;
            float4 av[Width / 4];
            converse2d::load_io_vectors<Width>(alpha, cvec * (Width / 4), av);
            const int64_t stride = int64_t(gridDim.x) * 32;
            for (int64_t p = int64_t(blockIdx.x) * 32 + int(threadIdx.y); p < pixels; p += stride) {
                const size_t idx4 = (size_t(p) * Cvec + cvec) * (Width / 4);
                float4 bv[Width / 4], rv[Width / 4];
                converse2d::load_io_vectors<Width>(branch_nhwc, idx4, bv);
                converse2d::load_io_vectors<Width>(residual_nhwc, idx4, rv);
                #pragma unroll
                for (int v = 0; v < Width / 4; ++v) {
                    rv[v] = make_float4(
                        __fadd_rn(__fmul_rn(av[v].x, bv[v].x), rv[v].x),
                        __fadd_rn(__fmul_rn(av[v].y, bv[v].y), rv[v].y),
                        __fadd_rn(__fmul_rn(av[v].z, bv[v].z), rv[v].z),
                        __fadd_rn(__fmul_rn(av[v].w, bv[v].w), rv[v].w));
                }
                converse2d::store_io_vectors<Width>(out_nhwc, idx4, rv);
            }
        } else {
            const int c = int(blockIdx.y) * 32 + int(threadIdx.x);
            if (c >= C) return;
            const float a = __ldg(alpha + c);
            const int64_t stride = int64_t(gridDim.x) * 8;
            for (int64_t p = int64_t(blockIdx.x) * 8 + int(threadIdx.y); p < pixels; p += stride) {
                const size_t idx = size_t(p) * C + c;
                const float bv = BTr::load(branch_nhwc, idx);
                const float rv = RTr::load(residual_nhwc, idx);
                RTr::store(out_nhwc, idx, __fadd_rn(__fmul_rn(a, bv), rv));
            }
        }
    }
}

template <typename BranchT, typename ResT, bool Vec4>
__global__ void __launch_bounds__(256) alpha_res_pure_nhwc_to_nchw_kernel(
    const float* __restrict__ alpha, const BranchT* __restrict__ branch_nhwc,
    const ResT* __restrict__ residual_nhwc, ResT* __restrict__ out_nchw,
    int B, int C, int hw) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    if constexpr (std::is_same_v<BranchT, __nv_bfloat16> || std::is_same_v<ResT, __nv_bfloat16>) return;
    else
#endif
    {
        using BTr = converse2d::IoTraits<BranchT>;
        using RTr = converse2d::IoTraits<ResT>;
        __shared__ float tile[32][33];
        __shared__ float s_a[32];
        const int tid = int(threadIdx.y) * 32 + int(threadIdx.x);
        const int p0 = int(blockIdx.x) * 32, c0 = int(blockIdx.y) * 32, b = int(blockIdx.z);
        if (tid < 32) s_a[tid] = (c0 + tid < C) ? alpha[c0 + tid] : 0.f;
        __syncthreads();
        const size_t nb = size_t(b) * hw;
        if constexpr (Vec4) {
            const int p_loc = tid >> 3;
            const int c4_loc = tid & 7;
            const int p = p0 + p_loc;
            const int c4 = (c0 >> 2) + c4_loc;
            const int C4 = C >> 2;
            const int c_l = c4_loc * 4;
            if (p < hw && c4 < C4) {
                const size_t idx4 = (nb + p) * C4 + c4;
                const float4 bv = BTr::load4(branch_nhwc, idx4);
                const float4 rv = RTr::load4(residual_nhwc, idx4);
                tile[p_loc][c_l + 0] = __fadd_rn(__fmul_rn(s_a[c_l + 0], bv.x), rv.x);
                tile[p_loc][c_l + 1] = __fadd_rn(__fmul_rn(s_a[c_l + 1], bv.y), rv.y);
                tile[p_loc][c_l + 2] = __fadd_rn(__fmul_rn(s_a[c_l + 2], bv.z), rv.z);
                tile[p_loc][c_l + 3] = __fadd_rn(__fmul_rn(s_a[c_l + 3], bv.w), rv.w);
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
                RTr::store4(out_nchw, (size_t(b) * C + c) * hw4 + p4, ov);
            }
        } else {
            const int x = int(threadIdx.x), y = int(threadIdx.y);
            const int c_in = c0 + x;
            const float a = s_a[x];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = y + i * 8, p = p0 + row;
                if (p < hw && c_in < C) {
                    const size_t idx = (nb + p) * C + c_in;
                    const float bv = BTr::load(branch_nhwc, idx);
                    const float rv = RTr::load(residual_nhwc, idx);
                    tile[row][x] = __fadd_rn(__fmul_rn(a, bv), rv);
                } else {
                    tile[row][x] = 0.f;
                }
            }
            __syncthreads();
            const int p_out = p0 + x;
            if (p_out < hw) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int row = y + i * 8, c = c0 + row;
                    if (c < C) RTr::store(out_nchw, (size_t(b) * C + c) * hw + p_out, tile[x][row]);
                }
            }
        }
    }
}

template <typename BranchT, typename GradT, int Width>
__global__ void __launch_bounds__(256) alpha_res_pure_nhwc_bwd_kernel(
    const GradT* __restrict__ grad_nhwc, const float* __restrict__ alpha,
    const BranchT* __restrict__ branch_nhwc, BranchT* __restrict__ db_nhwc,
    float* __restrict__ partials, int64_t N, int C,
    bool needs_alpha, bool needs_bias) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    if constexpr (std::is_same_v<BranchT, __nv_bfloat16> || std::is_same_v<GradT, __nv_bfloat16>) return;
    else
#endif
    {
        using BTr = converse2d::IoTraits<BranchT>;
        using GTr = converse2d::IoTraits<GradT>;
        __shared__ float s_red[4][8][32];
        if constexpr (Width > 1) {
            const int x = int(threadIdx.x), y = int(threadIdx.y);
            constexpr int lanes = 32 / Width;
            const int Cvec = C / Width;
            const int cvec = int(blockIdx.y) * lanes + x;
            const int tid = y * lanes + x;
            const bool active_c = (cvec < Cvec);
            float ahi[Width]{};
            float alo[Width]{};
            float bhi[Width]{};
            float blo[Width]{};
            if (active_c) {
                const int64_t stride = int64_t(gridDim.x) * 32;
                for (int64_t n = int64_t(blockIdx.x) * 32 + y; n < N; n += stride) {
                    const size_t idx4 = (size_t(n) * Cvec + cvec) * (Width / 4);
                    float4 gv[Width / 4];
                    converse2d::load_io_vectors<Width>(grad_nhwc, idx4, gv);
                    if (db_nhwc || needs_bias) {
                        float4 av[Width / 4], dbv[Width / 4];
                        converse2d::load_io_vectors<Width>(alpha, cvec * (Width / 4), av);
                        #pragma unroll
                        for (int v = 0; v < Width / 4; ++v) {
                            const float4 d = make_float4(
                                __fmul_rn(gv[v].x, av[v].x), __fmul_rn(gv[v].y, av[v].y),
                                __fmul_rn(gv[v].z, av[v].z), __fmul_rn(gv[v].w, av[v].w));
                            dbv[v] = d;
                            if (needs_bias) {
                                two_sum_accumulate(bhi[4*v], blo[4*v], d.x);
                                two_sum_accumulate(bhi[4*v+1], blo[4*v+1], d.y);
                                two_sum_accumulate(bhi[4*v+2], blo[4*v+2], d.z);
                                two_sum_accumulate(bhi[4*v+3], blo[4*v+3], d.w);
                            }
                        }
                        if (db_nhwc) converse2d::store_io_vectors<Width>(db_nhwc, idx4, dbv);
                    }
                    if (needs_alpha) {
                        float4 bv[Width / 4];
                        converse2d::load_io_vectors<Width>(branch_nhwc, idx4, bv);
                        #pragma unroll
                        for (int v = 0; v < Width / 4; ++v) {
                            two_sum_accumulate(ahi[4*v], alo[4*v], __fmul_rn(gv[v].x, bv[v].x));
                            two_sum_accumulate(ahi[4*v+1], alo[4*v+1], __fmul_rn(gv[v].y, bv[v].y));
                            two_sum_accumulate(ahi[4*v+2], alo[4*v+2], __fmul_rn(gv[v].z, bv[v].z));
                            two_sum_accumulate(ahi[4*v+3], alo[4*v+3], __fmul_rn(gv[v].w, bv[v].w));
                        }
                    }
                }
            }
            if (partials) {
                #pragma unroll
                for (int k = 0; k < Width; ++k) {
                    #pragma unroll
                    for (int off = 2 * lanes; off >= lanes; off >>= 1) {
                        if (needs_alpha) {
                            const float oh = __shfl_xor_sync(0xffffffffu, ahi[k], off);
                            const float ol = __shfl_xor_sync(0xffffffffu, alo[k], off);
                            two_sum_accumulate(ahi[k], alo[k], oh);
                            alo[k] = __fadd_rn(alo[k], ol);
                        }
                        if (needs_bias) {
                            const float oh = __shfl_xor_sync(0xffffffffu, bhi[k], off);
                            const float ol = __shfl_xor_sync(0xffffffffu, blo[k], off);
                            two_sum_accumulate(bhi[k], blo[k], oh);
                            blo[k] = __fadd_rn(blo[k], ol);
                        }
                    }
                }
                const int warp = y >> 2;
                if ((y & 3) == 0) {
                    #pragma unroll
                    for (int k = 0; k < Width; ++k) {
                        s_red[0][warp][x * Width + k] = ahi[k];
                        s_red[1][warp][x * Width + k] = alo[k];
                        s_red[2][warp][x * Width + k] = bhi[k];
                        s_red[3][warp][x * Width + k] = blo[k];
                    }
                }
                __syncthreads();
                if (tid < 32) {
                    const int c = int(blockIdx.y) * 32 + tid;
                    if (c < C) {
                        float ta_hi = 0.f, ta_lo = 0.f, tb_hi = 0.f, tb_lo = 0.f;
                        #pragma unroll
                        for (int w = 0; w < 8; ++w) {
                            if (needs_alpha) {
                                two_sum_accumulate(ta_hi, ta_lo, s_red[0][w][tid]);
                                two_sum_accumulate(ta_hi, ta_lo, s_red[1][w][tid]);
                            }
                            if (needs_bias) {
                                two_sum_accumulate(tb_hi, tb_lo, s_red[2][w][tid]);
                                two_sum_accumulate(tb_hi, tb_lo, s_red[3][w][tid]);
                            }
                        }
                        const size_t slot = size_t(blockIdx.x) * 4;
                        partials[(slot + 0) * C + c] = ta_hi;
                        partials[(slot + 1) * C + c] = ta_lo;
                        partials[(slot + 2) * C + c] = tb_hi;
                        partials[(slot + 3) * C + c] = tb_lo;
                    }
                }
            }
        } else {
            const int x = int(threadIdx.x), y = int(threadIdx.y);
            const int c = int(blockIdx.y) * 32 + x;
            const float a = (c < C) ? __ldg(alpha + c) : 0.f;
            float ahi = 0.f, alo = 0.f, bhi = 0.f, blo = 0.f;
            if (c < C) {
                const int64_t stride = int64_t(gridDim.x) * 32;
                for (int64_t n0 = int64_t(blockIdx.x) * 32 + y; n0 < N; n0 += stride) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int64_t n = n0 + i * 8;
                        if (n < N) {
                            const size_t idx = size_t(n) * C + c;
                            const float gv = GTr::load(grad_nhwc, idx);
                            const float dbv = __fmul_rn(gv, a);
                            if (db_nhwc) BTr::store(db_nhwc, idx, dbv);
                            if (needs_alpha) two_sum_accumulate(ahi, alo, __fmul_rn(gv, BTr::load(branch_nhwc, idx)));
                            if (needs_bias) two_sum_accumulate(bhi, blo, dbv);
                        }
                    }
                }
            }
            if (partials) {
                s_red[0][y][x] = ahi; s_red[1][y][x] = alo;
                s_red[2][y][x] = bhi; s_red[3][y][x] = blo;
                __syncthreads();
                if (y == 0 && c < C) {
                    float ta_hi = 0.f, ta_lo = 0.f, tb_hi = 0.f, tb_lo = 0.f;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        if (needs_alpha) {
                            two_sum_accumulate(ta_hi, ta_lo, s_red[0][w][x]);
                            two_sum_accumulate(ta_hi, ta_lo, s_red[1][w][x]);
                        }
                        if (needs_bias) {
                            two_sum_accumulate(tb_hi, tb_lo, s_red[2][w][x]);
                            two_sum_accumulate(tb_hi, tb_lo, s_red[3][w][x]);
                        }
                    }
                    const size_t slot = size_t(blockIdx.x) * 4;
                    partials[(slot + 0) * C + c] = ta_hi;
                    partials[(slot + 1) * C + c] = ta_lo;
                    partials[(slot + 2) * C + c] = tb_hi;
                    partials[(slot + 3) * C + c] = tb_lo;
                }
            }
        }
    }
}

template <class Fn>
void dispatch_branch_res(at::ScalarType b_st, at::ScalarType r_st, Fn&& fn) {
    if (b_st == at::kFloat && r_st == at::kFloat) {
        fn(static_cast<float*>(nullptr), static_cast<float*>(nullptr));
    } else if (b_st == at::kHalf && r_st == at::kFloat) {
        fn(static_cast<__half*>(nullptr), static_cast<float*>(nullptr));
    } else if (b_st == at::kBFloat16 && r_st == at::kFloat) {
        fn(static_cast<__nv_bfloat16*>(nullptr), static_cast<float*>(nullptr));
    } else if (b_st == at::kHalf && r_st == at::kHalf) {
        fn(static_cast<__half*>(nullptr), static_cast<__half*>(nullptr));
    } else if (b_st == at::kBFloat16 && r_st == at::kBFloat16) {
        fn(static_cast<__nv_bfloat16*>(nullptr), static_cast<__nv_bfloat16*>(nullptr));
    } else {
        TORCH_CHECK(false, "Unsupported (branch, residual) dtype combination in alpha_residual_nhwc");
    }
}

} // namespace

template<bool ChannelBias, bool Vectorized>
__global__ void affine_plane(const float* scale, const float* input, const float* residual,
                             float* output, int channels, int hw) {
    const int channel = blockIdx.y;
    const int64_t base = (int64_t(blockIdx.z)*channels+channel)*hw;
    const float a = scale[channel];
    const int elements = Vectorized ? hw/4 : hw;
    for (int j = blockIdx.x*blockDim.x+threadIdx.x;
         j < elements; j += blockDim.x*gridDim.x) {
        if constexpr(Vectorized) {
            const float4 v = reinterpret_cast<const float4*>(input+base)[j];
            float4 r;
            if constexpr(ChannelBias) {
                const float b = residual[channel];
                r = make_float4(b,b,b,b);
            } else r = reinterpret_cast<const float4*>(residual+base)[j];
            reinterpret_cast<float4*>(output+base)[j] = make_float4(
                __fadd_rn(__fmul_rn(a,v.x),r.x), __fadd_rn(__fmul_rn(a,v.y),r.y),
                __fadd_rn(__fmul_rn(a,v.z),r.z), __fadd_rn(__fmul_rn(a,v.w),r.w));
        } else {
            const float r = ChannelBias ? residual[channel] : residual[base+j];
            output[base+j] = __fadd_rn(__fmul_rn(a,input[base+j]),r);
        }
    }
}

template<bool ChannelBias>
bool launch_planes(const at::Tensor& scale, const at::Tensor& input,
                   const at::Tensor& residual, at::Tensor& output) {
    const auto b=input.size(0), c=input.size(1), hw=input.size(2)*input.size(3);
    if(b>65535 || c>65535 || hw>INT_MAX-1024*256) return false;
    if constexpr(!ChannelBias) { if(!residual.is_contiguous()) return false; }
    const auto aligned=[](const at::Tensor& t){return (reinterpret_cast<uintptr_t>(t.const_data_ptr())&15)==0;};
    const bool vectorized = hw%4==0 && aligned(input) && (ChannelBias || aligned(residual));
    const auto stream=c10::cuda::getCurrentCUDAStream(input.get_device());
    const auto run=[&](auto tag){
        constexpr bool V=decltype(tag)::value;
        const int n=int(V?hw/4:hw);
        const dim3 grid(std::min((n+255)/256,1024),unsigned(c),unsigned(b));
        affine_plane<ChannelBias,V><<<grid,256,0,stream>>>(scale.const_data_ptr<float>(),input.const_data_ptr<float>(),
            residual.const_data_ptr<float>(),output.data_ptr<float>(),int(c),int(hw));
    };
    if(vectorized)run(std::true_type{});else run(std::false_type{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return true;
}

__global__ void channel_affine_forward(const float* scale, const float* input, const float* bias,
                                       float* output, int64_t total, int64_t channels, int64_t hw) {
    for (int64_t i = int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
         i < total; i += int64_t(blockDim.x)*gridDim.x) {
        const int64_t c = (i/hw)%channels;
        output[i] = __fadd_rn(__fmul_rn(scale[c], input[i]), bias[c]);
    }
}

at::Tensor channel_affine_cuda(const at::Tensor& scale, const at::Tensor& input,
                              const at::Tensor& bias) {
    auto output = at::empty(input.sizes(), input.options());
    const auto n = output.numel();
    if (!n) return output;
    if (launch_planes<true>(scale,input,bias,output)) return output;
    const int blocks = static_cast<int>(std::min<int64_t>((n+255)/256, 4096));
    channel_affine_forward<<<blocks, 256, 0, c10::cuda::getCurrentCUDAStream(input.get_device())>>>(
        scale.const_data_ptr<float>(), input.const_data_ptr<float>(), bias.const_data_ptr<float>(),
        output.data_ptr<float>(), n, input.size(1), input.size(2)*input.size(3));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

at::Tensor alpha_residual_cuda(const at::Tensor& alpha, const at::Tensor& branch,
                               const at::Tensor& residual) {
    auto output = at::empty(branch.sizes(), branch.options());
    const auto total = output.numel();
    if (total == 0) return output;
    if (launch_planes<false>(alpha,branch,residual,output)) return output;
    constexpr int threads = 256;
    const int blocks = static_cast<int>(std::min<int64_t>((total + threads - 1) / threads, 4096));
    const auto stream = c10::cuda::getCurrentCUDAStream(branch.get_device());
    alpha_residual_forward<<<blocks, threads, 0, stream>>>(
        alpha.const_data_ptr<float>(), branch.const_data_ptr<float>(), residual.const_data_ptr<float>(),
        output.data_ptr<float>(), total, branch.size(1), branch.size(2), branch.size(3),
        residual.stride(0), residual.stride(1), residual.stride(2), residual.stride(3));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

std::tuple<at::Tensor, at::Tensor> alpha_residual_backward_cuda(
    const at::Tensor& grad_output, const at::Tensor& alpha, const at::Tensor& branch,
    bool needs_alpha, bool needs_branch) {
    const int64_t b = grad_output.size(0);
    const int64_t c = grad_output.size(1);
    const int64_t hw = grad_output.size(2) * grad_output.size(3);
    at::Tensor ga, gb;
    if (needs_branch) gb = at::empty(grad_output.sizes(), grad_output.options());
    if (needs_alpha) ga = at::zeros({1, c, 1, 1}, grad_output.options());
    if (grad_output.numel() == 0) return {ga, gb};

    const auto aligned = [](const at::Tensor& t) {
        return !t.defined() || (reinterpret_cast<uintptr_t>(t.const_data_ptr()) & 15) == 0;
    };
    const bool vectorized = (hw % 4 == 0) && aligned(grad_output) &&
                            (!needs_alpha || aligned(branch)) && (!needs_branch || aligned(gb));
    const int elems = int(vectorized ? (hw / 4) : hw);
    const int sm = device_sm_count(grad_output.get_device());
    const int max_bx = std::max(1, (elems + 255) / 256);
    const int target_bx = int((int64_t(sm) * 8 + b * c - 1) / std::max<int64_t>(b * c, 1));
    const int blocks_x = std::clamp(target_bx, 1, std::min(max_bx, 8));
    const int slots = int(b) * blocks_x;
    at::Tensor partials;
    if (needs_alpha) partials = at::empty({slots, 2, c}, grad_output.options());
    const auto stream = c10::cuda::getCurrentCUDAStream(grad_output.get_device());
    const dim3 grid{static_cast<unsigned>(blocks_x), static_cast<unsigned>(c), static_cast<unsigned>(b)};
    if (vectorized) {
        alpha_residual_bwd_nchw<true><<<grid, 256, 0, stream>>>(
            grad_output.const_data_ptr<float>(),
            needs_branch ? alpha.const_data_ptr<float>() : nullptr,
            needs_alpha ? branch.const_data_ptr<float>() : nullptr,
            needs_branch ? gb.data_ptr<float>() : nullptr,
            needs_alpha ? partials.data_ptr<float>() : nullptr,
            int(c), int(hw));
    } else {
        alpha_residual_bwd_nchw<false><<<grid, 256, 0, stream>>>(
            grad_output.const_data_ptr<float>(),
            needs_branch ? alpha.const_data_ptr<float>() : nullptr,
            needs_alpha ? branch.const_data_ptr<float>() : nullptr,
            needs_branch ? gb.data_ptr<float>() : nullptr,
            needs_alpha ? partials.data_ptr<float>() : nullptr,
            int(c), int(hw));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (needs_alpha) {
        const dim3 rgrid(unsigned((c + 31) / 32), 1);
        const dim3 rblock(32, 16);
        reduce_channel_twosum<<<rgrid, rblock, 0, stream>>>(
            partials.const_data_ptr<float>(), ga.data_ptr<float>(), nullptr,
            slots, int(c), 1);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {ga, gb};
}

at::Tensor alpha_residual_nhwc_forward_cuda(const at::Tensor& alpha, const at::Tensor& branch_nhwc,
                                            const at::Tensor& residual, at::Tensor* out_opt) {
    auto output = (out_opt && out_opt->defined()) ? *out_opt : at::empty(residual.sizes(), residual.options());
    if (output.numel() == 0) return output;
    const int b = int(residual.size(0));
    const int c = int(residual.size(1));
    const int hw = int(residual.size(2) * residual.size(3));
    const dim3 grid(unsigned((hw + 31) / 32), unsigned((c + 31) / 32), unsigned(b));
    const dim3 block(32, 8);
    const auto stream = c10::cuda::getCurrentCUDAStream(residual.get_device());
    dispatch_branch_res(branch_nhwc.scalar_type(), residual.scalar_type(), [&](auto* btag, auto* rtag) {
        using BranchT = std::remove_pointer_t<decltype(btag)>;
        using ResT = std::remove_pointer_t<decltype(rtag)>;
        alpha_res_nhwc_fwd_kernel<BranchT, ResT><<<grid, block, 0, stream>>>(
            alpha.const_data_ptr<float>(),
            static_cast<const BranchT*>(branch_nhwc.const_data_ptr()),
            static_cast<const ResT*>(residual.const_data_ptr()),
            static_cast<ResT*>(output.data_ptr()), b, c, hw);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> alpha_residual_nhwc_backward_cuda(
    const at::Tensor& grad_output, const at::Tensor& alpha, const at::Tensor& branch_nhwc,
    bool needs_alpha, bool needs_branch, bool needs_bias) {
    const int b = int(grad_output.size(0));
    const int c = int(grad_output.size(1));
    const int hw = int(grad_output.size(2) * grad_output.size(3));
    const auto fp32_opts = alpha.options();
    at::Tensor ga, db_nhwc, dbias;
    if (needs_alpha) ga = at::zeros({1, c, 1, 1}, fp32_opts);
    if (needs_branch) db_nhwc = at::empty({int64_t(b) * hw, c}, branch_nhwc.options());
    if (needs_bias) dbias = at::zeros({c}, fp32_opts);
    if (grad_output.numel() == 0) return {ga, db_nhwc, dbias};

    const bool need_reduce = needs_alpha || needs_bias;
    const int num_ptiles = (hw + 31) / 32;
    const int ctiles = (c + 31) / 32;
    const int sm = device_sm_count(grad_output.get_device());
    const int target_bx = (sm * 8 + b * ctiles - 1) / std::max(b * ctiles, 1);
    const int max_bx = std::max(64, std::min(256, target_bx));
    const int blocks_x = need_reduce ? std::clamp(target_bx, 1, std::min(num_ptiles, max_bx)) : num_ptiles;
    const int slots = b * blocks_x;
    at::Tensor partials;
    if (need_reduce) partials = at::empty({slots, 4, c}, fp32_opts);
    const dim3 grid{static_cast<unsigned>(blocks_x), static_cast<unsigned>(ctiles), static_cast<unsigned>(b)};
    const dim3 block(32, 8);
    const auto stream = c10::cuda::getCurrentCUDAStream(grad_output.get_device());
    dispatch_branch_res(branch_nhwc.scalar_type(), grad_output.scalar_type(), [&](auto* btag, auto* gtag) {
        using BranchT = std::remove_pointer_t<decltype(btag)>;
        using GradT = std::remove_pointer_t<decltype(gtag)>;
        alpha_res_nhwc_bwd_kernel<BranchT, GradT><<<grid, block, 0, stream>>>(
            static_cast<const GradT*>(grad_output.const_data_ptr()),
            alpha.const_data_ptr<float>(),
            needs_alpha ? static_cast<const BranchT*>(branch_nhwc.const_data_ptr()) : nullptr,
            needs_branch ? static_cast<BranchT*>(db_nhwc.data_ptr()) : nullptr,
            need_reduce ? partials.data_ptr<float>() : nullptr,
            b, c, hw, needs_alpha, needs_bias);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (need_reduce) {
        const dim3 rgrid{static_cast<unsigned>(ctiles), 2u};
        const dim3 rblock(32, 16);
        reduce_channel_twosum<<<rgrid, rblock, 0, stream>>>(
            partials.const_data_ptr<float>(),
            needs_alpha ? ga.data_ptr<float>() : nullptr,
            needs_bias ? dbias.data_ptr<float>() : nullptr,
            slots, c, 2);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {ga, db_nhwc, dbias};
}

at::Tensor alpha_residual_pure_nhwc_forward_cuda(const at::Tensor& alpha, const at::Tensor& branch_nhwc,
                                                 const at::Tensor& residual_nhwc, at::Tensor* out_opt) {
    auto output = (out_opt && out_opt->defined()) ? *out_opt : at::empty_like(residual_nhwc);
    if (output.numel() == 0) return output;
    const int64_t pixels = residual_nhwc.size(0);
    const int C = int(residual_nhwc.size(1));
    const auto stream = c10::cuda::getCurrentCUDAStream(residual_nhwc.get_device());
    dispatch_branch_res(branch_nhwc.scalar_type(), residual_nhwc.scalar_type(), [&](auto* btag, auto* rtag) {
        using BranchT = std::remove_pointer_t<decltype(btag)>;
        using ResT = std::remove_pointer_t<decltype(rtag)>;
        constexpr uintptr_t bmask = converse2d::IoTraits<BranchT>::vec4_align - 1u;
        constexpr uintptr_t rmask = converse2d::IoTraits<ResT>::vec4_align - 1u;
        const bool vec4 = (C % 4 == 0) &&
            ((reinterpret_cast<uintptr_t>(alpha.const_data_ptr()) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(branch_nhwc.const_data_ptr()) & bmask) == 0u) &&
            ((reinterpret_cast<uintptr_t>(residual_nhwc.const_data_ptr()) & rmask) == 0u) &&
            ((reinterpret_cast<uintptr_t>(output.data_ptr()) & rmask) == 0u);
        const bool vec8 = vec4 && (sizeof(BranchT) == 2 || sizeof(ResT) == 2) && C >= 64 && C % 8 == 0 &&
            ((reinterpret_cast<uintptr_t>(branch_nhwc.const_data_ptr()) |
              reinterpret_cast<uintptr_t>(residual_nhwc.const_data_ptr()) |
              reinterpret_cast<uintptr_t>(output.data_ptr())) & 15u) == 0u;
        const auto launch = [&](auto tag) {
            constexpr int Width = decltype(tag)::value;
            constexpr int c_tile = Width == 1 ? 32 : Width * 8;
            const int rows = Width == 1 ? 8 : 32;
            const int blocks_p = int(std::min<int64_t>((pixels + rows - 1) / rows, 4096));
            const int ctiles_w = (C + c_tile - 1) / c_tile;
            const dim3 grid{static_cast<unsigned>(blocks_p), static_cast<unsigned>(ctiles_w)};
            const dim3 block(Width == 1 ? 32 : 8, Width == 1 ? 8 : 32);
            alpha_res_pure_nhwc_fwd_kernel<BranchT, ResT, Width><<<grid, block, 0, stream>>>(
                alpha.const_data_ptr<float>(),
                static_cast<const BranchT*>(branch_nhwc.const_data_ptr()),
                static_cast<const ResT*>(residual_nhwc.const_data_ptr()),
                static_cast<ResT*>(output.data_ptr()), pixels, C);
        };
        if (vec8) {
            if constexpr (sizeof(BranchT) == 2 || sizeof(ResT) == 2)
                launch(std::integral_constant<int, 8>{});
        } else if (vec4) {
            launch(std::integral_constant<int, 4>{});
        } else {
            launch(std::integral_constant<int, 1>{});
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

void alpha_residual_pure_nhwc_to_nchw_cuda(const at::Tensor& alpha, const at::Tensor& branch_nhwc,
                                           const at::Tensor& residual_nhwc, at::Tensor& out_nchw) {
    if (out_nchw.numel() == 0) return;
    const int B = int(out_nchw.size(0)), C = int(out_nchw.size(1));
    const int hw = int(out_nchw.size(2) * out_nchw.size(3));
    const dim3 grid(unsigned((hw + 31) / 32), unsigned((C + 31) / 32), unsigned(B));
    const dim3 block(32, 8);
    const auto stream = c10::cuda::getCurrentCUDAStream(out_nchw.get_device());
    dispatch_branch_res(branch_nhwc.scalar_type(), residual_nhwc.scalar_type(), [&](auto* btag, auto* rtag) {
        using BranchT = std::remove_pointer_t<decltype(btag)>;
        using ResT = std::remove_pointer_t<decltype(rtag)>;
        constexpr uintptr_t bmask = converse2d::IoTraits<BranchT>::vec4_align - 1u;
        constexpr uintptr_t rmask = converse2d::IoTraits<ResT>::vec4_align - 1u;
        const bool vec4 = (C % 4 == 0) && (hw % 4 == 0) &&
            ((reinterpret_cast<uintptr_t>(branch_nhwc.const_data_ptr()) & bmask) == 0u) &&
            ((reinterpret_cast<uintptr_t>(residual_nhwc.const_data_ptr()) & rmask) == 0u) &&
            ((reinterpret_cast<uintptr_t>(out_nchw.data_ptr()) & rmask) == 0u);
        if (vec4) {
            alpha_res_pure_nhwc_to_nchw_kernel<BranchT, ResT, true><<<grid, block, 0, stream>>>(
                alpha.const_data_ptr<float>(),
                static_cast<const BranchT*>(branch_nhwc.const_data_ptr()),
                static_cast<const ResT*>(residual_nhwc.const_data_ptr()),
                static_cast<ResT*>(out_nchw.data_ptr()), B, C, hw);
        } else {
            alpha_res_pure_nhwc_to_nchw_kernel<BranchT, ResT, false><<<grid, block, 0, stream>>>(
                alpha.const_data_ptr<float>(),
                static_cast<const BranchT*>(branch_nhwc.const_data_ptr()),
                static_cast<const ResT*>(residual_nhwc.const_data_ptr()),
                static_cast<ResT*>(out_nchw.data_ptr()), B, C, hw);
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> alpha_residual_pure_nhwc_backward_cuda(
    const at::Tensor& grad_nhwc, const at::Tensor& alpha, const at::Tensor& branch_nhwc,
    bool needs_alpha, bool needs_branch, bool needs_bias) {
    const int64_t N = grad_nhwc.size(0);
    const int C = int(grad_nhwc.size(1));
    const auto fp32_opts = alpha.options();
    at::Tensor ga, db_nhwc, dbias;
    if (needs_alpha) ga = at::zeros({1, C, 1, 1}, fp32_opts);
    if (needs_branch) db_nhwc = at::empty({N, C}, branch_nhwc.options());
    if (needs_bias) dbias = at::zeros({C}, fp32_opts);
    if (grad_nhwc.numel() == 0) return {ga, db_nhwc, dbias};

    const bool need_reduce = needs_alpha || needs_bias;
    const int num_ntiles = int((N + 31) / 32);
    const int ctiles = (C + 31) / 32;
    const int sm = device_sm_count(grad_nhwc.get_device());
    const int target_bx = (sm * 8 + ctiles - 1) / std::max(ctiles, 1);
    const int max_bx = std::max(256, std::min(1024, target_bx));
    const int blocks_x = need_reduce
        ? std::clamp(target_bx, 1, std::min(num_ntiles, max_bx))
        : std::min(num_ntiles, 4096);
    at::Tensor partials;
    if (need_reduce) partials = at::empty({blocks_x, 4, C}, fp32_opts);
    const dim3 grid{static_cast<unsigned>(blocks_x), static_cast<unsigned>(ctiles)};
    const auto stream = c10::cuda::getCurrentCUDAStream(grad_nhwc.get_device());
    dispatch_branch_res(branch_nhwc.scalar_type(), grad_nhwc.scalar_type(), [&](auto* btag, auto* gtag) {
        using BranchT = std::remove_pointer_t<decltype(btag)>;
        using GradT = std::remove_pointer_t<decltype(gtag)>;
        constexpr uintptr_t bmask = converse2d::IoTraits<BranchT>::vec4_align - 1u;
        constexpr uintptr_t gmask = converse2d::IoTraits<GradT>::vec4_align - 1u;
        const bool vec4 = (C % 4 == 0) &&
            ((reinterpret_cast<uintptr_t>(alpha.const_data_ptr()) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(grad_nhwc.const_data_ptr()) & gmask) == 0u) &&
            (!needs_alpha || ((reinterpret_cast<uintptr_t>(branch_nhwc.const_data_ptr()) & bmask) == 0u)) &&
            (!needs_branch || ((reinterpret_cast<uintptr_t>(db_nhwc.data_ptr()) & bmask) == 0u));
        const bool vec8 = vec4 && (sizeof(BranchT) == 2 || sizeof(GradT) == 2) && C % 8 == 0 &&
            (reinterpret_cast<uintptr_t>(grad_nhwc.const_data_ptr()) & 15u) == 0u &&
            (!needs_alpha || (reinterpret_cast<uintptr_t>(branch_nhwc.const_data_ptr()) & 15u) == 0u) &&
            (!needs_branch || (reinterpret_cast<uintptr_t>(db_nhwc.data_ptr()) & 15u) == 0u);
        const auto launch = [&](auto tag) {
            constexpr int Width = decltype(tag)::value;
            const dim3 block(32 / Width, Width == 1 ? 8 : 32);
            alpha_res_pure_nhwc_bwd_kernel<BranchT, GradT, Width><<<grid, block, 0, stream>>>(
                static_cast<const GradT*>(grad_nhwc.const_data_ptr()),
                alpha.const_data_ptr<float>(),
                needs_alpha ? static_cast<const BranchT*>(branch_nhwc.const_data_ptr()) : nullptr,
                needs_branch ? static_cast<BranchT*>(db_nhwc.data_ptr()) : nullptr,
                need_reduce ? partials.data_ptr<float>() : nullptr,
                N, C, needs_alpha, needs_bias);
        };
        if (vec8) {
            if constexpr (sizeof(BranchT) == 2 || sizeof(GradT) == 2)
                launch(std::integral_constant<int, 8>{});
        } else if (vec4) {
            launch(std::integral_constant<int, 4>{});
        } else {
            launch(std::integral_constant<int, 1>{});
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (need_reduce) {
        const dim3 rgrid{static_cast<unsigned>(ctiles), 2u};
        const dim3 rblock(32, 16);
        reduce_channel_twosum<<<rgrid, rblock, 0, stream>>>(
            partials.const_data_ptr<float>(),
            needs_alpha ? ga.data_ptr<float>() : nullptr,
            needs_bias ? dbias.data_ptr<float>() : nullptr,
            blocks_x, C, 2);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {ga, db_nhwc, dbias};
}

} // namespace converse2d::peripheral
