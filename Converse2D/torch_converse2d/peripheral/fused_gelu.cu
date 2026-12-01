#include "fused_gelu.h"
#include <algorithm>
#include <cstdint>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

namespace converse2d::peripheral {
namespace {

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

__global__ void __launch_bounds__(256) reduce_bias_twosum(
    const float* __restrict__ partials, float* __restrict__ out, int slots, int C) {
    const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (c >= C) return;
    float hi = 0.f, lo = 0.f;
    for (int s = 0; s < slots; ++s) {
        const size_t base = (size_t(s) * 2) * C + c;
        two_sum_accumulate(hi, lo, partials[base]);
        two_sum_accumulate(hi, lo, partials[base + C]);
    }
    out[c] = __fadd_rn(hi, lo);
}

// Mode 0: NHWC -> NHWC exact GELU backward + fused deterministic TwoSum d_bias.
__global__ void __launch_bounds__(256) gelu_nhwc_bwd_bias_kernel(
    const float* __restrict__ dy_nhwc, const float* __restrict__ x_nhwc,
    float* __restrict__ dx_nhwc, float* __restrict__ partials, int64_t N, int C) {
    __shared__ float s_hi[8][32], s_lo[8][32];
    const int x = int(threadIdx.x), y = int(threadIdx.y);
    const int c = int(blockIdx.y) * 32 + x;
    float hi = 0.f, lo = 0.f;
    if (c < C) {
        const int64_t stride = int64_t(gridDim.x) * 8;
        for (int64_t n = int64_t(blockIdx.x) * 8 + y; n < N; n += stride) {
            const size_t idx = size_t(n) * C + c;
            const float dxv = gelu_bwd_exact(dy_nhwc[idx], x_nhwc[idx]);
            dx_nhwc[idx] = dxv;
            if (partials) two_sum_accumulate(hi, lo, dxv);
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

// Mode 1 Forward: NHWC -> NCHW exact GELU + tiled SMEM transpose.
__global__ void __launch_bounds__(256) gelu_nhwc_to_nchw_fwd_kernel(
    const float* __restrict__ x_nhwc, float* __restrict__ y_nchw, int B, int C, int hw) {
    __shared__ float tile[32][33];
    const int x = int(threadIdx.x), y = int(threadIdx.y);
    const int p0 = int(blockIdx.x) * 32, c0 = int(blockIdx.y) * 32, b = int(blockIdx.z);
    const int c_in = c0 + x;
    const size_t nb = size_t(b) * hw;
    #pragma unroll
    for (int r = 0; r < 32; r += 8) {
        const int row = y + r, p = p0 + row;
        const float v = (p < hw && c_in < C) ? x_nhwc[(nb + p) * C + c_in] : 0.f;
        tile[row][x] = (p < hw && c_in < C) ? gelu_fwd_exact(v) : 0.f;
    }
    __syncthreads();
    const int p_out = p0 + x;
    if (p_out < hw) {
        #pragma unroll
        for (int r = 0; r < 32; r += 8) {
            const int row = y + r, c = c0 + row;
            if (c < C) y_nchw[(size_t(b) * C + c) * hw + p_out] = tile[x][row];
        }
    }
}

// Mode 1 Backward: NCHW dy -> NHWC dx exact GELU backward + fused d_bias.
__global__ void __launch_bounds__(256) gelu_nhwc_to_nchw_bwd_kernel(
    const float* __restrict__ dy_nchw, const float* __restrict__ x_nhwc,
    float* __restrict__ dx_nhwc, float* __restrict__ partials, int B, int C, int hw) {
    __shared__ float tile[32][33];
    __shared__ float s_hi[8][32], s_lo[8][32];
    const int x = int(threadIdx.x), y = int(threadIdx.y);
    const int c0 = int(blockIdx.y) * 32, c_in = c0 + x;
    const int b = int(blockIdx.z);
    float bhi = 0.f, blo = 0.f;
    const int num_ptiles = (hw + 31) >> 5;
    const size_t nb = size_t(b) * hw;
    for (int pt = int(blockIdx.x); pt < num_ptiles; pt += int(gridDim.x)) {
        const int p0 = pt * 32, p_in = p0 + x;
        #pragma unroll
        for (int r = 0; r < 32; r += 8) {
            const int row = y + r, c = c0 + row;
            tile[row][x] = (p_in < hw && c < C) ? dy_nchw[(size_t(b) * C + c) * hw + p_in] : 0.f;
        }
        __syncthreads();
        if (c_in < C) {
            float tb = 0.f;
            #pragma unroll
            for (int r = 0; r < 32; r += 8) {
                const int row = y + r, p = p0 + row;
                if (p < hw) {
                    const size_t nidx = (nb + p) * C + c_in;
                    const float dxv = gelu_bwd_exact(tile[x][row], x_nhwc[nidx]);
                    dx_nhwc[nidx] = dxv;
                    if (partials) tb = __fadd_rn(tb, dxv);
                }
            }
            if (partials) two_sum_accumulate(bhi, blo, tb);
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

// Mode 2 Forward: NCHW -> NHWC exact GELU + tiled SMEM transpose.
__global__ void __launch_bounds__(256) gelu_nchw_to_nhwc_fwd_kernel(
    const float* __restrict__ x_nchw, float* __restrict__ y_nhwc, int B, int C, int hw) {
    __shared__ float tile[32][33];
    const int x = int(threadIdx.x), y = int(threadIdx.y);
    const int p0 = int(blockIdx.x) * 32, c0 = int(blockIdx.y) * 32, b = int(blockIdx.z);
    const int p_in = p0 + x;
    #pragma unroll
    for (int r = 0; r < 32; r += 8) {
        const int row = y + r, c = c0 + row;
        const float v = (p_in < hw && c < C) ? x_nchw[(size_t(b) * C + c) * hw + p_in] : 0.f;
        tile[row][x] = (p_in < hw && c < C) ? gelu_fwd_exact(v) : 0.f;
    }
    __syncthreads();
    const int c_out = c0 + x;
    const size_t nb = size_t(b) * hw;
    if (c_out < C) {
        #pragma unroll
        for (int r = 0; r < 32; r += 8) {
            const int row = y + r, p = p0 + row;
            if (p < hw) y_nhwc[(nb + p) * C + c_out] = tile[x][row];
        }
    }
}

// Mode 2 Backward: NHWC dy -> NCHW dx exact GELU backward + tiled SMEM transpose.
__global__ void __launch_bounds__(256) gelu_nchw_to_nhwc_bwd_kernel(
    const float* __restrict__ dy_nhwc, const float* __restrict__ x_nchw,
    float* __restrict__ dx_nchw, int B, int C, int hw) {
    __shared__ float tile[32][33];
    const int x = int(threadIdx.x), y = int(threadIdx.y);
    const int p0 = int(blockIdx.x) * 32, c0 = int(blockIdx.y) * 32, b = int(blockIdx.z);
    const int c_in = c0 + x;
    const size_t nb = size_t(b) * hw;
    #pragma unroll
    for (int r = 0; r < 32; r += 8) {
        const int row = y + r, p = p0 + row;
        tile[row][x] = (p < hw && c_in < C) ? dy_nhwc[(nb + p) * C + c_in] : 0.f;
    }
    __syncthreads();
    const int p_out = p0 + x;
    if (p_out < hw) {
        #pragma unroll
        for (int r = 0; r < 32; r += 8) {
            const int row = y + r, c = c0 + row;
            if (c < C) {
                const size_t idx = (size_t(b) * C + c) * hw + p_out;
                dx_nchw[idx] = gelu_bwd_exact(tile[x][row], x_nchw[idx]);
            }
        }
    }
}

} // namespace

std::tuple<at::Tensor, at::Tensor> fused_gelu_nhwc_bwd_bias_cuda(
    const at::Tensor& dy_nhwc, const at::Tensor& x_nhwc, bool needs_bias) {
    const int64_t N = x_nhwc.size(0);
    const int C = int(x_nhwc.size(1));
    auto dx_nhwc = at::empty(x_nhwc.sizes(), x_nhwc.options());
    at::Tensor db;
    if (needs_bias) db = at::zeros({C}, x_nhwc.options());
    if (x_nhwc.numel() == 0) return {dx_nhwc, db};

    const int blocks_n = needs_bias
        ? std::clamp(int((N + 255) / 256), 1, 144)
        : std::clamp(int((N + 7) / 8), 1, 4096);
    at::Tensor partials;
    if (needs_bias) partials = at::empty({blocks_n, 2, C}, x_nhwc.options());
    const dim3 grid(unsigned(blocks_n), unsigned((C + 31) / 32));
    const dim3 block(32, 8);
    const auto stream = c10::cuda::getCurrentCUDAStream(x_nhwc.get_device());
    gelu_nhwc_bwd_bias_kernel<<<grid, block, 0, stream>>>(
        dy_nhwc.const_data_ptr<float>(), x_nhwc.const_data_ptr<float>(),
        dx_nhwc.data_ptr<float>(), needs_bias ? partials.data_ptr<float>() : nullptr, N, C);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (needs_bias) {
        reduce_bias_twosum<<<unsigned((C + 255) / 256), 256, 0, stream>>>(
            partials.const_data_ptr<float>(), db.data_ptr<float>(), blocks_n, C);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {dx_nhwc, db};
}

at::Tensor fused_gelu_nhwc_to_nchw_fwd_cuda(
    const at::Tensor& x_nhwc, int64_t B, int64_t H, int64_t W) {
    const int C = int(x_nhwc.size(1));
    auto y_nchw = at::empty({B, C, H, W}, x_nhwc.options());
    if (y_nchw.numel() == 0) return y_nchw;
    const int hw = int(H * W);
    const dim3 grid(unsigned((hw + 31) / 32), unsigned((C + 31) / 32), unsigned(B));
    const dim3 block(32, 8);
    const auto stream = c10::cuda::getCurrentCUDAStream(x_nhwc.get_device());
    gelu_nhwc_to_nchw_fwd_kernel<<<grid, block, 0, stream>>>(
        x_nhwc.const_data_ptr<float>(), y_nchw.data_ptr<float>(), int(B), C, hw);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y_nchw;
}

std::tuple<at::Tensor, at::Tensor> fused_gelu_nhwc_to_nchw_bwd_cuda(
    const at::Tensor& dy_nchw, const at::Tensor& x_nhwc, bool needs_bias) {
    const int B = int(dy_nchw.size(0));
    const int C = int(dy_nchw.size(1));
    const int hw = int(dy_nchw.size(2) * dy_nchw.size(3));
    auto dx_nhwc = at::empty(x_nhwc.sizes(), x_nhwc.options());
    at::Tensor db;
    if (needs_bias) db = at::zeros({C}, x_nhwc.options());
    if (dy_nchw.numel() == 0) return {dx_nhwc, db};

    const int num_ptiles = (hw + 31) / 32;
    const int blocks_x = needs_bias ? std::clamp(num_ptiles, 1, 16) : num_ptiles;
    const int slots = B * blocks_x;
    at::Tensor partials;
    if (needs_bias) partials = at::empty({slots, 2, C}, x_nhwc.options());
    const dim3 grid(unsigned(blocks_x), unsigned((C + 31) / 32), unsigned(B));
    const dim3 block(32, 8);
    const auto stream = c10::cuda::getCurrentCUDAStream(dy_nchw.get_device());
    gelu_nhwc_to_nchw_bwd_kernel<<<grid, block, 0, stream>>>(
        dy_nchw.const_data_ptr<float>(), x_nhwc.const_data_ptr<float>(),
        dx_nhwc.data_ptr<float>(), needs_bias ? partials.data_ptr<float>() : nullptr, B, C, hw);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (needs_bias) {
        reduce_bias_twosum<<<unsigned((C + 255) / 256), 256, 0, stream>>>(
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
    gelu_nchw_to_nhwc_fwd_kernel<<<grid, block, 0, stream>>>(
        x_nchw.const_data_ptr<float>(), y_nhwc.data_ptr<float>(), B, C, hw);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y_nhwc;
}

at::Tensor fused_gelu_nchw_to_nhwc_bwd_cuda(
    const at::Tensor& dy_nhwc, const at::Tensor& x_nchw) {
    const int B = int(x_nchw.size(0));
    const int C = int(x_nchw.size(1));
    const int hw = int(x_nchw.size(2) * x_nchw.size(3));
    auto dx_nchw = at::empty(x_nchw.sizes(), x_nchw.options());
    if (dx_nchw.numel() == 0) return dx_nchw;
    const dim3 grid(unsigned((hw + 31) / 32), unsigned((C + 31) / 32), unsigned(B));
    const dim3 block(32, 8);
    const auto stream = c10::cuda::getCurrentCUDAStream(x_nchw.get_device());
    gelu_nchw_to_nhwc_bwd_kernel<<<grid, block, 0, stream>>>(
        dy_nhwc.const_data_ptr<float>(), x_nchw.const_data_ptr<float>(),
        dx_nchw.data_ptr<float>(), B, C, hw);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dx_nchw;
}

} // namespace converse2d::peripheral
