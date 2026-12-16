// Single-TU shared Polyphase row FFT and spatial reconstruction kernels.
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__

#include "polyphase_shared.h"
#include "polyphase_common.cuh"
#include <cstdint>

namespace converse2d::polyphase_shared {
namespace {

using I = int64_t;
using namespace converse2d::math;
using namespace converse2d::polyphase_common;

// Register-tiled 2D Spatial Polyphase Reconstruction (Form 1 Stage 4).
// Exact support pruning (S=4 -> 2x2, S=3 -> 3x3, S=2 -> 49 taps) and vectorized
// float2/float4 global stores for S=2/4. Uses branch wrap when tile+halo fits
// inside (H, W) and exact modulo fallback for tiny grids (e.g. H=4 in training).
template <int S, int BH, int BW>
__global__ void poly_spatial_reconstruct_kernel(
    const float *__restrict__ y,
    const float *__restrict__ z,
    const float *__restrict__ weight,
    float *__restrict__ out,
    int chunk_planes, int plane_offset, int C, int H, int W,
    int kb, int kc, int kh, int kw) {

    constexpr int ZH = (S == 4) ? (BH + 1) : (BH + 3);
    constexpr int ZW = (S == 4) ? (BW + 1) : (BW + 3);
    constexpr int ZOFF = (S == 4) ? 0 : 1;

    __shared__ float s_z[ZH][ZW];
    alignas(16) __shared__ float s_w[S * S][16];
    [[maybe_unused]] __shared__ float s_out[S == 3 ? BH : 1][S == 3 ? (BW * 3) : 1];

    const int local_plane = static_cast<int>(blockIdx.z);
    if (local_plane >= chunk_planes) return;
    const int global_plane = local_plane + plane_offset;
    const int b_idx = global_plane / C;
    const int c_idx = global_plane - b_idx * C;
    const int kbc = (kb == 1 ? 0 : b_idx) * kc + (kc == 1 ? 0 : c_idx);

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * BW + tx;
    const int cy = kh / 2;
    const int cx = kw / 2;

    if (tid < S * S) {
        const int a = tid / S;
        const int b_ph = tid - a * S;
        float *wp = s_w[tid];
        #pragma unroll
        for (int r = 0; r < 16; ++r) wp[r] = 0.0f;
        const float *k_ptr = weight + static_cast<size_t>(kbc) * (kh * kw);
        const int i0 = nonneg_mod(cy - a, S);
        const int j0 = nonneg_mod(cx - b_ph, S);
        for (int i = i0; i < kh; i += S) {
            const int ps = (i - cy + a) / S + 1;
            for (int j = j0; j < kw; j += S) {
                const int ts = (j - cx + b_ph) / S + 1;
                wp[(ps << 2) | ts] += k_ptr[i * kw + j];
            }
        }
    }

    const int h0 = static_cast<int>(blockIdx.y) * BH;
    const int w0 = static_cast<int>(blockIdx.x) * BW;
    const float *z_plane = z + static_cast<size_t>(local_plane) * H * W;
    const bool fast_h = (H >= ZH);
    const bool fast_w = (W >= ZW);

    #pragma unroll
    for (int dy = ty; dy < ZH; dy += BH) {
        int ghh = h0 + dy - ZOFF;
        if (fast_h) {
            if (ghh < 0) ghh += H;
            else if (ghh >= H) ghh -= H;
        } else {
            ghh = nonneg_mod(ghh, H);
        }
        const float *z_row = z_plane + static_cast<size_t>(ghh) * W;
        #pragma unroll
        for (int dx_i = tx; dx_i < ZW; dx_i += BW) {
            int gww = w0 + dx_i - ZOFF;
            if (fast_w) {
                if (gww < 0) gww += W;
                else if (gww >= W) gww -= W;
            } else {
                gww = nonneg_mod(gww, W);
            }
            s_z[dy][dx_i] = z_row[gww];
        }
    }
    const int gh = h0 + ty;
    const int gw = w0 + tx;
    const bool valid_px = (gh < H && gw < W);
    const float y_cur = valid_px
        ? __ldg(y + static_cast<size_t>(global_plane) * H * W + static_cast<size_t>(gh) * W + gw)
        : 0.0f;
    __syncthreads();

    const I Ws = static_cast<I>(W) * S;
    const I Hs = static_cast<I>(H) * S;
    float *out_plane = out + static_cast<size_t>(global_plane) * Hs * Ws;

    if constexpr (S == 4) {
        const float z11 = s_z[ty + 0][tx + 0], z12 = s_z[ty + 0][tx + 1];
        const float z21 = s_z[ty + 1][tx + 0], z22 = s_z[ty + 1][tx + 1];
        if (valid_px) {
            #pragma unroll
            for (int a = 0; a < 4; ++a) {
                const float *w0p = s_w[a * 4 + 0];
                const float *w1p = s_w[a * 4 + 1];
                const float *w2p = s_w[a * 4 + 2];
                const float *w3p = s_w[a * 4 + 3];
                const float v0 = __fadd_rn(y_cur, __fmaf_rn(w0p[10], z22, __fmaf_rn(w0p[9], z21, __fmaf_rn(w0p[6], z12, __fmul_rn(w0p[5], z11)))));
                const float v1 = __fadd_rn(y_cur, __fmaf_rn(w1p[10], z22, __fmaf_rn(w1p[9], z21, __fmaf_rn(w1p[6], z12, __fmul_rn(w1p[5], z11)))));
                const float v2 = __fadd_rn(y_cur, __fmaf_rn(w2p[10], z22, __fmaf_rn(w2p[9], z21, __fmaf_rn(w2p[6], z12, __fmul_rn(w2p[5], z11)))));
                const float v3 = __fadd_rn(y_cur, __fmaf_rn(w3p[10], z22, __fmaf_rn(w3p[9], z21, __fmaf_rn(w3p[6], z12, __fmul_rn(w3p[5], z11)))));
                float4 *dst4 = reinterpret_cast<float4 *>(out_plane + static_cast<size_t>(gh * 4 + a) * Ws);
                dst4[gw] = make_float4(v0, v1, v2, v3);
            }
        }
    } else if constexpr (S == 2) {
        const float z00 = s_z[ty + 0][tx + 0], z01 = s_z[ty + 0][tx + 1], z02 = s_z[ty + 0][tx + 2], z03 = s_z[ty + 0][tx + 3];
        const float z10 = s_z[ty + 1][tx + 0], z11 = s_z[ty + 1][tx + 1], z12 = s_z[ty + 1][tx + 2], z13 = s_z[ty + 1][tx + 3];
        const float z20 = s_z[ty + 2][tx + 0], z21 = s_z[ty + 2][tx + 1], z22 = s_z[ty + 2][tx + 2], z23 = s_z[ty + 2][tx + 3];
        const float z30 = s_z[ty + 3][tx + 0], z31 = s_z[ty + 3][tx + 1], z32 = s_z[ty + 3][tx + 2], z33 = s_z[ty + 3][tx + 3];
        auto eval_3x3 = [&](const float *wp) -> float {
            float acc = __fmul_rn(wp[0], z00);
            acc = __fmaf_rn(wp[1], z01, acc); acc = __fmaf_rn(wp[2], z02, acc);
            acc = __fmaf_rn(wp[4], z10, acc); acc = __fmaf_rn(wp[5], z11, acc); acc = __fmaf_rn(wp[6], z12, acc);
            acc = __fmaf_rn(wp[8], z20, acc); acc = __fmaf_rn(wp[9], z21, acc); acc = __fmaf_rn(wp[10], z22, acc);
            return __fadd_rn(y_cur, acc);
        };
        auto eval_3x4 = [&](const float *wp) -> float {
            float acc = __fmul_rn(wp[0], z00);
            acc = __fmaf_rn(wp[1], z01, acc); acc = __fmaf_rn(wp[2], z02, acc); acc = __fmaf_rn(wp[3], z03, acc);
            acc = __fmaf_rn(wp[4], z10, acc); acc = __fmaf_rn(wp[5], z11, acc); acc = __fmaf_rn(wp[6], z12, acc); acc = __fmaf_rn(wp[7], z13, acc);
            acc = __fmaf_rn(wp[8], z20, acc); acc = __fmaf_rn(wp[9], z21, acc); acc = __fmaf_rn(wp[10], z22, acc); acc = __fmaf_rn(wp[11], z23, acc);
            return __fadd_rn(y_cur, acc);
        };
        auto eval_4x3 = [&](const float *wp) -> float {
            float acc = __fmul_rn(wp[0], z00);
            acc = __fmaf_rn(wp[1], z01, acc); acc = __fmaf_rn(wp[2], z02, acc);
            acc = __fmaf_rn(wp[4], z10, acc); acc = __fmaf_rn(wp[5], z11, acc); acc = __fmaf_rn(wp[6], z12, acc);
            acc = __fmaf_rn(wp[8], z20, acc); acc = __fmaf_rn(wp[9], z21, acc); acc = __fmaf_rn(wp[10], z22, acc);
            acc = __fmaf_rn(wp[12], z30, acc); acc = __fmaf_rn(wp[13], z31, acc); acc = __fmaf_rn(wp[14], z32, acc);
            return __fadd_rn(y_cur, acc);
        };
        auto eval_4x4 = [&](const float *wp) -> float {
            float acc = __fmul_rn(wp[0], z00);
            acc = __fmaf_rn(wp[1], z01, acc); acc = __fmaf_rn(wp[2], z02, acc); acc = __fmaf_rn(wp[3], z03, acc);
            acc = __fmaf_rn(wp[4], z10, acc); acc = __fmaf_rn(wp[5], z11, acc); acc = __fmaf_rn(wp[6], z12, acc); acc = __fmaf_rn(wp[7], z13, acc);
            acc = __fmaf_rn(wp[8], z20, acc); acc = __fmaf_rn(wp[9], z21, acc); acc = __fmaf_rn(wp[10], z22, acc); acc = __fmaf_rn(wp[11], z23, acc);
            acc = __fmaf_rn(wp[12], z30, acc); acc = __fmaf_rn(wp[13], z31, acc); acc = __fmaf_rn(wp[14], z32, acc); acc = __fmaf_rn(wp[15], z33, acc);
            return __fadd_rn(y_cur, acc);
        };
        if (valid_px) {
            float2 *dst0 = reinterpret_cast<float2 *>(out_plane + static_cast<size_t>(gh * 2) * Ws);
            dst0[gw] = make_float2(eval_3x3(s_w[0]), eval_3x4(s_w[1]));
            float2 *dst1 = reinterpret_cast<float2 *>(out_plane + static_cast<size_t>(gh * 2 + 1) * Ws);
            dst1[gw] = make_float2(eval_4x3(s_w[2]), eval_4x4(s_w[3]));
        }
    } else {
        const float z00 = s_z[ty + 0][tx + 0], z01 = s_z[ty + 0][tx + 1], z02 = s_z[ty + 0][tx + 2];
        const float z10 = s_z[ty + 1][tx + 0], z11 = s_z[ty + 1][tx + 1], z12 = s_z[ty + 1][tx + 2];
        const float z20 = s_z[ty + 2][tx + 0], z21 = s_z[ty + 2][tx + 1], z22 = s_z[ty + 2][tx + 2];
        auto eval_s3 = [&](const float *wp) -> float {
            float acc = __fmul_rn(wp[0], z00);
            acc = __fmaf_rn(wp[1], z01, acc); acc = __fmaf_rn(wp[2], z02, acc);
            acc = __fmaf_rn(wp[4], z10, acc); acc = __fmaf_rn(wp[5], z11, acc); acc = __fmaf_rn(wp[6], z12, acc);
            acc = __fmaf_rn(wp[8], z20, acc); acc = __fmaf_rn(wp[9], z21, acc); acc = __fmaf_rn(wp[10], z22, acc);
            return __fadd_rn(y_cur, acc);
        };
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            #pragma unroll
            for (int b_ph = 0; b_ph < 3; ++b_ph) {
                s_out[ty][tx * 3 + b_ph] = eval_s3(s_w[a * 3 + b_ph]);
            }
            __syncthreads();
            if (gh < H) {
                float *dst_row = out_plane + static_cast<size_t>(gh * 3 + a) * Ws + static_cast<size_t>(w0) * 3;
                const int valid_cols = min(BW * 3, static_cast<int>(Ws) - w0 * 3);
                #pragma unroll
                for (int col = tx; col < BW * 3; col += BW) {
                    if (col < valid_cols) dst_row[col] = s_out[ty][col];
                }
            }
            if (a + 1 < 3) __syncthreads();
        }
    }
}

#ifdef CONVERSE2D_WITH_CUFFTDX
namespace dx = converse2d::dx;

template <unsigned W>
__global__ void poly_row_r2c_kernel(const float *__restrict__ in, float2 *__restrict__ spec, int total_rows) {
    using FFT = typename MakeRowFFT<W, cufftdx::fft_type::r2c>::type;
    using C = typename FFT::value_type;
    constexpr unsigned TY = FFT::block_dim.y;
    constexpr unsigned WH = W / 2u + 1u;
    extern __shared__ __align__(16) unsigned char smem[];
    const unsigned tx = threadIdx.x, ty = threadIdx.y;
    const int row = static_cast<int>(blockIdx.x * TY + ty);
    const bool valid = row < total_rows;
    C reg[FFT::storage_size];
    if constexpr (kPolyRowFolded<W>) {
        if (valid) {
            const float2 *ip2 = reinterpret_cast<const float2 *>(in + static_cast<size_t>(row) * W);
            #pragma unroll
            for (unsigned i = 0; i < FFT::input_ept; ++i) {
                const unsigned k = tx + i * FFT::stride;
                if (k < FFT::input_length) {
                    const float2 v = ip2[k];
                    reg[i] = C{v.x, v.y};
                }
            }
        } else {
            #pragma unroll
            for (unsigned i = 0; i < FFT::input_ept; ++i) reg[i] = C{0.0f, 0.0f};
        }
    } else {
        auto *rreg = reinterpret_cast<typename FFT::input_type *>(reg);
        if (valid) {
            const float *ip = in + static_cast<size_t>(row) * W;
            #pragma unroll
            for (unsigned i = 0; i < FFT::input_ept; ++i) {
                const unsigned k = tx + i * FFT::stride;
                if (k < FFT::input_length) rreg[i] = ip[k];
            }
        } else {
            #pragma unroll
            for (unsigned i = 0; i < FFT::input_ept; ++i) rreg[i] = 0.0f;
        }
    }
    FFT().execute(reg, smem);
    if (valid) {
        const auto *res = reinterpret_cast<const typename FFT::output_type *>(reg);
        float2 *op = spec + static_cast<size_t>(row) * WH;
        #pragma unroll
        for (unsigned i = 0; i < FFT::output_ept; ++i) {
            const unsigned k = tx + i * FFT::stride;
            if (k < FFT::output_length) op[k] = make_float2(res[i].x, res[i].y);
        }
    }
}

template <unsigned W, bool ADD_INPLACE>
__global__ void poly_row_c2r_kernel(const float2 *__restrict__ spec, float *__restrict__ out, int total_rows) {
    using FFT = typename MakeRowFFT<W, cufftdx::fft_type::c2r>::type;
    using C = typename FFT::value_type;
    constexpr unsigned TY = FFT::block_dim.y;
    constexpr unsigned WH = W / 2u + 1u;
    extern __shared__ __align__(16) unsigned char smem[];
    const unsigned tx = threadIdx.x, ty = threadIdx.y;
    const int row = static_cast<int>(blockIdx.x * TY + ty);
    const bool valid = row < total_rows;
    C reg[FFT::storage_size];
    if (valid) {
        const float2 *sp = spec + static_cast<size_t>(row) * WH;
        #pragma unroll
        for (unsigned i = 0; i < FFT::input_ept; ++i) {
            const unsigned k = tx + i * FFT::stride;
            if (k < FFT::input_length) {
                const float2 v = sp[k];
                reg[i] = C{v.x, v.y};
            }
        }
    } else {
        #pragma unroll
        for (unsigned i = 0; i < FFT::input_ept; ++i) reg[i] = C{0.0f, 0.0f};
    }
    FFT().execute(reg, smem);
    if (valid) {
        if constexpr (kPolyRowFolded<W>) {
            const auto *res = reinterpret_cast<const typename FFT::output_type *>(reg);
            float2 *op2 = reinterpret_cast<float2 *>(out + static_cast<size_t>(row) * W);
            #pragma unroll
            for (unsigned i = 0; i < FFT::output_ept; ++i) {
                const unsigned k = tx + i * FFT::stride;
                if (k < FFT::output_length) {
                    if constexpr (ADD_INPLACE) {
                        const float2 sk = op2[k];
                        op2[k] = make_float2(__fadd_rn(res[i].x, sk.x), __fadd_rn(res[i].y, sk.y));
                    } else {
                        op2[k] = make_float2(res[i].x, res[i].y);
                    }
                }
            }
        } else {
            const auto *rreg = reinterpret_cast<const typename FFT::output_type *>(reg);
            float *op = out + static_cast<size_t>(row) * W;
            #pragma unroll
            for (unsigned i = 0; i < FFT::output_ept; ++i) {
                const unsigned k = tx + i * FFT::stride;
                if (k < FFT::output_length) {
                    op[k] = ADD_INPLACE ? __fadd_rn(rreg[i], op[k]) : rreg[i];
                }
            }
        }
    }
}

template <unsigned W>
cudaError_t launch_row_r2c_t(const float *in, float2 *spec, int planes, int H, cudaStream_t stream) {
    using FFT = typename MakeRowFFT<W, cufftdx::fft_type::r2c>::type;
    const int total_rows = planes * H;
    const unsigned blocks = (static_cast<unsigned>(total_rows) + FFT::block_dim.y - 1u) / FFT::block_dim.y;
    const unsigned smem = dx::round16(FFT::shared_memory_size);
    if (auto err = dx::configure_smem<poly_row_r2c_kernel<W>>(smem, stream)) return err;
    poly_row_r2c_kernel<W><<<blocks, FFT::block_dim, smem, stream>>>(in, spec, total_rows);
    return cudaGetLastError();
}

template <unsigned W, bool ADD_INPLACE>
cudaError_t launch_row_c2r_t(const float2 *spec, float *out, int planes, int H, cudaStream_t stream) {
    using FFT = typename MakeRowFFT<W, cufftdx::fft_type::c2r>::type;
    const int total_rows = planes * H;
    const unsigned blocks = (static_cast<unsigned>(total_rows) + FFT::block_dim.y - 1u) / FFT::block_dim.y;
    const unsigned smem = dx::round16(FFT::shared_memory_size);
    if (auto err = dx::configure_smem<poly_row_c2r_kernel<W, ADD_INPLACE>>(smem, stream)) return err;
    poly_row_c2r_kernel<W, ADD_INPLACE><<<blocks, FFT::block_dim, smem, stream>>>(spec, out, total_rows);
    return cudaGetLastError();
}

template <unsigned W, cufftdx::fft_type Type, auto Kernel>
KernelStageAttrs query_row_attrs_t() {
    using FFT = typename MakeRowFFT<W, Type>::type;
    const int thr = static_cast<int>(FFT::block_dim.x * FFT::block_dim.y * FFT::block_dim.z);
    const int smem = static_cast<int>(dx::round16(FFT::shared_memory_size));
    return fill_stage_attrs(Kernel, thr, smem, static_cast<int>(FFT::block_dim.y));
}

template <bool ADD_INPLACE>
cudaError_t dispatch_row_c2r(const float2 *spec, float *out, int planes, int H, int W, cudaStream_t stream) {
    switch (W) {
        case 32:  return launch_row_c2r_t<32, ADD_INPLACE>(spec, out, planes, H, stream);
        case 48:  return launch_row_c2r_t<48, ADD_INPLACE>(spec, out, planes, H, stream);
        case 64:  return launch_row_c2r_t<64, ADD_INPLACE>(spec, out, planes, H, stream);
        case 96:  return launch_row_c2r_t<96, ADD_INPLACE>(spec, out, planes, H, stream);
        case 128: return launch_row_c2r_t<128, ADD_INPLACE>(spec, out, planes, H, stream);
        case 192: return launch_row_c2r_t<192, ADD_INPLACE>(spec, out, planes, H, stream);
        case 256: return launch_row_c2r_t<256, ADD_INPLACE>(spec, out, planes, H, stream);
        default:  return cudaErrorInvalidValue;
    }
}
#endif // CONVERSE2D_WITH_CUFFTDX

} // namespace

cudaError_t launch_spatial_reconstruct(
    const float *y, const float *z, const float *weight, float *out,
    int chunk_planes, int plane_offset, int C, int H, int W,
    int kb, int kc, int kh, int kw, int scale, cudaStream_t stream) {
    constexpr int BH = 8, BW = 32;
    const dim3 block(BW, BH, 1);
    const dim3 grid((W + BW - 1) / BW, (H + BH - 1) / BH, chunk_planes);
    if (scale == 2) poly_spatial_reconstruct_kernel<2, BH, BW><<<grid, block, 0, stream>>>(y, z, weight, out, chunk_planes, plane_offset, C, H, W, kb, kc, kh, kw);
    else if (scale == 3) poly_spatial_reconstruct_kernel<3, BH, BW><<<grid, block, 0, stream>>>(y, z, weight, out, chunk_planes, plane_offset, C, H, W, kb, kc, kh, kw);
    else if (scale == 4) poly_spatial_reconstruct_kernel<4, BH, BW><<<grid, block, 0, stream>>>(y, z, weight, out, chunk_planes, plane_offset, C, H, W, kb, kc, kh, kw);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

KernelStageAttrs query_spatial_reconstruct_attrs(int scale) {
    if (scale == 2) return fill_stage_attrs(poly_spatial_reconstruct_kernel<2, 8, 32>, 256, 0, 8);
    if (scale == 3) return fill_stage_attrs(poly_spatial_reconstruct_kernel<3, 8, 32>, 256, 0, 8);
    if (scale == 4) return fill_stage_attrs(poly_spatial_reconstruct_kernel<4, 8, 32>, 256, 0, 8);
    return KernelStageAttrs{};
}

#ifdef CONVERSE2D_WITH_CUFFTDX
bool dx_supported(int H, int W) { return valid_dx_dim(H) && valid_dx_dim(W); }

cudaError_t launch_row_r2c(const float *in, float2 *spec, int planes, int H, int W, cudaStream_t stream) {
    switch (W) {
        case 32:  return launch_row_r2c_t<32>(in, spec, planes, H, stream);
        case 48:  return launch_row_r2c_t<48>(in, spec, planes, H, stream);
        case 64:  return launch_row_r2c_t<64>(in, spec, planes, H, stream);
        case 96:  return launch_row_r2c_t<96>(in, spec, planes, H, stream);
        case 128: return launch_row_r2c_t<128>(in, spec, planes, H, stream);
        case 192: return launch_row_r2c_t<192>(in, spec, planes, H, stream);
        case 256: return launch_row_r2c_t<256>(in, spec, planes, H, stream);
        default:  return cudaErrorInvalidValue;
    }
}

cudaError_t launch_row_c2r(const float2 *spec, float *out, int planes, int H, int W, cudaStream_t stream) {
    return dispatch_row_c2r<false>(spec, out, planes, H, W, stream);
}

cudaError_t launch_row_c2r_add_inplace(const float2 *spec, float *out, int planes, int H, int W, cudaStream_t stream) {
    return dispatch_row_c2r<true>(spec, out, planes, H, W, stream);
}

KernelStageAttrs query_row_r2c_attrs(int W) {
    switch (W) {
        case 32:  return query_row_attrs_t<32, cufftdx::fft_type::r2c, poly_row_r2c_kernel<32>>();
        case 48:  return query_row_attrs_t<48, cufftdx::fft_type::r2c, poly_row_r2c_kernel<48>>();
        case 64:  return query_row_attrs_t<64, cufftdx::fft_type::r2c, poly_row_r2c_kernel<64>>();
        case 96:  return query_row_attrs_t<96, cufftdx::fft_type::r2c, poly_row_r2c_kernel<96>>();
        case 128: return query_row_attrs_t<128, cufftdx::fft_type::r2c, poly_row_r2c_kernel<128>>();
        case 192: return query_row_attrs_t<192, cufftdx::fft_type::r2c, poly_row_r2c_kernel<192>>();
        case 256: return query_row_attrs_t<256, cufftdx::fft_type::r2c, poly_row_r2c_kernel<256>>();
        default:  return KernelStageAttrs{};
    }
}

KernelStageAttrs query_row_c2r_attrs(int W) {
    switch (W) {
        case 32:  return query_row_attrs_t<32, cufftdx::fft_type::c2r, poly_row_c2r_kernel<32, false>>();
        case 48:  return query_row_attrs_t<48, cufftdx::fft_type::c2r, poly_row_c2r_kernel<48, false>>();
        case 64:  return query_row_attrs_t<64, cufftdx::fft_type::c2r, poly_row_c2r_kernel<64, false>>();
        case 96:  return query_row_attrs_t<96, cufftdx::fft_type::c2r, poly_row_c2r_kernel<96, false>>();
        case 128: return query_row_attrs_t<128, cufftdx::fft_type::c2r, poly_row_c2r_kernel<128, false>>();
        case 192: return query_row_attrs_t<192, cufftdx::fft_type::c2r, poly_row_c2r_kernel<192, false>>();
        case 256: return query_row_attrs_t<256, cufftdx::fft_type::c2r, poly_row_c2r_kernel<256, false>>();
        default:  return KernelStageAttrs{};
    }
}
#else
bool dx_supported(int, int) { return false; }
cudaError_t launch_row_r2c(const float *, float2 *, int, int, int, cudaStream_t) { return cudaErrorNotSupported; }
cudaError_t launch_row_c2r(const float2 *, float *, int, int, int, cudaStream_t) { return cudaErrorNotSupported; }
cudaError_t launch_row_c2r_add_inplace(const float2 *, float *, int, int, int, cudaStream_t) { return cudaErrorNotSupported; }
KernelStageAttrs query_row_r2c_attrs(int) { return KernelStageAttrs{}; }
KernelStageAttrs query_row_c2r_attrs(int) { return KernelStageAttrs{}; }
#endif // CONVERSE2D_WITH_CUFFTDX

} // namespace converse2d::polyphase_shared
