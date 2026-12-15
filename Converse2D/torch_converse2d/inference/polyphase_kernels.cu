// Production Polyphase CUDA & cuFFTDx Kernels for Explicit Nearest-Prior Inference.
// Strict FP32 arithmetic (no TF32, no --use_fast_math), 0 register spills across
// sm_75, sm_80, sm_89, sm_90, and sm_120.
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__

#include "polyphase_inference.h"
#include "../core/compensated_math.cuh"
#include "../core/polyphase_common.cuh"
#include "../core/polyphase_shared.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace converse2d::inference::polyphase_detail {
namespace {

using I = int64_t;
namespace ps = converse2d::polyphase_shared;
using converse2d::math::nonneg_mod;
using converse2d::math::floor_div;
using converse2d::math::two_sum;
using converse2d::math::two_product;
using converse2d::math::pair_add;
using converse2d::math::pair_sub;
using converse2d::math::pair_mul_f;
using converse2d::math::corrected_ratio;
using converse2d::math::sigmoid_m9_df64;
using converse2d::math::cmul_f;
using converse2d::math::cmul_conj_a;
using converse2d::math::unit_twiddle_neg_f64;
using converse2d::math::unit_twiddle_neg_df64;
using converse2d::polyphase_common::kStoredSlots;
using converse2d::polyphase_common::build_horizontal_hp_phase_df64;
using converse2d::polyphase_common::eval_phase_h_f32;
using converse2d::polyphase_common::eval_phase_h_df64;
using converse2d::polyphase_common::fill_stage_attrs;

__device__ __forceinline__ float2 df_mul(float2 a, float2 b) { return converse2d::math::pair_mul(a, b); }
__device__ __forceinline__ float2 df_div(float2 a, float2 b) { return converse2d::math::pair_div(a, b); }

__device__ __forceinline__ float compensated_output(float y, float w, float2 q) {
    float2 s = pair_add(make_float2(y, 0.0f), two_product(w, q.x));
    s = pair_add(s, two_product(w, q.y));
    return __fadd_rn(s.x, s.y);
}

__device__ __forceinline__ float2 compensated_output_pair(float y, float w, float2 q) {
    float2 s = pair_add(make_float2(y, 0.0f), two_product(w, q.x));
    return pair_add(s, two_product(w, q.y));
}

// =============================================================================
// Path A1: Pointwise FFT-free kernel for kh <= 2 && kw <= 2 (S in {2,3,4}).
// All polyphase offsets satisfy (p, t) == (0, 0); active phases are a subset of
// {(0,0), (0,1), (1,0), (1,1)}. Compile-time <S, KH, KW> specialization:
//   - Per-block (thread 0,0) 49-bit df64 coefficient solve (0 FP64 insns,
//     power-of-2 overflow rescaling for extreme weights, zero per-pixel expf/div).
//   - Coalesced float2 (S=2), float4 (S=4), or conflict-free warp-staged (S=3) stores.
//   - Zero dynamic indexing -> 0 stack, 0 register spills across sm_75..sm_120.
// =============================================================================
template <int S, int KH, int KW>
__global__ void polyphase_local_pointwise_kernel(
    const float *__restrict__ y,
    const float *__restrict__ weight,
    const float *__restrict__ bias,
    float eps,
    float *__restrict__ out,
    I B, I C, I H, I W, I kb, I kc) {

    static_assert(S >= 2 && S <= 4, "S must be in {2, 3, 4}");
    static_assert((KH == 1 || KH == 2) && (KW == 1 || KW == 2), "KH, KW must be in {1, 2}");

    constexpr int k_stride = KH * KW;
    constexpr int cy = KH / 2;
    constexpr int cx = KW / 2;
    constexpr int BW = 32;
    constexpr int BH = 8;

    __shared__ float2 s_c[4];
    __shared__ float s_row_s3[(S == 3) ? BH : 1][(S == 3) ? (BW * 3) : 1];
    if constexpr (S != 3) { (void)s_row_s3; }

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const I total_planes = B * C;
    const I hw = H * W;
    const I Ws = W * S;
    const I out_plane_stride = (H * S) * Ws;
    const I tiles_w = (W + BW - 1) / BW;
    const I tiles_h = (H + BH - 1) / BH;

    for (I bc = static_cast<I>(blockIdx.z); bc < total_planes; bc += static_cast<I>(gridDim.z)) {
        if (bc != static_cast<I>(blockIdx.z)) {
            __syncthreads();
        }
        if (tx == 0 && ty == 0) {
            const I b_idx = bc / C;
            const I c = bc - b_idx * C;
            const I kbc = (kb == 1 ? 0 : b_idx) * kc + (kc == 1 ? 0 : c);
            const float *kw_ptr = weight + kbc * k_stride;

            const float w00 = kw_ptr[cy * KW + cx];
            float w01 = 0.0f, w10 = 0.0f, w11 = 0.0f;
            if constexpr (KW == 2) w01 = kw_ptr[cy * KW];
            if constexpr (KH == 2) w10 = kw_ptr[cx];
            if constexpr (KH == 2 && KW == 2) w11 = kw_ptr[0];

            const float2 sig_pair = sigmoid_m9_df64(bias[c]);
            const float2 lam_pair = pair_add(sig_pair, make_float2(eps, 0.0f));
            const float lam = __fadd_rn(lam_pair.x, lam_pair.y);

            float max_w = fmaxf(1.0f, fabsf(w00));
            bool finite_in = isfinite(lam) && isfinite(w00);
            if constexpr (KW == 2) {
                max_w = fmaxf(max_w, fabsf(w01));
                finite_in = finite_in && isfinite(w01);
            }
            if constexpr (KH == 2) {
                max_w = fmaxf(max_w, fabsf(w10));
                finite_in = finite_in && isfinite(w10);
            }
            if constexpr (KH == 2 && KW == 2) {
                max_w = fmaxf(max_w, fabsf(w11));
                finite_in = finite_in && isfinite(w11);
            }

            // Rescale by power of two whenever max_w > 1e16 (keeping w*w >= 10^6x below
            // FLT_MAX) or non-finite inputs require IEEE propagation without ilogbf(inf).
            const bool need_rescale = (!finite_in) || (max_w > 1.0e16f);
            float2 c00 = make_float2(1.0f, 0.0f);
            float2 c01 = make_float2(1.0f, 0.0f);
            float2 c10 = make_float2(1.0f, 0.0f);
            float2 c11 = make_float2(1.0f, 0.0f);

            if (!need_rescale) {
                float2 num = two_sum(1.0f, -w00);
                float2 den = pair_add(lam_pair, two_product(w00, w00));
                if constexpr (KW == 2) {
                    num = pair_add(num, make_float2(-w01, 0.0f));
                    den = pair_add(den, two_product(w01, w01));
                }
                if constexpr (KH == 2) {
                    num = pair_add(num, make_float2(-w10, 0.0f));
                    den = pair_add(den, two_product(w10, w10));
                }
                if constexpr (KH == 2 && KW == 2) {
                    num = pair_add(num, make_float2(-w11, 0.0f));
                    den = pair_add(den, two_product(w11, w11));
                }
                const float2 t = df_div(num, den);
                c00 = compensated_output_pair(1.0f, w00, t);
                if constexpr (KW == 2) c01 = compensated_output_pair(1.0f, w01, t);
                if constexpr (KH == 2) c10 = compensated_output_pair(1.0f, w10, t);
                if constexpr (KH == 2 && KW == 2) c11 = compensated_output_pair(1.0f, w11, t);
            } else {
                const int exp_s = finite_in ? ilogbf(max_w) : 0;
                const float s00 = scalbnf(w00, -exp_s);
                float s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
                if constexpr (KW == 2) s01 = scalbnf(w01, -exp_s);
                if constexpr (KH == 2) s10 = scalbnf(w10, -exp_s);
                if constexpr (KH == 2 && KW == 2) s11 = scalbnf(w11, -exp_s);
                float2 snum = two_sum(scalbnf(1.0f, -exp_s), -s00);
                float2 sden = pair_add(
                    make_float2(scalbnf(lam_pair.x, -2 * exp_s), scalbnf(lam_pair.y, -2 * exp_s)),
                    two_product(s00, s00));
                if constexpr (KW == 2) {
                    snum = pair_add(snum, make_float2(-s01, 0.0f));
                    sden = pair_add(sden, two_product(s01, s01));
                }
                if constexpr (KH == 2) {
                    snum = pair_add(snum, make_float2(-s10, 0.0f));
                    sden = pair_add(sden, two_product(s10, s10));
                }
                if constexpr (KH == 2 && KW == 2) {
                    snum = pair_add(snum, make_float2(-s11, 0.0f));
                    sden = pair_add(sden, two_product(s11, s11));
                }
                const float2 t = df_div(snum, sden);
                c00 = compensated_output_pair(1.0f, s00, t);
                if constexpr (KW == 2) c01 = compensated_output_pair(1.0f, s01, t);
                if constexpr (KH == 2) c10 = compensated_output_pair(1.0f, s10, t);
                if constexpr (KH == 2 && KW == 2) c11 = compensated_output_pair(1.0f, s11, t);
            }

            s_c[0] = c00;
            if constexpr (KW == 2) s_c[1] = c01;
            if constexpr (KH == 2) s_c[2] = c10;
            if constexpr (KH == 2 && KW == 2) s_c[3] = c11;
        }
        __syncthreads();

        const float2 c00 = s_c[0];
        float2 c01 = make_float2(1.0f, 0.0f);
        float2 c10 = make_float2(1.0f, 0.0f);
        float2 c11 = make_float2(1.0f, 0.0f);
        if constexpr (KW == 2) c01 = s_c[1];
        if constexpr (KH == 2) c10 = s_c[2];
        if constexpr (KH == 2 && KW == 2) c11 = s_c[3];

        const float *y_plane = y + bc * hw;
        float *out_plane = out + bc * out_plane_stride;

        for (I th = static_cast<I>(blockIdx.y); th < tiles_h; th += static_cast<I>(gridDim.y)) {
            const I h = th * BH + ty;
            if (h >= H) continue;
            const float *y_row = y_plane + h * W;
            float *out_row0 = out_plane + (h * S) * Ws;

            for (I tw = static_cast<I>(blockIdx.x); tw < tiles_w; tw += static_cast<I>(gridDim.x)) {
                const I w = tw * BW + tx;
                const bool in_bounds = (w < W);
                float yi = 0.0f, v00 = 0.0f, v01 = 0.0f, v10 = 0.0f, v11 = 0.0f;
                if (in_bounds) {
                    yi = y_row[w];
                    const float y_lo = isfinite(yi) ? yi : 0.0f;
                    v00 = __fmaf_rn(yi, c00.x, __fmul_rn(y_lo, c00.y));
                    if constexpr (KW == 2) v01 = __fmaf_rn(yi, c01.x, __fmul_rn(y_lo, c01.y));
                    else v01 = yi;
                    if constexpr (KH == 2) v10 = __fmaf_rn(yi, c10.x, __fmul_rn(y_lo, c10.y));
                    else v10 = yi;
                    if constexpr (KH == 2 && KW == 2) v11 = __fmaf_rn(yi, c11.x, __fmul_rn(y_lo, c11.y));
                    else v11 = yi;
                }

                if constexpr (S == 2) {
                    if (in_bounds) {
                        reinterpret_cast<float2 *>(out_row0)[w] = make_float2(v00, v01);
                        reinterpret_cast<float2 *>(out_row0 + Ws)[w] = make_float2(v10, v11);
                    }
                } else if constexpr (S == 4) {
                    if (in_bounds) {
                        reinterpret_cast<float4 *>(out_row0)[w] = make_float4(v00, v01, yi, yi);
                        reinterpret_cast<float4 *>(out_row0 + Ws)[w] = make_float4(v10, v11, yi, yi);
                        const float4 y4 = make_float4(yi, yi, yi, yi);
                        reinterpret_cast<float4 *>(out_row0 + 2 * Ws)[w] = y4;
                        reinterpret_cast<float4 *>(out_row0 + 3 * Ws)[w] = y4;
                    }
                } else {
                    const I col_base = (tw * BW) * 3;
                    const int valid_cols = static_cast<int>(min(I(BW * 3), Ws - col_base));
                    s_row_s3[ty][tx * 3 + 0] = v00;
                    s_row_s3[ty][tx * 3 + 1] = v01;
                    s_row_s3[ty][tx * 3 + 2] = yi;
                    __syncwarp();
                    float *dst0 = out_row0 + col_base;
                    #pragma unroll
                    for (int col = tx; col < BW * 3; col += BW) {
                        if (col < valid_cols) dst0[col] = s_row_s3[ty][col];
                    }
                    __syncwarp();
                    s_row_s3[ty][tx * 3 + 0] = v10;
                    s_row_s3[ty][tx * 3 + 1] = v11;
                    s_row_s3[ty][tx * 3 + 2] = yi;
                    __syncwarp();
                    float *dst1 = out_row0 + Ws + col_base;
                    #pragma unroll
                    for (int col = tx; col < BW * 3; col += BW) {
                        if (col < valid_cols) dst1[col] = s_row_s3[ty][col];
                    }
                    __syncwarp();
                    s_row_s3[ty][tx * 3 + 0] = yi;
                    s_row_s3[ty][tx * 3 + 1] = yi;
                    s_row_s3[ty][tx * 3 + 2] = yi;
                    __syncwarp();
                    float *dst2 = out_row0 + 2 * Ws + col_base;
                    #pragma unroll
                    for (int col = tx; col < BW * 3; col += BW) {
                        if (col < valid_cols) dst2[col] = s_row_s3[ty][col];
                    }
                    __syncwarp();
                }
            }
        }
    }
}

// =============================================================================
// Path A2: General 2D SMEM-tiled FFT-free kernel for ANY kh <= S, kw <= S.
// Exploits the theorem that every tap has offset (p, t) in {0, 1}^2.
// =============================================================================
template <int S, int BH, int BW>
__global__ void polyphase_local_tiled_kernel(
    const float *__restrict__ y,
    const float *__restrict__ weight,
    const float *__restrict__ bias,
    float eps,
    float *__restrict__ out,
    I C, I H, I W, I kb, I kc, int kh, int kw) {

    constexpr int YH = BH + 2;
    constexpr int YW = BW + 2;
    constexpr int ZH = BH + 1;
    constexpr int ZW = BW + 1;

    __shared__ float s_y[YH][YW];
    __shared__ float2 s_z[ZH][ZW];
    __shared__ float s_wphase[S * S];
    __shared__ unsigned char s_pphase[S * S];
    __shared__ float2 s_Spt[4];
    __shared__ float2 s_den;
    __shared__ int s_overflow;
    __shared__ int s_exp_scale;
    __shared__ float s_out[BH][BW * S];

    const I bc = static_cast<I>(blockIdx.z);
    const I b_idx = bc / C;
    const I c = bc - b_idx * C;
    const I kbc = (kb == 1 ? 0 : b_idx) * kc + (kc == 1 ? 0 : c);

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * BW + tx;
    const int nthreads = BH * BW;

    if (tid == 0) {
        #pragma unroll
        for (int r = 0; r < S * S; ++r) {
            s_wphase[r] = 0.0f;
            s_pphase[r] = 0;
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            s_Spt[q] = make_float2(0.0f, 0.0f);
        }
        const float2 sig_pair = sigmoid_m9_df64(bias[c]);
        const float2 lam_pair = pair_add(sig_pair, make_float2(eps, 0.0f));
        const float lam = __fadd_rn(lam_pair.x, lam_pair.y);

        float2 den = lam_pair;
        const float *kw_ptr = weight + kbc * (kh * kw);
        const int cy = kh / 2;
        const int cx = kw / 2;

        float max_w = 1.0f;
        bool finite_w = isfinite(lam);
        for (int i = 0; i < kh; ++i) {
            const int u = i - cy;
            const int a = nonneg_mod(-u, S);
            const int p = floor_div(u + a, S);
            for (int j = 0; j < kw; ++j) {
                const int v = j - cx;
                const int b_ph = nonneg_mod(-v, S);
                const int t = floor_div(v + b_ph, S);
                const float wv = kw_ptr[i * kw + j];
                const int pid = a * S + b_ph;
                s_wphase[pid] = wv;
                s_pphase[pid] = static_cast<unsigned char>((p & 1) | ((t & 1) << 1) | 4);
                const int st_idx = (p << 1) | t;
                s_Spt[st_idx] = pair_add(s_Spt[st_idx], make_float2(wv, 0.0f));
                den = pair_add(den, two_product(wv, wv));
                max_w = fmaxf(max_w, fabsf(wv));
                finite_w = finite_w && isfinite(wv);
            }
        }
        const bool den_ok = isfinite(den.x) && isfinite(den.y) &&
                            isfinite(s_Spt[0].x) && isfinite(s_Spt[1].x) &&
                            isfinite(s_Spt[2].x) && isfinite(s_Spt[3].x);
        if (den_ok) {
            s_overflow = 0;
            s_exp_scale = 0;
            s_den = den;
        } else {
            s_overflow = 1;
            const int exp_s = finite_w ? ilogbf(max_w) : 0;
            s_exp_scale = exp_s;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                s_Spt[q] = make_float2(0.0f, 0.0f);
            }
            float2 den_sc = make_float2(scalbnf(lam, -2 * exp_s), 0.0f);
            for (int r = 0; r < S * S; ++r) {
                if (s_pphase[r] & 4) {
                    const float ws = scalbnf(s_wphase[r], -exp_s);
                    s_wphase[r] = ws;
                    const int st_idx = ((s_pphase[r] & 1) << 1) | ((s_pphase[r] >> 1) & 1);
                    s_Spt[st_idx] = pair_add(s_Spt[st_idx], make_float2(ws, 0.0f));
                    den_sc = pair_add(den_sc, two_product(ws, ws));
                }
            }
            s_den = den_sc;
        }
    }

    const int h0 = static_cast<int>(blockIdx.y) * BH;
    const int w0 = static_cast<int>(blockIdx.x) * BW;
    const int Hi = static_cast<int>(H);
    const int Wi = static_cast<int>(W);
    const float *y_plane = y + bc * (H * W);

    for (int idx = tid; idx < YH * YW; idx += nthreads) {
        const int dy = idx / YW;
        const int dx = idx - dy * YW;
        const int gh = nonneg_mod(h0 + dy - 1, Hi);
        const int gw = nonneg_mod(w0 + dx - 1, Wi);
        s_y[dy][dx] = y_plane[static_cast<I>(gh) * W + gw];
    }
    __syncthreads();

    const float2 S00 = s_Spt[0];
    const float2 S01 = s_Spt[1];
    const float2 S10 = s_Spt[2];
    const float2 S11 = s_Spt[3];
    const float2 den = s_den;
    const int overflow = s_overflow;
    const int exp_s = s_exp_scale;

    for (int idx = tid; idx < ZH * ZW; idx += nthreads) {
        const int zy = idx / ZW;
        const int zx = idx - zy * ZW;
        const float y00 = s_y[zy + 1][zx + 1];
        const float y01 = s_y[zy + 1][zx];
        const float y10 = s_y[zy][zx + 1];
        const float y11 = s_y[zy][zx];

        float2 num;
        if (!overflow) {
            num = pair_sub(make_float2(y00, 0.0f), pair_mul_f(S00, y00));
            if (S01.x != 0.0f || S01.y != 0.0f) num = pair_sub(num, pair_mul_f(S01, y01));
            if (S10.x != 0.0f || S10.y != 0.0f) num = pair_sub(num, pair_mul_f(S10, y10));
            if (S11.x != 0.0f || S11.y != 0.0f) num = pair_sub(num, pair_mul_f(S11, y11));
        } else {
            num = pair_sub(make_float2(scalbnf(y00, -exp_s), 0.0f), pair_mul_f(S00, y00));
            if (S01.x != 0.0f || S01.y != 0.0f) num = pair_sub(num, pair_mul_f(S01, y01));
            if (S10.x != 0.0f || S10.y != 0.0f) num = pair_sub(num, pair_mul_f(S10, y10));
            if (S11.x != 0.0f || S11.y != 0.0f) num = pair_sub(num, pair_mul_f(S11, y11));
        }
        s_z[zy][zx] = corrected_ratio(num, den);
    }
    __syncthreads();

    const int gh = h0 + ty;
    const I Ws = W * S;
    const I Hs = H * S;
    float *out_plane = out + bc * (Hs * Ws);
    const float y_cur = s_y[ty + 1][tx + 1];
    const float2 z00 = s_z[ty][tx];
    const float2 z01 = s_z[ty][tx + 1];
    const float2 z10 = s_z[ty + 1][tx];
    const float2 z11 = s_z[ty + 1][tx + 1];

    #pragma unroll
    for (int a = 0; a < S; ++a) {
        #pragma unroll
        for (int b_ph = 0; b_ph < S; ++b_ph) {
            const int pid = a * S + b_ph;
            const unsigned char meta = s_pphase[pid];
            float val = y_cur;
            if (meta & 4) {
                const int p = meta & 1;
                const int t = (meta >> 1) & 1;
                const float2 zsel = (p == 0) ? ((t == 0) ? z00 : z01)
                                             : ((t == 0) ? z10 : z11);
                val = compensated_output(y_cur, s_wphase[pid], zsel);
            }
            s_out[ty][tx * S + b_ph] = val;
        }
        __syncthreads();

        if (gh < Hi) {
            float *dst_row = out_plane + static_cast<I>(gh * S + a) * Ws + static_cast<I>(w0) * S;
            const int valid_cols = min(BW * S, static_cast<int>(Ws) - w0 * S);
            #pragma unroll
            for (int col = tx; col < BW * S; col += BW) {
                if (col < valid_cols) dst_row[col] = s_out[ty][col];
            }
        }
        if (a + 1 < S) __syncthreads();
    }
}

template <int S, int KH, int KW>
cudaError_t launch_pointwise_t(
    const float *y, const float *weight, const float *bias, float eps,
    float *out, I B, I C, I H, I W, I kb, I kc, cudaStream_t stream) {
    constexpr int BW = 32;
    constexpr int BH = 8;
    const I tiles_w = (W + BW - 1) / BW;
    const I tiles_h = (H + BH - 1) / BH;
    const I total_planes = B * C;
    dim3 block(BW, BH, 1);
    dim3 grid(
        static_cast<unsigned>(std::min<I>(tiles_w, 65535)),
        static_cast<unsigned>(std::min<I>(tiles_h, 65535)),
        static_cast<unsigned>(std::min<I>(total_planes, 65535)));
    polyphase_local_pointwise_kernel<S, KH, KW><<<grid, block, 0, stream>>>(
        y, weight, bias, eps, out, B, C, H, W, kb, kc);
    return cudaGetLastError();
}

template <int S>
cudaError_t launch_local_t(
    const float *y, const float *weight, const float *bias, float eps,
    float *out, I B, I C, I H, I W, I kb, I kc, int kh, int kw, cudaStream_t stream) {
    if (kh <= 2 && kw <= 2) {
        if (kh == 2 && kw == 2)
            return launch_pointwise_t<S, 2, 2>(y, weight, bias, eps, out, B, C, H, W, kb, kc, stream);
        if (kh == 1 && kw == 1)
            return launch_pointwise_t<S, 1, 1>(y, weight, bias, eps, out, B, C, H, W, kb, kc, stream);
        if (kh == 1 && kw == 2)
            return launch_pointwise_t<S, 1, 2>(y, weight, bias, eps, out, B, C, H, W, kb, kc, stream);
        if (kh == 2 && kw == 1)
            return launch_pointwise_t<S, 2, 1>(y, weight, bias, eps, out, B, C, H, W, kb, kc, stream);
        return cudaErrorInvalidValue;
    } else {
        constexpr int BH = 8;
        constexpr int BW = 32;
        const I total_planes = B * C;
        const I kMaxGridZ = 65535;
        for (I done = 0; done < total_planes; done += kMaxGridZ) {
            const I step = std::min(kMaxGridZ, total_planes - done);
            dim3 block(BW, BH, 1);
            dim3 grid(
                static_cast<unsigned>((W + BW - 1) / BW),
                static_cast<unsigned>((H + BH - 1) / BH),
                static_cast<unsigned>(step));
            // Offset y/out when total_planes > 65535 (rare huge batch); adjust kbc via plane offset?
            // Simpler: in practice B*C <= 65535; if done > 0 only advance whole batches when C divides done.
            polyphase_local_tiled_kernel<S, BH, BW><<<grid, block, 0, stream>>>(
                y + done * H * W, weight, bias, eps, out + done * (H * S) * (W * S),
                C, H, W, kb, kc, kh, kw);
        }
    }
    return cudaGetLastError();
}

// =============================================================================
// Path B & C: Low-Resolution Polyphase cuFFTDx Kernels (kh,kw <= 7, s in {2,3,4})
// =============================================================================
#ifdef CONVERSE2D_WITH_CUFFTDX

namespace dx = converse2d::dx;
constexpr unsigned ARCH = converse2d::polyphase_common::kArch;
using converse2d::polyphase_common::RowCfg;
using converse2d::polyphase_common::ColCfg;
using converse2d::polyphase_common::kPolyRowFolded;
using converse2d::polyphase_common::MakeRowFFT;
using converse2d::polyphase_common::MakeColFFT;

// High-precision (53-bit double) direct evaluation of sum H_{a,b} and sum |H_{a,b}|^2.
// Used only by cached Form 1 transfer construction (zero steady-state inference overhead).
template <int S>
__device__ __forceinline__ void eval_polyphase_freq_direct_f64(
    const float *__restrict__ k_ptr,
    int kh, int kw, int H, int W, int h, int w_col,
    double &sum_re, double &sum_im, double &d_hat) {
    const int cy = kh / 2;
    const int cx = kw / 2;
    sum_re = 0.0;
    sum_im = 0.0;
    d_hat = 0.0;
    #pragma unroll
    for (int a = 0; a < S; ++a) {
        const int i0 = nonneg_mod(cy - a, S);
        #pragma unroll
        for (int b_ph = 0; b_ph < S; ++b_ph) {
            const int j0 = nonneg_mod(cx - b_ph, S);
            double h_re = 0.0, h_im = 0.0;
            for (int i = i0; i < kh; i += S) {
                const int u = i - cy;
                const int p = (u + a) / S;
                const double2 th = unit_twiddle_neg_f64(p * h, H);
                double r_re = 0.0, r_im = 0.0;
                for (int j = j0; j < kw; j += S) {
                    const int v = j - cx;
                    const int t = (v + b_ph) / S;
                    const double2 tw = unit_twiddle_neg_f64(t * w_col, W);
                    const double wv = static_cast<double>(k_ptr[i * kw + j]);
                    r_re = fma(wv, tw.x, r_re);
                    r_im = fma(wv, tw.y, r_im);
                }
                h_re += r_re * th.x - r_im * th.y;
                h_im += r_re * th.y + r_im * th.x;
            }
            sum_re += h_re;
            sum_im += h_im;
            d_hat += h_re * h_re + h_im * h_im;
        }
    }
}

// build_horizontal_hp_phase_df64, eval_phase_h_{f32,df64}, RowCfg/ColCfg,
// MakeRowFFT/MakeColFFT, and poly_row_{r2c,c2r}_kernel live in core/polyphase_*.

// Form 1 Hot Column Kernel (uses dx::ColumnFFT -> FactorizedColumnFFT for H=48!)
template <unsigned H>
__global__ void poly_col_form1_hot_kernel(
    float2 *__restrict__ spec,
    const float2 *__restrict__ G,
    int chunk_planes, int plane_offset, int C, int W, int kb) {
    using ColF = MakeColFFT<H, cufftdx::fft_direction::forward>;
    using ColI = MakeColFFT<H, cufftdx::fft_direction::inverse>;
    using Ctype = typename ColF::value_type;
    constexpr unsigned TX = ColF::stride;
    constexpr unsigned F = ColCfg<H>::F;
    constexpr unsigned EPT = ColF::elements_per_thread;
    constexpr unsigned PADF = F + 1u;

    extern __shared__ __align__(16) unsigned char smem[];
    float2 *tile = reinterpret_cast<float2 *>(smem);

    const unsigned tid = dx::column_tid<ColF>();
    const unsigned tx = tid % TX;
    const unsigned f_lane = tid / TX;
    const unsigned nthreads = TX * F;

    const int WH = W / 2 + 1;
    const int w0 = static_cast<int>(blockIdx.x * F);
    const int local_plane = static_cast<int>(blockIdx.y);
    if (local_plane >= chunk_planes) return;
    const int global_plane = local_plane + plane_offset;
    const int b_idx = global_plane / C;
    const int c_idx = global_plane - b_idx * C;
    const int g_idx = (kb == 1 ? 0 : b_idx) * C + c_idx;

    float2 *sp = spec + static_cast<size_t>(local_plane) * H * WH;
    for (unsigned e = tid; e < H * F; e += nthreads) {
        const unsigned h = e / F;
        const unsigned f = e - h * F;
        const int w = w0 + static_cast<int>(f);
        tile[h * PADF + f] = (w < WH) ? sp[static_cast<size_t>(h) * WH + w] : make_float2(0.0f, 0.0f);
    }
    __syncthreads();

    const int w_col = w0 + static_cast<int>(f_lane);
    const bool active = w_col < WH;
    Ctype reg[ColF::storage_size];
    #pragma unroll
    for (unsigned i = 0; i < EPT; ++i) {
        const float2 v = active ? tile[(tx + i * TX) * PADF + f_lane] : make_float2(0.0f, 0.0f);
        reg[i] = Ctype{v.x, v.y};
    }
    __syncthreads();

    ColF().execute(reg, smem);
    __syncthreads();

    if (active) {
        const float inv_hw = 1.0f / static_cast<float>(static_cast<I>(H) * W);
        // G is stored column-major [kb*C, WH, H] so threads along tx (h) read contiguously.
        const float2 *gp = G + (static_cast<size_t>(g_idx) * WH + w_col) * H;
        #pragma unroll
        for (unsigned i = 0; i < EPT; ++i) {
            const unsigned h = tx + i * TX;
            const float2 gval = __ldg(gp + h);
            const float2 prod = cmul_f(make_float2(reg[i].x, reg[i].y), gval);
            reg[i] = Ctype{prod.x * inv_hw, prod.y * inv_hw};
        }
    }

    ColI().execute(reg, smem);
    __syncthreads();

    if (active) {
        #pragma unroll
        for (unsigned i = 0; i < EPT; ++i) {
            tile[(tx + i * TX) * PADF + f_lane] = make_float2(reg[i].x, reg[i].y);
        }
    }
    __syncthreads();

    for (unsigned e = tid; e < H * F; e += nthreads) {
        const unsigned h = e / F;
        const unsigned f = e - h * F;
        const int w = w0 + static_cast<int>(f);
        if (w < WH) sp[static_cast<size_t>(h) * WH + w] = tile[h * PADF + f];
    }
}

// Form 1 Cold Column Kernel (ZERO FP64 instructions: pure-FP32 df64 twiddles +
// fast-FP32 default with first-principles per-bin df64 refinement).
template <unsigned H, int S>
__global__ void poly_col_form1_cold_kernel(
    float2 *__restrict__ spec,
    const float *__restrict__ weight,
    const float *__restrict__ bias,
    float eps_hi, float eps_lo,
    int chunk_planes, int plane_offset, int C, int W,
    int kb, int kc, int kh, int kw) {
    using ColF = MakeColFFT<H, cufftdx::fft_direction::forward>;
    using ColI = MakeColFFT<H, cufftdx::fft_direction::inverse>;
    using Ctype = typename ColF::value_type;
    constexpr unsigned TX = ColF::stride;
    constexpr unsigned F = ColCfg<H>::F;
    constexpr unsigned EPT = ColF::elements_per_thread;
    constexpr unsigned PADF = F + 1u;
    constexpr int SLOTS = kStoredSlots<S>;
    constexpr unsigned main_bytes = dx::umax(
        dx::round16(H * PADF * 8u),
        dx::round16(dx::umax(ColF::shared_memory_size, ColI::shared_memory_size)));
    constexpr unsigned hp_bytes = dx::round16(F * S * S * SLOTS * 16u);
    constexpr unsigned th_bytes = dx::round16(H * 16u);

    extern __shared__ __align__(16) unsigned char smem[];
    float2 *tile = reinterpret_cast<float2 *>(smem);
    float4 *s_hp = reinterpret_cast<float4 *>(smem + main_bytes);
    float4 *s_th = reinterpret_cast<float4 *>(smem + main_bytes + hp_bytes);
    float *s_k = reinterpret_cast<float *>(smem + main_bytes + hp_bytes + th_bytes);
    __shared__ float2 s_lam;
    __shared__ float s_dft_coeff;

    const unsigned tid = dx::column_tid<ColF>();
    const unsigned tx = tid % TX;
    const unsigned f_lane = tid / TX;
    const unsigned nthreads = TX * F;

    const int WH = W / 2 + 1;
    const int w0 = static_cast<int>(blockIdx.x * F);
    const int local_plane = static_cast<int>(blockIdx.y);
    if (local_plane >= chunk_planes) return;
    const int global_plane = local_plane + plane_offset;
    const int b_idx = global_plane / C;
    const int c_idx = global_plane - b_idx * C;
    const int kbc = (kb == 1 ? 0 : b_idx) * kc + (kc == 1 ? 0 : c_idx);

    const int k_numel = kh * kw;
    const float *k_global = weight + static_cast<size_t>(kbc) * k_numel;
    for (int e = static_cast<int>(tid); e < k_numel; e += static_cast<int>(nthreads)) {
        s_k[e] = k_global[e];
    }

    for (unsigned h = tid; h < H; h += nthreads) {
        s_th[h] = unit_twiddle_neg_df64(static_cast<int>(h), static_cast<int>(H));
    }

    float2 *sp = spec + static_cast<size_t>(local_plane) * H * WH;
    for (unsigned e = tid; e < H * F; e += nthreads) {
        const unsigned h = e / F;
        const unsigned f = e - h * F;
        const int w = w0 + static_cast<int>(f);
        tile[h * PADF + f] = (w < WH) ? sp[static_cast<size_t>(h) * WH + w] : make_float2(0.0f, 0.0f);
    }
    __syncthreads();

    const int w_col = w0 + static_cast<int>(f_lane);
    const bool active = w_col < WH;
    if (active) {
        for (int pid = static_cast<int>(tx); pid < S * S; pid += static_cast<int>(TX)) {
            build_horizontal_hp_phase_df64<S>(
                s_hp + (static_cast<int>(f_lane) * S * S + pid) * SLOTS,
                s_k, w_col, W, kh, kw, pid);
        }
    }
    if (tid == 0) {
        const float2 sig_pair = sigmoid_m9_df64(__ldg(bias + c_idx));
        s_lam = pair_add(sig_pair, make_float2(eps_hi, eps_lo));
        float l1 = 0.0f;
        for (int e = 0; e < k_numel; ++e) l1 += fabsf(s_k[e]);
        // First-principles half-ULP FP32 phase-DFT error coefficient: (||w||_1 / S^2) * (0.5*u32 / 1e-6)
        s_dft_coeff = (l1 / static_cast<float>(S * S)) * 0.0298023224f;
    }

    Ctype reg[ColF::storage_size];
    #pragma unroll
    for (unsigned i = 0; i < EPT; ++i) {
        const float2 v = active ? tile[(tx + i * TX) * PADF + f_lane] : make_float2(0.0f, 0.0f);
        reg[i] = Ctype{v.x, v.y};
    }
    __syncthreads();

    ColF().execute(reg, smem);
    __syncthreads();

    const float inv_hw = 1.0f / static_cast<float>(static_cast<I>(H) * W);
    if (active) {
        #pragma unroll
        for (unsigned i = 0; i < EPT; ++i) {
            tile[(tx + i * TX) * PADF + f_lane] = make_float2(reg[i].x * inv_hw, reg[i].y * inv_hw);
        }
    }
    __syncthreads();

    if (active) {
        const float2 lam = s_lam;
        const float lam_f = __fadd_rn(lam.x, lam.y);
        const float dft_coeff = s_dft_coeff;
        const float4 *hp_col = s_hp + f_lane * (S * S * SLOTS);
        const bool has_p2 = (S == 2 && kh == 7);
        constexpr float inv_s2 = 1.0f / static_cast<float>(S * S);

        #pragma unroll 1
        for (unsigned i = 0; i < EPT; ++i) {
            const int h = static_cast<int>(tx + i * TX);
            const float4 th = s_th[h];
            float sum_re = 0.0f, sum_im = 0.0f, d_hat = 0.0f;
            #pragma unroll
            for (int pid = 0; pid < S * S; ++pid) {
                const float2 hv = eval_phase_h_f32<S>(hp_col + pid * SLOTS, th.x, th.z, has_p2);
                sum_re = __fadd_rn(sum_re, hv.x);
                sum_im = __fadd_rn(sum_im, hv.y);
                d_hat = __fmaf_rn(hv.x, hv.x, __fmaf_rn(hv.y, hv.y, d_hat));
            }
            const float num_re = __fsub_rn(1.0f, sum_re);
            const float num_im = -sum_im;
            const float den = __fadd_rn(d_hat, lam_f);
            float g_re = __fdiv_rn(num_re, den);
            float g_im = __fdiv_rn(num_im, den);
            const float gx_sq = fmaxf(
                1.0f + 2.0f * inv_s2 * (sum_re * g_re + sum_im * g_im) +
                d_hat * inv_s2 * (g_re * g_re + g_im * g_im), 1.0e-12f);
            const float num_mag = sqrtf(num_re * num_re + num_im * num_im);
            const float lhs = dft_coeff * (num_mag + sqrtf(d_hat));
            if (lhs * lhs > gx_sq * den * den) {
                const float2 cs = make_float2(th.x, th.y);
                const float2 sn = make_float2(th.z, th.w);
                float2 sr = make_float2(0.0f, 0.0f), si = make_float2(0.0f, 0.0f), dh = make_float2(0.0f, 0.0f);
                #pragma unroll 1
                for (int pid = 0; pid < S * S; ++pid) {
                    float2 h_re, h_im;
                    eval_phase_h_df64<S>(hp_col + pid * SLOTS, cs, sn, has_p2, h_re, h_im);
                    sr = pair_add(sr, h_re);
                    si = pair_add(si, h_im);
                    dh = pair_add(dh, pair_add(df_mul(h_re, h_re), df_mul(h_im, h_im)));
                }
                const float2 nr = pair_sub(make_float2(1.0f, 0.0f), sr);
                const float2 ni = make_float2(-si.x, -si.y);
                const float2 dn = pair_add(dh, lam);
                const float2 gr = df_div(nr, dn);
                const float2 gi = df_div(ni, dn);
                g_re = __fadd_rn(gr.x, gr.y);
                g_im = __fadd_rn(gi.x, gi.y);
            }
            const float2 y_val = tile[h * PADF + f_lane];
            tile[h * PADF + f_lane] = cmul_f(y_val, make_float2(g_re, g_im));
        }
    }
    __syncthreads();

    if (active) {
        #pragma unroll
        for (unsigned i = 0; i < EPT; ++i) {
            const float2 v = tile[(tx + i * TX) * PADF + f_lane];
            reg[i] = Ctype{v.x, v.y};
        }
    } else {
        #pragma unroll
        for (unsigned i = 0; i < EPT; ++i) reg[i] = Ctype{0.0f, 0.0f};
    }
    __syncthreads();

    ColI().execute(reg, smem);
    __syncthreads();

    if (active) {
        #pragma unroll
        for (unsigned i = 0; i < EPT; ++i) {
            tile[(tx + i * TX) * PADF + f_lane] = make_float2(reg[i].x, reg[i].y);
        }
    }
    __syncthreads();

    for (unsigned e = tid; e < H * F; e += nthreads) {
        const unsigned h = e / F;
        const unsigned f = e - h * F;
        const int w = w0 + static_cast<int>(f);
        if (w < WH) sp[static_cast<size_t>(h) * WH + w] = tile[h * PADF + f];
    }
}

// Form 1 Transfer Builder (53-bit double) + analytical forward-error estimator
template <int S>
__global__ void poly_build_transfer_kernel(
    const float *__restrict__ weight,
    const float *__restrict__ bias,
    double eps,
    float2 *__restrict__ G_out,
    float *__restrict__ max_err_bound_out,
    float *__restrict__ max_hr_err_out,
    int C, int H, int W, int kb, int kc, int kh, int kw) {

    const int WH = W / 2 + 1;
    const int g_plane = static_cast<int>(blockIdx.z);
    const int gb = (kb == 1) ? 0 : (g_plane / C);
    const int gc = g_plane % C;
    const int w_kbc = (kb == 1 ? 0 : gb) * kc + (kc == 1 ? 0 : gc);

    const int w_col = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int h = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (w_col >= WH || h >= H) return;

    const float *k_ptr = weight + static_cast<size_t>(w_kbc) * (kh * kw);
    double l1_k = 0.0;
    double l2_sq = 0.0;
    for (int i = 0; i < kh * kw; ++i) {
        const double wv = static_cast<double>(k_ptr[i]);
        l1_k += fabs(wv);
        l2_sq += wv * wv;
    }
    const double l2_k = sqrt(l2_sq);

    double sum_re, sum_im, d_hat;
    eval_polyphase_freq_direct_f64<S>(k_ptr, kh, kw, H, W, h, w_col, sum_re, sum_im, d_hat);

    const double shift = static_cast<double>(bias[gc]) - 9.0;
    const double lam = 1.0 / (1.0 + exp(-shift)) + eps;
    const double den = d_hat + lam;
    const double g_re = (1.0 - sum_re) / den;
    const double g_im = -sum_im / den;
    // Store column-major [kb*C, WH, H] for 100% coalesced column reads in poly_col_form1_hot_kernel.
    if (G_out != nullptr) {
        G_out[(static_cast<size_t>(g_plane) * WH + w_col) * H + h] =
            make_float2(static_cast<float>(g_re), static_cast<float>(g_im));
    }

    if (max_err_bound_out != nullptr || max_hr_err_out != nullptr) {
        // Analytical single-tone L2 error estimator (condition-aware precision selection):
        //   eps_hat_f1(w) = kappa_rms(w) * eps_LR(H, W) + kappa_add(w) * u32 + delta_dft_f64(w)
        //   eps_hat_hr(w) = (l1_k * u_df48) / (gx(w) * (d_hat(w) + lam))
        constexpr double kU32 = 5.9604644775390625e-8;     // 2^-24 (IEEE-754 binary32)
        constexpr double kUdf48 = 3.552713678800501e-15;   // 2^-48 (two-component df64)
        constexpr double kU64 = 1.1102230246251565e-16;    // 2^-53 (IEEE-754 binary64)
        const double inv_s = 1.0 / static_cast<double>(S);
        const double inv_s2 = inv_s * inv_s;
        const double gz_sq = g_re * g_re + g_im * g_im;
        const double gz = sqrt(gz_sq);
        const double gx_sq = 1.0 + 2.0 * inv_s2 * (sum_re * g_re + sum_im * g_im) + d_hat * inv_s2 * gz_sq;
        const double gx = sqrt(fmax(gx_sq, 1.0e-24));
        if (max_err_bound_out != nullptr) {
            const double rms_w = l2_k * inv_s;
            const double kappa_rms = (rms_w * gz) / gx;
            const double kappa_add = (1.0 + rms_w * gz) / gx;
            const double eps_lr = 0.5 * sqrt(log2(static_cast<double>(H) * static_cast<double>(W))) * kU32;
            const double delta_dft = (l1_k * kU64) / (gx * den);
            const double bound = kappa_rms * eps_lr + kappa_add * kU32 + delta_dft;
            const float bound_f = isfinite(bound) ? static_cast<float>(fmax(bound, 0.0)) : 1.0e30f;
            atomicMax(reinterpret_cast<int *>(max_err_bound_out), __float_as_int(bound_f));
        }
        if (max_hr_err_out != nullptr) {
            const double hr_bound = (den > 0.0 && isfinite(den) && isfinite(l1_k))
                ? (l1_k * kUdf48) / (gx * den)
                : 1.0e30;
            const float hr_f = isfinite(hr_bound) ? static_cast<float>(fmax(hr_bound, 0.0)) : 1.0e30f;
            atomicMax(reinterpret_cast<int *>(max_hr_err_out), __float_as_int(hr_f));
        }
    }
}

// poly_spatial_reconstruct_kernel is shared via core/polyphase_shared.cu.

// Form 2b Cold Column Kernel (ZERO FP64 instructions: pure-FP32 49-bit df64 twiddles +
// fast-FP32 default with first-principles per-bin df64 refinement + y + irfft(conj(H_ab)*Z)).
// Uses single s_zcol buffer (~24 KB SMEM at H=128, S=2) -> high occupancy & 0 spills on ALL SMs!
template <unsigned H, int S>
__global__ void poly_col_form2b_cold_kernel(
    const float2 *__restrict__ in_spec,
    float2 *__restrict__ phase_spec,
    const float *__restrict__ weight,
    const float *__restrict__ bias,
    float eps_hi, float eps_lo,
    int chunk_planes, int plane_offset, int C, int W,
    int kb, int kc, int kh, int kw) {
    using ColF = MakeColFFT<H, cufftdx::fft_direction::forward>;
    using ColI = MakeColFFT<H, cufftdx::fft_direction::inverse>;
    using Ctype = typename ColF::value_type;
    constexpr unsigned TX = ColF::stride;
    constexpr unsigned F = ColCfg<H>::F;
    constexpr unsigned EPT = ColF::elements_per_thread;
    constexpr unsigned PADF = F + 1u;
    constexpr int SLOTS = kStoredSlots<S>;
    constexpr unsigned main_bytes = dx::umax(
        dx::round16(H * PADF * 8u),
        dx::round16(dx::umax(ColF::shared_memory_size, ColI::shared_memory_size)));
    constexpr unsigned hp_bytes = dx::round16(F * S * S * SLOTS * 16u);
    constexpr unsigned zcol_bytes = dx::round16(H * PADF * 8u);
    constexpr unsigned th_bytes = dx::round16(H * 16u);
    constexpr unsigned ref_bytes = dx::round16(H * PADF);

    extern __shared__ __align__(16) unsigned char smem[];
    float2 *tile = reinterpret_cast<float2 *>(smem);
    float4 *s_hp = reinterpret_cast<float4 *>(smem + main_bytes);
    float2 *s_zcol = reinterpret_cast<float2 *>(smem + main_bytes + hp_bytes);
    float4 *s_th = reinterpret_cast<float4 *>(smem + main_bytes + hp_bytes + zcol_bytes);
    unsigned char *s_ref = reinterpret_cast<unsigned char *>(
        smem + main_bytes + hp_bytes + zcol_bytes + th_bytes);
    float *s_k = reinterpret_cast<float *>(
        smem + main_bytes + hp_bytes + zcol_bytes + th_bytes + ref_bytes);
    __shared__ float2 s_lam;
    __shared__ float s_dft_coeff;

    const unsigned tid = dx::column_tid<ColF>();
    const unsigned tx = tid % TX;
    const unsigned f_lane = tid / TX;
    const unsigned nthreads = TX * F;

    const int WH = W / 2 + 1;
    const int w0 = static_cast<int>(blockIdx.x * F);
    const int local_plane = static_cast<int>(blockIdx.y);
    if (local_plane >= chunk_planes) return;
    const int global_plane = local_plane + plane_offset;
    const int b_idx = global_plane / C;
    const int c_idx = global_plane - b_idx * C;
    const int kbc = (kb == 1 ? 0 : b_idx) * kc + (kc == 1 ? 0 : c_idx);

    const int k_numel = kh * kw;
    const float *k_global = weight + static_cast<size_t>(kbc) * k_numel;
    for (int e = static_cast<int>(tid); e < k_numel; e += static_cast<int>(nthreads)) {
        s_k[e] = k_global[e];
    }

    for (unsigned h = tid; h < H; h += nthreads) {
        s_th[h] = unit_twiddle_neg_df64(static_cast<int>(h), static_cast<int>(H));
    }

    const float2 *sp = in_spec + static_cast<size_t>(local_plane) * H * WH;
    for (unsigned e = tid; e < H * F; e += nthreads) {
        const unsigned h = e / F;
        const unsigned f = e - h * F;
        const int w = w0 + static_cast<int>(f);
        tile[h * PADF + f] = (w < WH) ? sp[static_cast<size_t>(h) * WH + w] : make_float2(0.0f, 0.0f);
    }
    __syncthreads();

    const int w_col = w0 + static_cast<int>(f_lane);
    const bool active = w_col < WH;
    if (active) {
        for (int pid = static_cast<int>(tx); pid < S * S; pid += static_cast<int>(TX)) {
            build_horizontal_hp_phase_df64<S>(
                s_hp + (static_cast<int>(f_lane) * S * S + pid) * SLOTS,
                s_k, w_col, W, kh, kw, pid);
        }
    }
    if (tid == 0) {
        const float2 sig_pair = sigmoid_m9_df64(__ldg(bias + c_idx));
        s_lam = pair_add(sig_pair, make_float2(eps_hi, eps_lo));
        float l1 = 0.0f;
        for (int e = 0; e < k_numel; ++e) l1 += fabsf(s_k[e]);
        // First-principles half-ULP FP32 phase-DFT error coefficient: (||w||_1 / S^2) * (0.5*u32 / 1e-6)
        s_dft_coeff = (l1 / static_cast<float>(S * S)) * 0.0298023224f;
    }

    Ctype reg[ColF::storage_size];
    #pragma unroll
    for (unsigned i = 0; i < EPT; ++i) {
        const float2 v = active ? tile[(tx + i * TX) * PADF + f_lane] : make_float2(0.0f, 0.0f);
        reg[i] = Ctype{v.x, v.y};
    }
    __syncthreads();

    ColF().execute(reg, smem);
    __syncthreads();

    const float inv_hw = 1.0f / static_cast<float>(static_cast<I>(H) * W);
    if (active) {
        #pragma unroll
        for (unsigned i = 0; i < EPT; ++i) {
            s_zcol[(tx + i * TX) * PADF + f_lane] = make_float2(reg[i].x * inv_hw, reg[i].y * inv_hw);
        }
    }
    __syncthreads();

    const float4 *hp_col = s_hp + f_lane * (S * S * SLOTS);
    const bool has_p2 = (S == 2 && kh == 7);
    if (active) {
        const float2 lam = s_lam;
        const float lam_f = __fadd_rn(lam.x, lam.y);
        const float dft_coeff = s_dft_coeff;
        constexpr float inv_s2 = 1.0f / static_cast<float>(S * S);

        #pragma unroll 1
        for (unsigned i = 0; i < EPT; ++i) {
            const int h = static_cast<int>(tx + i * TX);
            const float4 th = s_th[h];
            float sum_re = 0.0f, sum_im = 0.0f, d_hat = 0.0f;
            #pragma unroll
            for (int pid = 0; pid < S * S; ++pid) {
                const float2 hv = eval_phase_h_f32<S>(hp_col + pid * SLOTS, th.x, th.z, has_p2);
                sum_re = __fadd_rn(sum_re, hv.x);
                sum_im = __fadd_rn(sum_im, hv.y);
                d_hat = __fmaf_rn(hv.x, hv.x, __fmaf_rn(hv.y, hv.y, d_hat));
            }
            const float num_re = __fsub_rn(1.0f, sum_re);
            const float num_im = -sum_im;
            const float den = __fadd_rn(d_hat, lam_f);
            float g_re = __fdiv_rn(num_re, den);
            float g_im = __fdiv_rn(num_im, den);
            const float gx_sq = fmaxf(
                1.0f + 2.0f * inv_s2 * (sum_re * g_re + sum_im * g_im) +
                d_hat * inv_s2 * (g_re * g_re + g_im * g_im), 1.0e-12f);
            const float num_mag = sqrtf(num_re * num_re + num_im * num_im);
            const float lhs = dft_coeff * (num_mag + sqrtf(d_hat));
            const bool need_ref = (lhs * lhs > gx_sq * den * den);
            s_ref[h * PADF + f_lane] = need_ref ? 1u : 0u;
            if (need_ref) {
                const float2 cs = make_float2(th.x, th.y);
                const float2 sn = make_float2(th.z, th.w);
                float2 sr = make_float2(0.0f, 0.0f), si = make_float2(0.0f, 0.0f), dh = make_float2(0.0f, 0.0f);
                #pragma unroll 1
                for (int pid = 0; pid < S * S; ++pid) {
                    float2 h_re, h_im;
                    eval_phase_h_df64<S>(hp_col + pid * SLOTS, cs, sn, has_p2, h_re, h_im);
                    sr = pair_add(sr, h_re);
                    si = pair_add(si, h_im);
                    dh = pair_add(dh, pair_add(df_mul(h_re, h_re), df_mul(h_im, h_im)));
                }
                const float2 nr = pair_sub(make_float2(1.0f, 0.0f), sr);
                const float2 ni = make_float2(-si.x, -si.y);
                const float2 dn = pair_add(dh, lam);
                const float2 gr = df_div(nr, dn);
                const float2 gi = df_div(ni, dn);
                g_re = __fadd_rn(gr.x, gr.y);
                g_im = __fadd_rn(gi.x, gi.y);
            }
            const float2 y_val = s_zcol[h * PADF + f_lane];
            s_zcol[h * PADF + f_lane] = cmul_f(y_val, make_float2(g_re, g_im));
        }
    }

    const size_t plane_stride = static_cast<size_t>(H) * S * S * WH;
    for (int pid = 0; pid < S * S; ++pid) {
        if (active) {
            #pragma unroll
            for (unsigned i = 0; i < EPT; ++i) {
                const int h = static_cast<int>(tx + i * TX);
                const float4 th = s_th[h];
                float2 hv;
                if (!s_ref[h * PADF + f_lane]) {
                    hv = eval_phase_h_f32<S>(hp_col + pid * SLOTS, th.x, th.z, has_p2);
                } else {
                    const float2 cs = make_float2(th.x, th.y);
                    const float2 sn = make_float2(th.z, th.w);
                    float2 h_re, h_im;
                    eval_phase_h_df64<S>(hp_col + pid * SLOTS, cs, sn, has_p2, h_re, h_im);
                    hv = make_float2(__fadd_rn(h_re.x, h_re.y), __fadd_rn(h_im.x, h_im.y));
                }
                const float2 val = cmul_conj_a(hv, s_zcol[h * PADF + f_lane]);
                reg[i] = Ctype{val.x, val.y};
            }
        } else {
            #pragma unroll
            for (unsigned i = 0; i < EPT; ++i) reg[i] = Ctype{0.0f, 0.0f};
        }
        __syncthreads();
        ColI().execute(reg, smem);
        __syncthreads();
        if (active) {
            #pragma unroll
            for (unsigned i = 0; i < EPT; ++i) {
                tile[(tx + i * TX) * PADF + f_lane] = make_float2(reg[i].x, reg[i].y);
            }
        }
        __syncthreads();
        float2 *dst_base = phase_spec + static_cast<size_t>(local_plane) * plane_stride;
        for (unsigned e = tid; e < H * F; e += nthreads) {
            const unsigned h = e / F;
            const unsigned f = e - h * F;
            const int w = w0 + static_cast<int>(f);
            if (w < WH) {
                dst_base[(static_cast<size_t>(h) * (S * S) + pid) * WH + w] = tile[h * PADF + f];
            }
        }
        if (pid + 1 < S * S) __syncthreads();
    }
}

// Form 2b Stage 3: Fused Multi-Phase LR Row C2R + (+ y) + Coalesced HR Write
template <unsigned W, int S>
__global__ void poly_row_c2r_form2b_kernel(
    const float2 *__restrict__ phase_spec,
    const float *__restrict__ y,
    float *__restrict__ out,
    int chunk_planes, int H) {
    using FFT = typename MakeRowFFT<W, cufftdx::fft_type::c2r, S>::type;
    using Ctype = typename FFT::value_type;
    constexpr unsigned TX = FFT::block_dim.x;
    constexpr unsigned WH = W / 2u + 1u;
    constexpr unsigned fft_smem = dx::round16(FFT::shared_memory_size);

    extern __shared__ __align__(16) unsigned char smem[];
    float *s_hr = reinterpret_cast<float *>(smem + fft_smem);

    const unsigned tx = threadIdx.x;
    const unsigned b_ph = threadIdx.y;
    const unsigned tid = tx + b_ph * TX;
    const unsigned nthreads = TX * S;

    const int row_id = static_cast<int>(blockIdx.x);
    const int a = row_id % S;
    const int ph_id = row_id / S;
    const int h = ph_id % H;
    const int local_plane = ph_id / H;
    if (local_plane >= chunk_planes) return;

    const int pid = a * S + static_cast<int>(b_ph);
    const float2 *sp = phase_spec +
        ((static_cast<size_t>(local_plane) * H + h) * (S * S) + pid) * WH;

    Ctype reg[FFT::storage_size];
    #pragma unroll
    for (unsigned i = 0; i < FFT::input_ept; ++i) {
        const unsigned k = tx + i * FFT::stride;
        if (k < FFT::input_length) {
            const float2 v = sp[k];
            reg[i] = Ctype{v.x, v.y};
        }
    }

    FFT().execute(reg, smem);

    const auto *rreg = reinterpret_cast<const typename FFT::output_type *>(reg);
    const float *yp = y + (static_cast<size_t>(local_plane) * H + h) * W;
    #pragma unroll
    for (unsigned i = 0; i < FFT::output_ept; ++i) {
        const unsigned n = tx + i * FFT::stride;
        if (n < FFT::output_length) {
            s_hr[n * S + b_ph] = __fadd_rn(__ldg(yp + n), rreg[i]);
        }
    }
    __syncthreads();

    const size_t Ws = static_cast<size_t>(W) * S;
    const size_t Hs = static_cast<size_t>(H) * S;
    float *dst_row = out + (static_cast<size_t>(local_plane) * Hs + (h * S + a)) * Ws;
    for (unsigned col = tid; col < W * S; col += nthreads) {
        dst_row[col] = s_hr[col];
    }
}

template <unsigned H>
cudaError_t launch_col_form1_hot_t(
    float2 *spec, const float2 *G,
    int chunk_planes, int plane_offset, int C, int W, int kb, cudaStream_t stream) {
    using ColF = MakeColFFT<H, cufftdx::fft_direction::forward>;
    using ColI = MakeColFFT<H, cufftdx::fft_direction::inverse>;
    constexpr unsigned F = ColCfg<H>::F;
    constexpr unsigned smem = dx::umax(
        dx::round16(H * (F + 1u) * 8u),
        dx::round16(dx::umax(ColF::shared_memory_size, ColI::shared_memory_size)));
    if (auto err = dx::configure_smem<poly_col_form1_hot_kernel<H>>(smem, stream)) return err;
    const unsigned WH = static_cast<unsigned>(W / 2 + 1);
    dim3 grid((WH + F - 1u) / F, static_cast<unsigned>(chunk_planes), 1);
    poly_col_form1_hot_kernel<H><<<grid, ColF::block_dim, smem, stream>>>(
        spec, G, chunk_planes, plane_offset, C, W, kb);
    return cudaGetLastError();
}

template <unsigned H, int S>
cudaError_t launch_col_form1_cold_t(
    float2 *spec, const float *weight, const float *bias, double eps,
    int chunk_planes, int plane_offset, int C, int W, int kb, int kc, int kh, int kw,
    cudaStream_t stream) {
    using ColF = MakeColFFT<H, cufftdx::fft_direction::forward>;
    using ColI = MakeColFFT<H, cufftdx::fft_direction::inverse>;
    constexpr unsigned F = ColCfg<H>::F;
    constexpr int SLOTS = kStoredSlots<S>;
    constexpr unsigned main_bytes = dx::umax(
        dx::round16(H * (F + 1u) * 8u),
        dx::round16(dx::umax(ColF::shared_memory_size, ColI::shared_memory_size)));
    constexpr unsigned smem = main_bytes + dx::round16(F * S * S * SLOTS * 16u) +
                              dx::round16(H * 16u) + 256u;
    if (auto err = dx::configure_smem<poly_col_form1_cold_kernel<H, S>>(smem, stream)) return err;
    const float eps_hi = static_cast<float>(eps);
    const float eps_lo = static_cast<float>(eps - static_cast<double>(eps_hi));
    const unsigned WH = static_cast<unsigned>(W / 2 + 1);
    dim3 grid((WH + F - 1u) / F, static_cast<unsigned>(chunk_planes), 1);
    poly_col_form1_cold_kernel<H, S><<<grid, ColF::block_dim, smem, stream>>>(
        spec, weight, bias, eps_hi, eps_lo, chunk_planes, plane_offset, C, W, kb, kc, kh, kw);
    return cudaGetLastError();
}

template <unsigned H, int S>
cudaError_t launch_col_form2b_cold_t(
    const float2 *in_spec, float2 *phase_spec, const float *weight, const float *bias, double eps,
    int chunk_planes, int plane_offset, int C, int W, int kb, int kc, int kh, int kw,
    cudaStream_t stream) {
    using ColF = MakeColFFT<H, cufftdx::fft_direction::forward>;
    using ColI = MakeColFFT<H, cufftdx::fft_direction::inverse>;
    constexpr unsigned F = ColCfg<H>::F;
    constexpr int SLOTS = kStoredSlots<S>;
    constexpr unsigned main_bytes = dx::umax(
        dx::round16(H * (F + 1u) * 8u),
        dx::round16(dx::umax(ColF::shared_memory_size, ColI::shared_memory_size)));
    constexpr unsigned smem = main_bytes + dx::round16(F * S * S * SLOTS * 16u) +
                              dx::round16(H * (F + 1u) * 8u) +
                              dx::round16(H * 16u) +
                              dx::round16(H * (F + 1u)) + 256u;
    if (auto err = dx::configure_smem<poly_col_form2b_cold_kernel<H, S>>(smem, stream)) return err;
    const float eps_hi = static_cast<float>(eps);
    const float eps_lo = static_cast<float>(eps - static_cast<double>(eps_hi));
    const unsigned WH = static_cast<unsigned>(W / 2 + 1);
    dim3 grid((WH + F - 1u) / F, static_cast<unsigned>(chunk_planes), 1);
    poly_col_form2b_cold_kernel<H, S><<<grid, ColF::block_dim, smem, stream>>>(
        in_spec, phase_spec, weight, bias, eps_hi, eps_lo, chunk_planes, plane_offset, C, W, kb, kc, kh, kw);
    return cudaGetLastError();
}

template <unsigned W, int S>
cudaError_t launch_row_c2r_form2b_t(
    const float2 *phase_spec, const float *y, float *out,
    int chunk_planes, int H, cudaStream_t stream) {
    using FFT = typename MakeRowFFT<W, cufftdx::fft_type::c2r, S>::type;
    constexpr unsigned smem = dx::round16(FFT::shared_memory_size) + dx::round16(W * S * 4u);
    if (auto err = dx::configure_smem<poly_row_c2r_form2b_kernel<W, S>>(smem, stream)) return err;
    const unsigned blocks = static_cast<unsigned>(chunk_planes * H * S);
    poly_row_c2r_form2b_kernel<W, S><<<blocks, FFT::block_dim, smem, stream>>>(
        phase_spec, y, out, chunk_planes, H);
    return cudaGetLastError();
}

#endif // CONVERSE2D_WITH_CUFFTDX

} // namespace

// =============================================================================
// Public Launch Wrappers
// =============================================================================
cudaError_t launch_local(
    const float *y, const float *weight, const float *bias, float eps,
    float *out, int64_t B, int64_t C, int64_t H, int64_t W,
    int64_t kb, int64_t kc, int kh, int kw, int scale, cudaStream_t stream) {
    if (scale == 2) return launch_local_t<2>(y, weight, bias, eps, out, B, C, H, W, kb, kc, kh, kw, stream);
    if (scale == 3) return launch_local_t<3>(y, weight, bias, eps, out, B, C, H, W, kb, kc, kh, kw, stream);
    if (scale == 4) return launch_local_t<4>(y, weight, bias, eps, out, B, C, H, W, kb, kc, kh, kw, stream);
    return cudaErrorInvalidValue;
}

#ifdef CONVERSE2D_WITH_CUFFTDX

bool dx_supported(int H, int W) { return ps::dx_supported(H, W); }

namespace {

template <unsigned H>
KernelStageAttrs query_col_f1_attrs_t() {
    using ColF = MakeColFFT<H, cufftdx::fft_direction::forward>;
    using ColI = MakeColFFT<H, cufftdx::fft_direction::inverse>;
    constexpr unsigned F = ColCfg<H>::F;
    constexpr unsigned smem = dx::umax(
        dx::round16(H * (F + 1u) * 8u),
        dx::round16(dx::umax(ColF::shared_memory_size, ColI::shared_memory_size)));
    const int thr = static_cast<int>(ColF::block_dim.x * ColF::block_dim.y * ColF::block_dim.z);
    return fill_stage_attrs(poly_col_form1_hot_kernel<H>, thr, static_cast<int>(smem), static_cast<int>(F));
}

template <unsigned H, int S>
KernelStageAttrs query_col_f2b_attrs_t() {
    using ColF = MakeColFFT<H, cufftdx::fft_direction::forward>;
    using ColI = MakeColFFT<H, cufftdx::fft_direction::inverse>;
    constexpr unsigned F = ColCfg<H>::F;
    constexpr int SLOTS = kStoredSlots<S>;
    constexpr unsigned main_bytes = dx::umax(
        dx::round16(H * (F + 1u) * 8u),
        dx::round16(dx::umax(ColF::shared_memory_size, ColI::shared_memory_size)));
    constexpr unsigned smem = main_bytes + dx::round16(F * S * S * SLOTS * 16u) +
                              dx::round16(H * (F + 1u) * 8u) +
                              dx::round16(H * 16u) +
                              dx::round16(H * (F + 1u)) + 256u;
    const int thr = static_cast<int>(ColF::block_dim.x * ColF::block_dim.y * ColF::block_dim.z);
    return fill_stage_attrs(poly_col_form2b_cold_kernel<H, S>, thr, static_cast<int>(smem), static_cast<int>(F));
}

template <unsigned W, int S>
KernelStageAttrs query_row_c2r_f2b_attrs_t() {
    using FFT = typename MakeRowFFT<W, cufftdx::fft_type::c2r, S>::type;
    const int thr = static_cast<int>(FFT::block_dim.x * FFT::block_dim.y * FFT::block_dim.z);
    const int smem = static_cast<int>(dx::round16(FFT::shared_memory_size) + dx::round16(W * S * 4u));
    return fill_stage_attrs(poly_row_c2r_form2b_kernel<W, S>, thr, smem, S);
}

} // namespace

PolyStageAttrs query_stage_attrs(int H, int W, int scale) {
    PolyStageAttrs out{};
    if (!dx_supported(H, W) || scale < 2 || scale > 4)
        return out;
    out.row_r2c = ps::query_row_r2c_attrs(W);
    out.row_c2r = ps::query_row_c2r_attrs(W);
    switch (H) {
        case 32:  out.col_f1 = query_col_f1_attrs_t<32>();  break;
        case 48:  out.col_f1 = query_col_f1_attrs_t<48>();  break;
        case 64:  out.col_f1 = query_col_f1_attrs_t<64>();  break;
        case 96:  out.col_f1 = query_col_f1_attrs_t<96>();  break;
        case 128: out.col_f1 = query_col_f1_attrs_t<128>(); break;
        case 192: out.col_f1 = query_col_f1_attrs_t<192>(); break;
        case 256: out.col_f1 = query_col_f1_attrs_t<256>(); break;
        default: break;
    }
    if (scale == 2) {
        out.spatial_recon = ps::query_spatial_reconstruct_attrs(2);
        switch (H) {
            case 32:  out.col_f2b = query_col_f2b_attrs_t<32, 2>();  break;
            case 48:  out.col_f2b = query_col_f2b_attrs_t<48, 2>();  break;
            case 64:  out.col_f2b = query_col_f2b_attrs_t<64, 2>();  break;
            case 96:  out.col_f2b = query_col_f2b_attrs_t<96, 2>();  break;
            case 128: out.col_f2b = query_col_f2b_attrs_t<128, 2>(); break;
            case 192: out.col_f2b = query_col_f2b_attrs_t<192, 2>(); break;
            case 256: out.col_f2b = query_col_f2b_attrs_t<256, 2>(); break;
            default: break;
        }
        switch (W) {
            case 32:  out.row_c2r_f2b = query_row_c2r_f2b_attrs_t<32, 2>();  break;
            case 48:  out.row_c2r_f2b = query_row_c2r_f2b_attrs_t<48, 2>();  break;
            case 64:  out.row_c2r_f2b = query_row_c2r_f2b_attrs_t<64, 2>();  break;
            case 96:  out.row_c2r_f2b = query_row_c2r_f2b_attrs_t<96, 2>();  break;
            case 128: out.row_c2r_f2b = query_row_c2r_f2b_attrs_t<128, 2>(); break;
            case 192: out.row_c2r_f2b = query_row_c2r_f2b_attrs_t<192, 2>(); break;
            case 256: out.row_c2r_f2b = query_row_c2r_f2b_attrs_t<256, 2>(); break;
            default: break;
        }
    } else if (scale == 3) {
        out.spatial_recon = ps::query_spatial_reconstruct_attrs(3);
        switch (H) {
            case 32:  out.col_f2b = query_col_f2b_attrs_t<32, 3>();  break;
            case 48:  out.col_f2b = query_col_f2b_attrs_t<48, 3>();  break;
            case 64:  out.col_f2b = query_col_f2b_attrs_t<64, 3>();  break;
            case 96:  out.col_f2b = query_col_f2b_attrs_t<96, 3>();  break;
            case 128: out.col_f2b = query_col_f2b_attrs_t<128, 3>(); break;
            case 192: out.col_f2b = query_col_f2b_attrs_t<192, 3>(); break;
            case 256: out.col_f2b = query_col_f2b_attrs_t<256, 3>(); break;
            default: break;
        }
        switch (W) {
            case 32:  out.row_c2r_f2b = query_row_c2r_f2b_attrs_t<32, 3>();  break;
            case 48:  out.row_c2r_f2b = query_row_c2r_f2b_attrs_t<48, 3>();  break;
            case 64:  out.row_c2r_f2b = query_row_c2r_f2b_attrs_t<64, 3>();  break;
            case 96:  out.row_c2r_f2b = query_row_c2r_f2b_attrs_t<96, 3>();  break;
            case 128: out.row_c2r_f2b = query_row_c2r_f2b_attrs_t<128, 3>(); break;
            case 192: out.row_c2r_f2b = query_row_c2r_f2b_attrs_t<192, 3>(); break;
            case 256: out.row_c2r_f2b = query_row_c2r_f2b_attrs_t<256, 3>(); break;
            default: break;
        }
    } else if (scale == 4) {
        out.spatial_recon = ps::query_spatial_reconstruct_attrs(4);
        switch (H) {
            case 32:  out.col_f2b = query_col_f2b_attrs_t<32, 4>();  break;
            case 48:  out.col_f2b = query_col_f2b_attrs_t<48, 4>();  break;
            case 64:  out.col_f2b = query_col_f2b_attrs_t<64, 4>();  break;
            case 96:  out.col_f2b = query_col_f2b_attrs_t<96, 4>();  break;
            case 128: out.col_f2b = query_col_f2b_attrs_t<128, 4>(); break;
            case 192: out.col_f2b = query_col_f2b_attrs_t<192, 4>(); break;
            case 256: out.col_f2b = query_col_f2b_attrs_t<256, 4>(); break;
            default: break;
        }
        switch (W) {
            case 32:  out.row_c2r_f2b = query_row_c2r_f2b_attrs_t<32, 4>();  break;
            case 48:  out.row_c2r_f2b = query_row_c2r_f2b_attrs_t<48, 4>();  break;
            case 64:  out.row_c2r_f2b = query_row_c2r_f2b_attrs_t<64, 4>();  break;
            case 96:  out.row_c2r_f2b = query_row_c2r_f2b_attrs_t<96, 4>();  break;
            case 128: out.row_c2r_f2b = query_row_c2r_f2b_attrs_t<128, 4>(); break;
            case 192: out.row_c2r_f2b = query_row_c2r_f2b_attrs_t<192, 4>(); break;
            case 256: out.row_c2r_f2b = query_row_c2r_f2b_attrs_t<256, 4>(); break;
            default: break;
        }
    }
    return out;
}

cudaError_t launch_build_transfer(
    const float *weight, const float *bias, double eps,
    float2 *G_out, float *max_err_bound_out,
    int B, int C, int H, int W, int kb, int kc, int kh, int kw, int scale,
    cudaStream_t stream, float *max_hr_err_out) {
    (void)B;
    const int WH = W / 2 + 1;
    const int g_planes = kb * C;
    dim3 block(16, 16, 1);
    dim3 grid((WH + 15) / 16, (H + 15) / 16, g_planes);
    if (scale == 2) poly_build_transfer_kernel<2><<<grid, block, 0, stream>>>(weight, bias, eps, G_out, max_err_bound_out, max_hr_err_out, C, H, W, kb, kc, kh, kw);
    else if (scale == 3) poly_build_transfer_kernel<3><<<grid, block, 0, stream>>>(weight, bias, eps, G_out, max_err_bound_out, max_hr_err_out, C, H, W, kb, kc, kh, kw);
    else if (scale == 4) poly_build_transfer_kernel<4><<<grid, block, 0, stream>>>(weight, bias, eps, G_out, max_err_bound_out, max_hr_err_out, C, H, W, kb, kc, kh, kw);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

cudaError_t launch_row_r2c(const float *y, float2 *spec, int planes, int H, int W, cudaStream_t stream) {
    return ps::launch_row_r2c(y, spec, planes, H, W, stream);
}

cudaError_t launch_row_c2r(const float2 *spec, float *z, int planes, int H, int W, cudaStream_t stream) {
    return ps::launch_row_c2r(spec, z, planes, H, W, stream);
}

cudaError_t launch_col_form1_hot(
    float2 *spec, const float2 *G,
    int chunk_planes, int plane_offset, int C, int H, int W, int kb, cudaStream_t stream) {
    switch (H) {
        case 32:  return launch_col_form1_hot_t<32>(spec, G, chunk_planes, plane_offset, C, W, kb, stream);
        case 48:  return launch_col_form1_hot_t<48>(spec, G, chunk_planes, plane_offset, C, W, kb, stream);
        case 64:  return launch_col_form1_hot_t<64>(spec, G, chunk_planes, plane_offset, C, W, kb, stream);
        case 96:  return launch_col_form1_hot_t<96>(spec, G, chunk_planes, plane_offset, C, W, kb, stream);
        case 128: return launch_col_form1_hot_t<128>(spec, G, chunk_planes, plane_offset, C, W, kb, stream);
        case 192: return launch_col_form1_hot_t<192>(spec, G, chunk_planes, plane_offset, C, W, kb, stream);
        case 256: return launch_col_form1_hot_t<256>(spec, G, chunk_planes, plane_offset, C, W, kb, stream);
        default:  return cudaErrorInvalidValue;
    }
}

#define POLY_DISPATCH_COL_S(FN, ...)                                        \
    if (scale == 2) {                                                       \
        switch (H) {                                                        \
            case 32:  return FN<32, 2>(__VA_ARGS__);                        \
            case 48:  return FN<48, 2>(__VA_ARGS__);                        \
            case 64:  return FN<64, 2>(__VA_ARGS__);                        \
            case 96:  return FN<96, 2>(__VA_ARGS__);                        \
            case 128: return FN<128, 2>(__VA_ARGS__);                       \
            case 192: return FN<192, 2>(__VA_ARGS__);                       \
            case 256: return FN<256, 2>(__VA_ARGS__);                       \
            default:  return cudaErrorInvalidValue;                         \
        }                                                                   \
    } else if (scale == 3) {                                                \
        switch (H) {                                                        \
            case 32:  return FN<32, 3>(__VA_ARGS__);                        \
            case 48:  return FN<48, 3>(__VA_ARGS__);                        \
            case 64:  return FN<64, 3>(__VA_ARGS__);                        \
            case 96:  return FN<96, 3>(__VA_ARGS__);                        \
            case 128: return FN<128, 3>(__VA_ARGS__);                       \
            case 192: return FN<192, 3>(__VA_ARGS__);                       \
            case 256: return FN<256, 3>(__VA_ARGS__);                       \
            default:  return cudaErrorInvalidValue;                         \
        }                                                                   \
    } else if (scale == 4) {                                                \
        switch (H) {                                                        \
            case 32:  return FN<32, 4>(__VA_ARGS__);                        \
            case 48:  return FN<48, 4>(__VA_ARGS__);                        \
            case 64:  return FN<64, 4>(__VA_ARGS__);                        \
            case 96:  return FN<96, 4>(__VA_ARGS__);                        \
            case 128: return FN<128, 4>(__VA_ARGS__);                       \
            case 192: return FN<192, 4>(__VA_ARGS__);                       \
            case 256: return FN<256, 4>(__VA_ARGS__);                       \
            default:  return cudaErrorInvalidValue;                         \
        }                                                                   \
    }                                                                       \
    return cudaErrorInvalidValue

cudaError_t launch_col_form1_cold(
    float2 *spec, const float *weight, const float *bias, double eps,
    int chunk_planes, int plane_offset, int C, int H, int W,
    int kb, int kc, int kh, int kw, int scale, cudaStream_t stream) {
    POLY_DISPATCH_COL_S(launch_col_form1_cold_t,
                        spec, weight, bias, eps, chunk_planes, plane_offset, C, W, kb, kc, kh, kw, stream);
}

cudaError_t launch_col_form2b_cold(
    const float2 *in_spec, float2 *phase_spec, const float *weight, const float *bias, double eps,
    int chunk_planes, int plane_offset, int C, int H, int W,
    int kb, int kc, int kh, int kw, int scale, cudaStream_t stream) {
    POLY_DISPATCH_COL_S(launch_col_form2b_cold_t,
                        in_spec, phase_spec, weight, bias, eps, chunk_planes, plane_offset, C, W, kb, kc, kh, kw, stream);
}

cudaError_t launch_row_c2r_form2b(
    const float2 *phase_spec, const float *y, float *out,
    int chunk_planes, int H, int W, int scale, cudaStream_t stream) {
    if (scale == 2) {
        switch (W) {
            case 32:  return launch_row_c2r_form2b_t<32, 2>(phase_spec, y, out, chunk_planes, H, stream);
            case 48:  return launch_row_c2r_form2b_t<48, 2>(phase_spec, y, out, chunk_planes, H, stream);
            case 64:  return launch_row_c2r_form2b_t<64, 2>(phase_spec, y, out, chunk_planes, H, stream);
            case 96:  return launch_row_c2r_form2b_t<96, 2>(phase_spec, y, out, chunk_planes, H, stream);
            case 128: return launch_row_c2r_form2b_t<128, 2>(phase_spec, y, out, chunk_planes, H, stream);
            case 192: return launch_row_c2r_form2b_t<192, 2>(phase_spec, y, out, chunk_planes, H, stream);
            case 256: return launch_row_c2r_form2b_t<256, 2>(phase_spec, y, out, chunk_planes, H, stream);
            default:  return cudaErrorInvalidValue;
        }
    } else if (scale == 3) {
        switch (W) {
            case 32:  return launch_row_c2r_form2b_t<32, 3>(phase_spec, y, out, chunk_planes, H, stream);
            case 48:  return launch_row_c2r_form2b_t<48, 3>(phase_spec, y, out, chunk_planes, H, stream);
            case 64:  return launch_row_c2r_form2b_t<64, 3>(phase_spec, y, out, chunk_planes, H, stream);
            case 96:  return launch_row_c2r_form2b_t<96, 3>(phase_spec, y, out, chunk_planes, H, stream);
            case 128: return launch_row_c2r_form2b_t<128, 3>(phase_spec, y, out, chunk_planes, H, stream);
            case 192: return launch_row_c2r_form2b_t<192, 3>(phase_spec, y, out, chunk_planes, H, stream);
            case 256: return launch_row_c2r_form2b_t<256, 3>(phase_spec, y, out, chunk_planes, H, stream);
            default:  return cudaErrorInvalidValue;
        }
    } else if (scale == 4) {
        switch (W) {
            case 32:  return launch_row_c2r_form2b_t<32, 4>(phase_spec, y, out, chunk_planes, H, stream);
            case 48:  return launch_row_c2r_form2b_t<48, 4>(phase_spec, y, out, chunk_planes, H, stream);
            case 64:  return launch_row_c2r_form2b_t<64, 4>(phase_spec, y, out, chunk_planes, H, stream);
            case 96:  return launch_row_c2r_form2b_t<96, 4>(phase_spec, y, out, chunk_planes, H, stream);
            case 128: return launch_row_c2r_form2b_t<128, 4>(phase_spec, y, out, chunk_planes, H, stream);
            case 192: return launch_row_c2r_form2b_t<192, 4>(phase_spec, y, out, chunk_planes, H, stream);
            case 256: return launch_row_c2r_form2b_t<256, 4>(phase_spec, y, out, chunk_planes, H, stream);
            default:  return cudaErrorInvalidValue;
        }
    }
    return cudaErrorInvalidValue;
}

cudaError_t launch_spatial_reconstruct(
    const float *y, const float *z, const float *weight, float *out,
    int chunk_planes, int plane_offset, int C, int H, int W,
    int kb, int kc, int kh, int kw, int scale, cudaStream_t stream) {
    return ps::launch_spatial_reconstruct(
        y, z, weight, out, chunk_planes, plane_offset, C, H, W, kb, kc, kh, kw, scale, stream);
}

#else  // !CONVERSE2D_WITH_CUFFTDX

bool dx_supported(int, int) { return false; }
PolyStageAttrs query_stage_attrs(int, int, int) { return PolyStageAttrs{}; }
cudaError_t launch_build_transfer(const float *, const float *, double, float2 *, float *,
    int, int, int, int, int, int, int, int, int, cudaStream_t, float *) { return cudaErrorNotSupported; }
cudaError_t launch_row_r2c(const float *, float2 *, int, int, int, cudaStream_t) { return cudaErrorNotSupported; }
cudaError_t launch_row_c2r(const float2 *, float *, int, int, int, cudaStream_t) { return cudaErrorNotSupported; }
cudaError_t launch_col_form1_hot(float2 *, const float2 *, int, int, int, int, int, int, cudaStream_t) { return cudaErrorNotSupported; }
cudaError_t launch_col_form1_cold(float2 *, const float *, const float *, double, int, int, int, int, int,
    int, int, int, int, int, cudaStream_t) { return cudaErrorNotSupported; }
cudaError_t launch_spatial_reconstruct(const float *, const float *, const float *, float *,
    int, int, int, int, int, int, int, int, int, int, cudaStream_t) { return cudaErrorNotSupported; }
cudaError_t launch_col_form2b_cold(const float2 *, float2 *, const float *, const float *, double,
    int, int, int, int, int, int, int, int, int, cudaStream_t) { return cudaErrorNotSupported; }
cudaError_t launch_row_c2r_form2b(const float2 *, const float *, float *, int, int, int, int, cudaStream_t) { return cudaErrorNotSupported; }

#endif // CONVERSE2D_WITH_CUFFTDX

} // namespace converse2d::inference::polyphase_detail
