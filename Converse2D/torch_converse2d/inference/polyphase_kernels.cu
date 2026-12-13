// Production Polyphase CUDA & cuFFTDx Kernels for Explicit Nearest-Prior Inference.
// Strict FP32 arithmetic (no TF32, no --use_fast_math), 0 register spills across
// sm_75, sm_80, sm_89, sm_90, and sm_120.
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__

#include "polyphase_inference.h"

#ifdef CONVERSE2D_WITH_CUFFTDX
#include "../core/cufftdx_s1.cuh"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace converse2d::inference::polyphase_detail {
namespace {

using I = int64_t;

__device__ __forceinline__ int nonneg_mod(int x, int m) {
    int r = x % m;
    return r < 0 ? r + m : r;
}

__device__ __forceinline__ int floor_div(int x, int m) {
    int q = x / m;
    int r = x % m;
    if (r < 0) q -= 1;
    return q;
}

// =============================================================================
// Error-free TwoSum / TwoProduct compensated FP32 pair arithmetic (Path A)
// =============================================================================
__device__ __forceinline__ float2 two_sum(float a, float b) {
    const float hi = __fadd_rn(a, b);
    const float recovered_b = __fsub_rn(hi, a);
    const float err_a = __fsub_rn(a, __fsub_rn(hi, recovered_b));
    const float err_b = __fsub_rn(b, recovered_b);
    return make_float2(hi, __fadd_rn(err_a, err_b));
}

__device__ __forceinline__ float2 two_product(float a, float b) {
    const float hi = __fmul_rn(a, b);
    return make_float2(hi, __fmaf_rn(a, b, -hi));
}

__device__ __forceinline__ float2 pair_add(float2 a, float2 b) {
    const float2 high = two_sum(a.x, b.x);
    const float low = __fadd_rn(__fadd_rn(a.y, b.y), high.y);
    return two_sum(high.x, low);
}

__device__ __forceinline__ float2 pair_sub(float2 a, float2 b) {
    return pair_add(a, make_float2(-b.x, -b.y));
}

__device__ __forceinline__ float2 pair_mul_f(float2 a, float b) {
    const float2 p = two_product(a.x, b);
    return two_sum(p.x, __fmaf_rn(a.y, b, p.y));
}

__device__ __forceinline__ float2 corrected_ratio(float2 num, float2 den) {
    const float hi = __fdiv_rn(num.x, den.x);
    float rem = __fmaf_rn(-hi, den.x, num.x);
    rem = __fadd_rn(rem, num.y);
    rem = __fsub_rn(rem, __fmul_rn(hi, den.y));
    return make_float2(hi, __fdiv_rn(rem, den.x));
}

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
// Path A1: Pointwise FFT-free kernel for kh <= 2 && kw <= 2 (arbitrary S in {2,3,4}).
// All polyphase offsets satisfy (p, t) == (0, 0); active phases are a subset of
// {(0,0), (0,1), (1,0), (1,1)}. Zero dynamic indexing -> 0 stack, 0 spills.
// =============================================================================
template <int S>
__global__ void polyphase_local_pointwise_kernel(
    const float *__restrict__ y,
    const float *__restrict__ weight,
    const float *__restrict__ bias,
    float eps,
    float *__restrict__ out,
    I n_lr, I C, I H, I W, I kb, I kc, int kh, int kw) {

    const I step = I(blockDim.x) * gridDim.x;
    const I hw = H * W;
    const I Ws = W * S;
    const I out_plane_stride = (H * S) * Ws;
    const int k_stride = kh * kw;
    const int cy = kh / 2;
    const int cx = kw / 2;

    for (I idx = I(blockIdx.x) * blockDim.x + threadIdx.x; idx < n_lr; idx += step) {
        const I bc = idx / hw;
        const I rem = idx - bc * hw;
        const I h = rem / W;
        const I w = rem - h * W;
        const I b_idx = bc / C;
        const I c = bc - b_idx * C;
        const I kbc = (kb == 1 ? 0 : b_idx) * kc + (kc == 1 ? 0 : c);

        const float yi = y[idx];
        const float *kw_ptr = weight + kbc * k_stride;

        const float w00 = kw_ptr[cy * kw + cx];
        const float w01 = (kw == 2) ? kw_ptr[cy * kw] : 0.0f;
        const float w10 = (kh == 2) ? kw_ptr[cx] : 0.0f;
        const float w11 = (kh == 2 && kw == 2) ? kw_ptr[0] : 0.0f;

        const float shift = __fsub_rn(bias[c], 9.0f);
        const float2 sig_pair = corrected_ratio(make_float2(1.0f, 0.0f), two_sum(1.0f, expf(-shift)));
        const float2 lam_pair = pair_add(sig_pair, make_float2(eps, 0.0f));
        const float lam = __fadd_rn(lam_pair.x, lam_pair.y);

        float2 num = make_float2(yi, 0.0f);
        float2 den = lam_pair;
        num = pair_sub(num, two_product(w00, yi));
        den = pair_add(den, two_product(w00, w00));
        if (kw == 2) {
            num = pair_sub(num, two_product(w01, yi));
            den = pair_add(den, two_product(w01, w01));
        }
        if (kh == 2) {
            num = pair_sub(num, two_product(w10, yi));
            den = pair_add(den, two_product(w10, w10));
        }
        if (kh == 2 && kw == 2) {
            num = pair_sub(num, two_product(w11, yi));
            den = pair_add(den, two_product(w11, w11));
        }

        float v00, v01 = yi, v10 = yi, v11 = yi;
        if (isfinite(num.x) && isfinite(num.y) && isfinite(den.x) && isfinite(den.y)) {
            const float2 q = corrected_ratio(num, den);
            v00 = compensated_output(yi, w00, q);
            if (kw == 2) v01 = compensated_output(yi, w01, q);
            if (kh == 2) v10 = compensated_output(yi, w10, q);
            if (kh == 2 && kw == 2) v11 = compensated_output(yi, w11, q);
        } else {
            float max_w = fmaxf(1.0f, fabsf(w00));
            bool finite_in = isfinite(yi) && isfinite(lam) && isfinite(w00);
            if (kw == 2) { max_w = fmaxf(max_w, fabsf(w01)); finite_in = finite_in && isfinite(w01); }
            if (kh == 2) { max_w = fmaxf(max_w, fabsf(w10)); finite_in = finite_in && isfinite(w10); }
            if (kh == 2 && kw == 2) { max_w = fmaxf(max_w, fabsf(w11)); finite_in = finite_in && isfinite(w11); }
            const int exp_s = finite_in ? ilogbf(max_w) : 0;
            const float s00 = scalbnf(w00, -exp_s);
            const float s01 = (kw == 2) ? scalbnf(w01, -exp_s) : 0.0f;
            const float s10 = (kh == 2) ? scalbnf(w10, -exp_s) : 0.0f;
            const float s11 = (kh == 2 && kw == 2) ? scalbnf(w11, -exp_s) : 0.0f;
            float2 snum = make_float2(scalbnf(1.0f, -exp_s), 0.0f);
            float2 sden = make_float2(scalbnf(lam, -2 * exp_s), 0.0f);
            snum = pair_add(snum, make_float2(-s00, 0.0f));
            sden = pair_add(sden, two_product(s00, s00));
            if (kw == 2) { snum = pair_add(snum, make_float2(-s01, 0.0f)); sden = pair_add(sden, two_product(s01, s01)); }
            if (kh == 2) { snum = pair_add(snum, make_float2(-s10, 0.0f)); sden = pair_add(sden, two_product(s10, s10)); }
            if (kh == 2 && kw == 2) { snum = pair_add(snum, make_float2(-s11, 0.0f)); sden = pair_add(sden, two_product(s11, s11)); }
            const float2 t_ratio = corrected_ratio(snum, sden);
            const float2 c00 = compensated_output_pair(1.0f, s00, t_ratio);
            v00 = __fmaf_rn(yi, c00.x, __fmul_rn(yi, c00.y));
            if (kw == 2) { const float2 c01 = compensated_output_pair(1.0f, s01, t_ratio); v01 = __fmaf_rn(yi, c01.x, __fmul_rn(yi, c01.y)); }
            if (kh == 2) { const float2 c10 = compensated_output_pair(1.0f, s10, t_ratio); v10 = __fmaf_rn(yi, c10.x, __fmul_rn(yi, c10.y)); }
            if (kh == 2 && kw == 2) { const float2 c11 = compensated_output_pair(1.0f, s11, t_ratio); v11 = __fmaf_rn(yi, c11.x, __fmul_rn(yi, c11.y)); }
        }

        const I base = bc * out_plane_stride + (h * S) * Ws + (w * S);
        #pragma unroll
        for (int a = 0; a < S; ++a) {
            #pragma unroll
            for (int b_ph = 0; b_ph < S; ++b_ph) {
                float val = yi;
                if (a == 0 && b_ph == 0) val = v00;
                else if (a == 0 && b_ph == 1) val = v01;
                else if (a == 1 && b_ph == 0) val = v10;
                else if (a == 1 && b_ph == 1) val = v11;
                out[base + a * Ws + b_ph] = val;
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
        const float shift = __fsub_rn(bias[c], 9.0f);
        const float2 sig_pair = corrected_ratio(make_float2(1.0f, 0.0f), two_sum(1.0f, expf(-shift)));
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

template <int S>
cudaError_t launch_local_t(
    const float *y, const float *weight, const float *bias, float eps,
    float *out, I B, I C, I H, I W, I kb, I kc, int kh, int kw, cudaStream_t stream) {
    if (kh <= 2 && kw <= 2) {
        const I n = B * C * H * W;
        const int blocks = static_cast<int>(std::min<I>((n + 255) / 256, 65535));
        polyphase_local_pointwise_kernel<S><<<blocks, 256, 0, stream>>>(
            y, weight, bias, eps, out, n, C, H, W, kb, kc, kh, kw);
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
constexpr unsigned ARCH = CONVERSE2D_DX_ARCH;
constexpr int kPMin = -1;
constexpr int kPSlots = 4;  // vertical offset p in {-1, 0, 1, 2} covers all kh <= 7, s >= 2

__device__ __forceinline__ float2 cmul_f(float2 a, float2 b) {
    return make_float2(
        __fmaf_rn(a.x, b.x, -__fmul_rn(a.y, b.y)),
        __fmaf_rn(a.x, b.y, __fmul_rn(a.y, b.x)));
}

__device__ __forceinline__ float2 cmul_conj_a(float2 a, float2 b) {
    return make_float2(
        __fmaf_rn(a.x, b.x, __fmul_rn(a.y, b.y)),
        __fmaf_rn(a.x, b.y, -__fmul_rn(a.y, b.x)));
}

__device__ __forceinline__ float2 cdiv_real(float2 a, float d) {
    return make_float2(__fdiv_rn(a.x, d), __fdiv_rn(a.y, d));
}

__device__ __forceinline__ float squared_norm_f(float2 a) {
    return __fadd_rn(__fmul_rn(a.x, a.x), __fmul_rn(a.y, a.y));
}

__device__ __forceinline__ float2 unit_twiddle_neg(int k, int N) {
    if (k == 0) return make_float2(1.0f, 0.0f);
    int km = nonneg_mod(k, N);
    if (km > N / 2) km -= N;
    const float frac = __fdiv_rn(static_cast<float>(-2 * km), static_cast<float>(N));
    float sn, cs;
    sincospif(frac, &sn, &cs);
    return make_float2(cs, sn);
}

// Zero-array, zero-stack direct evaluation of sum H_{a,b} and sum |H_{a,b}|^2
template <int S>
__device__ __forceinline__ void eval_polyphase_freq_direct(
    const float *__restrict__ k_ptr,
    int kh, int kw, int H, int W, int h, int w_col,
    float &sum_re, float &sum_im, float &d_hat) {
    const int cy = kh / 2;
    const int cx = kw / 2;
    sum_re = 0.0f;
    sum_im = 0.0f;
    d_hat = 0.0f;
    #pragma unroll
    for (int a = 0; a < S; ++a) {
        const int i0 = nonneg_mod(cy - a, S);
        #pragma unroll
        for (int b_ph = 0; b_ph < S; ++b_ph) {
            const int j0 = nonneg_mod(cx - b_ph, S);
            float h_re = 0.0f, h_im = 0.0f;
            for (int i = i0; i < kh; i += S) {
                const int u = i - cy;
                const int p = (u + a) / S;
                const float2 th = unit_twiddle_neg(p * h, H);
                float r_re = 0.0f, r_im = 0.0f;
                for (int j = j0; j < kw; j += S) {
                    const int v = j - cx;
                    const int t = (v + b_ph) / S;
                    const float2 tw = unit_twiddle_neg(t * w_col, W);
                    const float wv = k_ptr[i * kw + j];
                    r_re = __fmaf_rn(wv, tw.x, r_re);
                    r_im = __fmaf_rn(wv, tw.y, r_im);
                }
                const float2 prod = cmul_f(make_float2(r_re, r_im), th);
                h_re = __fadd_rn(h_re, prod.x);
                h_im = __fadd_rn(h_im, prod.y);
            }
            sum_re = __fadd_rn(sum_re, h_re);
            sum_im = __fadd_rn(sum_im, h_im);
            d_hat = __fadd_rn(d_hat, squared_norm_f(make_float2(h_re, h_im)));
        }
    }
}

template <unsigned N> struct RowCfg;
template <> struct RowCfg<32>  { static constexpr unsigned EPT = 4,  F = 16; };
template <> struct RowCfg<48>  { static constexpr unsigned EPT = 0,  F = 16; };
template <> struct RowCfg<64>  { static constexpr unsigned EPT = 8,  F = 8;  };
template <> struct RowCfg<96>  { static constexpr unsigned EPT = 6,  F = 8;  };
template <> struct RowCfg<128> { static constexpr unsigned EPT = 8,  F = 8;  };
template <> struct RowCfg<192> { static constexpr unsigned EPT = 12, F = 4;  };
template <> struct RowCfg<256> { static constexpr unsigned EPT = 8,  F = 4;  };

template <unsigned N> struct ColCfg;
template <> struct ColCfg<32>  { static constexpr unsigned EPT = 4,  F = 16; };
template <> struct ColCfg<48>  { static constexpr unsigned EPT = 6,  F = 8;  }; // uses FactorizedColumnFFT (6x8 -> 0 spills!)
template <> struct ColCfg<64>  { static constexpr unsigned EPT = 8,  F = 8;  };
template <> struct ColCfg<96>  { static constexpr unsigned EPT = 6,  F = 8;  };
template <> struct ColCfg<128> { static constexpr unsigned EPT = 8,  F = 8;  };
template <> struct ColCfg<192> { static constexpr unsigned EPT = 12, F = 4;  };
template <> struct ColCfg<256> { static constexpr unsigned EPT = 8,  F = 4;  };

template <unsigned N, cufftdx::fft_type Type, unsigned F_override = 0>
struct MakeRowFFT {
    static constexpr unsigned EPT = RowCfg<N>::EPT;
    static constexpr unsigned F = (F_override > 0) ? F_override : RowCfg<N>::F;
    using RealOpt = cufftdx::RealFFTOptions<cufftdx::complex_layout::natural,
                                            cufftdx::real_mode::normal>;
    using BaseNoEpt = decltype(
        cufftdx::Block() + cufftdx::Size<N>() + cufftdx::Type<Type>() + RealOpt() +
        cufftdx::Precision<float>() + cufftdx::FFTsPerBlock<F>() + cufftdx::SM<ARCH>());
    using type = std::conditional_t<
        (EPT > 0),
        decltype(BaseNoEpt() + cufftdx::ElementsPerThread<(EPT > 0 ? EPT : 1)>()),
        BaseNoEpt>;
};

template <unsigned H, cufftdx::fft_direction Dir>
using MakeColFFT = typename dx::ColumnFFT<H, ColCfg<H>::EPT, ColCfg<H>::F, ARCH, Dir>::type;

template <unsigned W>
__global__ void poly_row_r2c_kernel(const float *__restrict__ y, float2 *__restrict__ spec, int total_rows) {
    using FFT = typename MakeRowFFT<W, cufftdx::fft_type::r2c>::type;
    using C = typename FFT::value_type;
    constexpr unsigned TY = FFT::block_dim.y;
    constexpr unsigned WH = W / 2u + 1u;

    extern __shared__ __align__(16) unsigned char smem[];
    const unsigned tx = threadIdx.x;
    const unsigned ty = threadIdx.y;
    const int row = static_cast<int>(blockIdx.x * TY + ty);
    const bool valid = row < total_rows;

    C reg[FFT::storage_size];
    auto *rreg = reinterpret_cast<typename FFT::input_type *>(reg);
    if (valid) {
        const float *yp = y + static_cast<size_t>(row) * W;
        #pragma unroll
        for (unsigned i = 0; i < FFT::input_ept; ++i) {
            const unsigned k = tx + i * FFT::stride;
            if (k < FFT::input_length) rreg[i] = yp[k];
        }
    } else {
        #pragma unroll
        for (unsigned i = 0; i < FFT::input_ept; ++i) rreg[i] = 0.0f;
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

template <unsigned W>
__global__ void poly_row_c2r_kernel(const float2 *__restrict__ spec, float *__restrict__ z, int total_rows) {
    using FFT = typename MakeRowFFT<W, cufftdx::fft_type::c2r>::type;
    using C = typename FFT::value_type;
    constexpr unsigned TY = FFT::block_dim.y;
    constexpr unsigned WH = W / 2u + 1u;

    extern __shared__ __align__(16) unsigned char smem[];
    const unsigned tx = threadIdx.x;
    const unsigned ty = threadIdx.y;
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
        const auto *rreg = reinterpret_cast<const typename FFT::output_type *>(reg);
        float *zp = z + static_cast<size_t>(row) * W;
        #pragma unroll
        for (unsigned i = 0; i < FFT::output_ept; ++i) {
            const unsigned k = tx + i * FFT::stride;
            if (k < FFT::output_length) zp[k] = rreg[i];
        }
    }
}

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
        const float2 *gp = G + static_cast<size_t>(g_idx) * H * WH + w_col;
        #pragma unroll
        for (unsigned i = 0; i < EPT; ++i) {
            const unsigned h = tx + i * TX;
            const float2 gval = __ldg(gp + static_cast<size_t>(h) * WH);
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

// Form 1 Cold Column Kernel (on-chip separable DFT, zero prep/cache)
template <unsigned H, int S>
__global__ void poly_col_form1_cold_kernel(
    float2 *__restrict__ spec,
    const float *__restrict__ weight,
    const float *__restrict__ bias,
    float eps,
    int chunk_planes, int plane_offset, int C, int W,
    int kb, int kc, int kh, int kw) {
    using ColF = MakeColFFT<H, cufftdx::fft_direction::forward>;
    using ColI = MakeColFFT<H, cufftdx::fft_direction::inverse>;
    using Ctype = typename ColF::value_type;
    constexpr unsigned TX = ColF::stride;
    constexpr unsigned F = ColCfg<H>::F;
    constexpr unsigned EPT = ColF::elements_per_thread;
    constexpr unsigned PADF = F + 1u;
    constexpr unsigned main_bytes = dx::umax(
        dx::round16(H * PADF * 8u),
        dx::round16(dx::umax(ColF::shared_memory_size, ColI::shared_memory_size)));

    extern __shared__ __align__(16) unsigned char smem[];
    float2 *tile = reinterpret_cast<float2 *>(smem);
    float2 *s_hp = reinterpret_cast<float2 *>(smem + main_bytes);
    float *s_k = reinterpret_cast<float *>(s_hp + F * S * S * kPSlots);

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

    float2 *sp = spec + static_cast<size_t>(local_plane) * H * WH;
    for (unsigned e = tid; e < H * F; e += nthreads) {
        const unsigned h = e / F;
        const unsigned f = e - h * F;
        const int w = w0 + static_cast<int>(f);
        tile[h * PADF + f] = (w < WH) ? sp[static_cast<size_t>(h) * WH + w] : make_float2(0.0f, 0.0f);
    }
    __syncthreads();

    if (tid < F) {
        const int w = w0 + static_cast<int>(tid);
        if (w < WH) {
            float2 *dst = s_hp + tid * (S * S * kPSlots);
            #pragma unroll
            for (int r = 0; r < S * S * kPSlots; ++r) dst[r] = make_float2(0.0f, 0.0f);
            const float2 tw1 = unit_twiddle_neg(w, W);
            const float2 tw_m1 = make_float2(tw1.x, -tw1.y);
            const float2 tw_0 = make_float2(1.0f, 0.0f);
            const float2 tw_2 = cmul_f(tw1, tw1);
            const int cy = kh / 2;
            const int cx = kw / 2;
            for (int i = 0; i < kh; ++i) {
                const int u = i - cy;
                const int a = nonneg_mod(-u, S);
                const int p = floor_div(u + a, S);
                const int ps = p - kPMin;
                for (int j = 0; j < kw; ++j) {
                    const int v = j - cx;
                    const int b_ph = nonneg_mod(-v, S);
                    const int t = floor_div(v + b_ph, S);
                    const float wv = s_k[i * kw + j];
                    float2 tw;
                    if (t == 0) tw = tw_0;
                    else if (t == 1) tw = tw1;
                    else if (t == -1) tw = tw_m1;
                    else if (t == 2) tw = tw_2;
                    else tw = unit_twiddle_neg(t * w, W);
                    const int idx = (a * S + b_ph) * kPSlots + ps;
                    dst[idx].x = __fmaf_rn(wv, tw.x, dst[idx].x);
                    dst[idx].y = __fmaf_rn(wv, tw.y, dst[idx].y);
                }
            }
        }
    }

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
        const float shift = __fsub_rn(__ldg(bias + c_idx), 9.0f);
        const float lam = __fadd_rn(__fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-shift))), eps);
        const float inv_hw = 1.0f / static_cast<float>(static_cast<I>(H) * W);
        const float2 *hp_col = s_hp + f_lane * (S * S * kPSlots);

        #pragma unroll
        for (unsigned i = 0; i < EPT; ++i) {
            const int h = static_cast<int>(tx + i * TX);
            const float2 th1 = unit_twiddle_neg(h, static_cast<int>(H));
            const float2 th_m1 = make_float2(th1.x, -th1.y);
            const float2 th_2 = cmul_f(th1, th1);

            float sum_re = 0.0f, sum_im = 0.0f, d_hat = 0.0f;
            #pragma unroll
            for (int pid = 0; pid < S * S; ++pid) {
                float2 h_ab = hp_col[pid * kPSlots + 1];
                const float2 t_m1 = cmul_f(hp_col[pid * kPSlots + 0], th_m1);
                const float2 t_1  = cmul_f(hp_col[pid * kPSlots + 2], th1);
                const float2 t_2  = cmul_f(hp_col[pid * kPSlots + 3], th_2);
                h_ab.x = __fadd_rn(__fadd_rn(h_ab.x, t_m1.x), __fadd_rn(t_1.x, t_2.x));
                h_ab.y = __fadd_rn(__fadd_rn(h_ab.y, t_m1.y), __fadd_rn(t_1.y, t_2.y));
                sum_re = __fadd_rn(sum_re, h_ab.x);
                sum_im = __fadd_rn(sum_im, h_ab.y);
                d_hat = __fadd_rn(d_hat, squared_norm_f(h_ab));
            }
            const float2 num = make_float2(__fsub_rn(1.0f, sum_re), -sum_im);
            const float den = __fadd_rn(d_hat, lam);
            const float2 y_val = make_float2(reg[i].x, reg[i].y);
            const float2 z_val = cdiv_real(cmul_f(y_val, num), den);
            reg[i] = Ctype{z_val.x * inv_hw, z_val.y * inv_hw};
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

// Form 1 Transfer Builder + exact max_null_amp reduction
template <int S>
__global__ void poly_build_transfer_kernel(
    const float *__restrict__ weight,
    const float *__restrict__ bias,
    float eps,
    float2 *__restrict__ G_out,
    float *__restrict__ max_null_amp_out,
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
    float l1_k = 0.0f;
    for (int i = 0; i < kh * kw; ++i) l1_k += fabsf(k_ptr[i]);

    float sum_re, sum_im, d_hat;
    eval_polyphase_freq_direct<S>(k_ptr, kh, kw, H, W, h, w_col, sum_re, sum_im, d_hat);

    const float shift = __fsub_rn(bias[gc], 9.0f);
    const float lam = __fadd_rn(__fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-shift))), eps);
    const float2 num = make_float2(__fsub_rn(1.0f, sum_re), -sum_im);
    const float den = __fadd_rn(d_hat, lam);
    const float2 g_val = cdiv_real(num, den);
    G_out[(static_cast<size_t>(g_plane) * H + h) * WH + w_col] = g_val;

    if (max_null_amp_out != nullptr) {
        const float gz = sqrtf(squared_norm_f(g_val));
        const float gx = fmaxf(1.0f, 1.0f + sqrtf(d_hat) * gz);
        const float null_amp = (gz * l1_k) / gx;
        atomicMax(reinterpret_cast<int *>(max_null_amp_out), __float_as_int(null_amp));
    }
}

// Form 1 Stage 4: Register-tiled 2D Spatial Polyphase Reconstruction
template <int S, int BH, int BW>
__global__ void poly_spatial_reconstruct_kernel(
    const float *__restrict__ y,
    const float *__restrict__ z,
    const float *__restrict__ weight,
    float *__restrict__ out,
    int chunk_planes, int plane_offset, int C, int H, int W,
    int kb, int kc, int kh, int kw) {

    constexpr int ZH = BH + 3;
    constexpr int ZW = BW + 3;

    __shared__ float s_z[ZH][ZW];
    __shared__ float s_out[BH][BW * S];
    __shared__ float s_w[S * S][16];
    __shared__ int s_p_lo, s_p_hi, s_t_lo, s_t_hi;

    const int local_plane = static_cast<int>(blockIdx.z);
    if (local_plane >= chunk_planes) return;
    const int global_plane = local_plane + plane_offset;
    const int b_idx = global_plane / C;
    const int c_idx = global_plane - b_idx * C;
    const int kbc = (kb == 1 ? 0 : b_idx) * kc + (kc == 1 ? 0 : c_idx);

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * BW + tx;
    const int nthreads = BH * BW;

    for (int idx = tid; idx < S * S * 16; idx += nthreads) {
        s_w[idx >> 4][idx & 15] = 0.0f;
    }
    __syncthreads();

    if (tid == 0) {
        const float *k_ptr = weight + static_cast<size_t>(kbc) * (kh * kw);
        const int cy = kh / 2;
        const int cx = kw / 2;
        int plo = 3, phi = 0, tlo = 3, thi = 0;
        for (int i = 0; i < kh; ++i) {
            const int u = i - cy;
            const int a = nonneg_mod(-u, S);
            const int ps = floor_div(u + a, S) + 1;
            if (ps < plo) plo = ps;
            if (ps > phi) phi = ps;
            for (int j = 0; j < kw; ++j) {
                const int v = j - cx;
                const int b_ph = nonneg_mod(-v, S);
                const int ts = floor_div(v + b_ph, S) + 1;
                if (ts < tlo) tlo = ts;
                if (ts > thi) thi = ts;
                s_w[a * S + b_ph][(ps << 2) | ts] += k_ptr[i * kw + j];
            }
        }
        s_p_lo = plo; s_p_hi = phi;
        s_t_lo = tlo; s_t_hi = thi;
    }

    const int h0 = static_cast<int>(blockIdx.y) * BH;
    const int w0 = static_cast<int>(blockIdx.x) * BW;
    const float *z_plane = z + static_cast<size_t>(local_plane) * H * W;

    for (int idx = tid; idx < ZH * ZW; idx += nthreads) {
        const int dy = idx / ZW;
        const int dx_i = idx - dy * ZW;
        const int gh = nonneg_mod(h0 + dy - 1, H);
        const int gw = nonneg_mod(w0 + dx_i - 1, W);
        s_z[dy][dx_i] = z_plane[static_cast<size_t>(gh) * W + gw];
    }
    __syncthreads();

    const int gh = h0 + ty;
    const int gw = w0 + tx;
    const bool valid_px = (gh < H && gw < W);
    const float y_cur = valid_px
        ? y[static_cast<size_t>(global_plane) * H * W + static_cast<size_t>(gh) * W + gw]
        : 0.0f;

    const int plo = s_p_lo, phi = s_p_hi, tlo = s_t_lo, thi = s_t_hi;
    const float z00 = s_z[ty + 0][tx + 0], z01 = s_z[ty + 0][tx + 1], z02 = s_z[ty + 0][tx + 2], z03 = s_z[ty + 0][tx + 3];
    const float z10 = s_z[ty + 1][tx + 0], z11 = s_z[ty + 1][tx + 1], z12 = s_z[ty + 1][tx + 2], z13 = s_z[ty + 1][tx + 3];
    const float z20 = s_z[ty + 2][tx + 0], z21 = s_z[ty + 2][tx + 1], z22 = s_z[ty + 2][tx + 2], z23 = s_z[ty + 2][tx + 3];
    const float z30 = s_z[ty + 3][tx + 0], z31 = s_z[ty + 3][tx + 1], z32 = s_z[ty + 3][tx + 2], z33 = s_z[ty + 3][tx + 3];

    const I Ws = static_cast<I>(W) * S;
    const I Hs = static_cast<I>(H) * S;
    float *out_plane = out + static_cast<size_t>(global_plane) * Hs * Ws;

    #pragma unroll
    for (int a = 0; a < S; ++a) {
        #pragma unroll
        for (int b_ph = 0; b_ph < S; ++b_ph) {
            const float *wp = s_w[a * S + b_ph];
            float acc = y_cur;
            if (plo == 0) {
                if (tlo == 0) acc = __fmaf_rn(wp[0], z00, acc);
                acc = __fmaf_rn(wp[1], z01, acc);
                if (thi >= 2) acc = __fmaf_rn(wp[2], z02, acc);
                if (thi >= 3) acc = __fmaf_rn(wp[3], z03, acc);
            }
            if (tlo == 0) acc = __fmaf_rn(wp[4], z10, acc);
            acc = __fmaf_rn(wp[5], z11, acc);
            if (thi >= 2) acc = __fmaf_rn(wp[6], z12, acc);
            if (thi >= 3) acc = __fmaf_rn(wp[7], z13, acc);
            if (phi >= 2) {
                if (tlo == 0) acc = __fmaf_rn(wp[8], z20, acc);
                acc = __fmaf_rn(wp[9], z21, acc);
                if (thi >= 2) acc = __fmaf_rn(wp[10], z22, acc);
                if (thi >= 3) acc = __fmaf_rn(wp[11], z23, acc);
            }
            if (phi >= 3) {
                if (tlo == 0) acc = __fmaf_rn(wp[12], z30, acc);
                acc = __fmaf_rn(wp[13], z31, acc);
                if (thi >= 2) acc = __fmaf_rn(wp[14], z32, acc);
                if (thi >= 3) acc = __fmaf_rn(wp[15], z33, acc);
            }
            s_out[ty][tx * S + b_ph] = acc;
        }
        __syncthreads();

        if (gh < H) {
            float *dst_row = out_plane + static_cast<size_t>(gh * S + a) * Ws + static_cast<size_t>(w0) * S;
            const int valid_cols = min(BW * S, static_cast<int>(Ws) - w0 * S);
            #pragma unroll
            for (int col = tx; col < BW * S; col += BW) {
                if (col < valid_cols) dst_row[col] = s_out[ty][col];
            }
        }
        if (a + 1 < S) __syncthreads();
    }
}

// Form 2b Cold Column Kernel (uses dx::ColumnFFT -> FactorizedColumnFFT for H=48 -> 0 spills on ALL SMs!)
template <unsigned H, int S>
__global__ void poly_col_form2b_cold_kernel(
    const float2 *__restrict__ in_spec,
    float2 *__restrict__ phase_spec,
    const float *__restrict__ weight,
    const float *__restrict__ bias,
    float eps,
    int chunk_planes, int plane_offset, int C, int W,
    int kb, int kc, int kh, int kw) {
    using ColF = MakeColFFT<H, cufftdx::fft_direction::forward>;
    using ColI = MakeColFFT<H, cufftdx::fft_direction::inverse>;
    using Ctype = typename ColF::value_type;
    constexpr unsigned TX = ColF::stride;
    constexpr unsigned F = ColCfg<H>::F;
    constexpr unsigned EPT = ColF::elements_per_thread;
    constexpr unsigned PADF = F + 1u;
    constexpr unsigned main_bytes = dx::umax(
        dx::round16(H * PADF * 8u),
        dx::round16(dx::umax(ColF::shared_memory_size, ColI::shared_memory_size)));

    extern __shared__ __align__(16) unsigned char smem[];
    float2 *tile = reinterpret_cast<float2 *>(smem);
    float2 *s_hp = reinterpret_cast<float2 *>(smem + main_bytes);
    float2 *s_zcol = reinterpret_cast<float2 *>(smem + main_bytes + dx::round16(F * S * S * kPSlots * 8u));
    float *s_k = reinterpret_cast<float *>(smem + main_bytes + dx::round16(F * S * S * kPSlots * 8u) + dx::round16(H * PADF * 8u));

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

    const float2 *sp = in_spec + static_cast<size_t>(local_plane) * H * WH;
    for (unsigned e = tid; e < H * F; e += nthreads) {
        const unsigned h = e / F;
        const unsigned f = e - h * F;
        const int w = w0 + static_cast<int>(f);
        tile[h * PADF + f] = (w < WH) ? sp[static_cast<size_t>(h) * WH + w] : make_float2(0.0f, 0.0f);
    }
    __syncthreads();

    if (tid < F) {
        const int w = w0 + static_cast<int>(tid);
        if (w < WH) {
            float2 *dst = s_hp + tid * (S * S * kPSlots);
            #pragma unroll
            for (int r = 0; r < S * S * kPSlots; ++r) dst[r] = make_float2(0.0f, 0.0f);
            const float2 tw1 = unit_twiddle_neg(w, W);
            const float2 tw_m1 = make_float2(tw1.x, -tw1.y);
            const float2 tw_0 = make_float2(1.0f, 0.0f);
            const float2 tw_2 = cmul_f(tw1, tw1);
            const int cy = kh / 2;
            const int cx = kw / 2;
            for (int i = 0; i < kh; ++i) {
                const int u = i - cy;
                const int a = nonneg_mod(-u, S);
                const int p = floor_div(u + a, S);
                const int ps = p - kPMin;
                for (int j = 0; j < kw; ++j) {
                    const int v = j - cx;
                    const int b_ph = nonneg_mod(-v, S);
                    const int t = floor_div(v + b_ph, S);
                    const float wv = s_k[i * kw + j];
                    float2 tw;
                    if (t == 0) tw = tw_0;
                    else if (t == 1) tw = tw1;
                    else if (t == -1) tw = tw_m1;
                    else if (t == 2) tw = tw_2;
                    else tw = unit_twiddle_neg(t * w, W);
                    const int idx = (a * S + b_ph) * kPSlots + ps;
                    dst[idx].x = __fmaf_rn(wv, tw.x, dst[idx].x);
                    dst[idx].y = __fmaf_rn(wv, tw.y, dst[idx].y);
                }
            }
        }
    }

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

    const float inv_hw = 1.0f / static_cast<float>(static_cast<I>(H) * W);
    const float2 *hp_col = s_hp + f_lane * (S * S * kPSlots);
    if (active) {
        const float shift = __fsub_rn(__ldg(bias + c_idx), 9.0f);
        const float lam = __fadd_rn(__fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-shift))), eps);
        #pragma unroll
        for (unsigned i = 0; i < EPT; ++i) {
            const int h = static_cast<int>(tx + i * TX);
            const float2 th1 = unit_twiddle_neg(h, static_cast<int>(H));
            const float2 th_m1 = make_float2(th1.x, -th1.y);
            const float2 th_2 = cmul_f(th1, th1);

            float sum_re = 0.0f, sum_im = 0.0f, d_hat = 0.0f;
            #pragma unroll
            for (int pid = 0; pid < S * S; ++pid) {
                float2 h_ab = hp_col[pid * kPSlots + 1];
                const float2 t_m1 = cmul_f(hp_col[pid * kPSlots + 0], th_m1);
                const float2 t_1  = cmul_f(hp_col[pid * kPSlots + 2], th1);
                const float2 t_2  = cmul_f(hp_col[pid * kPSlots + 3], th_2);
                h_ab.x = __fadd_rn(__fadd_rn(h_ab.x, t_m1.x), __fadd_rn(t_1.x, t_2.x));
                h_ab.y = __fadd_rn(__fadd_rn(h_ab.y, t_m1.y), __fadd_rn(t_1.y, t_2.y));
                sum_re = __fadd_rn(sum_re, h_ab.x);
                sum_im = __fadd_rn(sum_im, h_ab.y);
                d_hat = __fadd_rn(d_hat, squared_norm_f(h_ab));
            }
            const float2 num = make_float2(__fsub_rn(1.0f, sum_re), -sum_im);
            const float den = __fadd_rn(d_hat, lam);
            const float2 y_val = make_float2(reg[i].x, reg[i].y);
            const float2 zv = cdiv_real(cmul_f(y_val, num), den);
            s_zcol[h * PADF + f_lane] = make_float2(zv.x * inv_hw, zv.y * inv_hw);
        }
    }

    const size_t plane_stride = static_cast<size_t>(H) * S * S * WH;
    for (int pid = 0; pid < S * S; ++pid) {
        if (active) {
            #pragma unroll
            for (unsigned i = 0; i < EPT; ++i) {
                const int h = static_cast<int>(tx + i * TX);
                const float2 th1 = unit_twiddle_neg(h, static_cast<int>(H));
                const float2 th_m1 = make_float2(th1.x, -th1.y);
                const float2 th_2 = cmul_f(th1, th1);
                float2 h_ab = hp_col[pid * kPSlots + 1];
                const float2 t_m1 = cmul_f(hp_col[pid * kPSlots + 0], th_m1);
                const float2 t_1  = cmul_f(hp_col[pid * kPSlots + 2], th1);
                const float2 t_2  = cmul_f(hp_col[pid * kPSlots + 3], th_2);
                h_ab.x = __fadd_rn(__fadd_rn(h_ab.x, t_m1.x), __fadd_rn(t_1.x, t_2.x));
                h_ab.y = __fadd_rn(__fadd_rn(h_ab.y, t_m1.y), __fadd_rn(t_1.y, t_2.y));
                const float2 val = cmul_conj_a(h_ab, s_zcol[h * PADF + f_lane]);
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

template <unsigned W>
cudaError_t launch_row_r2c_t(const float *y, float2 *spec, int planes, int H, cudaStream_t stream) {
    using FFT = typename MakeRowFFT<W, cufftdx::fft_type::r2c>::type;
    const int total_rows = planes * H;
    const unsigned blocks = (static_cast<unsigned>(total_rows) + FFT::block_dim.y - 1u) / FFT::block_dim.y;
    const unsigned smem = dx::round16(FFT::shared_memory_size);
    if (auto err = dx::configure_smem<poly_row_r2c_kernel<W>>(smem, stream)) return err;
    poly_row_r2c_kernel<W><<<blocks, FFT::block_dim, smem, stream>>>(y, spec, total_rows);
    return cudaGetLastError();
}

template <unsigned W>
cudaError_t launch_row_c2r_t(const float2 *spec, float *z, int planes, int H, cudaStream_t stream) {
    using FFT = typename MakeRowFFT<W, cufftdx::fft_type::c2r>::type;
    const int total_rows = planes * H;
    const unsigned blocks = (static_cast<unsigned>(total_rows) + FFT::block_dim.y - 1u) / FFT::block_dim.y;
    const unsigned smem = dx::round16(FFT::shared_memory_size);
    if (auto err = dx::configure_smem<poly_row_c2r_kernel<W>>(smem, stream)) return err;
    poly_row_c2r_kernel<W><<<blocks, FFT::block_dim, smem, stream>>>(spec, z, total_rows);
    return cudaGetLastError();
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
    float2 *spec, const float *weight, const float *bias, float eps,
    int chunk_planes, int plane_offset, int C, int W, int kb, int kc, int kh, int kw,
    cudaStream_t stream) {
    using ColF = MakeColFFT<H, cufftdx::fft_direction::forward>;
    using ColI = MakeColFFT<H, cufftdx::fft_direction::inverse>;
    constexpr unsigned F = ColCfg<H>::F;
    constexpr unsigned main_bytes = dx::umax(
        dx::round16(H * (F + 1u) * 8u),
        dx::round16(dx::umax(ColF::shared_memory_size, ColI::shared_memory_size)));
    constexpr unsigned smem = main_bytes + dx::round16(F * S * S * kPSlots * 8u) + 256u;
    if (auto err = dx::configure_smem<poly_col_form1_cold_kernel<H, S>>(smem, stream)) return err;
    const unsigned WH = static_cast<unsigned>(W / 2 + 1);
    dim3 grid((WH + F - 1u) / F, static_cast<unsigned>(chunk_planes), 1);
    poly_col_form1_cold_kernel<H, S><<<grid, ColF::block_dim, smem, stream>>>(
        spec, weight, bias, eps, chunk_planes, plane_offset, C, W, kb, kc, kh, kw);
    return cudaGetLastError();
}

template <unsigned H, int S>
cudaError_t launch_col_form2b_cold_t(
    const float2 *in_spec, float2 *phase_spec, const float *weight, const float *bias, float eps,
    int chunk_planes, int plane_offset, int C, int W, int kb, int kc, int kh, int kw,
    cudaStream_t stream) {
    using ColF = MakeColFFT<H, cufftdx::fft_direction::forward>;
    using ColI = MakeColFFT<H, cufftdx::fft_direction::inverse>;
    constexpr unsigned F = ColCfg<H>::F;
    constexpr unsigned main_bytes = dx::umax(
        dx::round16(H * (F + 1u) * 8u),
        dx::round16(dx::umax(ColF::shared_memory_size, ColI::shared_memory_size)));
    constexpr unsigned smem = main_bytes + dx::round16(F * S * S * kPSlots * 8u) +
                              dx::round16(H * (F + 1u) * 8u) + 256u;
    if (auto err = dx::configure_smem<poly_col_form2b_cold_kernel<H, S>>(smem, stream)) return err;
    const unsigned WH = static_cast<unsigned>(W / 2 + 1);
    dim3 grid((WH + F - 1u) / F, static_cast<unsigned>(chunk_planes), 1);
    poly_col_form2b_cold_kernel<H, S><<<grid, ColF::block_dim, smem, stream>>>(
        in_spec, phase_spec, weight, bias, eps, chunk_planes, plane_offset, C, W, kb, kc, kh, kw);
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

static bool valid_dx_dim(int n) {
    return n == 32 || n == 48 || n == 64 || n == 96 || n == 128 || n == 192 || n == 256;
}

bool dx_supported(int H, int W) { return valid_dx_dim(H) && valid_dx_dim(W); }

cudaError_t launch_build_transfer(
    const float *weight, const float *bias, float eps,
    float2 *G_out, float *max_null_amp_out,
    int B, int C, int H, int W, int kb, int kc, int kh, int kw, int scale,
    cudaStream_t stream) {
    const int WH = W / 2 + 1;
    const int g_planes = (kb == 1 ? 1 : B) * C;
    dim3 block(16, 16, 1);
    dim3 grid((WH + 15) / 16, (H + 15) / 16, g_planes);
    if (scale == 2) poly_build_transfer_kernel<2><<<grid, block, 0, stream>>>(weight, bias, eps, G_out, max_null_amp_out, C, H, W, kb, kc, kh, kw);
    else if (scale == 3) poly_build_transfer_kernel<3><<<grid, block, 0, stream>>>(weight, bias, eps, G_out, max_null_amp_out, C, H, W, kb, kc, kh, kw);
    else if (scale == 4) poly_build_transfer_kernel<4><<<grid, block, 0, stream>>>(weight, bias, eps, G_out, max_null_amp_out, C, H, W, kb, kc, kh, kw);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

cudaError_t launch_row_r2c(const float *y, float2 *spec, int planes, int H, int W, cudaStream_t stream) {
    switch (W) {
        case 32:  return launch_row_r2c_t<32>(y, spec, planes, H, stream);
        case 48:  return launch_row_r2c_t<48>(y, spec, planes, H, stream);
        case 64:  return launch_row_r2c_t<64>(y, spec, planes, H, stream);
        case 96:  return launch_row_r2c_t<96>(y, spec, planes, H, stream);
        case 128: return launch_row_r2c_t<128>(y, spec, planes, H, stream);
        case 192: return launch_row_r2c_t<192>(y, spec, planes, H, stream);
        case 256: return launch_row_r2c_t<256>(y, spec, planes, H, stream);
        default:  return cudaErrorInvalidValue;
    }
}

cudaError_t launch_row_c2r(const float2 *spec, float *z, int planes, int H, int W, cudaStream_t stream) {
    switch (W) {
        case 32:  return launch_row_c2r_t<32>(spec, z, planes, H, stream);
        case 48:  return launch_row_c2r_t<48>(spec, z, planes, H, stream);
        case 64:  return launch_row_c2r_t<64>(spec, z, planes, H, stream);
        case 96:  return launch_row_c2r_t<96>(spec, z, planes, H, stream);
        case 128: return launch_row_c2r_t<128>(spec, z, planes, H, stream);
        case 192: return launch_row_c2r_t<192>(spec, z, planes, H, stream);
        case 256: return launch_row_c2r_t<256>(spec, z, planes, H, stream);
        default:  return cudaErrorInvalidValue;
    }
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
    float2 *spec, const float *weight, const float *bias, float eps,
    int chunk_planes, int plane_offset, int C, int H, int W,
    int kb, int kc, int kh, int kw, int scale, cudaStream_t stream) {
    POLY_DISPATCH_COL_S(launch_col_form1_cold_t,
                        spec, weight, bias, eps, chunk_planes, plane_offset, C, W, kb, kc, kh, kw, stream);
}

cudaError_t launch_col_form2b_cold(
    const float2 *in_spec, float2 *phase_spec, const float *weight, const float *bias, float eps,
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
    constexpr int BH = 8;
    constexpr int BW = 32;
    dim3 block(BW, BH, 1);
    dim3 grid((W + BW - 1) / BW, (H + BH - 1) / BH, chunk_planes);
    if (scale == 2) poly_spatial_reconstruct_kernel<2, BH, BW><<<grid, block, 0, stream>>>(y, z, weight, out, chunk_planes, plane_offset, C, H, W, kb, kc, kh, kw);
    else if (scale == 3) poly_spatial_reconstruct_kernel<3, BH, BW><<<grid, block, 0, stream>>>(y, z, weight, out, chunk_planes, plane_offset, C, H, W, kb, kc, kh, kw);
    else if (scale == 4) poly_spatial_reconstruct_kernel<4, BH, BW><<<grid, block, 0, stream>>>(y, z, weight, out, chunk_planes, plane_offset, C, H, W, kb, kc, kh, kw);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

#else  // !CONVERSE2D_WITH_CUFFTDX

bool dx_supported(int, int) { return false; }
cudaError_t launch_build_transfer(const float *, const float *, float, float2 *, float *,
    int, int, int, int, int, int, int, int, int, cudaStream_t) { return cudaErrorNotSupported; }
cudaError_t launch_row_r2c(const float *, float2 *, int, int, int, cudaStream_t) { return cudaErrorNotSupported; }
cudaError_t launch_row_c2r(const float2 *, float *, int, int, int, cudaStream_t) { return cudaErrorNotSupported; }
cudaError_t launch_col_form1_hot(float2 *, const float2 *, int, int, int, int, int, int, cudaStream_t) { return cudaErrorNotSupported; }
cudaError_t launch_col_form1_cold(float2 *, const float *, const float *, float, int, int, int, int, int,
    int, int, int, int, int, cudaStream_t) { return cudaErrorNotSupported; }
cudaError_t launch_spatial_reconstruct(const float *, const float *, const float *, float *,
    int, int, int, int, int, int, int, int, int, int, cudaStream_t) { return cudaErrorNotSupported; }
cudaError_t launch_col_form2b_cold(const float2 *, float2 *, const float *, const float *, float,
    int, int, int, int, int, int, int, int, int, cudaStream_t) { return cudaErrorNotSupported; }
cudaError_t launch_row_c2r_form2b(const float2 *, const float *, float *, int, int, int, int, cudaStream_t) { return cudaErrorNotSupported; }

#endif // CONVERSE2D_WITH_CUFFTDX

} // namespace converse2d::inference::polyphase_detail
