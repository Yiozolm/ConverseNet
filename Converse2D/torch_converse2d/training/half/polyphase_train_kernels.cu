// Native CUDA & cuFFTDx Kernels for Zero-HR-FFT Polyphase Training (s in {2,3,4}, kh,kw <= 7).
// Strict FP32 spatial contract, warp-partitioned spatial backward (dy_skip + dz + t1),
// register-shfl cuFFTDx column backward (zero spills, zero global dZ/dY), and O(WH) precomputed
// twiddle finalization (zero extra irfft2 calls).
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__

#include "polyphase_train.h"

#ifdef CONVERSE2D_WITH_CUFFTDX
#include "../../core/cufftdx_s1.cuh"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace converse2d::half_training::poly_train_detail {
namespace {

using I = int64_t;

__device__ __forceinline__ int nonneg_mod(int x, int m) {
    int r = x % m;
    return r < 0 ? r + m : r;
}

__device__ __forceinline__ float2 two_sum(float a, float b) {
    const float hi = __fadd_rn(a, b);
    const float rb = __fsub_rn(hi, a);
    const float ea = __fsub_rn(a, __fsub_rn(hi, rb));
    const float eb = __fsub_rn(b, rb);
    return make_float2(hi, __fadd_rn(ea, eb));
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

__device__ __forceinline__ float2 df_mul(float2 a, float2 b) {
    const float2 p = two_product(a.x, b.x);
    const float lo = __fmaf_rn(a.x, b.y, __fmaf_rn(a.y, b.x, p.y));
    return two_sum(p.x, lo);
}

__device__ __forceinline__ float2 df_div(float2 a, float2 b) {
    const float q1 = __fdiv_rn(a.x, b.x);
    const float2 rem = pair_sub(a, df_mul(make_float2(q1, 0.0f), b));
    const float q2 = __fdiv_rn(rem.x, b.x);
    return two_sum(q1, q2);
}

__device__ __forceinline__ float2 cmul_f(float2 a, float2 b) {
    return make_float2(
        __fmaf_rn(a.x, b.x, -__fmul_rn(a.y, b.y)),
        __fmaf_rn(a.x, b.y, __fmul_rn(a.y, b.x)));
}

__device__ __forceinline__ float2 cmul_conj_b(float2 a, float2 b) {
    return make_float2(
        __fmaf_rn(a.x, b.x, __fmul_rn(a.y, b.y)),
        __fmaf_rn(a.y, b.x, -__fmul_rn(a.x, b.y)));
}

// Pure-FP32 49-bit df64 twiddle e^{-2*pi*i*k/N} (zero FP64 instructions).
__device__ __forceinline__ float4 unit_twiddle_neg_df64(int k, int N) {
    int km = nonneg_mod(k, N);
    if (km == 0) return make_float4(1.0f, 0.0f, 0.0f, 0.0f);
    bool neg = false;
    if (km > N / 2) {
        km = N - km;
        neg = true;
    }
    const int q = (8 * km + N) / (2 * N);
    const int rem_int = 4 * km - q * N;
    float2 c, s;
    if (rem_int == 0) {
        c = make_float2(1.0f, 0.0f);
        s = make_float2(0.0f, 0.0f);
    } else {
        const float num = static_cast<float>(rem_int);
        const float den = static_cast<float>(N);
        const float u_hi = __fdiv_rn(num, den);
        const float r_f = __fmaf_rn(-u_hi, den, num);
        const float2 u = two_sum(u_hi, __fdiv_rn(r_f, den));
        const float2 x = df_mul(u, make_float2(1.5707963705062866f, -4.371138828673793e-8f));
        const float2 x2 = df_mul(x, x);
        const float x2f = x2.x;
        const float pc_tail = __fmaf_rn(
            x2f, __fmaf_rn(x2f, -1.1470745597729725e-11f, 2.08767569878681e-9f),
            -2.7557319223985893e-7f);
        float2 pc = pair_add(
            make_float2(2.4801587642286904e-5f, -3.406996094272531e-13f),
            df_mul(x2, make_float2(pc_tail, 0.0f)));
        pc = pair_add(make_float2(-1.3888889225199819e-3f, 3.363109443741236e-11f), df_mul(x2, pc));
        pc = pair_add(make_float2(4.16666679084301e-2f, -1.2417634702764654e-9f), df_mul(x2, pc));
        pc = pair_add(make_float2(-0.5f, 0.0f), df_mul(x2, pc));
        c = pair_add(make_float2(1.0f, 0.0f), df_mul(x2, pc));

        const float ps_tail = __fmaf_rn(
            x2f, __fmaf_rn(x2f, -7.647163731819816e-13f, 1.6059043836821613e-10f),
            -2.505210838544172e-8f);
        float2 ps = pair_add(
            make_float2(2.7557318844628753e-6f, 3.793571224014746e-14f),
            df_mul(x2, make_float2(ps_tail, 0.0f)));
        ps = pair_add(make_float2(-1.9841270113829523e-4f, 2.725596874969799e-12f), df_mul(x2, ps));
        ps = pair_add(make_float2(8.333333767950535e-3f, -4.346172032993616e-10f), df_mul(x2, ps));
        ps = pair_add(make_float2(-1.666666716337204e-1f, 4.967053879307994e-9f), df_mul(x2, ps));
        s = df_mul(x, pair_add(make_float2(1.0f, 0.0f), df_mul(x2, ps)));
    }
    float2 re, im;
    if (q == 0) { re = c; im = make_float2(-s.x, -s.y); }
    else if (q == 1) { re = make_float2(-s.x, -s.y); im = make_float2(-c.x, -c.y); }
    else { re = make_float2(-c.x, -c.y); im = s; }
    if (neg) im = make_float2(-im.x, -im.y);
    return make_float4(re.x, re.y, im.x, im.y);
}

__device__ __forceinline__ float2 sigmoid_m9_df64(float b_val) {
    if (isnan(b_val)) return make_float2(b_val, b_val);
    const float2 ns = two_sum(9.0f, -b_val);
    if (ns.x > 88.5f) return make_float2(0.0f, 0.0f);
    if (ns.x < -88.5f) return make_float2(1.0f, 0.0f);
    const float kf = rintf(__fmul_rn(ns.x, 1.4426950408889634f));
    const int k = static_cast<int>(kf);
    const float2 r = pair_sub(
        ns, pair_mul_f(make_float2(0.6931471824645996f, -1.9046542121259336e-9f), kf));
    const float rf = r.x;
    float tail = __fmaf_rn(rf, 2.505210838544172e-8f, 2.7557318844628753e-7f);
    tail = __fmaf_rn(rf, tail, 2.7557318844628753e-6f);
    tail = __fmaf_rn(rf, tail, 2.4801587642286904e-5f);
    tail = __fmaf_rn(rf, tail, 1.9841270113829523e-4f);
    float2 p = pair_add(make_float2(1.3888889225199819e-3f, -3.3631094437103215e-11f),
                        df_mul(r, make_float2(tail, 0.0f)));
    p = pair_add(make_float2(8.333333767950535e-3f, -4.346172032993616e-10f), df_mul(r, p));
    p = pair_add(make_float2(4.16666679084301e-2f, -1.2417634702764654e-9f), df_mul(r, p));
    p = pair_add(make_float2(1.666666716337204e-1f, -4.967053879307994e-9f), df_mul(r, p));
    p = pair_add(make_float2(0.5f, 0.0f), df_mul(r, p));
    p = pair_add(make_float2(1.0f, 0.0f), df_mul(r, p));
    p = pair_add(make_float2(1.0f, 0.0f), df_mul(r, p));
    const float2 ev = make_float2(scalbnf(p.x, k), scalbnf(p.y, k));
    return df_div(make_float2(1.0f, 0.0f), pair_add(make_float2(1.0f, 0.0f), ev));
}

__device__ __forceinline__ float lam_f32_from_bias(float b_val, float eps_hi, float eps_lo) {
    const float2 sig = sigmoid_m9_df64(b_val);
    const float2 lam = pair_add(sig, make_float2(eps_hi, eps_lo));
    return __fadd_rn(lam.x, lam.y);
}

template <int S>
constexpr int kStoredSlots = (S == 2) ? 4 : 3;

template <int S>
__device__ __forceinline__ void build_horizontal_hp_phase_df64(
    float4 *dst_phase, const float *s_k, int w, int W, int kh, int kw, int pid) {
    const int a = pid / S;
    const int b_ph = pid - a * S;
    const int cy = kh / 2;
    const int cx = kw / 2;
    const int i0 = nonneg_mod(cy - a, S);
    const int j0 = nonneg_mod(cx - b_ph, S);

    const float4 tw1 = unit_twiddle_neg_df64(w, W);
    const float4 tw_m1 = make_float4(tw1.x, tw1.y, -tw1.z, -tw1.w);
    const float4 tw_0 = make_float4(1.0f, 0.0f, 0.0f, 0.0f);
    const float2 tw1_r = make_float2(tw1.x, tw1.y);
    const float2 tw1_i = make_float2(tw1.z, tw1.w);
    const float2 tw2_r = pair_sub(df_mul(tw1_r, tw1_r), df_mul(tw1_i, tw1_i));
    const float2 tw1_ri = df_mul(tw1_r, tw1_i);
    const float2 tw2_i = make_float2(tw1_ri.x + tw1_ri.x, tw1_ri.y + tw1_ri.y);
    const float4 tw_2 = make_float4(tw2_r.x, tw2_r.y, tw2_i.x, tw2_i.y);

    float2 p0_r = make_float2(0.0f, 0.0f), p0_i = make_float2(0.0f, 0.0f);
    float2 s02_r = make_float2(0.0f, 0.0f), s02_i = make_float2(0.0f, 0.0f);
    float2 d02_r = make_float2(0.0f, 0.0f), d02_i = make_float2(0.0f, 0.0f);
    float2 p2_r = make_float2(0.0f, 0.0f), p2_i = make_float2(0.0f, 0.0f);

    for (int i = i0; i < kh; i += S) {
        const int u = i - cy;
        const int p = (u + a) / S;
        float2 row_r = make_float2(0.0f, 0.0f);
        float2 row_i = make_float2(0.0f, 0.0f);
        for (int j = j0; j < kw; j += S) {
            const int v = j - cx;
            const int t = (v + b_ph) / S;
            const float wv = s_k[i * kw + j];
            float4 tw;
            if (t == 0) tw = tw_0;
            else if (t == 1) tw = tw1;
            else if (t == -1) tw = tw_m1;
            else if (t == 2) tw = tw_2;
            else tw = unit_twiddle_neg_df64(t * w, W);
            row_r = pair_add(row_r, pair_mul_f(make_float2(tw.x, tw.y), wv));
            row_i = pair_add(row_i, pair_mul_f(make_float2(tw.z, tw.w), wv));
        }
        if (p == 0) {
            p0_r = pair_add(p0_r, row_r); p0_i = pair_add(p0_i, row_i);
        } else if (p == -1) {
            s02_r = pair_add(s02_r, row_r); s02_i = pair_add(s02_i, row_i);
            d02_r = pair_sub(d02_r, row_r); d02_i = pair_sub(d02_i, row_i);
        } else if (p == 1) {
            s02_r = pair_add(s02_r, row_r); s02_i = pair_add(s02_i, row_i);
            d02_r = pair_add(d02_r, row_r); d02_i = pair_add(d02_i, row_i);
        } else if constexpr (S == 2) {
            p2_r = pair_add(p2_r, row_r); p2_i = pair_add(p2_i, row_i);
        }
    }
    dst_phase[0] = make_float4(p0_r.x, p0_r.y, p0_i.x, p0_i.y);
    dst_phase[1] = make_float4(s02_r.x, s02_r.y, s02_i.x, s02_i.y);
    dst_phase[2] = make_float4(d02_r.x, d02_r.y, d02_i.x, d02_i.y);
    if constexpr (S == 2) {
        dst_phase[3] = make_float4(p2_r.x, p2_r.y, p2_i.x, p2_i.y);
    }
}

template <int S>
__device__ __forceinline__ float2 eval_phase_h_f32(
    const float4 *hp_base, float cs, float sn, bool has_p2) {
    const float4 s0 = hp_base[0];
    const float4 s1 = hp_base[1];
    const float4 s2 = hp_base[2];
    float h_re = __fmaf_rn(-s2.z, sn, __fmaf_rn(s1.x, cs, s0.x));
    float h_im = __fmaf_rn( s2.x, sn, __fmaf_rn(s1.z, cs, s0.z));
    if constexpr (S == 2) {
        if (has_p2) {
            const float4 s3 = hp_base[3];
            if (s3.x != 0.0f || s3.z != 0.0f) {
                const float c2 = __fmaf_rn(cs, cs, -__fmul_rn(sn, sn));
                const float s2_tw = __fmul_rn(2.0f, __fmul_rn(cs, sn));
                h_re = __fmaf_rn(s3.x, c2, __fmaf_rn(-s3.z, s2_tw, h_re));
                h_im = __fmaf_rn(s3.x, s2_tw, __fmaf_rn(s3.z, c2, h_im));
            }
        }
    }
    return make_float2(h_re, h_im);
}

template <int S>
__device__ __forceinline__ void eval_phase_h_df64(
    const float4 *hp_base, float2 cs, float2 sn, bool has_p2,
    float2 &h_re, float2 &h_im) {
    const float4 s0 = hp_base[0];
    const float4 s1 = hp_base[1];
    const float4 s2 = hp_base[2];
    h_re = pair_add(make_float2(s0.x, s0.y), df_mul(make_float2(s1.x, s1.y), cs));
    h_re = pair_sub(h_re, df_mul(make_float2(s2.z, s2.w), sn));
    h_im = pair_add(make_float2(s0.z, s0.w), df_mul(make_float2(s1.z, s1.w), cs));
    h_im = pair_add(h_im, df_mul(make_float2(s2.x, s2.y), sn));
    if constexpr (S == 2) {
        if (has_p2) {
            const float4 s3 = hp_base[3];
            if (s3.x != 0.0f || s3.y != 0.0f || s3.z != 0.0f || s3.w != 0.0f) {
                const float2 c2 = pair_sub(df_mul(cs, cs), df_mul(sn, sn));
                const float2 cs_sn = df_mul(cs, sn);
                const float2 s2_tw = make_float2(cs_sn.x + cs_sn.x, cs_sn.y + cs_sn.y);
                const float2 h3r = make_float2(s3.x, s3.y);
                const float2 h3i = make_float2(s3.z, s3.w);
                h_re = pair_add(h_re, pair_sub(df_mul(h3r, c2), df_mul(h3i, s2_tw)));
                h_im = pair_add(h_im, pair_add(df_mul(h3r, s2_tw), df_mul(h3i, c2)));
            }
        }
    }
}

// =============================================================================
// Exact 53-bit double Phase DFT Helpers (Form 2b training + exact lag-DFT)
// =============================================================================
__device__ __forceinline__ double2 unit_twiddle_neg_f64(int k, int N) {
    constexpr double kSqrt3Half = 0.8660254037844386467637231707529362;
    const int km = nonneg_mod(k, N);
    if (km == 0) return make_double2(1.0, 0.0);
    const int64_t km64 = static_cast<int64_t>(km);
    const int64_t n64 = static_cast<int64_t>(N);
    if (2 * km64 == n64) return make_double2(-1.0, 0.0);
    if (4 * km64 == n64) return make_double2(0.0, -1.0);
    if (4 * km64 == 3 * n64) return make_double2(0.0, 1.0);
    if (6 * km64 == n64) return make_double2(0.5, -kSqrt3Half);
    if (3 * km64 == n64) return make_double2(-0.5, -kSqrt3Half);
    if (3 * km64 == 2 * n64) return make_double2(-0.5, kSqrt3Half);
    if (6 * km64 == 5 * n64) return make_double2(0.5, kSqrt3Half);
    double s, c;
    sincospi(-2.0 * static_cast<double>(km) / static_cast<double>(N), &s, &c);
    return make_double2(c, s);
}

template <int S>
__device__ __forceinline__ void build_horizontal_hp_phase_f64(
    double2 *dst_phase, const float *s_k, int w, int W, int kh, int kw, int pid) {
    const int a = pid / S;
    const int b_ph = pid - a * S;
    const int cy = kh / 2;
    const int cx = kw / 2;
    const int i0 = nonneg_mod(cy - a, S);
    const int j0 = nonneg_mod(cx - b_ph, S);

    const double2 tw1 = unit_twiddle_neg_f64(w, W);
    const double2 tw_m1 = make_double2(tw1.x, -tw1.y);
    const double2 tw_0 = make_double2(1.0, 0.0);
    const double2 tw_2 = make_double2(tw1.x * tw1.x - tw1.y * tw1.y, 2.0 * tw1.x * tw1.y);

    double2 p0 = make_double2(0.0, 0.0);
    double2 s02 = make_double2(0.0, 0.0);
    double2 d02 = make_double2(0.0, 0.0);
    double2 p2 = make_double2(0.0, 0.0);

    for (int i = i0; i < kh; i += S) {
        const int u = i - cy;
        const int p = (u + a) / S;
        double rr = 0.0, ri = 0.0;
        for (int j = j0; j < kw; j += S) {
            const int v = j - cx;
            const int t = (v + b_ph) / S;
            const double wv = static_cast<double>(s_k[i * kw + j]);
            double2 tw;
            if (t == 0) tw = tw_0;
            else if (t == 1) tw = tw1;
            else if (t == -1) tw = tw_m1;
            else if (t == 2) tw = tw_2;
            else tw = unit_twiddle_neg_f64(t * w, W);
            rr += tw.x * wv;
            ri += tw.y * wv;
        }
        if (p == 0) {
            p0.x += rr; p0.y += ri;
        } else if (p == -1) {
            s02.x += rr; s02.y += ri;
            d02.x -= rr; d02.y -= ri;
        } else if (p == 1) {
            s02.x += rr; s02.y += ri;
            d02.x += rr; d02.y += ri;
        } else if constexpr (S == 2) {
            p2.x += rr; p2.y += ri;
        }
    }
    dst_phase[0] = p0;
    dst_phase[1] = s02;
    dst_phase[2] = d02;
    if constexpr (S == 2) {
        dst_phase[3] = p2;
    }
}

template <int S>
__device__ __forceinline__ double2 eval_phase_h_f64(
    const double2 *hp_base, double cs, double sn, bool has_p2) {
    const double2 s0 = hp_base[0];
    const double2 s1 = hp_base[1];
    const double2 s2 = hp_base[2];
    double re = s0.x + s1.x * cs - s2.y * sn;
    double im = s0.y + s1.y * cs + s2.x * sn;
    if constexpr (S == 2) {
        if (has_p2) {
            const double2 s3 = hp_base[3];
            if (s3.x != 0.0 || s3.y != 0.0) {
                const double c2 = cs * cs - sn * sn;
                const double s2_tw = 2.0 * cs * sn;
                re += s3.x * c2 - s3.y * s2_tw;
                im += s3.x * s2_tw + s3.y * c2;
            }
        }
    }
    return make_double2(re, im);
}

// =============================================================================
// Kernel A: Build num(h, w) = 1 - sum H_{a,b} and dhat(h, w) = sum |H_{a,b}|^2
//           plus pure-FP32 condition-aware forward/backward error estimator
//           (0 FP64 instructions -> ~2 us on sm_120!)
// =============================================================================
template <int S>
__global__ void poly_train_build_num_den_kernel(
    const float *__restrict__ weight,
    const float *__restrict__ bias,
    float eps_hi, float eps_lo,
    float2 *__restrict__ num_out,
    float *__restrict__ dhat_out,
    float *__restrict__ max_err_est_out,
    float *__restrict__ max_hr_err_out,
    int C, int H, int W, int kb, int kc, int kh, int kw, bool col_major) {

    constexpr int COL_TILE = 8;
    constexpr int ROW_THREADS = 32;
    constexpr int SLOTS = kStoredSlots<S>;
    constexpr int MAX_TH_SMEM = 256;

    __shared__ float s_k[49];
    __shared__ float4 s_hp[COL_TILE][S * S * SLOTS];
    __shared__ float4 s_th[MAX_TH_SMEM];
    __shared__ float s_warp_max[8];
    __shared__ float s_warp_max_hr[8];
    __shared__ float s_min_lam;
    __shared__ float s_l1_k;
    __shared__ float s_l2_k;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * COL_TILE + tx;
    const int nthreads = COL_TILE * ROW_THREADS;

    const int WH = W / 2 + 1;
    const int w0 = static_cast<int>(blockIdx.x) * COL_TILE;
    const int kbc = static_cast<int>(blockIdx.y);
    const int k_numel = kh * kw;

    const float *k_ptr = weight + static_cast<size_t>(kbc) * k_numel;
    for (int e = tid; e < k_numel; e += nthreads) {
        s_k[e] = k_ptr[e];
    }
    const int th_n = (H <= MAX_TH_SMEM) ? H : 0;
    for (int h = tid; h < th_n; h += nthreads) {
        s_th[h] = unit_twiddle_neg_df64(h, H);
    }
    if (tid == 0) {
        float min_lam = 1.0e30f;
        bool bad_bias = !(isfinite(eps_hi) && eps_hi > 0.0f);
        const int c_start = (kc == 1) ? 0 : (kbc % kc);
        const int c_end = (kc == 1) ? C : (c_start + 1);
        for (int c = c_start; c < c_end && !bad_bias; ++c) {
            const float bv = bias[c];
            if (!isfinite(bv)) {
                bad_bias = true;
                break;
            }
            const float lam_c = lam_f32_from_bias(bv, eps_hi, eps_lo);
            if (!(isfinite(lam_c) && lam_c > 0.0f)) {
                bad_bias = true;
                break;
            }
            min_lam = fminf(min_lam, lam_c);
        }
        s_min_lam = bad_bias ? -1.0f : min_lam;
    }
    __syncthreads();

    if (tid == 0) {
        float l1 = 0.0f, l2_sq = 0.0f;
        bool bad_k = false;
        for (int e = 0; e < k_numel; ++e) {
            const float wv = s_k[e];
            if (!isfinite(wv) || fabsf(wv) > 1.0e12f) {
                bad_k = true;
                break;
            }
            l1 = __fadd_rn(l1, fabsf(wv));
            l2_sq = __fmaf_rn(wv, wv, l2_sq);
        }
        s_l1_k = bad_k ? -1.0f : l1;
        s_l2_k = bad_k ? -1.0f : sqrtf(l2_sq);
    }

    const int w_col = w0 + tx;
    const bool col_valid = w_col < WH;
    if (col_valid) {
        for (int pid = ty; pid < S * S; pid += ROW_THREADS) {
            build_horizontal_hp_phase_df64<S>(
                &s_hp[tx][pid * SLOTS], s_k, w_col, W, kh, kw, pid);
        }
    }
    __syncthreads();

    const bool want_est = (max_err_est_out != nullptr) || (max_hr_err_out != nullptr);
    float local_max_est = 0.0f;
    float local_max_hr = 0.0f;
    if (col_valid) {
        const float4 *hp_col = s_hp[tx];
        const bool has_p2 = (S == 2 && kh == 7);
        const float min_lam = s_min_lam;
        const float l1_k = s_l1_k;
        const float rms_w = (want_est && s_l2_k >= 0.0f) ? (s_l2_k / static_cast<float>(S)) : -1.0f;
        constexpr float kInvS2 = 1.0f / static_cast<float>(S * S);
        constexpr float kU32 = 5.9604644775e-8f;
        constexpr float kUdf = 1.7763568394e-15f;
        constexpr float kUdf48 = 3.5527136788e-15f;
        const float eps_lr =
            0.5f * sqrtf(log2f(fmaxf(2.0f, static_cast<float>(H) * static_cast<float>(W)))) * kU32;

        float2 *num_plane = num_out + static_cast<size_t>(kbc) * H * WH;
        float *dhat_plane = dhat_out + static_cast<size_t>(kbc) * H * WH;

        for (int h = ty; h < H; h += ROW_THREADS) {
            const float4 th = (H <= MAX_TH_SMEM) ? s_th[h] : unit_twiddle_neg_df64(h, H);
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
            const float num_re = __fadd_rn(nr.x, nr.y);
            const float num_im = -__fadd_rn(si.x, si.y);
            const float d_hat = fmaxf(__fadd_rn(dh.x, dh.y), 0.0f);
            const size_t out_idx = col_major
                ? (static_cast<size_t>(w_col) * H + h)
                : (static_cast<size_t>(h) * WH + w_col);
            num_plane[out_idx] = make_float2(num_re, num_im);
            dhat_plane[out_idx] = d_hat;

            if (want_est) {
                const float den_r = __fadd_rn(d_hat, min_lam);
                float est_f = 1.0e30f;
                float hr_f = 1.0e30f;
                if (min_lam > 0.0f && l1_k >= 0.0f && den_r > 1.0e-18f &&
                    isfinite(den_r) && isfinite(num_re) && isfinite(num_im)) {
                    const float gr = __fdiv_rn(num_re, den_r);
                    const float gi = __fdiv_rn(num_im, den_r);
                    if (fabsf(gr) < 1.0e16f && fabsf(gi) < 1.0e16f) {
                        const float gz_sq = __fmaf_rn(gr, gr, __fmul_rn(gi, gi));
                        const float gz = sqrtf(gz_sq);
                        const float sr_f = __fsub_rn(1.0f, num_re);
                        const float si_f = -num_im;
                        const float gx_sq = __fmaf_rn(
                            d_hat * kInvS2, gz_sq,
                            __fmaf_rn(2.0f * kInvS2, __fmaf_rn(sr_f, gr, __fmul_rn(si_f, gi)), 1.0f));
                        const float gx = sqrtf(fmaxf(gx_sq, 1.0e-18f));
                        const float inv_gx = __fdiv_rn(1.0f, gx);
                        const float kr = __fmul_rn(__fmul_rn(rms_w, gz), inv_gx);
                        const float ka = __fmul_rn(__fmaf_rn(rms_w, gz, 1.0f), inv_gx);
                        const float delta_dft = __fdiv_rn(__fmul_rn(l1_k, kUdf), __fmul_rn(gx, den_r));
                        const float e_val = __fadd_rn(__fmaf_rn(kr, eps_lr, __fmul_rn(ka, kU32)), delta_dft);
                        if (isfinite(e_val)) est_f = fmaxf(e_val, 0.0f);
                        const float h_val = __fdiv_rn(__fmul_rn(l1_k, kUdf48), __fmul_rn(gx, den_r));
                        if (isfinite(h_val)) hr_f = fmaxf(h_val, 0.0f);
                    }
                }
                local_max_est = fmaxf(local_max_est, est_f);
                local_max_hr = fmaxf(local_max_hr, hr_f);
            }
        }
    }

    if (want_est) {
        // 2-step warp-shuffle + 8-warp reduction (1 barrier instead of 8).
        float v = local_max_est;
        float vh = local_max_hr;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
            vh = fmaxf(vh, __shfl_down_sync(0xffffffffu, vh, off));
        }
        const int lane = tid & 31;
        const int warp = tid >> 5;
        if (lane == 0) {
            s_warp_max[warp] = v;
            s_warp_max_hr[warp] = vh;
        }
        __syncthreads();
        if (warp == 0) {
            float bmax = (lane < 8) ? s_warp_max[lane] : 0.0f;
            float bmax_h = (lane < 8) ? s_warp_max_hr[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                bmax = fmaxf(bmax, __shfl_down_sync(0xffffffffu, bmax, off));
                bmax_h = fmaxf(bmax_h, __shfl_down_sync(0xffffffffu, bmax_h, off));
            }
            if (lane == 0) {
                if (max_err_est_out && bmax > 0.0f)
                    atomicMax(reinterpret_cast<int *>(max_err_est_out), __float_as_int(bmax));
                if (max_hr_err_out && bmax_h > 0.0f)
                    atomicMax(reinterpret_cast<int *>(max_hr_err_out), __float_as_int(bmax_h));
            }
        }
    }
}

// =============================================================================
// Forward general spectral solve: Z = Y * num / (dhat + lam) * inv_hw
// =============================================================================
__global__ void poly_train_fwd_spectral_solve_kernel(
    const float2 *__restrict__ Y,
    const float2 *__restrict__ num,
    const float *__restrict__ dhat,
    const float *__restrict__ bias,
    float eps_hi, float eps_lo,
    float2 *__restrict__ Z_out,
    int B, int C, int H, int W, int kb, int kc) {

    const int WH = W / 2 + 1;
    const I plane_sz = static_cast<I>(H) * WH;
    const I total = static_cast<I>(B) * C * plane_sz;
    const float inv_hw = 1.0f / static_cast<float>(static_cast<I>(H) * W);

    for (I idx = static_cast<I>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<I>(blockDim.x) * gridDim.x) {
        const I bc = idx / plane_sz;
        const I hw_idx = idx - bc * plane_sz;
        const int b_idx = static_cast<int>(bc / C);
        const int c_idx = static_cast<int>(bc - b_idx * C);
        const int kbc = (kb == 1 ? 0 : b_idx) * kc + (kc == 1 ? 0 : c_idx);
        const I k_idx = static_cast<I>(kbc) * plane_sz + hw_idx;

        const float lam = lam_f32_from_bias(__ldg(bias + c_idx), eps_hi, eps_lo);
        const float2 yv = Y[idx];
        const float2 nv = __ldg(num + k_idx);
        const float inv_den = __fdiv_rn(inv_hw, __fadd_rn(__ldg(dhat + k_idx), lam));
        const float2 prod = cmul_f(yv, nv);
        Z_out[idx] = make_float2(__fmul_rn(prod.x, inv_den), __fmul_rn(prod.y, inv_den));
    }
}

// =============================================================================
// Forward Spatial Reconstruction (exact support + coalesced halo + scalar s_w)
// =============================================================================
template <int S, int BH, int BW>
__global__ void poly_train_spatial_reconstruct_kernel(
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
    __shared__ float s_w[S * S][16];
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

    #pragma unroll
    for (int dy = ty; dy < ZH; dy += BH) {
        const int ghh = nonneg_mod(h0 + dy - ZOFF, H);
        const float *z_row = z_plane + static_cast<size_t>(ghh) * W;
        #pragma unroll
        for (int dx_i = tx; dx_i < ZW; dx_i += BW) {
            const int gww = nonneg_mod(w0 + dx_i - ZOFF, W);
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

// =============================================================================
// Kernel C: Fused Spatial Backward (dy_skip + dz + t1 in ONE pass over HR g!)
// =============================================================================
template <int S, int BH, int BW>
__global__ void poly_train_spatial_bwd_kernel(
    const float *__restrict__ g,
    const float *__restrict__ z_chunk,
    const float *__restrict__ weight,
    float *__restrict__ dy_skip,
    float *__restrict__ dz_chunk,
    double *__restrict__ t1_buf,
    int chunk_planes, int plane_offset, int C, int H, int W,
    int kb, int kc, int kh, int kw,
    bool need_y, bool need_k) {

    constexpr int ROWS_PER_THR = (S == 2) ? 4 : 2;
    constexpr int TILE_H = BH * ROWS_PER_THR;
    constexpr int G_TOP = (S == 2) ? 2 : 1;
    constexpr int G_BOT = (S == 4) ? 0 : 1;
    constexpr int G_LEFT = G_TOP;
    constexpr int G_RIGHT = G_BOT;
    constexpr int GH = TILE_H + G_TOP + G_BOT;
    constexpr int GW = BW + G_LEFT + G_RIGHT;
    constexpr int GW_PAD = (GW % 32 == 0) ? (GW + 1) : ((GW % 2 == 0) ? (GW + 1) : GW);

    constexpr int ZOFF = (S == 4) ? 0 : 1;
    constexpr int ZH = (S == 4) ? (TILE_H + 1) : (TILE_H + 3);
    constexpr int ZW = (S == 4) ? (BW + 1) : (BW + 3);

    __shared__ float s_g[S * S][GH][GW_PAD];
    __shared__ float s_z[ZH][ZW];
    __shared__ float s_k[49];
    __shared__ unsigned char s_tap_pid[49];
    __shared__ unsigned char s_tap_gp[49];
    __shared__ unsigned char s_tap_gt[49];
    __shared__ unsigned char s_tap_zp[49];
    __shared__ unsigned char s_tap_zt[49];

    const int local_plane = static_cast<int>(blockIdx.z);
    if (local_plane >= chunk_planes) return;
    const int bc = local_plane + plane_offset;
    const int b_idx = bc / C;
    const int c_idx = bc - b_idx * C;
    const int kbc = (kb == 1 ? 0 : b_idx) * kc + (kc == 1 ? 0 : c_idx);

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * BW + tx;
    const int k_numel = kh * kw;
    const int cy = kh / 2;
    const int cx = kw / 2;

    if (tid < k_numel) {
        const int i = tid / kw;
        const int j = tid - i * kw;
        const int u = i - cy;
        const int v = j - cx;
        const int a = nonneg_mod(-u, S);
        const int b_ph = nonneg_mod(-v, S);
        const int p = (u + a) / S;
        const int t = (v + b_ph) / S;
        s_k[tid] = weight[static_cast<size_t>(kbc) * k_numel + tid];
        s_tap_pid[tid] = static_cast<unsigned char>(a * S + b_ph);
        s_tap_gp[tid] = static_cast<unsigned char>(G_TOP - p);
        s_tap_gt[tid] = static_cast<unsigned char>(G_LEFT - t);
        s_tap_zp[tid] = static_cast<unsigned char>(ZOFF + p);
        s_tap_zt[tid] = static_cast<unsigned char>(ZOFF + t);
    }

    const int h0 = static_cast<int>(blockIdx.y) * TILE_H;
    const int w0 = static_cast<int>(blockIdx.x) * BW;
    const I Hs = static_cast<I>(H) * S;
    const I Ws = static_cast<I>(W) * S;
    const float *g_plane = g + static_cast<size_t>(bc) * Hs * Ws;

    #pragma unroll 1
    for (int gy = ty; gy < GH; gy += BH) {
        const int lr_y = nonneg_mod(h0 + gy - G_TOP, H);
        #pragma unroll
        for (int a = 0; a < S; ++a) {
            const float *g_row = g_plane + static_cast<size_t>(lr_y * S + a) * Ws;
            if constexpr (S == 2) {
                const float2 *g_row2 = reinterpret_cast<const float2 *>(g_row);
                #pragma unroll
                for (int gx = tx; gx < GW; gx += BW) {
                    const int lr_x = nonneg_mod(w0 + gx - G_LEFT, W);
                    const float2 v = __ldg(g_row2 + lr_x);
                    s_g[a * 2 + 0][gy][gx] = v.x;
                    s_g[a * 2 + 1][gy][gx] = v.y;
                }
            } else if constexpr (S == 4) {
                const float4 *g_row4 = reinterpret_cast<const float4 *>(g_row);
                #pragma unroll
                for (int gx = tx; gx < GW; gx += BW) {
                    const int lr_x = nonneg_mod(w0 + gx - G_LEFT, W);
                    const float4 v = __ldg(g_row4 + lr_x);
                    s_g[a * 4 + 0][gy][gx] = v.x;
                    s_g[a * 4 + 1][gy][gx] = v.y;
                    s_g[a * 4 + 2][gy][gx] = v.z;
                    s_g[a * 4 + 3][gy][gx] = v.w;
                }
            } else {
                #pragma unroll
                for (int gx = tx; gx < GW; gx += BW) {
                    const int lr_x = nonneg_mod(w0 + gx - G_LEFT, W);
                    const float *gp = g_row + lr_x * 3;
                    s_g[a * 3 + 0][gy][gx] = __ldg(gp + 0);
                    s_g[a * 3 + 1][gy][gx] = __ldg(gp + 1);
                    s_g[a * 3 + 2][gy][gx] = __ldg(gp + 2);
                }
            }
        }
    }

    if (need_k) {
        const float *z_plane = z_chunk + static_cast<size_t>(local_plane) * H * W;
        #pragma unroll 1
        for (int dy = ty; dy < ZH; dy += BH) {
            const int ghh = nonneg_mod(h0 + dy - ZOFF, H);
            const float *z_row = z_plane + static_cast<size_t>(ghh) * W;
            #pragma unroll
            for (int dx_i = tx; dx_i < ZW; dx_i += BW) {
                const int gww = nonneg_mod(w0 + dx_i - ZOFF, W);
                s_z[dy][dx_i] = __ldg(z_row + gww);
            }
        }
    }
    __syncthreads();

    const int gw = w0 + tx;
    const bool valid_x = gw < W;

    if (need_y && valid_x) {
        #pragma unroll
        for (int ri = 0; ri < ROWS_PER_THR; ++ri) {
            const int row = ty + ri * BH;
            const int gh = h0 + row;
            if (gh < H) {
                float s_val = 0.0f;
                #pragma unroll
                for (int pid = 0; pid < S * S; ++pid) s_val = __fadd_rn(s_val, s_g[pid][row + G_TOP][tx + G_LEFT]);
                dy_skip[static_cast<size_t>(bc) * H * W + static_cast<size_t>(gh) * W + gw] = s_val;
            }
        }
    }
    if (valid_x) {
        float dz_r[ROWS_PER_THR];
        #pragma unroll
        for (int ri = 0; ri < ROWS_PER_THR; ++ri) dz_r[ri] = 0.0f;
        for (int ij = 0; ij < k_numel; ++ij) {
            const float wv = s_k[ij];
            const int pid = s_tap_pid[ij];
            const int gp = s_tap_gp[ij];
            const int gt = s_tap_gt[ij];
            #pragma unroll
            for (int ri = 0; ri < ROWS_PER_THR; ++ri) {
                const int row = ty + ri * BH;
                if (h0 + row < H) dz_r[ri] = __fmaf_rn(wv, s_g[pid][row + gp][tx + gt], dz_r[ri]);
            }
        }
        #pragma unroll
        for (int ri = 0; ri < ROWS_PER_THR; ++ri) {
            const int gh = h0 + ty + ri * BH;
            if (gh < H) dz_chunk[static_cast<size_t>(local_plane) * H * W + static_cast<size_t>(gh) * W + gw] = dz_r[ri];
        }
    }

    if (need_k) {
        const int r_lim = min(TILE_H, H - h0);
        for (int ij = ty; ij < k_numel; ij += BH) {
            const int pid = s_tap_pid[ij];
            const int zp = s_tap_zp[ij];
            const int zt = s_tap_zt[ij];
            float col_acc = 0.0f;
            float col_comp = 0.0f;
            if (valid_x) {
                #pragma unroll 4
                for (int r = 0; r < r_lim; ++r) {
                    const float p = __fmul_rn(s_g[pid][r + G_TOP][tx + G_LEFT], s_z[r + zp][tx + zt]);
                    const float yk = __fsub_rn(p, col_comp);
                    const float tk = __fadd_rn(col_acc, yk);
                    col_comp = __fsub_rn(__fsub_rn(tk, col_acc), yk);
                    col_acc = tk;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                col_acc = __fadd_rn(col_acc, __shfl_down_sync(0xffffffffu, col_acc, off));
                col_comp = __fadd_rn(col_comp, __shfl_down_sync(0xffffffffu, col_comp, off));
            }
            if (tx == 0) {
                atomicAdd(t1_buf + static_cast<size_t>(kbc) * k_numel + ij,
                          static_cast<double>(col_acc) - static_cast<double>(col_comp));
            }
        }
    }
}

// =============================================================================
// Kernel D (General arbitrary H, W): Fused Spectral Backward + Direct Vertical Lag-DFT
// =============================================================================
template <int S>
__global__ void poly_train_spectral_bwd_kernel(
    const float2 *__restrict__ dZ,
    const float2 *__restrict__ Y,
    const float2 *__restrict__ num,
    const float *__restrict__ dhat,
    const float *__restrict__ bias,
    double eps,
    float2 *__restrict__ dY_out,
    double *__restrict__ dlam_buf,
    double2 *__restrict__ np_buf,
    double2 *__restrict__ qdp_buf,
    int B, int C, int H, int W, int kb, int kc,
    bool need_y, bool need_k, bool need_b) {

    constexpr int COL_TILE = 8;
    constexpr int ROW_THREADS = 32;
    constexpr int MAX_TH_SMEM = 256;

    __shared__ float2 s_th[MAX_TH_SMEM];
    __shared__ double s_col_red[COL_TILE][ROW_THREADS];
    __shared__ double s_dlam_c;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * COL_TILE + tx;
    const int nthreads = COL_TILE * ROW_THREADS;

    const int WH = W / 2 + 1;
    const int w_col = static_cast<int>(blockIdx.x) * COL_TILE + tx;
    const int bc = static_cast<int>(blockIdx.y);
    const bool valid = (w_col < WH && bc < B * C);
    const int b_idx = bc / C;
    const int c_idx = bc - b_idx * C;

    const int th_n = (H <= MAX_TH_SMEM) ? H : 0;
    for (int h = tid; h < th_n; h += nthreads) {
        const float4 th = unit_twiddle_neg_df64(h, H);
        s_th[h] = make_float2(th.x, -th.z);
    }
    if (tid == 0) {
        const double bd = static_cast<double>(__ldg(bias + c_idx)) - 9.0;
        s_dlam_c = 1.0 / (1.0 + exp(-bd)) + eps;
    }
    __syncthreads();

    const int kbc = valid ? ((kb == 1 ? 0 : b_idx) * kc + (kc == 1 ? 0 : c_idx)) : 0;
    const I plane_sz = static_cast<I>(H) * WH;
    const double d_lam = s_dlam_c;
    const float lam = static_cast<float>(d_lam);
    const float inv_hw = 1.0f / static_cast<float>(static_cast<I>(H) * W);
    const double mult = (w_col == 0 || ((W & 1) == 0 && w_col == WH - 1)) ? 1.0 : 2.0;

    double dlam_acc = 0.0;
    float2 np0 = make_float2(0.0f, 0.0f), np1 = make_float2(0.0f, 0.0f);
    float2 npm1 = make_float2(0.0f, 0.0f), np2 = make_float2(0.0f, 0.0f);
    float q0 = 0.0f;
    float2 q1 = make_float2(0.0f, 0.0f), q2 = make_float2(0.0f, 0.0f), q3 = make_float2(0.0f, 0.0f);

    if (valid) {
        const float2 *dZ_p = dZ + static_cast<size_t>(bc) * plane_sz + w_col;
        const float2 *Y_p  = Y ? (Y + static_cast<size_t>(bc) * plane_sz + w_col) : nullptr;
        const float2 *num_p = num + static_cast<size_t>(kbc) * plane_sz + w_col;
        const float  *dh_p  = dhat + static_cast<size_t>(kbc) * plane_sz + w_col;
        float2 *dY_p = need_y ? (dY_out + static_cast<size_t>(bc) * plane_sz + w_col) : nullptr;

        for (int h = ty; h < H; h += ROW_THREADS) {
            const size_t off = static_cast<size_t>(h) * WH;
            const float2 dzv = __ldg(dZ_p + off);
            const float2 nv  = __ldg(num_p + off);
            const float dh_f = __ldg(dh_p + off);
            const float den = __fadd_rn(dh_f, lam);
            const float inv_den = __fdiv_rn(1.0f, den);

            if (need_y) {
                const float2 dyv = cmul_conj_b(dzv, nv);
                const float sc = __fmul_rn(inv_den, inv_hw);
                dY_p[off] = make_float2(__fmul_rn(dyv.x, sc), __fmul_rn(dyv.y, sc));
            }
            if (need_k || need_b) {
                const float2 yv = __ldg(Y_p + off);
                const double d_den = static_cast<double>(dh_f) + d_lam;
                const double yn_r = static_cast<double>(yv.x) * static_cast<double>(nv.x) -
                                    static_cast<double>(yv.y) * static_cast<double>(nv.y);
                const double yn_i = static_cast<double>(yv.x) * static_cast<double>(nv.y) +
                                    static_cast<double>(yv.y) * static_cast<double>(nv.x);
                const double q_d = (static_cast<double>(dzv.x) * yn_r + static_cast<double>(dzv.y) * yn_i) / (d_den * d_den);
                if (need_b) dlam_acc += q_d;
                const float q_den = static_cast<float>(q_d);
                if (need_k) {
                    const float2 c_raw = cmul_conj_b(dzv, yv);
                    const float2 cv = make_float2(__fmul_rn(c_raw.x, inv_den), __fmul_rn(c_raw.y, inv_den));
                    const float2 tw = (H <= MAX_TH_SMEM) ? s_th[h] : [&]() {
                        const float4 t4 = unit_twiddle_neg_df64(h, H);
                        return make_float2(t4.x, -t4.z);
                    }();
                    const float cs = tw.x, sn = tw.y;
                    np0.x = __fadd_rn(np0.x, cv.x); np0.y = __fadd_rn(np0.y, cv.y);
                    np1.x = __fmaf_rn(cv.x, cs, __fmaf_rn(-cv.y, sn, np1.x));
                    np1.y = __fmaf_rn(cv.x, sn, __fmaf_rn( cv.y, cs, np1.y));
                    if constexpr (S <= 3) {
                        npm1.x = __fmaf_rn(cv.x, cs, __fmaf_rn( cv.y, sn, npm1.x));
                        npm1.y = __fmaf_rn(-cv.x, sn, __fmaf_rn(cv.y, cs, npm1.y));
                    }
                    q0 = __fadd_rn(q0, q_den);
                    q1.x = __fmaf_rn(q_den, cs, q1.x); q1.y = __fmaf_rn(q_den, sn, q1.y);
                    if constexpr (S <= 3) {
                        const float c2 = __fmaf_rn(cs, cs, -__fmul_rn(sn, sn));
                        const float s2 = __fmul_rn(2.0f, __fmul_rn(cs, sn));
                        q2.x = __fmaf_rn(q_den, c2, q2.x); q2.y = __fmaf_rn(q_den, s2, q2.y);
                        if constexpr (S == 2) {
                            np2.x = __fmaf_rn(cv.x, c2, __fmaf_rn(-cv.y, s2, np2.x));
                            np2.y = __fmaf_rn(cv.x, s2, __fmaf_rn( cv.y, c2, np2.y));
                            const float c3 = __fmaf_rn(c2, cs, -__fmul_rn(s2, sn));
                            const float s3 = __fmaf_rn(c2, sn,  __fmul_rn(s2, cs));
                            q3.x = __fmaf_rn(q_den, c3, q3.x); q3.y = __fmaf_rn(q_den, s3, q3.y);
                        }
                    }
                }
            }
        }
    }

    auto reduce_col = [&](double val) -> double {
        s_col_red[tx][ty] = valid ? val : 0.0;
        __syncthreads();
        double out = 0.0;
        if (ty == 0 && valid) {
            #pragma unroll
            for (int r = 0; r < ROW_THREADS; ++r) out += s_col_red[tx][r];
        }
        __syncthreads();
        return out;
    };

    if (need_b) {
        const double col_q = reduce_col(dlam_acc);
        if (ty == 0 && valid) {
            const double inv_hw_d = 1.0 / (static_cast<double>(H) * static_cast<double>(W));
            atomicAdd(dlam_buf + c_idx, -mult * col_q * inv_hw_d);
        }
    }
    if (need_k) {
        const size_t base = (static_cast<size_t>(kbc) * WH + w_col) * 4;
        auto emit_c = [&](double2 *dst, int slot, float2 v) {
            const double rx = reduce_col(static_cast<double>(v.x));
            const double ry = reduce_col(static_cast<double>(v.y));
            if (ty == 0 && valid) {
                atomicAdd(&dst[base + slot].x, rx);
                atomicAdd(&dst[base + slot].y, ry);
            }
        };
        emit_c(np_buf, 0, np0);
        emit_c(np_buf, 1, np1);
        if constexpr (S <= 3) emit_c(np_buf, 2, npm1);
        if constexpr (S == 2) emit_c(np_buf, 3, np2);

        const double rq0 = reduce_col(static_cast<double>(q0));
        if (ty == 0 && valid) atomicAdd(&qdp_buf[base + 0].x, rq0);
        emit_c(qdp_buf, 1, q1);
        if constexpr (S <= 3) emit_c(qdp_buf, 2, q2);
        if constexpr (S == 2) emit_c(qdp_buf, 3, q3);
    }
}

// =============================================================================
// Kernel E: Finalize dk = t1 + t2 + t3 (256-thread 4-way lag-DFT) and db!
// =============================================================================
template <int S>
__global__ void poly_train_finalize_dk_kernel(
    const float *__restrict__ weight,
    const double *__restrict__ t1_buf,
    const double2 *__restrict__ t1_p_buf,
    const double2 *__restrict__ np_buf,
    const double2 *__restrict__ qdp_buf,
    float *__restrict__ dk_out,
    int H, int W, int kh, int kw) {

    constexpr int DMAX = (S == 4) ? 1 : ((S == 3) ? 2 : 3);
    constexpr int DSPAN = 2 * DMAX + 1;
    constexpr int MAX_W_SMEM = 513;
    constexpr int N_LAGS = 16 + DSPAN * DSPAN;

    __shared__ double2 s_tw_w[MAX_W_SMEM];
    __shared__ double s_lag_red[N_LAGS][4];
    __shared__ double s_num_field[4][4];
    __shared__ double s_rden[DSPAN][DSPAN];
    __shared__ double s_k[49];
    __shared__ int s_pid[49], s_p[49], s_t[49];

    const int tid = threadIdx.x;
    const int kbc = static_cast<int>(blockIdx.x);
    const int WH = W / 2 + 1;
    const double inv_hw = 1.0 / (static_cast<double>(H) * static_cast<double>(W));
    const double2 *np_p = np_buf + static_cast<size_t>(kbc) * WH * 4;
    const double2 *qp_p = qdp_buf + static_cast<size_t>(kbc) * WH * 4;

    const int tw_n = (WH <= MAX_W_SMEM) ? WH : 0;
    for (int w = tid; w < tw_n; w += 256) {
        const double2 tw = unit_twiddle_neg_f64(w, W);
        s_tw_w[w] = make_double2(tw.x, -tw.y);
    }

    const int k_numel = kh * kw;
    const int cy = kh / 2;
    const int cx = kw / 2;
    if (tid < k_numel) {
        const int i = tid / kw;
        const int j = tid - i * kw;
        const int u = i - cy;
        const int v = j - cx;
        const int a = nonneg_mod(-u, S);
        const int b_ph = nonneg_mod(-v, S);
        s_k[tid] = static_cast<double>(weight[static_cast<size_t>(kbc) * k_numel + tid]);
        s_pid[tid] = a * S + b_ph;
        s_p[tid] = (u + a) / S;
        s_t[tid] = (v + b_ph) / S;
    }
    __syncthreads();

    auto lag_tw = [&](int w, int lag) -> double2 {
        if (lag == 0) return make_double2(1.0, 0.0);
        double2 t1;
        if (WH <= MAX_W_SMEM) {
            t1 = s_tw_w[w];
        } else {
            const double2 tw = unit_twiddle_neg_f64(w, W);
            t1 = make_double2(tw.x, -tw.y);
        }
        const int alag = lag < 0 ? -lag : lag;
        double cs, sn;
        if (alag == 1) {
            cs = t1.x; sn = t1.y;
        } else if (alag == 2) {
            cs = t1.x * t1.x - t1.y * t1.y;
            sn = 2.0 * t1.x * t1.y;
        } else {
            const double c2 = t1.x * t1.x - t1.y * t1.y;
            const double s2 = 2.0 * t1.x * t1.y;
            cs = c2 * t1.x - s2 * t1.y;
            sn = c2 * t1.y + s2 * t1.x;
        }
        return make_double2(cs, lag < 0 ? -sn : sn);
    };

    const int lag_id = tid >> 2;
    const int sub = tid & 3;
    auto eval_lag_chunk = [&](int lid, int s_id) -> double {
        double acc = 0.0;
        if (lid < 16) {
            const int ps = lid >> 2;
            const int ts = lid & 3;
            constexpr int kLag[4] = {0, 1, -1, 2};
            const int t_lag = kLag[ts];
            const bool active_lag = (S == 2) || (S == 3 && ps < 3 && ts < 3) || (S == 4 && ps < 2 && ts < 2);
            if (active_lag) {
                for (int w = s_id; w < WH; w += 4) {
                    const double mult = (w == 0 || ((W & 1) == 0 && w == WH - 1)) ? 1.0 : 2.0;
                    const double2 nv = np_p[w * 4 + ps];
                    const double2 tw = lag_tw(w, t_lag);
                    acc += mult * (nv.x * tw.x - nv.y * tw.y);
                }
            }
        } else if (lid < N_LAGS) {
            const int id = lid - 16;
            const int dpi = id / DSPAN;
            const int dti = id - dpi * DSPAN;
            const int dp = dpi - DMAX;
            const int dt = dti - DMAX;
            const int dp_abs = dp < 0 ? -dp : dp;
            const double dp_sign = dp < 0 ? -1.0 : 1.0;
            for (int w = s_id; w < WH; w += 4) {
                const double mult = (w == 0 || ((W & 1) == 0 && w == WH - 1)) ? 1.0 : 2.0;
                const double2 qv = qp_p[w * 4 + dp_abs];
                const double qr = qv.x;
                const double qi = qv.y * dp_sign;
                const double2 tw = lag_tw(w, dt);
                acc += mult * (qr * tw.x - qi * tw.y);
            }
        }
        return acc;
    };

    if (lag_id < N_LAGS) {
        s_lag_red[lag_id][sub] = eval_lag_chunk(lag_id, sub);
    }
    if constexpr (N_LAGS > 64) {
        if (tid < 4) {
            s_lag_red[64][tid] = eval_lag_chunk(64, tid);
        }
    }
    __syncthreads();

    if (tid < N_LAGS) {
        const double sum4 = (s_lag_red[tid][0] + s_lag_red[tid][1] + s_lag_red[tid][2] + s_lag_red[tid][3]) * inv_hw;
        if (tid < 16) {
            s_num_field[tid >> 2][tid & 3] = sum4;
        } else {
            const int id = tid - 16;
            s_rden[id / DSPAN][id % DSPAN] = sum4;
        }
    }
    __syncthreads();

    auto lag_to_slot = [](int lag) -> int {
        if (lag == 0) return 0;
        if (lag == 1) return 1;
        if (lag == -1) return 2;
        return 3;
    };

    if (tid < k_numel) {
        const int pid = s_pid[tid];
        const int p = s_p[tid];
        const int t = s_t[tid];
        double t1 = 0.0;
        if (t1_p_buf != nullptr) {
            constexpr int N_P = (S == 4) ? 2 : ((S == 3) ? 3 : 4);
            const int p_slot = lag_to_slot(p);
            const double2 *t1p_kbc = t1_p_buf + static_cast<size_t>(kbc) * WH * (S * S) * N_P;
            double acc = 0.0;
            for (int w = 0; w < WH; ++w) {
                const double mult = (w == 0 || ((W & 1) == 0 && w == WH - 1)) ? 1.0 : 2.0;
                const double2 v = t1p_kbc[(static_cast<size_t>(w) * (S * S) + pid) * N_P + p_slot];
                const double2 tw = lag_tw(w, t);
                acc += mult * (v.x * tw.x - v.y * tw.y);
            }
            t1 = acc * inv_hw;
        } else {
            t1 = t1_buf[static_cast<size_t>(kbc) * k_numel + tid];
        }
        const double t2 = -s_num_field[lag_to_slot(p)][lag_to_slot(t)];
        double t3 = 0.0;
        for (int j2 = 0; j2 < k_numel; ++j2) {
            if (s_pid[j2] == pid) {
                const int dp = p - s_p[j2];
                const int dt = t - s_t[j2];
                t3 -= 2.0 * s_k[j2] * s_rden[dp + DMAX][dt + DMAX];
            }
        }
        dk_out[static_cast<size_t>(kbc) * k_numel + tid] = static_cast<float>(t1 + t2 + t3);
    }
}

__global__ void poly_train_finalize_db_kernel(
    const float *__restrict__ bias,
    const double *__restrict__ dlam_buf,
    float *__restrict__ db_out,
    int C) {
    const int c = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C) return;
    const double bd = static_cast<double>(bias[c]) - 9.0;
    const double sig = 1.0 / (1.0 + exp(-bd));
    db_out[c] = static_cast<float>(dlam_buf[c] * sig * (1.0 - sig));
}

// =============================================================================
// Form 2b Training Kernels (Unconditionally stable at spectral zeros/near-zeros)
// Pure 53-bit double phase DFT + exact R_ab = conj(H_ab)*N/D + analytical VJP.
// Shared across BOTH compiled cuFFTDx (col_major=true) and general cuFFT (false).
// =============================================================================
template <int S>
__global__ void poly_train_form2b_fwd_spectral_kernel(
    const float2 *__restrict__ Y_spec,
    const float *__restrict__ weight,
    const float *__restrict__ bias,
    double eps,
    float2 *__restrict__ phase_spec_out,
    int chunk_planes, int plane_offset, int C, int H, int W,
    int kb, int kc, int kh, int kw, bool col_major) {

    constexpr int COL_TILE = 8;
    constexpr int ROW_THREADS = 32;
    constexpr int SLOTS = kStoredSlots<S>;
    constexpr int MAX_TH_SMEM = 256;

    __shared__ float s_k[49];
    __shared__ double2 s_hp[COL_TILE][S * S * SLOTS];
    __shared__ double2 s_th[MAX_TH_SMEM];
    __shared__ double s_lam;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * COL_TILE + tx;
    const int nthreads = COL_TILE * ROW_THREADS;

    const int WH = W / 2 + 1;
    const int w0 = static_cast<int>(blockIdx.x) * COL_TILE;
    const int local_plane = static_cast<int>(blockIdx.y);
    if (local_plane >= chunk_planes) return;
    const int global_plane = local_plane + plane_offset;
    const int b_idx = global_plane / C;
    const int c_idx = global_plane - b_idx * C;
    const int kbc = (kb == 1 ? 0 : b_idx) * kc + (kc == 1 ? 0 : c_idx);
    const int k_numel = kh * kw;

    const float *k_ptr = weight + static_cast<size_t>(kbc) * k_numel;
    for (int e = tid; e < k_numel; e += nthreads) {
        s_k[e] = k_ptr[e];
    }
    const int th_n = (H <= MAX_TH_SMEM) ? H : 0;
    for (int h = tid; h < th_n; h += nthreads) {
        s_th[h] = unit_twiddle_neg_f64(h, H);
    }
    if (tid == 0) {
        const double bd = static_cast<double>(__ldg(bias + c_idx)) - 9.0;
        s_lam = 1.0 / (1.0 + exp(-bd)) + eps;
    }
    __syncthreads();

    const int w_col = w0 + tx;
    const bool col_valid = w_col < WH;
    if (col_valid) {
        for (int pid = ty; pid < S * S; pid += ROW_THREADS) {
            build_horizontal_hp_phase_f64<S>(
                &s_hp[tx][pid * SLOTS], s_k, w_col, W, kh, kw, pid);
        }
    }
    __syncthreads();

    if (!col_valid) return;

    const double2 *hp_col = s_hp[tx];
    const bool has_p2 = (S == 2 && kh == 7);
    const double d_lam = s_lam;
    const double inv_hw = 1.0 / (static_cast<double>(H) * static_cast<double>(W));
    const size_t plane_sz = static_cast<size_t>(H) * WH;
    const float2 *Y_plane = Y_spec ? (Y_spec + static_cast<size_t>(local_plane) * plane_sz) : nullptr;
    float2 *P_base = phase_spec_out + static_cast<size_t>(local_plane) * (S * S) * plane_sz;

    for (int h = ty; h < H; h += ROW_THREADS) {
        const double2 th = (H <= MAX_TH_SMEM) ? s_th[h] : unit_twiddle_neg_f64(h, H);
        double sum_re = 0.0, sum_im = 0.0, d_hat = 0.0;
        #pragma unroll 1
        for (int pid = 0; pid < S * S; ++pid) {
            const double2 hv = eval_phase_h_f64<S>(hp_col + pid * SLOTS, th.x, th.y, has_p2);
            sum_re += hv.x;
            sum_im += hv.y;
            d_hat += hv.x * hv.x + hv.y * hv.y;
        }
        const double num_re = 1.0 - sum_re;
        const double num_im = -sum_im;
        const double inv_den_hw = inv_hw / (d_hat + d_lam);
        const size_t freq_idx = col_major
            ? (static_cast<size_t>(w_col) * H + h)
            : (static_cast<size_t>(h) * WH + w_col);
        const float2 yv_f = __ldg(Y_plane + freq_idx);
        const double yr = static_cast<double>(yv_f.x);
        const double yi = static_cast<double>(yv_f.y);

        #pragma unroll 1
        for (int pid = 0; pid < S * S; ++pid) {
            const double2 hv = eval_phase_h_f64<S>(hp_col + pid * SLOTS, th.x, th.y, has_p2);
            // Form R_ab = (conj(H_ab) * N / D) * inv_hw in double BEFORE multiplying by Y.
            const double r_re = (hv.x * num_re + hv.y * num_im) * inv_den_hw;
            const double r_im = (hv.x * num_im - hv.y * num_re) * inv_den_hw;
            const double out_re = r_re * yr - r_im * yi;
            const double out_im = r_re * yi + r_im * yr;
            P_base[static_cast<size_t>(pid) * plane_sz + freq_idx] =
                make_float2(static_cast<float>(out_re), static_cast<float>(out_im));
        }
    }
}

template <int S, int BH, int BW>
__global__ void poly_train_form2b_interleave_add_kernel(
    const float *__restrict__ y,
    const float *__restrict__ phase_sp,
    float *__restrict__ out,
    int chunk_planes, int plane_offset, int H, int W) {

    [[maybe_unused]] __shared__ float s_out[S == 3 ? BH : 1][S == 3 ? (BW * 3) : 1];

    const int local_plane = static_cast<int>(blockIdx.z);
    if (local_plane >= chunk_planes) return;
    const int global_plane = local_plane + plane_offset;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int w0 = static_cast<int>(blockIdx.x) * BW;
    const int gh = static_cast<int>(blockIdx.y) * BH + ty;
    const int gw = w0 + tx;
    const bool valid_px = (gh < H && gw < W);

    const size_t lr_plane = static_cast<size_t>(H) * W;
    const size_t px_off = static_cast<size_t>(gh) * W + gw;
    const float y_cur = valid_px
        ? __ldg(y + static_cast<size_t>(global_plane) * lr_plane + px_off)
        : 0.0f;
    const float *p_base = phase_sp + static_cast<size_t>(local_plane) * (S * S) * lr_plane;
    const size_t Ws = static_cast<size_t>(W) * S;
    const size_t Hs = static_cast<size_t>(H) * S;
    float *out_plane = out + static_cast<size_t>(global_plane) * Hs * Ws;

    if constexpr (S == 2) {
        if (valid_px) {
            #pragma unroll
            for (int a = 0; a < 2; ++a) {
                const float v0 = __fadd_rn(y_cur, __ldg(p_base + static_cast<size_t>(a * 2 + 0) * lr_plane + px_off));
                const float v1 = __fadd_rn(y_cur, __ldg(p_base + static_cast<size_t>(a * 2 + 1) * lr_plane + px_off));
                float2 *dst2 = reinterpret_cast<float2 *>(out_plane + static_cast<size_t>(gh * 2 + a) * Ws);
                dst2[gw] = make_float2(v0, v1);
            }
        }
    } else if constexpr (S == 4) {
        if (valid_px) {
            #pragma unroll
            for (int a = 0; a < 4; ++a) {
                const float v0 = __fadd_rn(y_cur, __ldg(p_base + static_cast<size_t>(a * 4 + 0) * lr_plane + px_off));
                const float v1 = __fadd_rn(y_cur, __ldg(p_base + static_cast<size_t>(a * 4 + 1) * lr_plane + px_off));
                const float v2 = __fadd_rn(y_cur, __ldg(p_base + static_cast<size_t>(a * 4 + 2) * lr_plane + px_off));
                const float v3 = __fadd_rn(y_cur, __ldg(p_base + static_cast<size_t>(a * 4 + 3) * lr_plane + px_off));
                float4 *dst4 = reinterpret_cast<float4 *>(out_plane + static_cast<size_t>(gh * 4 + a) * Ws);
                dst4[gw] = make_float4(v0, v1, v2, v3);
            }
        }
    } else {
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            if (valid_px) {
                s_out[ty][tx * 3 + 0] = __fadd_rn(y_cur, __ldg(p_base + static_cast<size_t>(a * 3 + 0) * lr_plane + px_off));
                s_out[ty][tx * 3 + 1] = __fadd_rn(y_cur, __ldg(p_base + static_cast<size_t>(a * 3 + 1) * lr_plane + px_off));
                s_out[ty][tx * 3 + 2] = __fadd_rn(y_cur, __ldg(p_base + static_cast<size_t>(a * 3 + 2) * lr_plane + px_off));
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

template <int S, int BH, int BW>
__global__ void poly_train_form2b_deinterleave_g_kernel(
    const float *__restrict__ g,
    float *__restrict__ g_phases_out,
    float *__restrict__ dy_skip_out,
    int chunk_planes, int plane_offset, int H, int W, bool need_y) {

    [[maybe_unused]] __shared__ float s_in[S == 3 ? BH : 1][S == 3 ? (BW * 3) : 1];

    const int local_plane = static_cast<int>(blockIdx.z);
    if (local_plane >= chunk_planes) return;
    const int global_plane = local_plane + plane_offset;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int w0 = static_cast<int>(blockIdx.x) * BW;
    const int gh = static_cast<int>(blockIdx.y) * BH + ty;
    const int gw = w0 + tx;
    const bool valid_px = (gh < H && gw < W);

    const size_t lr_plane = static_cast<size_t>(H) * W;
    const size_t px_off = static_cast<size_t>(gh) * W + gw;
    const size_t Ws = static_cast<size_t>(W) * S;
    const size_t Hs = static_cast<size_t>(H) * S;
    const float *g_plane = g + static_cast<size_t>(global_plane) * Hs * Ws;
    float *gp_base = g_phases_out + static_cast<size_t>(local_plane) * (S * S) * lr_plane;

    float skip_acc = 0.0f;
    if constexpr (S == 2) {
        if (valid_px) {
            #pragma unroll
            for (int a = 0; a < 2; ++a) {
                const float2 *src2 = reinterpret_cast<const float2 *>(g_plane + static_cast<size_t>(gh * 2 + a) * Ws);
                const float2 v = __ldg(src2 + gw);
                gp_base[static_cast<size_t>(a * 2 + 0) * lr_plane + px_off] = v.x;
                gp_base[static_cast<size_t>(a * 2 + 1) * lr_plane + px_off] = v.y;
                skip_acc = __fadd_rn(skip_acc, __fadd_rn(v.x, v.y));
            }
        }
    } else if constexpr (S == 4) {
        if (valid_px) {
            #pragma unroll
            for (int a = 0; a < 4; ++a) {
                const float4 *src4 = reinterpret_cast<const float4 *>(g_plane + static_cast<size_t>(gh * 4 + a) * Ws);
                const float4 v = __ldg(src4 + gw);
                gp_base[static_cast<size_t>(a * 4 + 0) * lr_plane + px_off] = v.x;
                gp_base[static_cast<size_t>(a * 4 + 1) * lr_plane + px_off] = v.y;
                gp_base[static_cast<size_t>(a * 4 + 2) * lr_plane + px_off] = v.z;
                gp_base[static_cast<size_t>(a * 4 + 3) * lr_plane + px_off] = v.w;
                skip_acc = __fadd_rn(skip_acc, __fadd_rn(__fadd_rn(v.x, v.y), __fadd_rn(v.z, v.w)));
            }
        }
    } else {
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            if (gh < H) {
                const float *src_row = g_plane + static_cast<size_t>(gh * 3 + a) * Ws + static_cast<size_t>(w0) * 3;
                const int valid_cols = min(BW * 3, static_cast<int>(Ws) - w0 * 3);
                #pragma unroll
                for (int col = tx; col < BW * 3; col += BW) {
                    s_in[ty][col] = (col < valid_cols) ? __ldg(src_row + col) : 0.0f;
                }
            }
            __syncthreads();
            if (valid_px) {
                const float v0 = s_in[ty][tx * 3 + 0];
                const float v1 = s_in[ty][tx * 3 + 1];
                const float v2 = s_in[ty][tx * 3 + 2];
                gp_base[static_cast<size_t>(a * 3 + 0) * lr_plane + px_off] = v0;
                gp_base[static_cast<size_t>(a * 3 + 1) * lr_plane + px_off] = v1;
                gp_base[static_cast<size_t>(a * 3 + 2) * lr_plane + px_off] = v2;
                skip_acc = __fadd_rn(skip_acc, __fadd_rn(__fadd_rn(v0, v1), v2));
            }
            if (a + 1 < 3) __syncthreads();
        }
    }
    if (need_y && valid_px) {
        dy_skip_out[static_cast<size_t>(global_plane) * lr_plane + px_off] = skip_acc;
    }
}

template <int S>
__global__ void poly_train_form2b_bwd_spectral_kernel(
    const float2 *__restrict__ G_spec,
    const float2 *__restrict__ Y_spec,
    const float *__restrict__ weight,
    const float *__restrict__ bias,
    double eps,
    float2 *__restrict__ dY_out,
    double2 *__restrict__ Z_out,
    double *__restrict__ dlam_buf,
    double2 *__restrict__ np_buf,
    double2 *__restrict__ qdp_buf,
    int chunk_planes, int plane_offset, int C, int H, int W,
    int kb, int kc, int kh, int kw,
    bool col_major, bool need_y, bool need_k, bool need_b) {

    constexpr int COL_TILE = 8;
    constexpr int ROW_THREADS = 32;
    constexpr int SLOTS = kStoredSlots<S>;
    constexpr int MAX_TH_SMEM = 256;

    __shared__ float s_k[49];
    __shared__ double2 s_hp[COL_TILE][S * S * SLOTS];
    __shared__ double2 s_th[MAX_TH_SMEM];
    __shared__ double s_col_red[COL_TILE][ROW_THREADS];
    __shared__ double s_dlam;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * COL_TILE + tx;
    const int nthreads = COL_TILE * ROW_THREADS;

    const int WH = W / 2 + 1;
    const int w0 = static_cast<int>(blockIdx.x) * COL_TILE;
    const int w_col = w0 + tx;
    const int local_plane = static_cast<int>(blockIdx.y);
    if (local_plane >= chunk_planes) return;
    const int global_plane = local_plane + plane_offset;
    const int b_idx = global_plane / C;
    const int c_idx = global_plane - b_idx * C;
    const int kbc = (kb == 1 ? 0 : b_idx) * kc + (kc == 1 ? 0 : c_idx);
    const int k_numel = kh * kw;

    const float *k_ptr = weight + static_cast<size_t>(kbc) * k_numel;
    for (int e = tid; e < k_numel; e += nthreads) {
        s_k[e] = k_ptr[e];
    }
    const int th_n = (H <= MAX_TH_SMEM) ? H : 0;
    for (int h = tid; h < th_n; h += nthreads) {
        s_th[h] = unit_twiddle_neg_f64(h, H);
    }
    if (tid == 0) {
        const double bd = static_cast<double>(__ldg(bias + c_idx)) - 9.0;
        s_dlam = 1.0 / (1.0 + exp(-bd)) + eps;
    }
    __syncthreads();

    const bool valid = w_col < WH;
    if (valid) {
        for (int pid = ty; pid < S * S; pid += ROW_THREADS) {
            build_horizontal_hp_phase_f64<S>(
                &s_hp[tx][pid * SLOTS], s_k, w_col, W, kh, kw, pid);
        }
    }
    __syncthreads();

    const double2 *hp_col = s_hp[tx];
    const bool has_p2 = (S == 2 && kh == 7);
    const double d_lam = s_dlam;
    const double inv_hw = 1.0 / (static_cast<double>(H) * static_cast<double>(W));
    const double mult = (w_col == 0 || ((W & 1) == 0 && w_col == WH - 1)) ? 1.0 : 2.0;
    const size_t plane_sz = static_cast<size_t>(H) * WH;

    double dlam_acc = 0.0;
    double2 np0 = make_double2(0.0, 0.0), np1 = make_double2(0.0, 0.0);
    double2 npm1 = make_double2(0.0, 0.0), np2 = make_double2(0.0, 0.0);
    double q0 = 0.0;
    double2 q1 = make_double2(0.0, 0.0), q2 = make_double2(0.0, 0.0), q3 = make_double2(0.0, 0.0);

    if (valid) {
        const float2 *G_base = G_spec + static_cast<size_t>(local_plane) * (S * S) * plane_sz;
        const float2 *Y_plane = Y_spec ? (Y_spec + static_cast<size_t>(local_plane) * plane_sz) : nullptr;
        float2 *dY_plane = need_y ? (dY_out + static_cast<size_t>(local_plane) * plane_sz) : nullptr;
        double2 *Z_plane = need_k ? (Z_out + static_cast<size_t>(local_plane) * plane_sz) : nullptr;

        for (int h = ty; h < H; h += ROW_THREADS) {
            const double2 th = (H <= MAX_TH_SMEM) ? s_th[h] : unit_twiddle_neg_f64(h, H);
            const size_t freq_idx = col_major
                ? (static_cast<size_t>(w_col) * H + h)
                : (static_cast<size_t>(h) * WH + w_col);

            double sum_re = 0.0, sum_im = 0.0, d_hat = 0.0;
            double U_re = 0.0, U_im = 0.0;
            #pragma unroll 1
            for (int pid = 0; pid < S * S; ++pid) {
                const double2 hv = eval_phase_h_f64<S>(hp_col + pid * SLOTS, th.x, th.y, has_p2);
                const float2 gvf = __ldg(G_base + static_cast<size_t>(pid) * plane_sz + freq_idx);
                const double gr = static_cast<double>(gvf.x);
                const double gi = static_cast<double>(gvf.y);
                sum_re += hv.x;
                sum_im += hv.y;
                d_hat += hv.x * hv.x + hv.y * hv.y;
                U_re += hv.x * gr - hv.y * gi;
                U_im += hv.x * gi + hv.y * gr;
            }
            const double num_re = 1.0 - sum_re;
            const double num_im = -sum_im;
            const double den = d_hat + d_lam;
            const double inv_den = 1.0 / den;

            if (need_y) {
                const double sc = inv_den * inv_hw;
                const double dy_re = (U_re * num_re + U_im * num_im) * sc;
                const double dy_im = (U_im * num_re - U_re * num_im) * sc;
                dY_plane[freq_idx] = make_float2(static_cast<float>(dy_re), static_cast<float>(dy_im));
            }
            if (need_k || need_b) {
                const float2 yvf = __ldg(Y_plane + freq_idx);
                const double yr = static_cast<double>(yvf.x);
                const double yi = static_cast<double>(yvf.y);
                const double yn_r = yr * num_re - yi * num_im;
                const double yn_i = yr * num_im + yi * num_re;
                const double q_d = (yn_r * U_re + yn_i * U_im) * (inv_den * inv_den);
                if (need_b) dlam_acc += q_d;
                if (need_k) {
                    Z_plane[freq_idx] = make_double2(yn_r * inv_den, yn_i * inv_den);
                    const double c_re = (U_re * yr + U_im * yi) * inv_den;
                    const double c_im = (U_im * yr - U_re * yi) * inv_den;
                    const double cs = th.x;
                    const double sn = -th.y; // e^{+2*pi*i*h/H}
                    np0.x += c_re; np0.y += c_im;
                    np1.x += c_re * cs - c_im * sn;
                    np1.y += c_re * sn + c_im * cs;
                    if constexpr (S <= 3) {
                        npm1.x += c_re * cs + c_im * sn;
                        npm1.y += -c_re * sn + c_im * cs;
                    }
                    q0 += q_d;
                    q1.x += q_d * cs; q1.y += q_d * sn;
                    if constexpr (S <= 3) {
                        const double c2 = cs * cs - sn * sn;
                        const double s2 = 2.0 * cs * sn;
                        q2.x += q_d * c2; q2.y += q_d * s2;
                        if constexpr (S == 2) {
                            np2.x += c_re * c2 - c_im * s2;
                            np2.y += c_re * s2 + c_im * c2;
                            const double c3 = c2 * cs - s2 * sn;
                            const double s3 = c2 * sn + s2 * cs;
                            q3.x += q_d * c3; q3.y += q_d * s3;
                        }
                    }
                }
            }
        }
    }

    auto reduce_col = [&](double val) -> double {
        s_col_red[tx][ty] = valid ? val : 0.0;
        __syncthreads();
        double out = 0.0;
        if (ty == 0 && valid) {
            #pragma unroll
            for (int r = 0; r < ROW_THREADS; ++r) out += s_col_red[tx][r];
        }
        __syncthreads();
        return out;
    };

    if (need_b) {
        const double col_q = reduce_col(dlam_acc);
        if (ty == 0 && valid) {
            atomicAdd(dlam_buf + c_idx, -mult * col_q * inv_hw);
        }
    }
    if (need_k) {
        const size_t base = (static_cast<size_t>(kbc) * WH + w_col) * 4;
        auto emit_c = [&](double2 *dst, int slot, double2 v) {
            const double rx = reduce_col(v.x);
            const double ry = reduce_col(v.y);
            if (ty == 0 && valid) {
                atomicAdd(&dst[base + slot].x, rx);
                atomicAdd(&dst[base + slot].y, ry);
            }
        };
        emit_c(np_buf, 0, np0);
        emit_c(np_buf, 1, np1);
        if constexpr (S <= 3) emit_c(np_buf, 2, npm1);
        if constexpr (S == 2) emit_c(np_buf, 3, np2);

        const double rq0 = reduce_col(q0);
        if (ty == 0 && valid) atomicAdd(&qdp_buf[base + 0].x, rq0);
        emit_c(qdp_buf, 1, q1);
        if constexpr (S <= 3) emit_c(qdp_buf, 2, q2);
        if constexpr (S == 2) emit_c(qdp_buf, 3, q3);
    }
}

template <int S>
__global__ void poly_train_form2b_bwd_t1_kernel(
    const float2 *__restrict__ G_spec,
    const double2 *__restrict__ Z_buf,
    double2 *__restrict__ t1_p_buf,
    int chunk_planes, int plane_offset, int C, int H, int W,
    int kb, int kc, bool col_major) {

    constexpr int COL_TILE = 8;
    constexpr int ROW_THREADS = 32;
    constexpr int MAX_TH_SMEM = 256;
    constexpr int N_P = (S == 4) ? 2 : ((S == 3) ? 3 : 4);

    __shared__ double2 s_th_pos[MAX_TH_SMEM];
    __shared__ double s_col_red[COL_TILE][ROW_THREADS];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * COL_TILE + tx;
    const int nthreads = COL_TILE * ROW_THREADS;

    const int WH = W / 2 + 1;
    const int w_col = static_cast<int>(blockIdx.x) * COL_TILE + tx;
    const int local_plane = static_cast<int>(blockIdx.y);
    const int pid = static_cast<int>(blockIdx.z);
    if (local_plane >= chunk_planes || pid >= S * S) return;

    const int global_plane = local_plane + plane_offset;
    const int b_idx = global_plane / C;
    const int c_idx = global_plane - b_idx * C;
    const int kbc = (kb == 1 ? 0 : b_idx) * kc + (kc == 1 ? 0 : c_idx);

    const int th_n = (H <= MAX_TH_SMEM) ? H : 0;
    for (int h = tid; h < th_n; h += nthreads) {
        const double2 tw = unit_twiddle_neg_f64(h, H);
        s_th_pos[h] = make_double2(tw.x, -tw.y);
    }
    __syncthreads();

    const bool valid = w_col < WH;
    const size_t plane_sz = static_cast<size_t>(H) * WH;

    double2 tp0 = make_double2(0.0, 0.0), tp1 = make_double2(0.0, 0.0);
    double2 tpm1 = make_double2(0.0, 0.0), tp2 = make_double2(0.0, 0.0);

    if (valid) {
        const float2 *G_plane = G_spec + (static_cast<size_t>(local_plane) * (S * S) + pid) * plane_sz;
        const double2 *Z_plane = Z_buf + static_cast<size_t>(local_plane) * plane_sz;
        for (int h = ty; h < H; h += ROW_THREADS) {
            const size_t freq_idx = col_major
                ? (static_cast<size_t>(w_col) * H + h)
                : (static_cast<size_t>(h) * WH + w_col);
            const double2 zv = Z_plane[freq_idx];
            const float2 gvf = __ldg(G_plane + freq_idx);
            const double gr = static_cast<double>(gvf.x);
            const double gi = static_cast<double>(gvf.y);
            // Z * conj(G_pid)
            const double c_re = zv.x * gr + zv.y * gi;
            const double c_im = zv.y * gr - zv.x * gi;
            const double2 tw = (H <= MAX_TH_SMEM) ? s_th_pos[h] : [&]() {
                const double2 t = unit_twiddle_neg_f64(h, H);
                return make_double2(t.x, -t.y);
            }();
            const double cs = tw.x, sn = tw.y;
            tp0.x += c_re; tp0.y += c_im;
            tp1.x += c_re * cs - c_im * sn;
            tp1.y += c_re * sn + c_im * cs;
            if constexpr (S <= 3) {
                tpm1.x += c_re * cs + c_im * sn;
                tpm1.y += -c_re * sn + c_im * cs;
                if constexpr (S == 2) {
                    const double c2 = cs * cs - sn * sn;
                    const double s2 = 2.0 * cs * sn;
                    tp2.x += c_re * c2 - c_im * s2;
                    tp2.y += c_re * s2 + c_im * c2;
                }
            }
        }
    }

    auto reduce_col = [&](double val) -> double {
        s_col_red[tx][ty] = valid ? val : 0.0;
        __syncthreads();
        double out = 0.0;
        if (ty == 0 && valid) {
            #pragma unroll
            for (int r = 0; r < ROW_THREADS; ++r) out += s_col_red[tx][r];
        }
        __syncthreads();
        return out;
    };

    const size_t base = ((static_cast<size_t>(kbc) * WH + w_col) * (S * S) + pid) * N_P;
    auto emit_tp = [&](int slot, double2 v) {
        const double rx = reduce_col(v.x);
        const double ry = reduce_col(v.y);
        if (ty == 0 && valid) {
            atomicAdd(&t1_p_buf[base + slot].x, rx);
            atomicAdd(&t1_p_buf[base + slot].y, ry);
        }
    };
    emit_tp(0, tp0);
    emit_tp(1, tp1);
    if constexpr (S <= 3) emit_tp(2, tpm1);
    if constexpr (S == 2) emit_tp(3, tp2);
}

// =============================================================================
// Compiled LR cuFFTDx Kernels (0 register spills across sm_75/80/89/90/120!)
// =============================================================================
#ifdef CONVERSE2D_WITH_CUFFTDX

namespace dx = converse2d::dx;
constexpr unsigned ARCH = CONVERSE2D_DX_ARCH;

template <unsigned N> struct RowCfg;
template <> struct RowCfg<32>  { static constexpr unsigned EPT = 4,  F = 16; };
template <> struct RowCfg<48>  { static constexpr unsigned EPT = 0,  F = 16; };
template <> struct RowCfg<64>  { static constexpr unsigned EPT = 4,  F = 16; };
template <> struct RowCfg<96>  { static constexpr unsigned EPT = 6,  F = 8;  };
template <> struct RowCfg<128> { static constexpr unsigned EPT = 8,  F = 8;  };
template <> struct RowCfg<192> { static constexpr unsigned EPT = 12, F = 4;  };
template <> struct RowCfg<256> { static constexpr unsigned EPT = 8,  F = 4;  };

template <unsigned N>
constexpr bool kRowFolded = (N & (N - 1u)) == 0u;

template <unsigned N> struct ColCfg;
template <> struct ColCfg<32>  { static constexpr unsigned EPT = 4,  F = 16; };
template <> struct ColCfg<48>  { static constexpr unsigned EPT = 6,  F = 8;  };
template <> struct ColCfg<64>  { static constexpr unsigned EPT = 8,  F = 8;  };
template <> struct ColCfg<96>  { static constexpr unsigned EPT = 6,  F = 8;  };
template <> struct ColCfg<128> { static constexpr unsigned EPT = 8,  F = 8;  };
template <> struct ColCfg<192> { static constexpr unsigned EPT = 12, F = 4;  };
template <> struct ColCfg<256> { static constexpr unsigned EPT = 8,  F = 4;  };

template <unsigned N, cufftdx::fft_type Type>
struct MakeRowFFT {
    static constexpr unsigned EPT = RowCfg<N>::EPT;
    static constexpr unsigned F = RowCfg<N>::F;
    using RealOpt = std::conditional_t<
        kRowFolded<N>,
        cufftdx::RealFFTOptions<cufftdx::complex_layout::natural, cufftdx::real_mode::folded>,
        cufftdx::RealFFTOptions<cufftdx::complex_layout::natural, cufftdx::real_mode::normal>>;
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
__global__ void train_row_r2c_kernel(const float *__restrict__ in, float2 *__restrict__ spec, int total_rows) {
    using FFT = typename MakeRowFFT<W, cufftdx::fft_type::r2c>::type;
    using C = typename FFT::value_type;
    constexpr unsigned TY = FFT::block_dim.y;
    constexpr unsigned WH = W / 2u + 1u;
    extern __shared__ __align__(16) unsigned char smem[];
    const unsigned tx = threadIdx.x, ty = threadIdx.y;
    const int row = static_cast<int>(blockIdx.x * TY + ty);
    const bool valid = row < total_rows;
    C reg[FFT::storage_size];
    if constexpr (kRowFolded<W>) {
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
__global__ void train_row_c2r_kernel(
    const float2 *__restrict__ spec,
    float *__restrict__ out, int total_rows) {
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
        if constexpr (kRowFolded<W>) {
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

template <unsigned H>
__global__ void train_col_fwd_kernel(
    float2 *__restrict__ spec,
    float2 *__restrict__ Y_spec_out,
    const float2 *__restrict__ num,
    const float *__restrict__ dhat,
    const float *__restrict__ bias,
    float eps_hi, float eps_lo,
    int chunk_planes, int plane_offset, int C, int W, int kb, int kc) {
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
    const int kbc = (kb == 1 ? 0 : b_idx) * kc + (kc == 1 ? 0 : c_idx);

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
        const float lam = lam_f32_from_bias(__ldg(bias + c_idx), eps_hi, eps_lo);
        const float inv_hw = 1.0f / static_cast<float>(static_cast<I>(H) * W);
        // Column-major [chunk_planes, WH, H] layout -> 100% coalesced stride-1 accesses across tx (h).
        float2 *yp = Y_spec_out
            ? (Y_spec_out + (static_cast<size_t>(local_plane) * WH + w_col) * H)
            : nullptr;
        const float2 *np = num + (static_cast<size_t>(kbc) * WH + w_col) * H;
        const float *dp = dhat + (static_cast<size_t>(kbc) * WH + w_col) * H;
        #pragma unroll
        for (unsigned i = 0; i < EPT; ++i) {
            const unsigned h = tx + i * TX;
            const float2 yv = make_float2(reg[i].x, reg[i].y);
            if (yp) yp[h] = yv;
            const float2 nv = __ldg(np + h);
            const float inv_den = __fdiv_rn(inv_hw, __fadd_rn(__ldg(dp + h), lam));
            const float2 prod = cmul_f(yv, nv);
            reg[i] = Ctype{__fmul_rn(prod.x, inv_den), __fmul_rn(prod.y, inv_den)};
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

template <unsigned H, int S>
__global__ void train_col_bwd_kernel(
    float2 *__restrict__ spec,
    const float2 *__restrict__ Y_spec,
    const float2 *__restrict__ num,
    const float *__restrict__ dhat,
    const float *__restrict__ bias,
    double eps,
    double *__restrict__ dlam_buf,
    double2 *__restrict__ np_buf,
    double2 *__restrict__ qdp_buf,
    int chunk_planes, int plane_offset, int C, int W, int kb, int kc,
    bool need_y, bool need_k, bool need_b) {

    using ColF = MakeColFFT<H, cufftdx::fft_direction::forward>;
    using ColI = MakeColFFT<H, cufftdx::fft_direction::inverse>;
    using Ctype = typename ColF::value_type;
    constexpr unsigned TX = ColF::stride;
    constexpr unsigned F = ColCfg<H>::F;
    constexpr unsigned EPT = ColF::elements_per_thread;
    constexpr unsigned PADF = F + 1u;
    static_assert(TX <= 32u && (TX & (TX - 1u)) == 0u, "TX must be power-of-2 <= 32 for warp shfl");

    extern __shared__ __align__(16) unsigned char smem[];
    float2 *tile = reinterpret_cast<float2 *>(smem);
    __shared__ float2 s_th[H];
    __shared__ double s_dlam;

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

    if (need_k) {
        for (unsigned h = tid; h < H; h += nthreads) {
            const float4 th = unit_twiddle_neg_df64(static_cast<int>(h), static_cast<int>(H));
            s_th[h] = make_float2(th.x, -th.z);
        }
    }
    if (tid == 0) {
        const double bd = static_cast<double>(__ldg(bias + c_idx)) - 9.0;
        s_dlam = 1.0 / (1.0 + exp(-bd)) + eps;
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
        #pragma unroll
        for (unsigned i = 0; i < EPT; ++i) {
            tile[(tx + i * TX) * PADF + f_lane] = make_float2(reg[i].x, reg[i].y);
        }
    }
    __syncthreads();

    const double d_lam = s_dlam;
    const float lam = static_cast<float>(d_lam);
    const float inv_hw = 1.0f / static_cast<float>(static_cast<I>(H) * W);
    // Column-major [chunk_planes, WH, H] layout -> 100% coalesced stride-1 loads across tx (h).
    const float2 *yp = Y_spec
        ? (Y_spec + (static_cast<size_t>(local_plane) * WH + w_col) * H)
        : nullptr;
    const float2 *np = num + (static_cast<size_t>(kbc) * WH + w_col) * H;
    const float *dp = dhat + (static_cast<size_t>(kbc) * WH + w_col) * H;

    if (need_k || need_b) {
        auto shfl_sum_f = [&](float v) -> float {
            #pragma unroll
            for (unsigned off = TX >> 1; off > 0; off >>= 1) {
                v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, off));
            }
            return v;
        };

        if (need_b || need_k) {
            double dlam_acc = 0.0;
            float q0 = 0.0f;
            float2 q1 = make_float2(0.0f, 0.0f), q2 = make_float2(0.0f, 0.0f), q3 = make_float2(0.0f, 0.0f);
            if (active) {
                #pragma unroll 1
                for (unsigned i = 0; i < EPT; ++i) {
                    const int h = static_cast<int>(tx + i * TX);
                    const float2 dzv = tile[h * PADF + f_lane];
                    const float2 nv = __ldg(np + h);
                    const float2 yv = __ldg(yp + h);
                    const float dh_f = __ldg(dp + h);
                    const double d_den = static_cast<double>(dh_f) + d_lam;
                    const double yn_r = static_cast<double>(yv.x) * static_cast<double>(nv.x) -
                                        static_cast<double>(yv.y) * static_cast<double>(nv.y);
                    const double yn_i = static_cast<double>(yv.x) * static_cast<double>(nv.y) +
                                        static_cast<double>(yv.y) * static_cast<double>(nv.x);
                    const double q_d = (static_cast<double>(dzv.x) * yn_r + static_cast<double>(dzv.y) * yn_i) / (d_den * d_den);
                    if (need_b) dlam_acc += q_d;
                    const float q_den = static_cast<float>(q_d);
                    if (need_k) {
                        const float2 tw = s_th[h];
                        q0 = __fadd_rn(q0, q_den);
                        q1.x = __fmaf_rn(q_den, tw.x, q1.x);
                        q1.y = __fmaf_rn(q_den, tw.y, q1.y);
                        if constexpr (S <= 3) {
                            const float c2 = __fmaf_rn(tw.x, tw.x, -__fmul_rn(tw.y, tw.y));
                            const float s2 = __fmul_rn(2.0f, __fmul_rn(tw.x, tw.y));
                            q2.x = __fmaf_rn(q_den, c2, q2.x);
                            q2.y = __fmaf_rn(q_den, s2, q2.y);
                            if constexpr (S == 2) {
                                const float c3 = __fmaf_rn(c2, tw.x, -__fmul_rn(s2, tw.y));
                                const float s3 = __fmaf_rn(c2, tw.y,  __fmul_rn(s2, tw.x));
                                q3.x = __fmaf_rn(q_den, c3, q3.x);
                                q3.y = __fmaf_rn(q_den, s3, q3.y);
                            }
                        }
                    }
                }
            }
            if (need_b) {
                double col_q = active ? dlam_acc : 0.0;
                #pragma unroll
                for (unsigned off = TX >> 1; off > 0; off >>= 1) {
                    col_q += __shfl_down_sync(0xffffffffu, col_q, off);
                }
                if (tx == 0 && active) {
                    const double mult = (w_col == 0 || ((W & 1) == 0 && w_col == WH - 1)) ? 1.0 : 2.0;
                    const double inv_hw_d = 1.0 / (static_cast<double>(H) * static_cast<double>(W));
                    atomicAdd(dlam_buf + c_idx, -mult * col_q * inv_hw_d);
                }
            }
            if (need_k) {
                const size_t base = (static_cast<size_t>(kbc) * WH + w_col) * 4;
                const float rq0 = shfl_sum_f(active ? q0 : 0.0f);
                if (tx == 0 && active) atomicAdd(&qdp_buf[base + 0].x, static_cast<double>(rq0));
                auto emit_q = [&](int slot, float2 v) {
                    const float rx = shfl_sum_f(active ? v.x : 0.0f);
                    const float ry = shfl_sum_f(active ? v.y : 0.0f);
                    if (tx == 0 && active) {
                        atomicAdd(&qdp_buf[base + slot].x, static_cast<double>(rx));
                        atomicAdd(&qdp_buf[base + slot].y, static_cast<double>(ry));
                    }
                };
                emit_q(1, q1);
                if constexpr (S <= 3) emit_q(2, q2);
                if constexpr (S == 2) emit_q(3, q3);
            }
        }

        if (need_k) {
            float2 np0 = make_float2(0.0f, 0.0f), np1 = make_float2(0.0f, 0.0f);
            float2 npm1 = make_float2(0.0f, 0.0f), np2 = make_float2(0.0f, 0.0f);
            if (active) {
                #pragma unroll 1
                for (unsigned i = 0; i < EPT; ++i) {
                    const int h = static_cast<int>(tx + i * TX);
                    const float2 dzv = tile[h * PADF + f_lane];
                    const float2 yv = __ldg(yp + h);
                    const float inv_den = __fdiv_rn(1.0f, __fadd_rn(__ldg(dp + h), lam));
                    const float2 c_raw = cmul_conj_b(dzv, yv);
                    const float2 cv = make_float2(__fmul_rn(c_raw.x, inv_den), __fmul_rn(c_raw.y, inv_den));
                    const float2 tw = s_th[h];
                    np0.x = __fadd_rn(np0.x, cv.x); np0.y = __fadd_rn(np0.y, cv.y);
                    np1.x = __fmaf_rn(cv.x, tw.x, __fmaf_rn(-cv.y, tw.y, np1.x));
                    np1.y = __fmaf_rn(cv.x, tw.y, __fmaf_rn( cv.y, tw.x, np1.y));
                    if constexpr (S <= 3) {
                        npm1.x = __fmaf_rn(cv.x, tw.x, __fmaf_rn( cv.y, tw.y, npm1.x));
                        npm1.y = __fmaf_rn(-cv.x, tw.y, __fmaf_rn(cv.y, tw.x, npm1.y));
                        if constexpr (S == 2) {
                            const float c2 = __fmaf_rn(tw.x, tw.x, -__fmul_rn(tw.y, tw.y));
                            const float s2 = __fmul_rn(2.0f, __fmul_rn(tw.x, tw.y));
                            np2.x = __fmaf_rn(cv.x, c2, __fmaf_rn(-cv.y, s2, np2.x));
                            np2.y = __fmaf_rn(cv.x, s2, __fmaf_rn( cv.y, c2, np2.y));
                        }
                    }
                }
            }
            const size_t base = (static_cast<size_t>(kbc) * WH + w_col) * 4;
            auto emit_n = [&](int slot, float2 v) {
                const float rx = shfl_sum_f(active ? v.x : 0.0f);
                const float ry = shfl_sum_f(active ? v.y : 0.0f);
                if (tx == 0 && active) {
                    atomicAdd(&np_buf[base + slot].x, static_cast<double>(rx));
                    atomicAdd(&np_buf[base + slot].y, static_cast<double>(ry));
                }
            };
            emit_n(0, np0);
            emit_n(1, np1);
            if constexpr (S <= 3) emit_n(2, npm1);
            if constexpr (S == 2) emit_n(3, np2);
        }
    }

    if (need_y) {
        if (active) {
            #pragma unroll
            for (unsigned i = 0; i < EPT; ++i) {
                const int h = static_cast<int>(tx + i * TX);
                const float2 dzv = tile[h * PADF + f_lane];
                const float2 nv = __ldg(np + h);
                const float sc = __fdiv_rn(inv_hw, __fadd_rn(__ldg(dp + h), lam));
                const float2 dyv = cmul_conj_b(dzv, nv);
                reg[i] = Ctype{__fmul_rn(dyv.x, sc), __fmul_rn(dyv.y, sc)};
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
}

template <unsigned W>
cudaError_t launch_row_r2c_t(const float *in, float2 *spec, int planes, int H, cudaStream_t stream) {
    using FFT = typename MakeRowFFT<W, cufftdx::fft_type::r2c>::type;
    const int total_rows = planes * H;
    const unsigned blocks = (static_cast<unsigned>(total_rows) + FFT::block_dim.y - 1u) / FFT::block_dim.y;
    const unsigned smem = dx::round16(FFT::shared_memory_size);
    if (auto err = dx::configure_smem<train_row_r2c_kernel<W>>(smem, stream)) return err;
    train_row_r2c_kernel<W><<<blocks, FFT::block_dim, smem, stream>>>(in, spec, total_rows);
    return cudaGetLastError();
}

template <unsigned W, bool ADD_INPLACE>
cudaError_t launch_row_c2r_t(const float2 *spec, float *out, int planes, int H, cudaStream_t stream) {
    using FFT = typename MakeRowFFT<W, cufftdx::fft_type::c2r>::type;
    const int total_rows = planes * H;
    const unsigned blocks = (static_cast<unsigned>(total_rows) + FFT::block_dim.y - 1u) / FFT::block_dim.y;
    const unsigned smem = dx::round16(FFT::shared_memory_size);
    if (auto err = dx::configure_smem<train_row_c2r_kernel<W, ADD_INPLACE>>(smem, stream)) return err;
    train_row_c2r_kernel<W, ADD_INPLACE><<<blocks, FFT::block_dim, smem, stream>>>(spec, out, total_rows);
    return cudaGetLastError();
}

template <unsigned H>
cudaError_t launch_col_fwd_t(
    float2 *spec, float2 *Y_spec_out, const float2 *num, const float *dhat,
    const float *bias, double eps,
    int chunk_planes, int plane_offset, int C, int W, int kb, int kc, cudaStream_t stream) {
    using ColF = MakeColFFT<H, cufftdx::fft_direction::forward>;
    using ColI = MakeColFFT<H, cufftdx::fft_direction::inverse>;
    constexpr unsigned F = ColCfg<H>::F;
    constexpr unsigned smem = dx::umax(
        dx::round16(H * (F + 1u) * 8u),
        dx::round16(dx::umax(ColF::shared_memory_size, ColI::shared_memory_size)));
    if (auto err = dx::configure_smem<train_col_fwd_kernel<H>>(smem, stream)) return err;
    const float eps_hi = static_cast<float>(eps);
    const float eps_lo = static_cast<float>(eps - static_cast<double>(eps_hi));
    const unsigned WH = static_cast<unsigned>(W / 2 + 1);
    dim3 grid((WH + F - 1u) / F, static_cast<unsigned>(chunk_planes), 1);
    train_col_fwd_kernel<H><<<grid, ColF::block_dim, smem, stream>>>(
        spec, Y_spec_out, num, dhat, bias, eps_hi, eps_lo,
        chunk_planes, plane_offset, C, W, kb, kc);
    return cudaGetLastError();
}

template <unsigned H, int S>
cudaError_t launch_col_bwd_t(
    float2 *spec, const float2 *Y_spec, const float2 *num, const float *dhat,
    const float *bias, double eps,
    double *dlam_buf, double2 *np_buf, double2 *qdp_buf,
    int chunk_planes, int plane_offset, int C, int W, int kb, int kc,
    bool need_y, bool need_k, bool need_b, cudaStream_t stream) {
    using ColF = MakeColFFT<H, cufftdx::fft_direction::forward>;
    using ColI = MakeColFFT<H, cufftdx::fft_direction::inverse>;
    constexpr unsigned F = ColCfg<H>::F;
    constexpr unsigned smem = dx::umax(
        dx::round16(H * (F + 1u) * 8u),
        dx::round16(dx::umax(ColF::shared_memory_size, ColI::shared_memory_size)));
    if (auto err = dx::configure_smem<train_col_bwd_kernel<H, S>>(smem, stream)) return err;
    const unsigned WH = static_cast<unsigned>(W / 2 + 1);
    dim3 grid((WH + F - 1u) / F, static_cast<unsigned>(chunk_planes), 1);
    train_col_bwd_kernel<H, S><<<grid, ColF::block_dim, smem, stream>>>(
        spec, Y_spec, num, dhat, bias, eps,
        dlam_buf, np_buf, qdp_buf, chunk_planes, plane_offset, C, W, kb, kc,
        need_y, need_k, need_b);
    return cudaGetLastError();
}

// Pure cuFFTDx batched column forward/inverse kernels for Form 2b (zero spills, 1 transpose).
template <unsigned H>
__global__ void train_col_fft_fwd_kernel(
    const float2 *__restrict__ in_row_major,
    float2 *__restrict__ out_col_major,
    int n_planes, int W) {
    using ColF = MakeColFFT<H, cufftdx::fft_direction::forward>;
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
    const int plane = static_cast<int>(blockIdx.y);
    if (plane >= n_planes) return;

    const float2 *sp = in_row_major + static_cast<size_t>(plane) * H * WH;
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

    if (active) {
        float2 *dst = out_col_major + (static_cast<size_t>(plane) * WH + w_col) * H;
        #pragma unroll
        for (unsigned i = 0; i < EPT; ++i) {
            dst[tx + i * TX] = make_float2(reg[i].x, reg[i].y);
        }
    }
}

template <unsigned H>
__global__ void train_col_fft_inv_kernel(
    const float2 *__restrict__ in_col_major,
    float2 *__restrict__ out_row_major,
    int n_planes, int W) {
    using ColI = MakeColFFT<H, cufftdx::fft_direction::inverse>;
    using Ctype = typename ColI::value_type;
    constexpr unsigned TX = ColI::stride;
    constexpr unsigned F = ColCfg<H>::F;
    constexpr unsigned EPT = ColI::elements_per_thread;
    constexpr unsigned PADF = F + 1u;

    extern __shared__ __align__(16) unsigned char smem[];
    float2 *tile = reinterpret_cast<float2 *>(smem);

    const unsigned tid = dx::column_tid<ColI>();
    const unsigned tx = tid % TX;
    const unsigned f_lane = tid / TX;
    const unsigned nthreads = TX * F;

    const int WH = W / 2 + 1;
    const int w0 = static_cast<int>(blockIdx.x * F);
    const int plane = static_cast<int>(blockIdx.y);
    if (plane >= n_planes) return;

    const int w_col = w0 + static_cast<int>(f_lane);
    const bool active = w_col < WH;
    Ctype reg[ColI::storage_size];
    if (active) {
        const float2 *src = in_col_major + (static_cast<size_t>(plane) * WH + w_col) * H;
        #pragma unroll
        for (unsigned i = 0; i < EPT; ++i) {
            const float2 v = src[tx + i * TX];
            reg[i] = Ctype{v.x, v.y};
        }
    } else {
        #pragma unroll
        for (unsigned i = 0; i < EPT; ++i) reg[i] = Ctype{0.0f, 0.0f};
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

    float2 *dp = out_row_major + static_cast<size_t>(plane) * H * WH;
    for (unsigned e = tid; e < H * F; e += nthreads) {
        const unsigned h = e / F;
        const unsigned f = e - h * F;
        const int w = w0 + static_cast<int>(f);
        if (w < WH) dp[static_cast<size_t>(h) * WH + w] = tile[h * PADF + f];
    }
}

template <unsigned H>
cudaError_t launch_col_fft_fwd_t(
    const float2 *in_row_major, float2 *out_col_major,
    int n_planes, int W, cudaStream_t stream) {
    using ColF = MakeColFFT<H, cufftdx::fft_direction::forward>;
    constexpr unsigned F = ColCfg<H>::F;
    constexpr unsigned smem = dx::umax(
        dx::round16(H * (F + 1u) * 8u), dx::round16(ColF::shared_memory_size));
    if (auto err = dx::configure_smem<train_col_fft_fwd_kernel<H>>(smem, stream)) return err;
    const unsigned WH = static_cast<unsigned>(W / 2 + 1);
    dim3 grid((WH + F - 1u) / F, static_cast<unsigned>(n_planes), 1);
    train_col_fft_fwd_kernel<H><<<grid, ColF::block_dim, smem, stream>>>(
        in_row_major, out_col_major, n_planes, W);
    return cudaGetLastError();
}

template <unsigned H>
cudaError_t launch_col_fft_inv_t(
    const float2 *in_col_major, float2 *out_row_major,
    int n_planes, int W, cudaStream_t stream) {
    using ColI = MakeColFFT<H, cufftdx::fft_direction::inverse>;
    constexpr unsigned F = ColCfg<H>::F;
    constexpr unsigned smem = dx::umax(
        dx::round16(H * (F + 1u) * 8u), dx::round16(ColI::shared_memory_size));
    if (auto err = dx::configure_smem<train_col_fft_inv_kernel<H>>(smem, stream)) return err;
    const unsigned WH = static_cast<unsigned>(W / 2 + 1);
    dim3 grid((WH + F - 1u) / F, static_cast<unsigned>(n_planes), 1);
    train_col_fft_inv_kernel<H><<<grid, ColI::block_dim, smem, stream>>>(
        in_col_major, out_row_major, n_planes, W);
    return cudaGetLastError();
}

#endif // CONVERSE2D_WITH_CUFFTDX

} // namespace

cudaError_t launch_build_num_den(
    const float *weight, const float *bias, double eps,
    float2 *num_out, float *dhat_out, float *max_err_est_out,
    int C, int H, int W, int kb, int kc, int kh, int kw, int scale,
    bool col_major, cudaStream_t stream, float *max_hr_err_out) {
    const int WH = W / 2 + 1;
    const bool eps_ok = std::isfinite(eps) && eps >= 1.0e-30 && eps <= 1.0e30;
    const float eps_hi = eps_ok ? static_cast<float>(eps) : -1.0f;
    const float eps_lo = eps_ok ? static_cast<float>(eps - static_cast<double>(eps_hi)) : 0.0f;
    dim3 block(8, 32, 1);
    dim3 grid((WH + 7) / 8, kb * kc, 1);
    if (scale == 2) poly_train_build_num_den_kernel<2><<<grid, block, 0, stream>>>(weight, bias, eps_hi, eps_lo, num_out, dhat_out, max_err_est_out, max_hr_err_out, C, H, W, kb, kc, kh, kw, col_major);
    else if (scale == 3) poly_train_build_num_den_kernel<3><<<grid, block, 0, stream>>>(weight, bias, eps_hi, eps_lo, num_out, dhat_out, max_err_est_out, max_hr_err_out, C, H, W, kb, kc, kh, kw, col_major);
    else if (scale == 4) poly_train_build_num_den_kernel<4><<<grid, block, 0, stream>>>(weight, bias, eps_hi, eps_lo, num_out, dhat_out, max_err_est_out, max_hr_err_out, C, H, W, kb, kc, kh, kw, col_major);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

cudaError_t launch_fwd_spectral_solve(
    const float2 *Y_spec, const float2 *num, const float *dhat,
    const float *bias, double eps, float2 *Z_spec_out,
    int B, int C, int H, int W, int kb, int kc, cudaStream_t stream) {
    const I total = static_cast<I>(B) * C * H * (W / 2 + 1);
    const int blocks = static_cast<int>(std::min<I>((total + 255) / 256, 65535));
    const float eps_hi = static_cast<float>(eps);
    const float eps_lo = static_cast<float>(eps - static_cast<double>(eps_hi));
    poly_train_fwd_spectral_solve_kernel<<<blocks, 256, 0, stream>>>(
        Y_spec, num, dhat, bias, eps_hi, eps_lo, Z_spec_out, B, C, H, W, kb, kc);
    return cudaGetLastError();
}

cudaError_t launch_spatial_reconstruct(
    const float *y, const float *z, const float *weight, float *out,
    int chunk_planes, int plane_offset, int C, int H, int W,
    int kb, int kc, int kh, int kw, int scale, cudaStream_t stream) {
    constexpr int BH = 8, BW = 32;
    dim3 block(BW, BH, 1);
    dim3 grid((W + BW - 1) / BW, (H + BH - 1) / BH, chunk_planes);
    if (scale == 2) poly_train_spatial_reconstruct_kernel<2, BH, BW><<<grid, block, 0, stream>>>(y, z, weight, out, chunk_planes, plane_offset, C, H, W, kb, kc, kh, kw);
    else if (scale == 3) poly_train_spatial_reconstruct_kernel<3, BH, BW><<<grid, block, 0, stream>>>(y, z, weight, out, chunk_planes, plane_offset, C, H, W, kb, kc, kh, kw);
    else if (scale == 4) poly_train_spatial_reconstruct_kernel<4, BH, BW><<<grid, block, 0, stream>>>(y, z, weight, out, chunk_planes, plane_offset, C, H, W, kb, kc, kh, kw);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

cudaError_t launch_spatial_backward_fused(
    const float *g, const float *z_chunk, const float *weight,
    float *dy_skip, float *dz_chunk, double *t1_buf,
    int chunk_planes, int plane_offset, int C, int H, int W,
    int kb, int kc, int kh, int kw, int scale,
    bool need_y, bool need_k, cudaStream_t stream) {
    constexpr int BH = 8, BW = 32;
    const int tile_h = (scale == 2) ? 32 : 16;
    dim3 block(BW, BH, 1);
    dim3 grid((W + BW - 1) / BW, (H + tile_h - 1) / tile_h, chunk_planes);
    if (scale == 2) poly_train_spatial_bwd_kernel<2, BH, BW><<<grid, block, 0, stream>>>(g, z_chunk, weight, dy_skip, dz_chunk, t1_buf, chunk_planes, plane_offset, C, H, W, kb, kc, kh, kw, need_y, need_k);
    else if (scale == 3) poly_train_spatial_bwd_kernel<3, BH, BW><<<grid, block, 0, stream>>>(g, z_chunk, weight, dy_skip, dz_chunk, t1_buf, chunk_planes, plane_offset, C, H, W, kb, kc, kh, kw, need_y, need_k);
    else if (scale == 4) poly_train_spatial_bwd_kernel<4, BH, BW><<<grid, block, 0, stream>>>(g, z_chunk, weight, dy_skip, dz_chunk, t1_buf, chunk_planes, plane_offset, C, H, W, kb, kc, kh, kw, need_y, need_k);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

cudaError_t launch_spectral_backward_fused(
    const float2 *dZ, const float2 *Y, const float2 *num, const float *dhat,
    const float *bias, double eps,
    float2 *dY_out, double *dlam_buf, double2 *np_buf, double2 *qdp_buf,
    int B, int C, int H, int W, int kb, int kc, int scale,
    bool need_y, bool need_k, bool need_b, cudaStream_t stream) {
    const int WH = W / 2 + 1;
    dim3 block(8, 32, 1);
    dim3 grid((WH + 7) / 8, B * C, 1);
    if (scale == 2) poly_train_spectral_bwd_kernel<2><<<grid, block, 0, stream>>>(dZ, Y, num, dhat, bias, eps, dY_out, dlam_buf, np_buf, qdp_buf, B, C, H, W, kb, kc, need_y, need_k, need_b);
    else if (scale == 3) poly_train_spectral_bwd_kernel<3><<<grid, block, 0, stream>>>(dZ, Y, num, dhat, bias, eps, dY_out, dlam_buf, np_buf, qdp_buf, B, C, H, W, kb, kc, need_y, need_k, need_b);
    else if (scale == 4) poly_train_spectral_bwd_kernel<4><<<grid, block, 0, stream>>>(dZ, Y, num, dhat, bias, eps, dY_out, dlam_buf, np_buf, qdp_buf, B, C, H, W, kb, kc, need_y, need_k, need_b);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

cudaError_t launch_finalize_grads(
    const float *weight, const float *bias,
    const double *t1_buf, const double2 *t1_p_buf, const double *dlam_buf,
    const double2 *np_buf, const double2 *qdp_buf,
    float *dk_out, float *db_out,
    int C, int H, int W, int kb, int kc, int kh, int kw, int scale,
    bool need_k, bool need_b, cudaStream_t stream) {
    if (need_k) {
        const int n_kbc = kb * kc;
        if (scale == 2) poly_train_finalize_dk_kernel<2><<<n_kbc, 256, 0, stream>>>(weight, t1_buf, t1_p_buf, np_buf, qdp_buf, dk_out, H, W, kh, kw);
        else if (scale == 3) poly_train_finalize_dk_kernel<3><<<n_kbc, 256, 0, stream>>>(weight, t1_buf, t1_p_buf, np_buf, qdp_buf, dk_out, H, W, kh, kw);
        else if (scale == 4) poly_train_finalize_dk_kernel<4><<<n_kbc, 256, 0, stream>>>(weight, t1_buf, t1_p_buf, np_buf, qdp_buf, dk_out, H, W, kh, kw);
        else return cudaErrorInvalidValue;
        if (auto err = cudaGetLastError()) return err;
    }
    if (need_b) {
        const int blocks = (C + 255) / 256;
        poly_train_finalize_db_kernel<<<blocks, 256, 0, stream>>>(bias, dlam_buf, db_out, C);
        if (auto err = cudaGetLastError()) return err;
    }
    return cudaSuccess;
}

cudaError_t launch_form2b_fwd_spectral(
    const float2 *Y_spec, const float *weight, const float *bias, double eps,
    float2 *phase_spec_out,
    int chunk_planes, int plane_offset, int C, int H, int W,
    int kb, int kc, int kh, int kw, int scale, bool col_major, cudaStream_t stream) {
    const int WH = W / 2 + 1;
    dim3 block(8, 32, 1);
    dim3 grid((WH + 7) / 8, chunk_planes, 1);
    if (scale == 2) poly_train_form2b_fwd_spectral_kernel<2><<<grid, block, 0, stream>>>(Y_spec, weight, bias, eps, phase_spec_out, chunk_planes, plane_offset, C, H, W, kb, kc, kh, kw, col_major);
    else if (scale == 3) poly_train_form2b_fwd_spectral_kernel<3><<<grid, block, 0, stream>>>(Y_spec, weight, bias, eps, phase_spec_out, chunk_planes, plane_offset, C, H, W, kb, kc, kh, kw, col_major);
    else if (scale == 4) poly_train_form2b_fwd_spectral_kernel<4><<<grid, block, 0, stream>>>(Y_spec, weight, bias, eps, phase_spec_out, chunk_planes, plane_offset, C, H, W, kb, kc, kh, kw, col_major);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

cudaError_t launch_form2b_interleave_add(
    const float *y, const float *phase_sp, float *out,
    int chunk_planes, int plane_offset, int H, int W, int scale, cudaStream_t stream) {
    constexpr int BH = 8, BW = 32;
    dim3 block(BW, BH, 1);
    dim3 grid((W + BW - 1) / BW, (H + BH - 1) / BH, chunk_planes);
    if (scale == 2) poly_train_form2b_interleave_add_kernel<2, BH, BW><<<grid, block, 0, stream>>>(y, phase_sp, out, chunk_planes, plane_offset, H, W);
    else if (scale == 3) poly_train_form2b_interleave_add_kernel<3, BH, BW><<<grid, block, 0, stream>>>(y, phase_sp, out, chunk_planes, plane_offset, H, W);
    else if (scale == 4) poly_train_form2b_interleave_add_kernel<4, BH, BW><<<grid, block, 0, stream>>>(y, phase_sp, out, chunk_planes, plane_offset, H, W);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

cudaError_t launch_form2b_deinterleave_g(
    const float *g, float *g_phases_out, float *dy_skip_out,
    int chunk_planes, int plane_offset, int H, int W, int scale,
    bool need_y, cudaStream_t stream) {
    constexpr int BH = 8, BW = 32;
    dim3 block(BW, BH, 1);
    dim3 grid((W + BW - 1) / BW, (H + BH - 1) / BH, chunk_planes);
    if (scale == 2) poly_train_form2b_deinterleave_g_kernel<2, BH, BW><<<grid, block, 0, stream>>>(g, g_phases_out, dy_skip_out, chunk_planes, plane_offset, H, W, need_y);
    else if (scale == 3) poly_train_form2b_deinterleave_g_kernel<3, BH, BW><<<grid, block, 0, stream>>>(g, g_phases_out, dy_skip_out, chunk_planes, plane_offset, H, W, need_y);
    else if (scale == 4) poly_train_form2b_deinterleave_g_kernel<4, BH, BW><<<grid, block, 0, stream>>>(g, g_phases_out, dy_skip_out, chunk_planes, plane_offset, H, W, need_y);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

cudaError_t launch_form2b_bwd_spectral(
    const float2 *G_spec, const float2 *Y_spec,
    const float *weight, const float *bias, double eps,
    float2 *dY_out, double2 *Z_out,
    double *dlam_buf, double2 *np_buf, double2 *qdp_buf,
    int chunk_planes, int plane_offset, int C, int H, int W,
    int kb, int kc, int kh, int kw, int scale,
    bool col_major, bool need_y, bool need_k, bool need_b, cudaStream_t stream) {
    const int WH = W / 2 + 1;
    dim3 block(8, 32, 1);
    dim3 grid((WH + 7) / 8, chunk_planes, 1);
    if (scale == 2) poly_train_form2b_bwd_spectral_kernel<2><<<grid, block, 0, stream>>>(G_spec, Y_spec, weight, bias, eps, dY_out, Z_out, dlam_buf, np_buf, qdp_buf, chunk_planes, plane_offset, C, H, W, kb, kc, kh, kw, col_major, need_y, need_k, need_b);
    else if (scale == 3) poly_train_form2b_bwd_spectral_kernel<3><<<grid, block, 0, stream>>>(G_spec, Y_spec, weight, bias, eps, dY_out, Z_out, dlam_buf, np_buf, qdp_buf, chunk_planes, plane_offset, C, H, W, kb, kc, kh, kw, col_major, need_y, need_k, need_b);
    else if (scale == 4) poly_train_form2b_bwd_spectral_kernel<4><<<grid, block, 0, stream>>>(G_spec, Y_spec, weight, bias, eps, dY_out, Z_out, dlam_buf, np_buf, qdp_buf, chunk_planes, plane_offset, C, H, W, kb, kc, kh, kw, col_major, need_y, need_k, need_b);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

cudaError_t launch_form2b_bwd_t1(
    const float2 *G_spec, const double2 *Z_buf, double2 *t1_p_buf,
    int chunk_planes, int plane_offset, int C, int H, int W,
    int kb, int kc, int scale, bool col_major, cudaStream_t stream) {
    const int WH = W / 2 + 1;
    dim3 block(8, 32, 1);
    dim3 grid((WH + 7) / 8, chunk_planes, scale * scale);
    if (scale == 2) poly_train_form2b_bwd_t1_kernel<2><<<grid, block, 0, stream>>>(G_spec, Z_buf, t1_p_buf, chunk_planes, plane_offset, C, H, W, kb, kc, col_major);
    else if (scale == 3) poly_train_form2b_bwd_t1_kernel<3><<<grid, block, 0, stream>>>(G_spec, Z_buf, t1_p_buf, chunk_planes, plane_offset, C, H, W, kb, kc, col_major);
    else if (scale == 4) poly_train_form2b_bwd_t1_kernel<4><<<grid, block, 0, stream>>>(G_spec, Z_buf, t1_p_buf, chunk_planes, plane_offset, C, H, W, kb, kc, col_major);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

#ifdef CONVERSE2D_WITH_CUFFTDX
static bool valid_dx_dim(int n) {
    return n == 32 || n == 48 || n == 64 || n == 96 || n == 128 || n == 192 || n == 256;
}
bool dx_train_supported(int H, int W) { return valid_dx_dim(H) && valid_dx_dim(W); }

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
    switch (W) {
        case 32:  return launch_row_c2r_t<32, false>(spec, out, planes, H, stream);
        case 48:  return launch_row_c2r_t<48, false>(spec, out, planes, H, stream);
        case 64:  return launch_row_c2r_t<64, false>(spec, out, planes, H, stream);
        case 96:  return launch_row_c2r_t<96, false>(spec, out, planes, H, stream);
        case 128: return launch_row_c2r_t<128, false>(spec, out, planes, H, stream);
        case 192: return launch_row_c2r_t<192, false>(spec, out, planes, H, stream);
        case 256: return launch_row_c2r_t<256, false>(spec, out, planes, H, stream);
        default:  return cudaErrorInvalidValue;
    }
}

cudaError_t launch_row_c2r_add_inplace(const float2 *spec, float *out, int planes, int H, int W, cudaStream_t stream) {
    switch (W) {
        case 32:  return launch_row_c2r_t<32, true>(spec, out, planes, H, stream);
        case 48:  return launch_row_c2r_t<48, true>(spec, out, planes, H, stream);
        case 64:  return launch_row_c2r_t<64, true>(spec, out, planes, H, stream);
        case 96:  return launch_row_c2r_t<96, true>(spec, out, planes, H, stream);
        case 128: return launch_row_c2r_t<128, true>(spec, out, planes, H, stream);
        case 192: return launch_row_c2r_t<192, true>(spec, out, planes, H, stream);
        case 256: return launch_row_c2r_t<256, true>(spec, out, planes, H, stream);
        default:  return cudaErrorInvalidValue;
    }
}

cudaError_t launch_col_train_fwd(
    float2 *spec, float2 *Y_spec_out, const float2 *num, const float *dhat,
    const float *bias, double eps,
    int chunk_planes, int plane_offset, int C, int H, int W, int kb, int kc,
    cudaStream_t stream) {
    switch (H) {
        case 32:  return launch_col_fwd_t<32>(spec, Y_spec_out, num, dhat, bias, eps, chunk_planes, plane_offset, C, W, kb, kc, stream);
        case 48:  return launch_col_fwd_t<48>(spec, Y_spec_out, num, dhat, bias, eps, chunk_planes, plane_offset, C, W, kb, kc, stream);
        case 64:  return launch_col_fwd_t<64>(spec, Y_spec_out, num, dhat, bias, eps, chunk_planes, plane_offset, C, W, kb, kc, stream);
        case 96:  return launch_col_fwd_t<96>(spec, Y_spec_out, num, dhat, bias, eps, chunk_planes, plane_offset, C, W, kb, kc, stream);
        case 128: return launch_col_fwd_t<128>(spec, Y_spec_out, num, dhat, bias, eps, chunk_planes, plane_offset, C, W, kb, kc, stream);
        case 192: return launch_col_fwd_t<192>(spec, Y_spec_out, num, dhat, bias, eps, chunk_planes, plane_offset, C, W, kb, kc, stream);
        case 256: return launch_col_fwd_t<256>(spec, Y_spec_out, num, dhat, bias, eps, chunk_planes, plane_offset, C, W, kb, kc, stream);
        default:  return cudaErrorInvalidValue;
    }
}

#define POLY_TRAIN_DISPATCH_COL_BWD(S_VAL) \
    switch (H) { \
        case 32:  return launch_col_bwd_t<32, S_VAL>(spec, Y_spec, num, dhat, bias, eps, dlam_buf, np_buf, qdp_buf, chunk_planes, plane_offset, C, W, kb, kc, need_y, need_k, need_b, stream); \
        case 48:  return launch_col_bwd_t<48, S_VAL>(spec, Y_spec, num, dhat, bias, eps, dlam_buf, np_buf, qdp_buf, chunk_planes, plane_offset, C, W, kb, kc, need_y, need_k, need_b, stream); \
        case 64:  return launch_col_bwd_t<64, S_VAL>(spec, Y_spec, num, dhat, bias, eps, dlam_buf, np_buf, qdp_buf, chunk_planes, plane_offset, C, W, kb, kc, need_y, need_k, need_b, stream); \
        case 96:  return launch_col_bwd_t<96, S_VAL>(spec, Y_spec, num, dhat, bias, eps, dlam_buf, np_buf, qdp_buf, chunk_planes, plane_offset, C, W, kb, kc, need_y, need_k, need_b, stream); \
        case 128: return launch_col_bwd_t<128, S_VAL>(spec, Y_spec, num, dhat, bias, eps, dlam_buf, np_buf, qdp_buf, chunk_planes, plane_offset, C, W, kb, kc, need_y, need_k, need_b, stream); \
        case 192: return launch_col_bwd_t<192, S_VAL>(spec, Y_spec, num, dhat, bias, eps, dlam_buf, np_buf, qdp_buf, chunk_planes, plane_offset, C, W, kb, kc, need_y, need_k, need_b, stream); \
        case 256: return launch_col_bwd_t<256, S_VAL>(spec, Y_spec, num, dhat, bias, eps, dlam_buf, np_buf, qdp_buf, chunk_planes, plane_offset, C, W, kb, kc, need_y, need_k, need_b, stream); \
        default:  return cudaErrorInvalidValue; \
    }

cudaError_t launch_col_train_bwd(
    float2 *spec, const float2 *Y_spec, const float2 *num, const float *dhat,
    const float *bias, double eps,
    double *dlam_buf, double2 *np_buf, double2 *qdp_buf,
    int chunk_planes, int plane_offset, int C, int H, int W, int kb, int kc, int scale,
    bool need_y, bool need_k, bool need_b, cudaStream_t stream) {
    if (scale == 2) { POLY_TRAIN_DISPATCH_COL_BWD(2); }
    if (scale == 3) { POLY_TRAIN_DISPATCH_COL_BWD(3); }
    if (scale == 4) { POLY_TRAIN_DISPATCH_COL_BWD(4); }
    return cudaErrorInvalidValue;
}

cudaError_t launch_col_fft_fwd(
    const float2 *in_row_major, float2 *out_col_major,
    int n_planes, int H, int W, cudaStream_t stream) {
    switch (H) {
        case 32:  return launch_col_fft_fwd_t<32>(in_row_major, out_col_major, n_planes, W, stream);
        case 48:  return launch_col_fft_fwd_t<48>(in_row_major, out_col_major, n_planes, W, stream);
        case 64:  return launch_col_fft_fwd_t<64>(in_row_major, out_col_major, n_planes, W, stream);
        case 96:  return launch_col_fft_fwd_t<96>(in_row_major, out_col_major, n_planes, W, stream);
        case 128: return launch_col_fft_fwd_t<128>(in_row_major, out_col_major, n_planes, W, stream);
        case 192: return launch_col_fft_fwd_t<192>(in_row_major, out_col_major, n_planes, W, stream);
        case 256: return launch_col_fft_fwd_t<256>(in_row_major, out_col_major, n_planes, W, stream);
        default:  return cudaErrorInvalidValue;
    }
}

cudaError_t launch_col_fft_inv(
    const float2 *in_col_major, float2 *out_row_major,
    int n_planes, int H, int W, cudaStream_t stream) {
    switch (H) {
        case 32:  return launch_col_fft_inv_t<32>(in_col_major, out_row_major, n_planes, W, stream);
        case 48:  return launch_col_fft_inv_t<48>(in_col_major, out_row_major, n_planes, W, stream);
        case 64:  return launch_col_fft_inv_t<64>(in_col_major, out_row_major, n_planes, W, stream);
        case 96:  return launch_col_fft_inv_t<96>(in_col_major, out_row_major, n_planes, W, stream);
        case 128: return launch_col_fft_inv_t<128>(in_col_major, out_row_major, n_planes, W, stream);
        case 192: return launch_col_fft_inv_t<192>(in_col_major, out_row_major, n_planes, W, stream);
        case 256: return launch_col_fft_inv_t<256>(in_col_major, out_row_major, n_planes, W, stream);
        default:  return cudaErrorInvalidValue;
    }
}
#else
bool dx_train_supported(int, int) { return false; }
cudaError_t launch_row_r2c(const float *, float2 *, int, int, int, cudaStream_t) { return cudaErrorNotSupported; }
cudaError_t launch_row_c2r(const float2 *, float *, int, int, int, cudaStream_t) { return cudaErrorNotSupported; }
cudaError_t launch_row_c2r_add_inplace(const float2 *, float *, int, int, int, cudaStream_t) { return cudaErrorNotSupported; }
cudaError_t launch_col_train_fwd(float2 *, float2 *, const float2 *, const float *, const float *, double,
    int, int, int, int, int, int, int, cudaStream_t) { return cudaErrorNotSupported; }
cudaError_t launch_col_train_bwd(float2 *, const float2 *, const float2 *, const float *, const float *, double,
    double *, double2 *, double2 *, int, int, int, int, int, int, int, int, bool, bool, bool, cudaStream_t) { return cudaErrorNotSupported; }
cudaError_t launch_col_fft_fwd(const float2 *, float2 *, int, int, int, cudaStream_t) { return cudaErrorNotSupported; }
cudaError_t launch_col_fft_inv(const float2 *, float2 *, int, int, int, cudaStream_t) { return cudaErrorNotSupported; }
#endif

namespace {
template <typename KernelFn>
converse2d::KernelStageAttrs fill_train_stage_attrs(
    KernelFn fn, int threads, int dyn_smem, int rows_or_cols) {
    converse2d::KernelStageAttrs a{};
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, fn) != cudaSuccess) {
        cudaGetLastError();
        return a;
    }
    a.threads = threads;
    a.num_regs = fa.numRegs;
    a.static_smem = static_cast<int>(fa.sharedSizeBytes);
    a.dynamic_smem = dyn_smem;
    a.rows_or_cols = rows_or_cols;
    return a;
}
#ifdef CONVERSE2D_WITH_CUFFTDX
template <unsigned W>
converse2d::KernelStageAttrs query_row_r2c_a() {
    using FFT = typename MakeRowFFT<W, cufftdx::fft_type::r2c>::type;
    return fill_train_stage_attrs(
        train_row_r2c_kernel<W>,
        static_cast<int>(FFT::block_dim.x * FFT::block_dim.y * FFT::block_dim.z),
        static_cast<int>(dx::round16(FFT::shared_memory_size)),
        static_cast<int>(FFT::block_dim.y));
}
template <unsigned W>
converse2d::KernelStageAttrs query_row_c2r_a() {
    using FFT = typename MakeRowFFT<W, cufftdx::fft_type::c2r>::type;
    return fill_train_stage_attrs(
        train_row_c2r_kernel<W, false>,
        static_cast<int>(FFT::block_dim.x * FFT::block_dim.y * FFT::block_dim.z),
        static_cast<int>(dx::round16(FFT::shared_memory_size)),
        static_cast<int>(FFT::block_dim.y));
}
template <unsigned H>
converse2d::KernelStageAttrs query_col_fwd_a() {
    using ColF = MakeColFFT<H, cufftdx::fft_direction::forward>;
    using ColI = MakeColFFT<H, cufftdx::fft_direction::inverse>;
    constexpr unsigned F = ColCfg<H>::F;
    constexpr unsigned smem = dx::umax(
        dx::round16(H * (F + 1u) * 8u),
        dx::round16(dx::umax(ColF::shared_memory_size, ColI::shared_memory_size)));
    return fill_train_stage_attrs(
        train_col_fwd_kernel<H>,
        static_cast<int>(ColF::block_dim.x * ColF::block_dim.y * ColF::block_dim.z),
        static_cast<int>(smem), static_cast<int>(F));
}
template <unsigned H, int S>
converse2d::KernelStageAttrs query_col_bwd_a() {
    using ColF = MakeColFFT<H, cufftdx::fft_direction::forward>;
    using ColI = MakeColFFT<H, cufftdx::fft_direction::inverse>;
    constexpr unsigned F = ColCfg<H>::F;
    constexpr unsigned smem = dx::umax(
        dx::round16(H * (F + 1u) * 8u),
        dx::round16(dx::umax(ColF::shared_memory_size, ColI::shared_memory_size)));
    return fill_train_stage_attrs(
        train_col_bwd_kernel<H, S>,
        static_cast<int>(ColF::block_dim.x * ColF::block_dim.y * ColF::block_dim.z),
        static_cast<int>(smem), static_cast<int>(F));
}
#endif
} // namespace

PolyTrainStageAttrs query_stage_attrs(int H, int W, int scale) {
    PolyTrainStageAttrs out{};
    if (scale < 2 || scale > 4)
        return out;
    if (scale == 2) {
        out.build_num_den = fill_train_stage_attrs(poly_train_build_num_den_kernel<2>, 256, 0, 8);
        out.spatial_recon = fill_train_stage_attrs(poly_train_spatial_reconstruct_kernel<2, 8, 32>, 256, 0, 8);
        out.spatial_bwd = fill_train_stage_attrs(poly_train_spatial_bwd_kernel<2, 8, 32>, 256, 0, 32);
    } else if (scale == 3) {
        out.build_num_den = fill_train_stage_attrs(poly_train_build_num_den_kernel<3>, 256, 0, 8);
        out.spatial_recon = fill_train_stage_attrs(poly_train_spatial_reconstruct_kernel<3, 8, 32>, 256, 0, 8);
        out.spatial_bwd = fill_train_stage_attrs(poly_train_spatial_bwd_kernel<3, 8, 32>, 256, 0, 16);
    } else {
        out.build_num_den = fill_train_stage_attrs(poly_train_build_num_den_kernel<4>, 256, 0, 8);
        out.spatial_recon = fill_train_stage_attrs(poly_train_spatial_reconstruct_kernel<4, 8, 32>, 256, 0, 8);
        out.spatial_bwd = fill_train_stage_attrs(poly_train_spatial_bwd_kernel<4, 8, 32>, 256, 0, 16);
    }
#ifdef CONVERSE2D_WITH_CUFFTDX
    if (!dx_train_supported(H, W))
        return out;
    switch (W) {
        case 32:  out.row_r2c = query_row_r2c_a<32>();  out.row_c2r = query_row_c2r_a<32>();  break;
        case 48:  out.row_r2c = query_row_r2c_a<48>();  out.row_c2r = query_row_c2r_a<48>();  break;
        case 64:  out.row_r2c = query_row_r2c_a<64>();  out.row_c2r = query_row_c2r_a<64>();  break;
        case 96:  out.row_r2c = query_row_r2c_a<96>();  out.row_c2r = query_row_c2r_a<96>();  break;
        case 128: out.row_r2c = query_row_r2c_a<128>(); out.row_c2r = query_row_c2r_a<128>(); break;
        case 192: out.row_r2c = query_row_r2c_a<192>(); out.row_c2r = query_row_c2r_a<192>(); break;
        case 256: out.row_r2c = query_row_r2c_a<256>(); out.row_c2r = query_row_c2r_a<256>(); break;
        default: break;
    }
    switch (H) {
        case 32:  out.col_fwd = query_col_fwd_a<32>();  break;
        case 48:  out.col_fwd = query_col_fwd_a<48>();  break;
        case 64:  out.col_fwd = query_col_fwd_a<64>();  break;
        case 96:  out.col_fwd = query_col_fwd_a<96>();  break;
        case 128: out.col_fwd = query_col_fwd_a<128>(); break;
        case 192: out.col_fwd = query_col_fwd_a<192>(); break;
        case 256: out.col_fwd = query_col_fwd_a<256>(); break;
        default: break;
    }
#define POLY_TRAIN_QUERY_COL_BWD(S_VAL) \
    switch (H) { \
        case 32:  out.col_bwd = query_col_bwd_a<32, S_VAL>();  break; \
        case 48:  out.col_bwd = query_col_bwd_a<48, S_VAL>();  break; \
        case 64:  out.col_bwd = query_col_bwd_a<64, S_VAL>();  break; \
        case 96:  out.col_bwd = query_col_bwd_a<96, S_VAL>();  break; \
        case 128: out.col_bwd = query_col_bwd_a<128, S_VAL>(); break; \
        case 192: out.col_bwd = query_col_bwd_a<192, S_VAL>(); break; \
        case 256: out.col_bwd = query_col_bwd_a<256, S_VAL>(); break; \
        default: break; \
    }
    if (scale == 2) { POLY_TRAIN_QUERY_COL_BWD(2); }
    else if (scale == 3) { POLY_TRAIN_QUERY_COL_BWD(3); }
    else { POLY_TRAIN_QUERY_COL_BWD(4); }
#undef POLY_TRAIN_QUERY_COL_BWD
#else
    (void)H;
    (void)W;
#endif
    return out;
}

} // namespace converse2d::half_training::poly_train_detail
