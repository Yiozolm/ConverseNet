#pragma once
// Unified pure-FP32 compensated (double-float, ~48-49 bit mantissa) arithmetic,
// exact integer-reduced twiddles, and sigmoid(b - 9) helpers shared by
// core/fp32_math.cuh, inference/psf_tables.cu, inference/polyphase_kernels.cu,
// and training/half/polyphase_train_kernels.cu.
//
// Zero ATen or cuFFTDx dependencies. Every FP32 operation uses explicit IEEE-754
// round-to-nearest intrinsics so nothing is contracted or reassociated.
#include <cstdint>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <math.h>

namespace converse2d::math {

__device__ __forceinline__ int nonneg_mod(int x, int m) {
    const int r = x % m;
    return r < 0 ? r + m : r;
}

__device__ __forceinline__ int floor_div(int x, int m) {
    int q = x / m;
    const int r = x % m;
    if (r < 0) q -= 1;
    return q;
}

// =============================================================================
// Error-free IEEE-754 double-float (Df64): value = hi + lo, |lo| <= ulp(hi)/2
// =============================================================================
struct Df64 {
    float hi, lo;
};

struct Df64Complex {
    Df64 re, im;
};

__device__ __forceinline__ Df64 df_quick_two_sum(float a, float b) { // |a| >= |b|
    const float s = __fadd_rn(a, b);
    return {s, __fsub_rn(b, __fsub_rn(s, a))};
}

__device__ __forceinline__ Df64 df_two_sum(float a, float b) {
    const float s = __fadd_rn(a, b);
    const float bb = __fsub_rn(s, a);
    return {s, __fadd_rn(__fsub_rn(a, __fsub_rn(s, bb)), __fsub_rn(b, bb))};
}

__device__ __forceinline__ Df64 df_two_prod(float a, float b) {
    const float p = __fmul_rn(a, b);
    return {p, __fmaf_rn(a, b, -p)};
}

// Accurate 20-op IEEE-754 addition (used by psf_tables and eval_taps_df64_stream).
__device__ __forceinline__ Df64 df_add(Df64 a, Df64 b) {
    const Df64 s = df_two_sum(a.hi, b.hi);
    const Df64 t = df_two_sum(a.lo, b.lo);
    const Df64 r = df_quick_two_sum(s.hi, __fadd_rn(s.lo, t.hi));
    return df_quick_two_sum(r.hi, __fadd_rn(r.lo, t.lo));
}

__device__ __forceinline__ Df64 df_neg(Df64 a) { return {-a.hi, -a.lo}; }

__device__ __forceinline__ Df64 df_sub(Df64 a, Df64 b) { return df_add(a, df_neg(b)); }

__device__ __forceinline__ Df64 df_mul(Df64 a, Df64 b) {
    const Df64 p = df_two_prod(a.hi, b.hi);
    const float e = __fmaf_rn(a.hi, b.lo, __fmaf_rn(a.lo, b.hi, p.lo));
    return df_quick_two_sum(p.hi, e);
}

__device__ __forceinline__ Df64 df_mul_f(Df64 a, float b) {
    const Df64 p = df_two_prod(a.hi, b);
    return df_quick_two_sum(p.hi, __fmaf_rn(a.lo, b, p.lo));
}

__device__ __forceinline__ Df64 df_add_f(float a, Df64 b) {
    const Df64 s = df_two_sum(a, b.hi);
    return df_quick_two_sum(s.hi, __fadd_rn(s.lo, b.lo));
}

__device__ __forceinline__ float df_add_f_round(float a, Df64 b) {
    const Df64 s = df_two_sum(a, b.hi);
    return __fadd_rn(s.hi, __fadd_rn(s.lo, b.lo));
}

__device__ __forceinline__ Df64 df_fma(Df64 a, Df64 b, Df64 c) {
    return df_add(c, df_mul(a, b));
}

__device__ __forceinline__ Df64 df_div(Df64 a, Df64 b) {
    const float q1 = __fdiv_rn(a.hi, b.hi);
    const Df64 r = df_add(a, df_neg(df_mul_f(b, q1)));
    return df_quick_two_sum(q1, __fdiv_rn(r.hi, b.hi));
}

// Shared single-reciprocal division for finite (nr, ni) / den with den.hi != 0
// (~45.8-bit reciprocal via multiplicative Newton-Dekker step; <= 10.75 * 2^-48
// quotient error vs 11 * 2^-48 for two independent df_div calls). Exact 2^+-64
// power-of-two rescaling outside [2^-100, 2^100] keeps 1/d.hi strictly normal.
__device__ __forceinline__ Df64Complex df_div_pair(Df64 nr, Df64 ni, Df64 den) {
    const float ad = fabsf(den.hi);
    const float s = (ad > 0x1.0p+100f) ? 0x1.0p-64f : ((ad < 0x1.0p-100f) ? 0x1.0p+64f : 1.0f);
    const Df64 d{__fmul_rn(den.hi, s), __fmul_rn(den.lo, s)};
    const float q1 = __fdiv_rn(1.0f, d.hi);
    const float e1 = __fmaf_rn(-d.hi, q1, 1.0f);
    const float r = __fmaf_rn(-d.lo, q1, e1);
    const Df64 inv = df_quick_two_sum(q1, __fmul_rn(r, q1));
    const Df64 qr = df_mul(nr, inv);
    const Df64 qi = df_mul(ni, inv);
    return {{__fmul_rn(qr.hi, s), __fmul_rn(qr.lo, s)},
            {__fmul_rn(qi.hi, s), __fmul_rn(qi.lo, s)}};
}

__device__ __forceinline__ Df64Complex df_div_pair_safe(Df64 nr, Df64 ni, Df64 den) {
    if (!isfinite(den.hi) || !isfinite(den.lo) || den.hi == 0.f)
        return {{__fdiv_rn(nr.hi, den.hi), 0.f}, {__fdiv_rn(ni.hi, den.hi), 0.f}};
    Df64Complex q = df_div_pair(nr, ni, den);
    if (!isfinite(q.re.hi) || !isfinite(q.re.lo))
        q.re = {__fdiv_rn(nr.hi, den.hi), 0.f};
    if (!isfinite(q.im.hi) || !isfinite(q.im.lo))
        q.im = {__fdiv_rn(ni.hi, den.hi), 0.f};
    return q;
}

__device__ __forceinline__ float df_round(Df64 a) { return __fadd_rn(a.hi, a.lo); }

__device__ __forceinline__ Df64Complex df_cmul_add(Df64Complex a, Df64Complex b, Df64Complex c) {
    return {df_add(c.re, df_add(df_mul(a.re, b.re), df_neg(df_mul(a.im, b.im)))),
            df_add(c.im, df_add(df_mul(a.re, b.im), df_mul(a.im, b.re)))};
}

__device__ __forceinline__ float4 df_pack(Df64Complex a) {
    return make_float4(a.re.hi, a.re.lo, a.im.hi, a.im.lo);
}

__device__ __forceinline__ Df64Complex df_unpack(float4 a) {
    return {{a.x, a.y}, {a.z, a.w}};
}

// sin(pi x), cos(pi x) for 0 <= x <= 1/4: Taylor series in y = pi x <= pi/4
// (truncation below 1e-16). Used by psf_tables (transfer, tap_tables, otf_df64).
__device__ inline void df_sincospi(Df64 x, Df64 &s, Df64 &c) {
    constexpr Df64 pi{3.1415927410125732f, -8.742277657347586e-08f};
    constexpr Df64 sine[9] = {
        {1.0f, 0.0f}, {-0.1666666716337204f, 4.967053879312289e-09f},
        {0.008333333767950535f, -4.34617203337595e-10f},
        {-0.00019841270113829523f, 2.725596874933456e-12f},
        {2.7557318844628753e-06f, 3.793571224297229e-14f},
        {-2.5052107943679403e-08f, -4.4176230446483665e-16f},
        {1.6059044372074283e-10f, -5.352526511562726e-18f},
        {-7.647163609812713e-13f, -1.2200710471178288e-20f},
        {2.8114573589663704e-15f, -1.0462084739763658e-22f}};
    constexpr Df64 cosine[9] = {
        {1.0f, 0.0f}, {-0.5f, 0.0f}, {0.0416666679084301f, -1.2417634698280722e-09f},
        {-0.0013888889225199819f, 3.3631094437103215e-11f},
        {2.4801587642286904e-05f, -3.40699609366682e-13f},
        {-2.755731998149713e-07f, 7.575112209051195e-15f},
        {2.0876755879584152e-09f, 1.1082839147459852e-16f},
        {-1.147074536050896e-11f, -2.372207689231238e-19f},
        {4.7794772561329454e-14f, 7.62544404448643e-22f}};
    const Df64 y = df_mul(pi, x), y2 = df_mul(y, y);
    Df64 ps = sine[8], pc = cosine[8];
#pragma unroll
    for (int k = 7; k >= 0; --k) {
        ps = df_add(sine[k], df_mul(ps, y2));
        pc = df_add(cosine[k], df_mul(pc, y2));
    }
    s = df_mul(y, ps);
    c = pc;
}

// exp(-2 pi i m / n) for 0 <= m < n <= 2^23: exact integer octant reduction.
__device__ inline Df64Complex df_twiddle_neg(long long m, long long n) {
    const long long q = (4 * m) / n;
    long long r = 4 * m - q * n;
    const bool complement = 2 * r > n;
    if (complement)
        r = n - r;
    const float numerator = static_cast<float>(r), denominator = static_cast<float>(2 * n);
    const float x = __fdiv_rn(numerator, denominator);
    const float rest = __fmaf_rn(-x, denominator, numerator);
    Df64 s, c;
    df_sincospi(df_quick_two_sum(x, __fdiv_rn(rest, denominator)), s, c);
    if (complement) {
        const Df64 t = s;
        s = c;
        c = t;
    }
    Df64 cq = c, sq = s;
    if (q == 1) {
        cq = df_neg(s);
        sq = c;
    } else if (q == 2) {
        cq = df_neg(c);
        sq = df_neg(s);
    } else if (q == 3) {
        cq = s;
        sq = df_neg(c);
    }
    return {cq, df_neg(sq)};
}

// =============================================================================
// Lightweight float2 pair helpers (preserving exact polyphase kernel arithmetic)
// =============================================================================
__device__ __forceinline__ float2 two_sum(float a, float b) {
    const Df64 r = df_two_sum(a, b);
    return make_float2(r.hi, r.lo);
}

__device__ __forceinline__ float2 two_product(float a, float b) {
    const Df64 r = df_two_prod(a, b);
    return make_float2(r.hi, r.lo);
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

__device__ __forceinline__ float2 pair_mul(float2 a, float2 b) {
    const float2 p = two_product(a.x, b.x);
    const float lo = __fmaf_rn(a.x, b.y, __fmaf_rn(a.y, b.x, p.y));
    return two_sum(p.x, lo);
}

__device__ __forceinline__ float2 pair_div(float2 a, float2 b) {
    const float q1 = __fdiv_rn(a.x, b.x);
    const float2 rem = pair_sub(a, pair_mul_f(b, q1));
    const float q2 = __fdiv_rn(rem.x, b.x);
    return two_sum(q1, q2);
}

__device__ __forceinline__ float2 corrected_ratio(float2 num, float2 den) {
    const float hi = __fdiv_rn(num.x, den.x);
    float rem = __fmaf_rn(-hi, den.x, num.x);
    rem = __fadd_rn(rem, num.y);
    rem = __fsub_rn(rem, __fmul_rn(hi, den.y));
    return make_float2(hi, __fdiv_rn(rem, den.x));
}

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

__device__ __forceinline__ float2 cmul_conj_b(float2 a, float2 b) {
    return make_float2(
        __fmaf_rn(a.x, b.x, __fmul_rn(a.y, b.y)),
        __fmaf_rn(a.y, b.x, -__fmul_rn(a.x, b.y)));
}

// Pure-FP32 49-bit df64 sigmoid(bias - 9.0) via Cody-Waite range reduction
// (zero FP64 instructions; relative accuracy ~2e-14 across normal & weak regimes).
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
                        pair_mul(r, make_float2(tail, 0.0f)));
    p = pair_add(make_float2(8.333333767950535e-3f, -4.346172032993616e-10f), pair_mul(r, p));
    p = pair_add(make_float2(4.16666679084301e-2f, -1.2417634702764654e-9f), pair_mul(r, p));
    p = pair_add(make_float2(1.666666716337204e-1f, -4.967053879307994e-9f), pair_mul(r, p));
    p = pair_add(make_float2(0.5f, 0.0f), pair_mul(r, p));
    p = pair_add(make_float2(1.0f, 0.0f), pair_mul(r, p));
    p = pair_add(make_float2(1.0f, 0.0f), pair_mul(r, p));
    const float2 ev = make_float2(scalbnf(p.x, k), scalbnf(p.y, k));
    return pair_div(make_float2(1.0f, 0.0f), pair_add(make_float2(1.0f, 0.0f), ev));
}

// Pure-FP32 49-bit df64 twiddle e^{-2*pi*i*k/N} (zero FP64 instructions).
// Exact integer quadrant reduction (4*km = q*N + rem_int, |rem_int| <= N/2).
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
        const float2 x = pair_mul(u, make_float2(1.5707963705062866f, -4.371138828673793e-8f));
        const float2 x2 = pair_mul(x, x);
        const float x2f = x2.x;
        const float pc_tail = __fmaf_rn(
            x2f, __fmaf_rn(x2f, -1.1470745597729725e-11f, 2.08767569878681e-9f),
            -2.7557319223985893e-7f);
        float2 pc = pair_add(
            make_float2(2.4801587642286904e-5f, -3.406996094272531e-13f),
            pair_mul(x2, make_float2(pc_tail, 0.0f)));
        pc = pair_add(make_float2(-1.3888889225199819e-3f, 3.363109443741236e-11f), pair_mul(x2, pc));
        pc = pair_add(make_float2(4.16666679084301e-2f, -1.2417634702764654e-9f), pair_mul(x2, pc));
        pc = pair_add(make_float2(-0.5f, 0.0f), pair_mul(x2, pc));
        c = pair_add(make_float2(1.0f, 0.0f), pair_mul(x2, pc));

        const float ps_tail = __fmaf_rn(
            x2f, __fmaf_rn(x2f, -7.647163731819816e-13f, 1.6059043836821613e-10f),
            -2.505210838544172e-8f);
        float2 ps = pair_add(
            make_float2(2.7557318844628753e-6f, 3.793571224014746e-14f),
            pair_mul(x2, make_float2(ps_tail, 0.0f)));
        ps = pair_add(make_float2(-1.9841270113829523e-4f, 2.725596874969799e-12f), pair_mul(x2, ps));
        ps = pair_add(make_float2(8.333333767950535e-3f, -4.346172032993616e-10f), pair_mul(x2, ps));
        ps = pair_add(make_float2(-1.666666716337204e-1f, 4.967053879307994e-9f), pair_mul(x2, ps));
        s = pair_mul(x, pair_add(make_float2(1.0f, 0.0f), pair_mul(x2, ps)));
    }
    float2 re, im;
    if (q == 0) {
        re = c;
        im = make_float2(-s.x, -s.y);
    } else if (q == 1) {
        re = make_float2(-s.x, -s.y);
        im = make_float2(-c.x, -c.y);
    } else {
        re = make_float2(-c.x, -c.y);
        im = s;
    }
    if (neg) im = make_float2(-im.x, -im.y);
    return make_float4(re.x, re.y, im.x, im.y);
}

// Exact 53-bit double twiddle e^{-2*pi*i*k/N} with exact 2/3/4/6-th roots of unity.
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

} // namespace converse2d::math
#endif // __CUDACC__
