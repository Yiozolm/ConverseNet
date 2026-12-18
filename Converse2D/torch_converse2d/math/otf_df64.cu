#include "otf_df64.h"
#include "compensated_math.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>

namespace converse2d::otf {
namespace {
using Pair = converse2d::math::Df64;
using Complex = converse2d::math::Df64Complex;

constexpr int kBlockThreads = 256;
constexpr int kWarpsPerBlock = kBlockThreads / 32;

// 11-op compensated addition (~47-bit mantissa, 23 guard bits above FP32 output)
// using existing error-free primitives from math/compensated_math.cuh.
__device__ __forceinline__ Pair df_add_fast(Pair a, Pair b) {
    const Pair s = converse2d::math::df_two_sum(a.hi, b.hi);
    return converse2d::math::df_quick_two_sum(
        s.hi, __fadd_rn(__fadd_rn(a.lo, b.lo), s.lo));
}

__device__ __forceinline__ Pair df_sub_fast(Pair a, Pair b) {
    return df_add_fast(a, converse2d::math::df_neg(b));
}

__device__ __forceinline__ Pair df_mul_f(Pair a, float b) {
    const Pair p = converse2d::math::df_two_prod(a.hi, b);
    return converse2d::math::df_quick_two_sum(p.hi, __fmaf_rn(a.lo, b, p.lo));
}

// Combined vertical r[kh, H] and horizontal cw[kw, half] twiddle builder.
// Hoists df_twiddle_neg out of column_sums_kernel so horizontal twiddles are
// evaluated once per (b, v) instead of once per (kbc, a, b, v).
__global__ void pair_twiddles_kernel(float4 *__restrict__ r,
                                     float4 *__restrict__ cw,
                                     int kh, int kw, int H, int W, int half,
                                     const int *__restrict__ pred = nullptr) {
    if (pred && __ldg(pred) == 0)
        return;
    const int n_r = kh * H;
    const int n_cw = kw * half;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_r) {
        const int a = i / H;
        const int u = i - a * H;
        const long long m = (static_cast<long long>(u) * (a - kh / 2)) % H;
        r[i] = converse2d::math::df_pack(
            converse2d::math::df_twiddle_neg(m < 0 ? m + H : m, H));
    } else if (i < n_r + n_cw) {
        const int j = i - n_r;
        const int b = j / half;
        const int v = j - b * half;
        const long long m = (static_cast<long long>(v) * (b - kw / 2)) % W;
        cw[j] = converse2d::math::df_pack(
            converse2d::math::df_twiddle_neg(m < 0 ? m + W : m, W));
    }
}

__global__ void column_sums_kernel(const float *__restrict__ weight,
                                   const float *__restrict__ bias,
                                   const float4 *__restrict__ cw,
                                   float4 *__restrict__ s,
                                   float *__restrict__ lam,
                                   long long total_s, long long lam_c,
                                   int channels, int kernel_channels,
                                   int kh, int kw, int half, double eps,
                                   const int *__restrict__ pred = nullptr) {
    if (pred && __ldg(pred) == 0)
        return;
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (lam && i < lam_c) {
        const double bd = static_cast<double>(bias[i]) - 9.0;
        const double sig = 1.0 / (1.0 + exp(-bd));
        lam[i] = static_cast<float>(sig + eps);
    }
    if (i >= total_s)
        return;
    const int v = static_cast<int>(i % half);
    const long long rest = i / half;
    const int a = static_cast<int>(rest % kh);
    const long long kbc = rest / kh;
    const int c = static_cast<int>(kbc % channels);
    const long long kb = kbc / channels;
    const float *row =
        weight + ((kb * kernel_channels + (kernel_channels == 1 ? 0 : c)) * kh + a) * kw;
    Complex sum{{0.f, 0.f}, {0.f, 0.f}};
    for (int b = 0; b < kw; ++b) {
        const float wb = row[b];
        const Complex tw = converse2d::math::df_unpack(__ldg(&cw[b * half + v]));
        sum.re = df_add_fast(sum.re, df_mul_f(tw.re, wb));
        sum.im = df_add_fast(sum.im, df_mul_f(tw.im, wb));
    }
    s[i] = converse2d::math::df_pack(sum);
}

// Warp-coalesced df64 OTF synthesis:
//   - TRANSPOSE_UV == true:  fb_out[kbc, v, u] (u fastest). Each warp owns one
//     (kbc, v) column, loads s[kbc, 0..kh-1, v] once, folds odd-kh symmetric
//     pairs (S_c, A_k, D_k) once per column, and streams coalesced r[u] & fb[u].
//   - TRANSPOSE_UV == false: fb_out[kbc, u, v] (v fastest). Each warp owns one
//     (kbc, u) row, loads r[0..kh-1, u] once per warp, and streams coalesced s & fb.
//   - KH_STATIC in {3, 5, 7}: unrolled symmetric folding (2.33x-3.0x fewer df64 ops).
//   - KH_STATIC == 0: general runtime kh loop.
template <bool TRANSPOSE_UV, int KH_STATIC>
__global__ void otf_from_pair_kernel(const float4 *__restrict__ r,
                                     const float4 *__restrict__ s,
                                     float2 *__restrict__ fb_out,
                                     int planes, int kh_rt, int H, int half,
                                     const int *__restrict__ pred = nullptr) {
    if (pred && __ldg(pred) == 0)
        return;
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int global_warp = blockIdx.x * kWarpsPerBlock + warp_in_block;
    const int warp_stride = gridDim.x * kWarpsPerBlock;

    if constexpr (TRANSPOSE_UV) {
        const long long total_cols = static_cast<long long>(planes) * half;
        for (long long col = global_warp; col < total_cols; col += warp_stride) {
            const int v = static_cast<int>(col % half);
            const long long kbc = col / half;
            const int kh = KH_STATIC > 0 ? KH_STATIC : kh_rt;
            const float4 *s_col = s + kbc * kh * half + v;
            float2 *dst = fb_out + col * H;

            if constexpr (KH_STATIC == 3 || KH_STATIC == 5 || KH_STATIC == 7) {
                constexpr int C_MID = KH_STATIC / 2;
                const Complex sc = converse2d::math::df_unpack(__ldg(&s_col[C_MID * half]));
                Complex ak[C_MID], dk[C_MID];
#pragma unroll
                for (int k = 1; k <= C_MID; ++k) {
                    const Complex slo = converse2d::math::df_unpack(__ldg(&s_col[(C_MID - k) * half]));
                    const Complex shi = converse2d::math::df_unpack(__ldg(&s_col[(C_MID + k) * half]));
                    ak[k - 1] = {df_add_fast(slo.re, shi.re), df_add_fast(slo.im, shi.im)};
                    dk[k - 1] = {df_sub_fast(slo.im, shi.im), df_sub_fast(shi.re, slo.re)};
                }
                for (int u = lane; u < H; u += 32) {
                    Pair re = sc.re, im = sc.im;
#pragma unroll
                    for (int k = 1; k <= C_MID; ++k) {
                        const Complex rk = converse2d::math::df_unpack(__ldg(&r[(C_MID + k) * H + u]));
                        re = df_add_fast(re, df_add_fast(
                            converse2d::math::df_mul(rk.re, ak[k - 1].re),
                            converse2d::math::df_mul(rk.im, dk[k - 1].re)));
                        im = df_add_fast(im, df_add_fast(
                            converse2d::math::df_mul(rk.re, ak[k - 1].im),
                            converse2d::math::df_mul(rk.im, dk[k - 1].im)));
                    }
                    dst[u] = make_float2(converse2d::math::df_round(re),
                                         converse2d::math::df_round(im));
                }
            } else {
                for (int u = lane; u < H; u += 32) {
                    Complex fb{{0.f, 0.f}, {0.f, 0.f}};
                    for (int a = 0; a < kh; ++a) {
                        fb = converse2d::math::df_cmul_add(
                            converse2d::math::df_unpack(__ldg(&r[a * H + u])),
                            converse2d::math::df_unpack(__ldg(&s_col[a * half])), fb);
                    }
                    dst[u] = make_float2(converse2d::math::df_round(fb.re),
                                         converse2d::math::df_round(fb.im));
                }
            }
        }
    } else {
        const long long total_rows = static_cast<long long>(planes) * H;
        for (long long row = global_warp; row < total_rows; row += warp_stride) {
            const int u = static_cast<int>(row % H);
            const long long kbc = row / H;
            const int kh = KH_STATIC > 0 ? KH_STATIC : kh_rt;
            const float4 *s_plane = s + kbc * kh * half;
            float2 *dst = fb_out + row * half;

            if constexpr (KH_STATIC == 3 || KH_STATIC == 5 || KH_STATIC == 7) {
                constexpr int C_MID = KH_STATIC / 2;
                Complex rk[C_MID];
#pragma unroll
                for (int k = 1; k <= C_MID; ++k)
                    rk[k - 1] = converse2d::math::df_unpack(__ldg(&r[(C_MID + k) * H + u]));
                for (int v = lane; v < half; v += 32) {
                    const Complex sc = converse2d::math::df_unpack(__ldg(&s_plane[C_MID * half + v]));
                    Pair re = sc.re, im = sc.im;
#pragma unroll
                    for (int k = 1; k <= C_MID; ++k) {
                        const Complex slo = converse2d::math::df_unpack(__ldg(&s_plane[(C_MID - k) * half + v]));
                        const Complex shi = converse2d::math::df_unpack(__ldg(&s_plane[(C_MID + k) * half + v]));
                        const Pair ak_re = df_add_fast(slo.re, shi.re);
                        const Pair ak_im = df_add_fast(slo.im, shi.im);
                        const Pair dk_re = df_sub_fast(slo.im, shi.im);
                        const Pair dk_im = df_sub_fast(shi.re, slo.re);
                        re = df_add_fast(re, df_add_fast(
                            converse2d::math::df_mul(rk[k - 1].re, ak_re),
                            converse2d::math::df_mul(rk[k - 1].im, dk_re)));
                        im = df_add_fast(im, df_add_fast(
                            converse2d::math::df_mul(rk[k - 1].re, ak_im),
                            converse2d::math::df_mul(rk[k - 1].im, dk_im)));
                    }
                    dst[v] = make_float2(converse2d::math::df_round(re),
                                         converse2d::math::df_round(im));
                }
            } else {
                for (int v = lane; v < half; v += 32) {
                    Complex fb{{0.f, 0.f}, {0.f, 0.f}};
                    for (int a = 0; a < kh; ++a) {
                        fb = converse2d::math::df_cmul_add(
                            converse2d::math::df_unpack(__ldg(&r[a * H + u])),
                            converse2d::math::df_unpack(__ldg(&s_plane[a * half + v])), fb);
                    }
                    dst[v] = make_float2(converse2d::math::df_round(fb.re),
                                         converse2d::math::df_round(fb.im));
                }
            }
        }
    }
}

inline unsigned grid_256(int64_t n) {
    return static_cast<unsigned>((n + kBlockThreads - 1) / kBlockThreads);
}

// One resident wave (SM_count * max_active_blocks_per_SM) cached per device
// and kernel specialization. Limits empty-CTA launch/retire overhead on the
// predicated flag==0 fast path while saturating all SMs via grid-stride loop.
template <auto Kernel>
unsigned predicated_otf_grid(int dev, int64_t full_blocks) {
    static std::atomic<int> cap_cache[64]{};
    const bool cacheable = dev >= 0 && dev < 64;
    int cap = cacheable ? cap_cache[dev].load(std::memory_order_relaxed) : 0;
    if (cap <= 0) {
        int sms = 0, active = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
            cudaGetLastError();
            sms = 0;
        }
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &active, Kernel, kBlockThreads, 0) != cudaSuccess) {
            cudaGetLastError();
            active = 0;
        }
        if (sms > 0 && active > 0) {
            const int64_t prod = static_cast<int64_t>(sms) * active;
            cap = static_cast<int>(std::min<int64_t>(prod, INT_MAX));
            if (cacheable)
                cap_cache[dev].store(cap, std::memory_order_relaxed);
        }
    }
    const int64_t limited =
        cap > 0 ? std::min<int64_t>(full_blocks, static_cast<int64_t>(cap)) : full_blocks;
    return static_cast<unsigned>(std::max<int64_t>(1, std::min<int64_t>(limited, int64_t{UINT_MAX})));
}

template <bool TRANSPOSE_UV, int KH_STATIC>
void launch_otf_pair_spec(const float4 *r, const float4 *s, float2 *fb_out,
                          int planes, int kh, int H, int half,
                          const int *pred, int dev, cudaStream_t stream) {
    const int64_t total_warps =
        static_cast<int64_t>(planes) * (TRANSPOSE_UV ? half : H);
    if (total_warps <= 0)
        return;
    const int64_t full_blocks = (total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock;
    const unsigned grid = pred
        ? predicated_otf_grid<otf_from_pair_kernel<TRANSPOSE_UV, KH_STATIC>>(dev, full_blocks)
        : static_cast<unsigned>(std::min<int64_t>(full_blocks, int64_t{UINT_MAX}));
    otf_from_pair_kernel<TRANSPOSE_UV, KH_STATIC><<<grid, kBlockThreads, 0, stream>>>(
        r, s, fb_out, planes, kh, H, half, pred);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool TRANSPOSE_UV>
void launch_otf_pair_by_kh(const float4 *r, const float4 *s, float2 *fb_out,
                           int planes, int kh, int H, int half,
                           const int *pred, int dev, cudaStream_t stream) {
    switch (kh) {
    case 3:
        launch_otf_pair_spec<TRANSPOSE_UV, 3>(r, s, fb_out, planes, kh, H, half, pred, dev, stream);
        break;
    case 5:
        launch_otf_pair_spec<TRANSPOSE_UV, 5>(r, s, fb_out, planes, kh, H, half, pred, dev, stream);
        break;
    case 7:
        launch_otf_pair_spec<TRANSPOSE_UV, 7>(r, s, fb_out, planes, kh, H, half, pred, dev, stream);
        break;
    default:
        launch_otf_pair_spec<TRANSPOSE_UV, 0>(r, s, fb_out, planes, kh, H, half, pred, dev, stream);
        break;
    }
}

void launch_otf_from_pair(const at::Tensor &r, const at::Tensor &s, at::Tensor &fb,
                          int64_t planes, int64_t kh, int64_t H, int64_t half,
                          const int *pred, bool transpose_uv, int dev, cudaStream_t stream) {
    const auto *r_ptr = reinterpret_cast<const float4 *>(r.const_data_ptr<float>());
    const auto *s_ptr = reinterpret_cast<const float4 *>(s.const_data_ptr<float>());
    auto *fb_ptr = reinterpret_cast<float2 *>(fb.data_ptr());
    if (transpose_uv)
        launch_otf_pair_by_kh<true>(r_ptr, s_ptr, fb_ptr, static_cast<int>(planes),
                                    static_cast<int>(kh), static_cast<int>(H),
                                    static_cast<int>(half), pred, dev, stream);
    else
        launch_otf_pair_by_kh<false>(r_ptr, s_ptr, fb_ptr, static_cast<int>(planes),
                                     static_cast<int>(kh), static_cast<int>(H),
                                     static_cast<int>(half), pred, dev, stream);
}
} // namespace

std::pair<at::Tensor, at::Tensor> build_pair_tables_df64(
    const at::Tensor &weight, int64_t H, int64_t W, int64_t channels,
    const at::Tensor &bias, int64_t lam_C, double eps, at::Tensor *lam_out,
    const int *pred_if_nonzero) {
    auto source = weight.resolve_conj().resolve_neg().contiguous();
    const bool has_bias = bias.defined() && lam_out != nullptr && lam_C > 0;
    auto b = has_bias ? bias.resolve_conj().resolve_neg().contiguous() : at::Tensor();
    c10::cuda::CUDAGuard guard(source.device());
    auto stream = c10::cuda::getCurrentCUDAStream(source.get_device());
    const int64_t kb = source.size(0), kc = source.size(1);
    const int64_t kh = source.size(2), kw = source.size(3), half = W / 2 + 1;
    const int64_t planes = kb * channels;
    auto options = source.options();
    auto r = at::empty({kh, H, 4}, options);
    auto cw = at::empty({kw, half, 4}, options);
    auto s = at::empty({planes, kh, half, 4}, options);
    if (has_bias)
        *lam_out = at::empty({1, lam_C, 1, 1}, options.dtype(at::kFloat));
    const int64_t n_tw = kh * H + kw * half;
    pair_twiddles_kernel<<<grid_256(n_tw), kBlockThreads, 0, stream>>>(
        reinterpret_cast<float4 *>(r.data_ptr<float>()),
        reinterpret_cast<float4 *>(cw.data_ptr<float>()),
        static_cast<int>(kh), static_cast<int>(kw),
        static_cast<int>(H), static_cast<int>(W), static_cast<int>(half),
        pred_if_nonzero);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const int64_t sums = planes * kh * half;
    const int64_t launch_n = std::max(sums, has_bias ? lam_C : int64_t{0});
    column_sums_kernel<<<grid_256(launch_n), kBlockThreads, 0, stream>>>(
        source.const_data_ptr<float>(),
        has_bias ? b.const_data_ptr<float>() : nullptr,
        reinterpret_cast<const float4 *>(cw.const_data_ptr<float>()),
        reinterpret_cast<float4 *>(s.data_ptr<float>()),
        has_bias ? lam_out->data_ptr<float>() : nullptr,
        sums, has_bias ? lam_C : 0,
        static_cast<int>(channels), static_cast<int>(kc),
        static_cast<int>(kh), static_cast<int>(kw), static_cast<int>(half),
        eps, pred_if_nonzero);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {r, s};
}

at::Tensor build_otf_df64_if(
    const at::Tensor &weight, int64_t H, int64_t W,
    const at::Tensor &pred_if_nonzero, bool transpose_uv) {
    auto source = weight.resolve_conj().resolve_neg().contiguous();
    const int64_t kb = source.size(0), kc = source.size(1);
    const int64_t kh = source.size(2), kw = source.size(3), half = W / 2 + 1;
    TORCH_CHECK(kh * kw <= kMaxDf64Taps && H <= kMaxDf64Dim && W <= kMaxDf64Dim,
                "build_otf_df64_if requires kh*kw <= 64 and H, W <= 2^22");
    c10::cuda::CUDAGuard guard(source.device());
    const int dev = source.get_device();
    auto stream = c10::cuda::getCurrentCUDAStream(dev);
    const int *pred = pred_if_nonzero.defined() ? pred_if_nonzero.const_data_ptr<int>() : nullptr;
    auto [r, s] = build_pair_tables_df64(source, H, W, kc, at::Tensor(), 0, 0.0, nullptr, pred);
    auto fb = transpose_uv
        ? at::empty({kb, kc, half, H}, source.options().dtype(at::kComplexFloat))
        : at::empty({kb, kc, H, half}, source.options().dtype(at::kComplexFloat));
    if (fb.numel() > 0) {
        launch_otf_from_pair(r, s, fb, kb * kc, kh, H, half, pred, transpose_uv, dev, stream);
    }
    return fb;
}

std::pair<at::Tensor, at::Tensor> build_otf_and_lam(
    const at::Tensor &weight, const at::Tensor &bias,
    int64_t H, int64_t W, int64_t C, double eps, bool force_fp64, bool transpose_uv) {
    auto source = weight.resolve_conj().resolve_neg().contiguous();
    const int64_t kb = source.size(0), kc = source.size(1);
    const int64_t kh = source.size(2), kw = source.size(3), half = W / 2 + 1;
    const bool has_bias = bias.defined();
    at::Tensor lam;
    if (!force_fp64 && kh * kw <= kMaxDf64Taps && H <= kMaxDf64Dim && W <= kMaxDf64Dim) {
        c10::cuda::CUDAGuard guard(source.device());
        const int dev = source.get_device();
        auto stream = c10::cuda::getCurrentCUDAStream(dev);
        auto [r, s] = build_pair_tables_df64(source, H, W, kc, bias, C, eps, has_bias ? &lam : nullptr);
        auto fb = transpose_uv
            ? at::empty({kb, kc, half, H}, source.options().dtype(at::kComplexFloat))
            : at::empty({kb, kc, H, half}, source.options().dtype(at::kComplexFloat));
        if (fb.numel() > 0) {
            launch_otf_from_pair(r, s, fb, kb * kc, kh, H, half, nullptr, transpose_uv, dev, stream);
        }
        return {fb, lam};
    }
    auto otf64 = at::constant_pad_nd(source.to(at::kDouble), {0, W - kw, 0, H - kh}, 0);
    otf64 = at::roll(otf64, {-(kh / 2), -(kw / 2)}, {-2, -1});
    auto fb = at::fft_rfft2(otf64).to(at::kComplexFloat);
    if (transpose_uv)
        fb = fb.transpose(-2, -1).contiguous();
    if (has_bias) {
        auto b = bias.resolve_conj().resolve_neg().contiguous();
        lam = (at::sigmoid(b.to(at::kDouble) - 9.0) + eps).to(at::kFloat).view({1, C, 1, 1});
    }
    return {fb, lam};
}

} // namespace converse2d::otf
