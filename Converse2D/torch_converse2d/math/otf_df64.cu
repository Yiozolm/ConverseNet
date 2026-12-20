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
using Complex = converse2d::math::Df64Complex;

__global__ void row_twiddles_kernel(float4 *__restrict__ r, long long kh, long long H,
                                    const int *__restrict__ pred = nullptr) {
    if (pred && __ldg(pred) == 0)
        return;
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= kh * H)
        return;
    const long long a = i / H, u = i - a * H;
    const long long m = (u * (a - kh / 2)) % H;
    r[i] = converse2d::math::df_pack(converse2d::math::df_twiddle_neg(m < 0 ? m + H : m, H));
}

__global__ void column_sums_kernel(const float *__restrict__ weight,
                                   const float *__restrict__ bias,
                                   float4 *__restrict__ s,
                                   float *__restrict__ lam,
                                   long long total_s, long long lam_c,
                                   long long channels, long long kernel_channels,
                                   long long kh, long long kw,
                                   long long W, long long half, double eps,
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
    const long long v = i % half, rest = i / half;
    const long long a = rest % kh, kbc = rest / kh;
    const long long c = kbc % channels, kb = kbc / channels;
    const float *row =
        weight + ((kb * kernel_channels + (kernel_channels == 1 ? 0 : c)) * kh + a) * kw;
    Complex sum{{0.f, 0.f}, {0.f, 0.f}};
    for (long long b = 0; b < kw; ++b) {
        const long long m = (v * (b - kw / 2)) % W;
        sum = converse2d::math::df_cmul_add(
            {{row[b], 0.f}, {0.f, 0.f}},
            converse2d::math::df_twiddle_neg(m < 0 ? m + W : m, W), sum);
    }
    s[i] = converse2d::math::df_pack(sum);
}

constexpr int kBlockThreads = 256;

// Coalesced half-spectrum OTF[kbc, u, v] (or [kbc, v, u] when transpose_uv is true).
__global__ void otf_from_pair_kernel(const float4 *__restrict__ r,
                                     const float4 *__restrict__ s,
                                     float2 *__restrict__ fb_out,
                                     long long total, long long kh,
                                     long long H, long long half,
                                     const int *__restrict__ pred = nullptr,
                                     bool transpose_uv = false) {
    if (pred && __ldg(pred) == 0)
        return;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += stride) {
        long long u, v, kbc;
        if (transpose_uv) {
            u = i % H;
            const long long rest = i / H;
            v = rest % half;
            kbc = rest / half;
        } else {
            v = i % half;
            const long long rest = i / half;
            u = rest % H;
            kbc = rest / H;
        }
        const float4 *column = s + kbc * kh * half + v;
        Complex fb{{0.f, 0.f}, {0.f, 0.f}};
        for (long long a = 0; a < kh; ++a)
            fb = converse2d::math::df_cmul_add(
                converse2d::math::df_unpack(r[a * H + u]),
                converse2d::math::df_unpack(column[a * half]), fb);
        fb_out[i] = make_float2(converse2d::math::df_round(fb.re),
                                converse2d::math::df_round(fb.im));
    }
}

inline unsigned grid_256(int64_t n) {
    return static_cast<unsigned>((n + kBlockThreads - 1) / kBlockThreads);
}

// One resident wave (SM_count * max_active_blocks_per_SM) cached per device.
// Limits empty-CTA launch/retire overhead on the predicated flag==0 fast path
// while keeping every SM saturated via the grid-stride loop when flag!=0.
// Unconditional callers (build_otf_and_lam) keep the full grid_256 launch.
unsigned predicated_otf_grid(int dev, int64_t n) {
    const int64_t full = (n + kBlockThreads - 1) / kBlockThreads;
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
                &active, otf_from_pair_kernel, kBlockThreads, 0) != cudaSuccess) {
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
    const int64_t limited = cap > 0 ? std::min<int64_t>(full, static_cast<int64_t>(cap)) : full;
    return static_cast<unsigned>(std::min<int64_t>(limited, int64_t{UINT_MAX}));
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
    auto s = at::empty({planes, kh, half, 4}, options);
    if (has_bias)
        *lam_out = at::empty({1, lam_C, 1, 1}, options.dtype(at::kFloat));
    row_twiddles_kernel<<<grid_256(kh * H), 256, 0, stream>>>(
        reinterpret_cast<float4 *>(r.data_ptr<float>()), kh, H, pred_if_nonzero);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const int64_t sums = planes * kh * half;
    const int64_t launch_n = std::max(sums, has_bias ? lam_C : int64_t{0});
    column_sums_kernel<<<grid_256(launch_n), 256, 0, stream>>>(
        source.const_data_ptr<float>(),
        has_bias ? b.const_data_ptr<float>() : nullptr,
        reinterpret_cast<float4 *>(s.data_ptr<float>()),
        has_bias ? lam_out->data_ptr<float>() : nullptr,
        sums, has_bias ? lam_C : 0, channels, kc, kh, kw, W, half, eps, pred_if_nonzero);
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
    auto stream = c10::cuda::getCurrentCUDAStream(source.get_device());
    const int *pred = pred_if_nonzero.defined() ? pred_if_nonzero.const_data_ptr<int>() : nullptr;
    auto [r, s] = build_pair_tables_df64(source, H, W, kc, at::Tensor(), 0, 0.0, nullptr, pred);
    auto fb = transpose_uv
        ? at::empty({kb, kc, half, H}, source.options().dtype(at::kComplexFloat))
        : at::empty({kb, kc, H, half}, source.options().dtype(at::kComplexFloat));
    if (fb.numel() > 0) {
        const unsigned grid = pred ? predicated_otf_grid(source.get_device(), fb.numel())
                                   : grid_256(fb.numel());
        otf_from_pair_kernel<<<grid, kBlockThreads, 0, stream>>>(
            reinterpret_cast<const float4 *>(r.const_data_ptr<float>()),
            reinterpret_cast<const float4 *>(s.const_data_ptr<float>()),
            reinterpret_cast<float2 *>(fb.data_ptr()), fb.numel(), kh, H, half, pred, transpose_uv);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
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
        auto stream = c10::cuda::getCurrentCUDAStream(source.get_device());
        auto [r, s] = build_pair_tables_df64(source, H, W, kc, bias, C, eps, has_bias ? &lam : nullptr);
        auto fb = transpose_uv
            ? at::empty({kb, kc, half, H}, source.options().dtype(at::kComplexFloat))
            : at::empty({kb, kc, H, half}, source.options().dtype(at::kComplexFloat));
        otf_from_pair_kernel<<<grid_256(fb.numel()), 256, 0, stream>>>(
            reinterpret_cast<const float4 *>(r.const_data_ptr<float>()),
            reinterpret_cast<const float4 *>(s.const_data_ptr<float>()),
            reinterpret_cast<float2 *>(fb.data_ptr()), fb.numel(), kh, H, half, nullptr, transpose_uv);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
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
