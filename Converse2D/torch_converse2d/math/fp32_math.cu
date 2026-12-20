// Single-TU instantiation of check_alias_taps_safe_kernel (6 instances total).
// Previously defined inline in core/fp32_math.cuh, causing nvcc to emit the same
// 6 kernels into all 17 CUDA translation units that included it (96 redundant).
#include "fp32_math.cuh"

namespace converse2d::taps_detail {

template <int SCALE, int KH>
__global__ void check_alias_taps_safe_kernel(
    const float2 *__restrict__ tab,
    const float2 *__restrict__ twid,
    const float *__restrict__ lam,
    int *__restrict__ needs_df64,
    int64_t total, int64_t out_channels, int64_t C,
    int64_t H, int64_t W) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total)
        return;
    const int64_t lr_w = W / 2 + 1;
    const int64_t w = i % lr_w;
    const int64_t rest = i / lr_w;
    const int64_t h = rest % H;
    const int64_t kbc = rest / H;
    const bool has_per_ch_lam = (lam != nullptr) && (out_channels == C);
    const float lam_c = has_per_ch_lam ? __ldg(&lam[kbc % out_channels]) : 0.0f;
    bool bad = has_per_ch_lam && !(isfinite(lam_c) && lam_c > 0.0f);
    const int64_t Ws = W * SCALE;
    const int64_t Ws_half = Ws / 2;
    const int64_t hr_w = Ws_half + 1;
    float pw_sum = 0.0f;
    float m_max = 0.0f;
#pragma unroll
    for (int dj = 0; dj < SCALE; ++dj) {
        const int64_t ww = w + dj * W;
        const bool mirrored = ww > Ws_half;
        const int64_t v_stored = mirrored ? (Ws - ww) : ww;
        const size_t col = static_cast<size_t>(kbc) * hr_w + v_stored;
        float2 ctab[KH];
        ctab[0] = __ldg(&tab[col * KH]);
        if (mirrored) ctab[0].y = -ctab[0].y;
#pragma unroll
        for (int k = 1; k <= KH / 2; ++k) {
            float2 ak = __ldg(&tab[col * KH + 2 * k - 1]);
            float2 dk = __ldg(&tab[col * KH + 2 * k]);
            if (mirrored) { ak.y = -ak.y; dk.x = -dk.x; }
            ctab[2 * k - 1] = ak;
            ctab[2 * k] = dk;
        }
        const float m = taps_l1_bound<KH>(ctab);
        if (!isfinite(m)) bad = true;
        m_max = fmaxf(m_max, m);
#pragma unroll
        for (int di = 0; di < SCALE; ++di) {
            const float2 tw = __ldg(&twid[h + di * H]);
            const float2 fb = eval_taps<KH>(ctab, tw);
            pw_sum = fmaf(fb.x, fb.x, fmaf(fb.y, fb.y, pw_sum));
        }
    }
    const float pw_mean = pw_sum * (1.0f / static_cast<float>(SCALE * SCALE));
    const float den = pw_mean + lam_c;
    if (bad || !isfinite(den) || (den + sqrtf(pw_mean) < kTapsCheckRatio * m_max)) {
        const unsigned active = __activemask();
        if ((static_cast<int>(threadIdx.x) & 31) == __ffs(static_cast<int>(active)) - 1) {
            atomicOr(needs_df64, 1);
        }
    }
}

void launch_check_alias_taps_safe(
    const float2 *tab, const float2 *twid, const float *lam, int *needs_df64,
    int64_t kb, int64_t out_channels, int64_t C, int64_t H, int64_t W,
    int64_t scale, int64_t kh, cudaStream_t stream) {
    const int64_t total = kb * out_channels * H * (W / 2 + 1);
    if (total <= 0) return;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    if (scale == 1) {
        if (kh == 3) check_alias_taps_safe_kernel<1, 3><<<blocks, 256, 0, stream>>>(tab, twid, lam, needs_df64, total, out_channels, C, H, W);
        else if (kh == 5) check_alias_taps_safe_kernel<1, 5><<<blocks, 256, 0, stream>>>(tab, twid, lam, needs_df64, total, out_channels, C, H, W);
        else if (kh == 7) check_alias_taps_safe_kernel<1, 7><<<blocks, 256, 0, stream>>>(tab, twid, lam, needs_df64, total, out_channels, C, H, W);
    } else if (scale == 2) {
        if (kh == 3) check_alias_taps_safe_kernel<2, 3><<<blocks, 256, 0, stream>>>(tab, twid, lam, needs_df64, total, out_channels, C, H, W);
        else if (kh == 5) check_alias_taps_safe_kernel<2, 5><<<blocks, 256, 0, stream>>>(tab, twid, lam, needs_df64, total, out_channels, C, H, W);
        else if (kh == 7) check_alias_taps_safe_kernel<2, 7><<<blocks, 256, 0, stream>>>(tab, twid, lam, needs_df64, total, out_channels, C, H, W);
    } else if (scale == 3) {
        if (kh == 3) check_alias_taps_safe_kernel<3, 3><<<blocks, 256, 0, stream>>>(tab, twid, lam, needs_df64, total, out_channels, C, H, W);
        else if (kh == 5) check_alias_taps_safe_kernel<3, 5><<<blocks, 256, 0, stream>>>(tab, twid, lam, needs_df64, total, out_channels, C, H, W);
        else if (kh == 7) check_alias_taps_safe_kernel<3, 7><<<blocks, 256, 0, stream>>>(tab, twid, lam, needs_df64, total, out_channels, C, H, W);
    }
}

} // namespace converse2d::taps_detail
