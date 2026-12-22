#pragma once
// Shared device helpers and cuFFTDx row/column descriptors for Polyphase
// nearest-prior inference and training kernels (kh, kw <= 7, s in {2, 3, 4}).
#include "../../math/compensated_math.cuh"
#include "../../runtime/mixed_io.h"
#include <cuda_runtime.h>
#ifdef CONVERSE2D_WITH_CUFFTDX
#include "../../runtime/cufftdx_s1.cuh"
#include <type_traits>
#endif

namespace converse2d::polyphase_common {

inline bool valid_dx_dim(int n) {
    return n == 32 || n == 48 || n == 64 || n == 96 || n == 128 || n == 192 || n == 256;
}

template <typename KernelFn>
inline KernelStageAttrs fill_stage_attrs(KernelFn fn, int threads, int dyn_smem, int rows_or_cols) {
    KernelStageAttrs a{};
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

// For kh <= 7: S >= 3 only has vertical offsets p in {-1, 0, 1} (3 pre-combined
// slots: hp[0], sum02=hp[-1]+hp[1], diff02=hp[1]-hp[-1]); S == 2 adds p == 2.
template <int S>
constexpr int kStoredSlots = (S == 2) ? 4 : 3;

#ifdef __CUDACC__
// Compute horizontal 1D polyphase DFT for ONE phase (a, b_ph) in pure-FP32 49-bit df64
// using column-invariant base twiddle tw1 = exp(-2*pi*i*w/W) (kh, kw <= 7, s in {2, 3, 4}).
template <int S>
__device__ __forceinline__ void build_horizontal_hp_phase_df64(
    float4 *dst_phase, const float *s_k, float4 tw1, int kh, int kw, int pid) {
    using namespace converse2d::math;
    const int a = pid / S;
    const int b_ph = pid - a * S;
    const int cy = kh / 2;
    const int cx = kw / 2;
    const int i0 = nonneg_mod(cy - a, S);
    const int j0 = nonneg_mod(cx - b_ph, S);

    const float4 tw_m1 = make_float4(tw1.x, tw1.y, -tw1.z, -tw1.w);
    const float4 tw_0 = make_float4(1.0f, 0.0f, 0.0f, 0.0f);
    [[maybe_unused]] float4 tw_2 = tw_0;
    if constexpr (S == 2) {
        const float2 tw1_r = make_float2(tw1.x, tw1.y);
        const float2 tw1_i = make_float2(tw1.z, tw1.w);
        const float2 tw2_r = pair_sub(pair_mul(tw1_r, tw1_r), pair_mul(tw1_i, tw1_i));
        const float2 tw1_ri = pair_mul(tw1_r, tw1_i);
        const float2 tw2_i = make_float2(__fadd_rn(tw1_ri.x, tw1_ri.x), __fadd_rn(tw1_ri.y, tw1_ri.y));
        tw_2 = make_float4(tw2_r.x, tw2_r.y, tw2_i.x, tw2_i.y);
    }

    float2 p0_r = make_float2(0.0f, 0.0f), p0_i = make_float2(0.0f, 0.0f);
    float2 s02_r = make_float2(0.0f, 0.0f), s02_i = make_float2(0.0f, 0.0f);
    float2 d02_r = make_float2(0.0f, 0.0f), d02_i = make_float2(0.0f, 0.0f);
    [[maybe_unused]] float2 p2_r = make_float2(0.0f, 0.0f), p2_i = make_float2(0.0f, 0.0f);

    const int t0 = (j0 - cx + b_ph) / S;
    int p = (i0 - cy + a) / S;
    for (int i = i0; i < kh; i += S, ++p) {
        float2 row_r = make_float2(0.0f, 0.0f);
        float2 row_i = make_float2(0.0f, 0.0f);
        int t = t0;
        for (int j = j0; j < kw; j += S, ++t) {
            const float wv = s_k[i * kw + j];
            float4 tw;
            if (t == 0) tw = tw_0;
            else if (t == 1) tw = tw1;
            else if constexpr (S == 2) tw = (t == -1) ? tw_m1 : tw_2;
            else tw = tw_m1;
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

// Fast-path FP32 vertical phase DFT using exact-rounded hi components of s_hp & s_th.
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

// Reconstruct H_{a,b}(h, w) in 49-bit df64 on FP32 FMA pipes.
template <int S>
__device__ __forceinline__ void eval_phase_h_df64(
    const float4 *hp_base, float2 cs, float2 sn, bool has_p2,
    float2 &h_re, float2 &h_im) {
    using namespace converse2d::math;
    const float4 s0 = hp_base[0];
    const float4 s1 = hp_base[1];
    const float4 s2 = hp_base[2];
    h_re = pair_add(make_float2(s0.x, s0.y), pair_mul(make_float2(s1.x, s1.y), cs));
    h_re = pair_sub(h_re, pair_mul(make_float2(s2.z, s2.w), sn));
    h_im = pair_add(make_float2(s0.z, s0.w), pair_mul(make_float2(s1.z, s1.w), cs));
    h_im = pair_add(h_im, pair_mul(make_float2(s2.x, s2.y), sn));
    if constexpr (S == 2) {
        if (has_p2) {
            const float4 s3 = hp_base[3];
            if (s3.x != 0.0f || s3.y != 0.0f || s3.z != 0.0f || s3.w != 0.0f) {
                const float2 c2 = pair_sub(pair_mul(cs, cs), pair_mul(sn, sn));
                const float2 cs_sn = pair_mul(cs, sn);
                const float2 s2_tw = make_float2(cs_sn.x + cs_sn.x, cs_sn.y + cs_sn.y);
                const float2 h3r = make_float2(s3.x, s3.y);
                const float2 h3i = make_float2(s3.z, s3.w);
                h_re = pair_add(h_re, pair_sub(pair_mul(h3r, c2), pair_mul(h3i, s2_tw)));
                h_im = pair_add(h_im, pair_add(pair_mul(h3r, s2_tw), pair_mul(h3i, c2)));
            }
        }
    }
}
#endif // __CUDACC__

#ifdef CONVERSE2D_WITH_CUFFTDX
constexpr unsigned kArch = CONVERSE2D_DX_ARCH;

template <unsigned N> struct RowCfg;
template <> struct RowCfg<32>  { static constexpr unsigned EPT = 4,  F = 16; };
template <> struct RowCfg<48>  { static constexpr unsigned EPT = 0,  F = 16; };
template <> struct RowCfg<64>  { static constexpr unsigned EPT = 4,  F = 16; };
template <> struct RowCfg<96>  { static constexpr unsigned EPT = 6,  F = 8;  };
template <> struct RowCfg<128> { static constexpr unsigned EPT = 8,  F = 8;  };
template <> struct RowCfg<192> { static constexpr unsigned EPT = 12, F = 4;  };
template <> struct RowCfg<256> { static constexpr unsigned EPT = 8,  F = 4;  };

template <unsigned N>
constexpr bool kPolyRowFolded = (N & (N - 1u)) == 0u;

template <unsigned N> struct ColCfg;
template <> struct ColCfg<32>  { static constexpr unsigned EPT = 4,  F = 16; };
template <> struct ColCfg<48>  { static constexpr unsigned EPT = 6,  F = 8;  }; // FactorizedColumnFFT (6x8 -> 0 spills)
template <> struct ColCfg<64>  { static constexpr unsigned EPT = 8,  F = 8;  };
template <> struct ColCfg<96>  { static constexpr unsigned EPT = 6,  F = 8;  };
template <> struct ColCfg<128> { static constexpr unsigned EPT = 8,  F = 8;  };
template <> struct ColCfg<192> { static constexpr unsigned EPT = 12, F = 4;  };
template <> struct ColCfg<256> { static constexpr unsigned EPT = 8,  F = 4;  };

template <unsigned N, cufftdx::fft_type Type, unsigned F_override = 0>
struct MakeRowFFT {
    static constexpr unsigned EPT = RowCfg<N>::EPT;
    static constexpr unsigned F = (F_override > 0) ? F_override : RowCfg<N>::F;
    static constexpr bool kFolded = (F_override == 0) && kPolyRowFolded<N>;
    using RealOpt = std::conditional_t<
        kFolded,
        cufftdx::RealFFTOptions<cufftdx::complex_layout::natural, cufftdx::real_mode::folded>,
        cufftdx::RealFFTOptions<cufftdx::complex_layout::natural, cufftdx::real_mode::normal>>;
    using BaseNoEpt = decltype(
        cufftdx::Block() + cufftdx::Size<N>() + cufftdx::Type<Type>() + RealOpt() +
        cufftdx::Precision<float>() + cufftdx::FFTsPerBlock<F>() + cufftdx::SM<kArch>());
    using type = std::conditional_t<
        (EPT > 0),
        decltype(BaseNoEpt() + cufftdx::ElementsPerThread<(EPT > 0 ? EPT : 1)>()),
        BaseNoEpt>;
};

template <unsigned H, cufftdx::fft_direction Dir>
using MakeColFFT = typename converse2d::dx::ColumnFFT<H, ColCfg<H>::EPT, ColCfg<H>::F, kArch, Dir>::type;
#endif // CONVERSE2D_WITH_CUFFTDX

} // namespace converse2d::polyphase_common
