// Alias-coupled three-pass cuFFTDx column fusion for s in {2, 3}
// (fixed_filter_launch.h). Supports explicit prior x0 and implicit nearest prior
// (when taps.uz != nullptr) with register-vertical alias reduction and G=4 sector alignment.
// No ATen headers; see fixed_filter_launch.h.
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#include "fixed_filter_launch.h"

#include <algorithm>

#ifdef CONVERSE2D_WITH_CUFFTDX
#include "dx_alias_kernels.cuh"

#ifndef CONVERSE2D_FIXED_FILTER_SM
#define CONVERSE2D_FIXED_FILTER_SM 800
#endif

namespace converse2d::fixed_filter {
namespace {
namespace dx = converse2d::dx;
constexpr unsigned ARCH = CONVERSE2D_FIXED_FILTER_SM;

using AliasS2H16 = dx::AliasColumn<16, 2, 8, ARCH, 4>;
using AliasS2H32 = dx::AliasColumn<32, 2, 8, ARCH, 4>;
using AliasS2H48 = dx::AliasColumn<48, 2, 8, ARCH, 6>;
using AliasS2H64 = dx::AliasColumn<64, 2, 8, ARCH, 8>;
using AliasS2H96 = dx::AliasColumn<96, 2, 4, ARCH, 12>;
using AliasS2H128 = dx::AliasColumn<128, 2, 4, ARCH, 8>;
using AliasS2H192 = dx::AliasColumn<192, 2, 4, ARCH, 12>;
using AliasS2H200 = dx::AliasColumn<200, 2, 4, ARCH, 10>;
using AliasS2H256 = dx::AliasColumn<256, 2, 4, ARCH, 8>;
using AliasS2H384 = dx::AliasColumn<384, 2, 4, ARCH, 12>;
using AliasS2H512 = dx::AliasColumn<512, 2, 4, ARCH, 16>;
using AliasS2H768 = dx::AliasColumn<768, 2, 4, ARCH, 24>;
using AliasS2H1024 = dx::AliasColumn<1024, 2, 4, ARCH, 16>;

using AliasS3H27 = dx::AliasColumn<27, 3, 4, ARCH, 9>;
using AliasS3H30 = dx::AliasColumn<30, 3, 8, ARCH, 6>;
using AliasS3H48 = dx::AliasColumn<48, 3, 4, ARCH, 6>;
using AliasS3H96 = dx::AliasColumn<96, 3, 4, ARCH, 6>;
using AliasS3H108 = dx::AliasColumn<108, 3, 4, ARCH, 12>;
using AliasS3H144 = dx::AliasColumn<144, 3, 4, ARCH, 12>;
using AliasS3H192 = dx::AliasColumn<192, 3, 4, ARCH, 12>;
using AliasS3H288 = dx::AliasColumn<288, 3, 4, ARCH, 12>;
using AliasS3H300 = dx::AliasColumn<300, 3, 4, ARCH, 12>;
using AliasS3H384 = dx::AliasColumn<384, 3, 4, ARCH, 12>;
using AliasS3H576 = dx::AliasColumn<576, 3, 4, ARCH, 24>;
using AliasS3H768 = dx::AliasColumn<768, 3, 4, ARCH, 24>;
using AliasS3H1152 = dx::AliasColumn<1152, 3, 2, ARCH, 24>;
using AliasS3H1536 = dx::AliasColumn<1536, 3, 2, ARCH, 24>;

template <class P, int KH, bool NEAREST>
cudaError_t launch_alias_col_kh(void *z, const void *fy, int64_t planes,
                                int64_t channels, int64_t h, int64_t w,
                                bool batch_kernels, int64_t plane_offset,
                                cudaStream_t stream, const TapTables &taps,
                                int dev) {
    if (planes < 0)
        return cudaErrorInvalidValue;
    if (planes == 0)
        return cudaSuccess;
    constexpr unsigned smem = NEAREST ? P::nearest_smem_bytes : P::smem_bytes;
    cudaError_t error;
    const auto kernel = [&] {
        if constexpr (NEAREST)
            return dx::configure_kernel<dx::alias_nearest_column_taps<P, KH>>(error, smem, stream, dev);
        else
            return dx::configure_kernel<dx::alias_column_taps<P, KH>>(error, smem, stream, dev);
    }();
    if (error)
        return error;
    const int64_t hs = h * P::S, ws = w * P::S, p = pitch(ws);
    dx::AliasColArgs a{};
    a.tab = static_cast<const float2 *>(taps.tab);
    a.twid = static_cast<const float2 *>(taps.twid);
    a.uz = static_cast<const float2 *>(taps.uz);
    a.lamv = taps.lamv;
    a.pitch = static_cast<unsigned>(p);
    a.H = static_cast<unsigned>(h);
    a.W = static_cast<unsigned>(w);
    a.lr_half = static_cast<unsigned>(w / 2 + 1);
    a.hr_half = static_cast<unsigned>(ws / 2 + 1);
    a.channels = static_cast<unsigned>(channels);
    a.inv_hw = static_cast<float>(1.0 / (static_cast<double>(hs) * static_cast<double>(ws)));
    a.batch_kernels = batch_kernels;
    const unsigned groups = (a.lr_half + P::G_ - 1) / P::G_;
    auto *z_base = static_cast<float2 *>(z);
    auto *fy_base = static_cast<const float2 *>(fy);
    for (int64_t done = 0; done < planes; done += kMaxGridY) {
        const int64_t step = std::min(kMaxGridY, planes - done);
        a.z = z_base + done * hs * p;
        a.fy = fy_base + done * h * a.lr_half;
        a.plane_offset = static_cast<unsigned>(plane_offset + done);
        const dim3 grid(groups, static_cast<unsigned>(step));
        kernel<<<grid, P::block_dim, smem, stream>>>(a);
        if (const cudaError_t err = cudaGetLastError())
            return err;
    }
    return cudaSuccess;
}

template <class P, bool NEAREST>
cudaError_t launch_alias_col(void *z, const void *fy, int64_t planes,
                             int64_t channels, int64_t h, int64_t w,
                             bool batch_kernels, int64_t plane_offset,
                             cudaStream_t stream, const TapTables &taps,
                             int dev) {
    switch (taps.kh) {
    case 3: return launch_alias_col_kh<P, 3, NEAREST>(z, fy, planes, channels, h, w, batch_kernels, plane_offset, stream, taps, dev);
    case 5: return launch_alias_col_kh<P, 5, NEAREST>(z, fy, planes, channels, h, w, batch_kernels, plane_offset, stream, taps, dev);
    case 7: return launch_alias_col_kh<P, 7, NEAREST>(z, fy, planes, channels, h, w, batch_kernels, plane_offset, stream, taps, dev);
    default: return cudaErrorInvalidValue;
    }
}

template <bool NEAREST, class Result, class Visitor>
Result visit_alias_column(int64_t Hs, int64_t scale, Result fallback, Visitor visit) {
    if (scale == 2) {
        switch (Hs) {
        case 16: return visit(AliasS2H16{});
        case 32: return visit(AliasS2H32{});
        case 48: return visit(AliasS2H48{});
        case 64: return visit(AliasS2H64{});
        case 96: return visit(AliasS2H96{});
        case 128: return visit(AliasS2H128{});
        case 192: return visit(AliasS2H192{});
        case 200: return visit(AliasS2H200{});
        case 256: return visit(AliasS2H256{});
        case 384: return visit(AliasS2H384{});
        case 512: return visit(AliasS2H512{});
        case 768: return visit(AliasS2H768{});
        case 1024: return visit(AliasS2H1024{});
        }
    }
    if (scale == 3) {
        if constexpr (NEAREST) {
            switch (Hs) {
            case 108: return visit(AliasS3H108{});
            case 1152: return visit(AliasS3H1152{});
            case 1536: return visit(AliasS3H1536{});
            }
        }
        switch (Hs) {
        case 27: return visit(AliasS3H27{});
        case 30: return visit(AliasS3H30{});
        case 48: return visit(AliasS3H48{});
        case 96: return visit(AliasS3H96{});
        case 144: return visit(AliasS3H144{});
        case 192: return visit(AliasS3H192{});
        case 288: return visit(AliasS3H288{});
        case 300: return visit(AliasS3H300{});
        case 384: return visit(AliasS3H384{});
        case 576: return visit(AliasS3H576{});
        case 768: return visit(AliasS3H768{});
        }
    }
    return fallback;
}
} // namespace

bool alias_supported(int64_t hs, int64_t ws, int64_t scale, bool nearest) {
    return alias_smem(hs, ws, scale, nearest) > 0;
}

int64_t alias_smem(int64_t hs, int64_t ws, int64_t scale, bool nearest) {
    if ((scale != 2 && scale != 3) || ws < 2 * scale || hs % scale != 0 || ws % scale != 0)
        return 0;
    if (nearest)
        return visit_alias_column<true>(hs, scale, int64_t{0}, [](auto shape) {
            return static_cast<int64_t>(decltype(shape)::nearest_smem_bytes);
        });
    return visit_alias_column<false>(hs, scale, int64_t{0}, [](auto shape) {
        return static_cast<int64_t>(decltype(shape)::smem_bytes);
    });
}

int64_t alias_groups(int64_t hs, int64_t ws, int64_t scale, bool nearest) {
    if ((scale != 2 && scale != 3) || ws < 2 * scale || hs % scale != 0 || ws % scale != 0)
        return 0;
    const auto groups = [ws, scale](auto shape) {
        constexpr int64_t G = decltype(shape)::G_;
        return (ws / scale / 2 + G) / G;
    };
    return nearest ? visit_alias_column<true>(hs, scale, int64_t{0}, groups)
                   : visit_alias_column<false>(hs, scale, int64_t{0}, groups);
}

cudaError_t launch_alias_column(void *z, const void *fy, int64_t planes,
                                int64_t channels, int64_t h, int64_t w,
                                int64_t scale, bool batch_kernels,
                                int64_t plane_offset, cudaStream_t stream,
                                const TapTables &taps, int dev) {
    const int64_t hs = h * scale;
    if (taps.uz)
        return visit_alias_column<true>(hs, scale, cudaErrorInvalidValue, [&](auto shape) {
            return launch_alias_col<decltype(shape), true>(
                z, fy, planes, channels, h, w, batch_kernels, plane_offset, stream, taps, dev);
        });
    return visit_alias_column<false>(hs, scale, cudaErrorInvalidValue, [&](auto shape) {
        return launch_alias_col<decltype(shape), false>(
            z, fy, planes, channels, h, w, batch_kernels, plane_offset, stream, taps, dev);
    });
}
} // namespace converse2d::fixed_filter
#else
namespace converse2d::fixed_filter {
bool alias_supported(int64_t, int64_t, int64_t, bool) { return false; }
int64_t alias_smem(int64_t, int64_t, int64_t, bool) { return 0; }
int64_t alias_groups(int64_t, int64_t, int64_t, bool) { return 0; }
cudaError_t launch_alias_column(void *, const void *, int64_t, int64_t, int64_t,
                                int64_t, int64_t, bool, int64_t, cudaStream_t,
                                const TapTables &, int) {
    return cudaErrorNotSupported;
}
} // namespace converse2d::fixed_filter
#endif
