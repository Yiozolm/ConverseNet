// Column-pass launches and compiled-plane table of the s=1 fixed filter
// (fixed_filter_launch.h). Supports separable taps (kh in {3, 5, 7}, SMEM tap
// preload, float4 vector I/O, 90/180-deg twid symmetry), cached G^T, FactorizedColumnFFT,
// and chunked L2 tiling via plane_offset. No ATen headers; see fixed_filter_launch.h.
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#include "fixed_filter_launch.h"

#include <algorithm>

#ifdef CONVERSE2D_WITH_CUFFTDX
#include "dx_s1_kernels.cuh"

#ifndef CONVERSE2D_FIXED_FILTER_SM
#define CONVERSE2D_FIXED_FILTER_SM 800
#endif

namespace converse2d::fixed_filter {
namespace {
namespace dx = converse2d::dx;
constexpr unsigned ARCH = CONVERSE2D_FIXED_FILTER_SM;

using Col9 = dx::Column<9, 9, 32, ARCH>;
using Col16 = dx::Column<16, 4, 32, ARCH>;
using Col32 = dx::Column<32, 8, 16, ARCH>;
using Col33 = dx::Column<33, 33, 32, ARCH>;
using Col48 = dx::Column<48, 6, 16, ARCH>;
using Col64 = dx::Column<64, 8, 16, ARCH>;
using Col96 = dx::Column<96, 24, 16, ARCH>;
using Col100 = dx::Column<100, 10, 8, ARCH>;
using Col128 = dx::Column<128, 8, 8, ARCH, true>;
using Col144 = dx::Column<144, 12, 8, ARCH>;
using Col192 = dx::Column<192, 12, 8, ARCH>;
using Col200 = dx::Column<200, 10, 8, ARCH>;
using Col256 = dx::Column<256, 8, 8, ARCH, true>;
using Col288 = dx::Column<288, 12, 8, ARCH>;
using Col300 = dx::Column<300, 12, 8, ARCH>;
using Col384 = dx::Column<384, 12, 8, ARCH>;
using Col512 = dx::Column<512, 8, 4, ARCH>;
using Col576 = dx::Column<576, 24, 8, ARCH>;
using Col768 = dx::Column<768, 24, 8, ARCH>;
using Col1024 = dx::Column<1024, 16, 4, ARCH>;
using Col1536 = dx::Column<1536, 24, 2, ARCH>;
using Col2048 = dx::Column<2048, 16, 2, ARCH>;

template <class Result, class Visitor>
Result visit_column(int64_t H, Result fallback, Visitor visit) {
    switch (H) {
    case 9: return visit(Col9{});
    case 16: return visit(Col16{});
    case 32: return visit(Col32{});
    case 33: return visit(Col33{});
    case 48: return visit(Col48{});
    case 64: return visit(Col64{});
    case 96: return visit(Col96{});
    case 100: return visit(Col100{});
    case 128: return visit(Col128{});
    case 144: return visit(Col144{});
    case 192: return visit(Col192{});
    case 200: return visit(Col200{});
    case 256: return visit(Col256{});
    case 288: return visit(Col288{});
    case 300: return visit(Col300{});
    case 384: return visit(Col384{});
    case 512: return visit(Col512{});
    case 576: return visit(Col576{});
    case 768: return visit(Col768{});
    case 1024: return visit(Col1024{});
    case 1536: return visit(Col1536{});
    case 2048: return visit(Col2048{});
    default: return fallback;
    }
}

template <class P>
cudaError_t column_gt(void *z, const void *gt, int64_t planes, int64_t channels,
                      int64_t w, bool batch_kernels, int64_t plane_offset,
                      cudaStream_t stream, int dev) {
    if (planes < 0)
        return cudaErrorInvalidValue;
    if (planes == 0)
        return cudaSuccess;
    cudaError_t error;
    auto kernel = batch_kernels
        ? dx::configure_kernel<dx::column_filter<P, true>>(error, P::smem_bytes, stream, dev)
        : dx::configure_kernel<dx::column_filter<P, false>>(error, P::smem_bytes, stream, dev);
    if (error)
        return error;
    constexpr unsigned F = P::ColF::ffts_per_block;
    const unsigned half = static_cast<unsigned>(w / 2 + 1);
    const int64_t p = pitch(w);
    const unsigned gx = (half + F - 1) / F;
    auto *zp = static_cast<float2 *>(z);
    for (int64_t done = 0; done < planes; done += kMaxGridY) {
        const int64_t step = std::min(kMaxGridY, planes - done);
        const dim3 grid(gx, static_cast<unsigned>(step));
        kernel<<<grid, P::block_dim, P::smem_bytes, stream>>>(
            zp + done * static_cast<int64_t>(P::height) * p,
            static_cast<const float2 *>(gt), static_cast<unsigned>(p), half,
            static_cast<unsigned>(channels),
            static_cast<unsigned>(plane_offset + done), 1u);
        if (const cudaError_t err = cudaGetLastError())
            return err;
    }
    return cudaSuccess;
}

template <class P, int KH>
cudaError_t column_taps_kh(void *z, int64_t planes, int64_t channels, int64_t w,
                           bool batch_kernels, int64_t plane_offset,
                           cudaStream_t stream, const TapTables &taps, int dev) {
    if (planes < 0)
        return cudaErrorInvalidValue;
    if (planes == 0)
        return cudaSuccess;
    if (const cudaError_t error =
            dx::configure_smem<dx::column_taps<P, KH>>(P::taps_smem_bytes, stream, dev))
        return error;
    constexpr unsigned F = P::ColF::ffts_per_block;
    dx::PipeArgs a{};
    a.tab = static_cast<const float2 *>(taps.tab);
    a.twid = static_cast<const float2 *>(taps.twid);
    a.lamv = taps.lamv;
    a.pitch = static_cast<unsigned>(pitch(w));
    a.half = static_cast<unsigned>(w / 2 + 1);
    a.batches = 1u;
    a.channels = static_cast<unsigned>(channels);
    a.groups = (a.half + F - 1) / F;
    a.inv_hw = static_cast<float>(1.0 / (static_cast<double>(P::height) * static_cast<double>(w)));
    a.batch_kernels = batch_kernels;
    auto *zp = static_cast<float2 *>(z);
    for (int64_t done = 0; done < planes; done += kMaxGridY) {
        const int64_t step = std::min(kMaxGridY, planes - done);
        a.z = zp + done * static_cast<int64_t>(P::height) * a.pitch;
        a.items = a.groups * static_cast<unsigned>(step);
        a.plane_offset = static_cast<unsigned>(plane_offset + done);
        const dim3 grid(a.groups, static_cast<unsigned>(step));
        dx::column_taps<P, KH><<<grid, P::block_dim, P::taps_smem_bytes, stream>>>(a);
        if (const cudaError_t err = cudaGetLastError())
            return err;
    }
    return cudaSuccess;
}

template <class P>
cudaError_t dispatch_column(void *z, const void *gt, int64_t planes,
                            int64_t channels, int64_t w, bool batch_kernels,
                            int64_t plane_offset, cudaStream_t stream,
                            const TapTables *taps, int dev) {
    if (!taps)
        return column_gt<P>(z, gt, planes, channels, w, batch_kernels,
                            plane_offset, stream, dev);
    switch (taps->kh) {
    case 3: return column_taps_kh<P, 3>(z, planes, channels, w, batch_kernels, plane_offset, stream, *taps, dev);
    case 5: return column_taps_kh<P, 5>(z, planes, channels, w, batch_kernels, plane_offset, stream, *taps, dev);
    case 7: return column_taps_kh<P, 7>(z, planes, channels, w, batch_kernels, plane_offset, stream, *taps, dev);
    default: return cudaErrorInvalidValue;
    }
}
} // namespace

Kind kind(int64_t h, int64_t w) {
    if (fused_smem(h, w, true) > 0)
        return FUSED;
    if (w >= 2 && visit_column(h, false, [](auto) { return true; }))
        return COLUMN;
    return NONE;
}

int64_t column_groups(int64_t h, int64_t w) {
    if (w < 2)
        return 0;
    return visit_column(h, int64_t{0}, [w](auto col) {
        constexpr int64_t F = decltype(col)::ColF::ffts_per_block;
        return (w / 2 + F) / F;
    });
}

int64_t column_smem(int64_t h, bool use_taps) {
    return visit_column(h, int64_t{0}, [use_taps](auto col) {
        using P = decltype(col);
        return static_cast<int64_t>(use_taps ? P::taps_smem_bytes : P::smem_bytes);
    });
}

cudaError_t launch_column(void *z, const void *gt, int64_t planes,
                          int64_t channels, int64_t h, int64_t w,
                          bool batch_kernels, int64_t plane_offset,
                          cudaStream_t stream, const TapTables *taps, int dev) {
    return visit_column(h, cudaErrorInvalidValue, [&](auto col) {
        return dispatch_column<decltype(col)>(z, gt, planes, channels, w,
                                              batch_kernels, plane_offset,
                                              stream, taps, dev);
    });
}
} // namespace converse2d::fixed_filter
#else
namespace converse2d::fixed_filter {
Kind kind(int64_t, int64_t) { return NONE; }
int64_t column_groups(int64_t, int64_t) { return 0; }
int64_t column_smem(int64_t, bool) { return 0; }
cudaError_t launch_column(void *, const void *, int64_t, int64_t, int64_t, int64_t,
                          bool, int64_t, cudaStream_t, const TapTables *, int) {
    return cudaErrorNotSupported;
}
} // namespace converse2d::fixed_filter
#endif

namespace converse2d::fixed_filter {
int64_t pitch(int64_t w) { return (w / 2 + 1 + 7) / 8 * 8; }
} // namespace converse2d::fixed_filter
