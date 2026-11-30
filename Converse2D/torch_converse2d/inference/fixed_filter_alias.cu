// Alias-coupled three-pass cuFFTDx column fusion for s in {2, 3}
// (fixed_filter_launch.h). No ATen headers; see fixed_filter_launch.h.
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#include "fixed_filter_launch.h"

#include <algorithm>

#ifdef CONVERSE2D_WITH_CUFFTDX
#include "fixed_filter_kernels.cuh"

namespace converse2d::fixed_filter {
namespace {
constexpr unsigned ARCH = CONVERSE2D_FIXED_FILTER_SM;

template <unsigned HS, unsigned SCALE, unsigned G, unsigned EPT, int KH>
cudaError_t launch_alias_kh(void *z, const void *fy, int64_t planes,
                            int64_t channels, int64_t h, int64_t w,
                            bool batch_kernels, int64_t plane_offset,
                            cudaStream_t stream, const TapTables &taps) {
    if (planes < 0)
        return cudaErrorInvalidValue;
    if (planes == 0)
        return cudaSuccess;
    using Sh = AliasColumnShape<HS, SCALE, G, EPT>;
    auto kernel = alias_column_taps<HS, SCALE, G, EPT, ARCH, KH>;
    if (const cudaError_t error =
            configure_smem_ptr(reinterpret_cast<const void *>(kernel), Sh::smem_bytes))
        return error;
    const int64_t hs = h * SCALE, ws = w * SCALE, p = pitch(ws);
    AliasColArgs a{};
    a.z = static_cast<float2 *>(z);
    a.fy = static_cast<const float2 *>(fy);
    a.tab = static_cast<const float2 *>(taps.tab);
    a.twid = static_cast<const float2 *>(taps.twid);
    a.lamv = taps.lamv;
    a.pitch = static_cast<unsigned>(p);
    a.H = static_cast<unsigned>(h);
    a.W = static_cast<unsigned>(w);
    a.lr_half = static_cast<unsigned>(w / 2 + 1);
    a.hr_half = static_cast<unsigned>(ws / 2 + 1);
    a.channels = static_cast<unsigned>(channels);
    a.plane_offset = static_cast<unsigned>(plane_offset);
    a.inv_hw = static_cast<float>(1.0 / (static_cast<double>(hs) * static_cast<double>(ws)));
    a.batch_kernels = batch_kernels;
    auto *z_base = static_cast<float2 *>(z);
    const unsigned groups = (a.lr_half + G - 1) / G;
    for (int64_t done = 0; done < planes; done += kMaxGridY) {
        const int64_t step = std::min(kMaxGridY, planes - done);
        AliasColArgs sub = a;
        sub.z = z_base + done * hs * p;
        sub.plane_offset = static_cast<unsigned>(plane_offset + done);
        const dim3 grid(groups, static_cast<unsigned>(step));
        kernel<<<grid, dim3(Sh::TX, Sh::F), Sh::smem_bytes, stream>>>(sub);
        if (const cudaError_t error = cudaGetLastError())
            return error;
    }
    return cudaSuccess;
}

template <unsigned HS, unsigned SCALE, unsigned G, unsigned EPT>
cudaError_t launch_alias_col(void *z, const void *fy, int64_t planes,
                             int64_t channels, int64_t h, int64_t w,
                             bool batch_kernels, int64_t plane_offset,
                             cudaStream_t stream, const TapTables &taps) {
    switch (taps.kh) {
    case 3: return launch_alias_kh<HS, SCALE, G, EPT, 3>(z, fy, planes, channels, h, w, batch_kernels, plane_offset, stream, taps);
    case 5: return launch_alias_kh<HS, SCALE, G, EPT, 5>(z, fy, planes, channels, h, w, batch_kernels, plane_offset, stream, taps);
    case 7: return launch_alias_kh<HS, SCALE, G, EPT, 7>(z, fy, planes, channels, h, w, batch_kernels, plane_offset, stream, taps);
    default: return cudaErrorInvalidValue;
    }
}
} // namespace

bool alias_supported(int64_t hs, int64_t ws, int64_t scale) {
    if (ws < 2 * scale || hs % scale != 0 || ws % scale != 0)
        return false;
    if (scale == 2) {
        switch (hs) {
        case 16: case 64: case 128: case 256: case 512: case 1024:
            return true;
        default:
            return false;
        }
    }
    if (scale == 3) {
        switch (hs) {
        case 30: case 96: case 192: case 384:
            return true;
        default:
            return false;
        }
    }
    return false;
}

int64_t alias_smem(int64_t hs, int64_t scale) {
    if (scale == 2) {
        switch (hs) {
        case 16: return static_cast<int64_t>(AliasColumnShape<16, 2, 8, 16>::smem_bytes);
        case 64: return static_cast<int64_t>(AliasColumnShape<64, 2, 8, 8>::smem_bytes);
        case 128: return static_cast<int64_t>(AliasColumnShape<128, 2, 4, 8>::smem_bytes);
        case 256: return static_cast<int64_t>(AliasColumnShape<256, 2, 4, 16>::smem_bytes);
        case 512: return static_cast<int64_t>(AliasColumnShape<512, 2, 2, 8>::smem_bytes);
        case 1024: return static_cast<int64_t>(AliasColumnShape<1024, 2, 2, 16>::smem_bytes);
        default: return 0;
        }
    }
    if (scale == 3) {
        switch (hs) {
        case 30: return static_cast<int64_t>(AliasColumnShape<30, 3, 4, 30>::smem_bytes);
        case 96: return static_cast<int64_t>(AliasColumnShape<96, 3, 4, 24>::smem_bytes);
        case 192: return static_cast<int64_t>(AliasColumnShape<192, 3, 2, 24>::smem_bytes);
        case 384: return static_cast<int64_t>(AliasColumnShape<384, 3, 2, 24>::smem_bytes);
        default: return 0;
        }
    }
    return 0;
}

cudaError_t launch_alias_column(void *z, const void *fy, int64_t planes,
                                int64_t channels, int64_t h, int64_t w,
                                int64_t scale, bool batch_kernels,
                                int64_t plane_offset, cudaStream_t stream,
                                const TapTables &taps) {
    const int64_t hs = h * scale;
    if (scale == 2) {
        switch (hs) {
        case 16: return launch_alias_col<16, 2, 8, 16>(z, fy, planes, channels, h, w, batch_kernels, plane_offset, stream, taps);
        case 64: return launch_alias_col<64, 2, 8, 8>(z, fy, planes, channels, h, w, batch_kernels, plane_offset, stream, taps);
        case 128: return launch_alias_col<128, 2, 4, 8>(z, fy, planes, channels, h, w, batch_kernels, plane_offset, stream, taps);
        case 256: return launch_alias_col<256, 2, 4, 16>(z, fy, planes, channels, h, w, batch_kernels, plane_offset, stream, taps);
        case 512: return launch_alias_col<512, 2, 2, 8>(z, fy, planes, channels, h, w, batch_kernels, plane_offset, stream, taps);
        case 1024: return launch_alias_col<1024, 2, 2, 16>(z, fy, planes, channels, h, w, batch_kernels, plane_offset, stream, taps);
        default: return cudaErrorInvalidValue;
        }
    }
    if (scale == 3) {
        switch (hs) {
        case 30: return launch_alias_col<30, 3, 4, 30>(z, fy, planes, channels, h, w, batch_kernels, plane_offset, stream, taps);
        case 96: return launch_alias_col<96, 3, 4, 24>(z, fy, planes, channels, h, w, batch_kernels, plane_offset, stream, taps);
        case 192: return launch_alias_col<192, 3, 2, 24>(z, fy, planes, channels, h, w, batch_kernels, plane_offset, stream, taps);
        case 384: return launch_alias_col<384, 3, 2, 24>(z, fy, planes, channels, h, w, batch_kernels, plane_offset, stream, taps);
        default: return cudaErrorInvalidValue;
        }
    }
    return cudaErrorInvalidValue;
}
} // namespace converse2d::fixed_filter
#else
namespace converse2d::fixed_filter {
bool alias_supported(int64_t, int64_t, int64_t) { return false; }
int64_t alias_smem(int64_t, int64_t) { return 0; }
cudaError_t launch_alias_column(void *, const void *, int64_t, int64_t, int64_t,
                                int64_t, int64_t, bool, int64_t, cudaStream_t,
                                const TapTables &) {
    return cudaErrorNotSupported;
}
} // namespace converse2d::fixed_filter
#endif
