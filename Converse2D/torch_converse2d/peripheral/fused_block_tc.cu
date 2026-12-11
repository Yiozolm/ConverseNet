// Fused Tensor Core kernels for ConverseBlock pointwise 1x1 chains (Pre, Post,
// FlashFFN, PostFfn). Uses mma.sync.aligned.m16n8k16 + ldmatrix + cp.async on
// sm_80+ and nvcuda::wmma on sm_75, with exact erff GELU and FP32 accumulators.
#include "fused_block_tc.h"

#include <atomic>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <type_traits>

namespace converse2d::peripheral::tc {
namespace {

namespace wmma = nvcuda::wmma;
constexpr int kThreads = 256;
constexpr int kSkew = 8;
constexpr int kDefaultShared = 48 * 1024;

constexpr int align32(int bytes) { return (bytes + 31) & ~31; }
constexpr int max_size(int a, int b) { return a > b ? a : b; }

template <auto Kernel>
inline cudaError_t configure_tc_smem(int bytes, cudaStream_t stream, int dev) {
    if (bytes <= kDefaultShared)
        return cudaSuccess;
    static std::atomic<int> configured[64]{};
    const bool cacheable = dev >= 0 && dev < 64;
    if (cacheable && configured[dev].load(std::memory_order_acquire) >= bytes)
        return cudaSuccess;
    cudaStreamCaptureStatus capture;
    if (const auto status = cudaStreamIsCapturing(stream, &capture))
        return status;
    if (capture != cudaStreamCaptureStatusNone)
        return cudaErrorStreamCaptureUnsupported;
    const auto status = cudaFuncSetAttribute(
        Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (status == cudaSuccess && cacheable)
        configured[dev].store(bytes, std::memory_order_release);
    return status;
}

__device__ __forceinline__ float fp32(float x) { return x; }
__device__ __forceinline__ float fp32(__half x) { return __half2float(x); }
template <class T> __device__ __forceinline__ T cast_low(float x);
template <> __device__ __forceinline__ float cast_low(float x) { return x; }
template <> __device__ __forceinline__ __half cast_low(float x) { return __float2half_rn(x); }
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ float fp32(__nv_bfloat16 x) { return __bfloat162float(x); }
template <> __device__ __forceinline__ __nv_bfloat16 cast_low(float x) {
    return __float2bfloat16_rn(x);
}
#endif

__device__ __forceinline__ float gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

template <int Channels, int Rows, int InputStride, class L, class R>
__device__ __forceinline__ void layernorm(const R* input, L* normalized, int valid,
                                          const float* gamma, const float* beta, float eps) {
    constexpr int width = Channels <= 64 ? 8 : 16;
    constexpr int per_lane = Channels / width;
    const int lane = threadIdx.x % width;
    for (int row = threadIdx.x / width; row < Rows; row += kThreads / width) {
        float values[per_lane];
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < per_lane; ++i) {
            const int c = (i / 2) * (2 * width) + lane * 2 + i % 2;
            values[i] = row < valid ? fp32(input[size_t(row) * InputStride + c]) : 0.f;
            sum += values[i];
        }
#pragma unroll
        for (int d = width / 2; d; d /= 2)
            sum += __shfl_xor_sync(0xffffffff, sum, d, width);
        const float mean = sum * (1.f / Channels);
        float var = 0.f;
#pragma unroll
        for (int i = 0; i < per_lane; ++i) {
            values[i] -= mean;
            var = fmaf(values[i], values[i], var);
        }
#pragma unroll
        for (int d = width / 2; d; d /= 2)
            var += __shfl_xor_sync(0xffffffff, var, d, width);
        const float rstd = __frsqrt_rn(var * (1.f / Channels) + eps);
#pragma unroll
        for (int i = 0; i < per_lane; ++i) {
            const int c = (i / 2) * (2 * width) + lane * 2 + i % 2;
            normalized[row * (Channels + kSkew) + c] =
                cast_low<L>(fmaf(gamma[c], values[i] * rstd, beta[c]));
        }
    }
}

template <int Rows, int Channels, class L>
__device__ __forceinline__ void copy_nhwc(const L* source, L* shared, int valid) {
    constexpr int packs = Channels / 8;
    const bool aligned = (reinterpret_cast<uintptr_t>(source) & 15) == 0;
    for (int i = threadIdx.x; i < Rows * packs; i += kThreads) {
        const int row = i / packs;
        const int c = i % packs * 8;
        auto* dst = shared + row * (Channels + kSkew) + c;
        if (aligned) {
            const uint4 value = row < valid ?
                reinterpret_cast<const uint4*>(source)[i] : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(dst) = value;
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e)
                dst[e] = row < valid ? source[8 * i + e] : cast_low<L>(0.f);
        }
    }
}

template <class L>
union Pack16 {
    uint4 bits;
    L elements[16 / sizeof(L)];
    __device__ Pack16() {}
};

template <int Rows, int Channels, class L>
__device__ __forceinline__ void gelu_nchw_to_tile(const L* source, L* shared, int valid, int spatial) {
    constexpr bool vectorize =
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 750)
        Channels != 256; // Avoid spilling the pack while the FP32 WMMA epilogue is live.
#else
        true;
#endif
    if (vectorize && (reinterpret_cast<uintptr_t>(source) & 15) == 0 && spatial % 8 == 0 && valid == Rows) {
        for (int i = threadIdx.x; i < Channels * Rows / 8; i += kThreads) {
            const int row = i % (Rows / 8) * 8;
            const int ch = i / (Rows / 8);
            Pack16<L> data;
            data.bits = *reinterpret_cast<const uint4*>(source + size_t(ch) * spatial + row);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                shared[(row + j) * (Channels + kSkew) + ch] = cast_low<L>(gelu(fp32(data.elements[j])));
            }
        }
    } else {
        for (int i = threadIdx.x; i < Rows * Channels; i += kThreads) {
            const int row = i % Rows;
            const int ch = i / Rows;
            const float value = row < valid ? fp32(source[size_t(ch) * spatial + row]) : 0.f;
            shared[row * (Channels + kSkew) + ch] = cast_low<L>(gelu(value));
        }
    }
}

template <int Rows, class T>
constexpr int transpose_pitch = Rows + (sizeof(T) == 4 ? 1 : 2);

template <int Rows, int Channels, class T>
__device__ __forceinline__ void write_nchw(T* out, const T* transposed, int valid, int spatial) {
    constexpr int pack = 16 / sizeof(T);
    constexpr int stride = transpose_pitch<Rows, T>;
    if ((reinterpret_cast<uintptr_t>(out) & 15) == 0 && spatial % pack == 0 && valid == Rows) {
        for (int i = threadIdx.x; i < Channels * Rows / pack; i += kThreads) {
            const int row = i % (Rows / pack) * pack;
            const int ch = i / (Rows / pack);
            Pack16<T> data;
#pragma unroll
            for (int j = 0; j < pack; ++j)
                data.elements[j] = transposed[ch * stride + row + j];
            *reinterpret_cast<uint4*>(out + size_t(ch) * spatial + row) = data.bits;
        }
    } else {
        for (int i = threadIdx.x; i < Channels * Rows; i += kThreads) {
            const int row = i % Rows;
            const int ch = i / Rows;
            if (row < valid)
                out[size_t(ch) * spatial + row] = transposed[ch * stride + row];
        }
    }
}

// PyTorch stores the weight [N, K]. Each row is one column of the GEMM B operand.
template <int N, int K, int KTile, class L>
__device__ __forceinline__ void load_weights(const L* weight, L* tile, int k0) {
    constexpr int packs = KTile / 8;
    const bool aligned = (reinterpret_cast<uintptr_t>(weight) & 15) == 0;
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
    if (aligned) {
        for (int i = threadIdx.x; i < N * packs; i += kThreads) {
            const int row = i / packs;
            const int k = i % packs * 8;
            const L* src = weight + row * K + k0 + k;
            L* dst = tile + row * (KTile + kSkew) + k;
            const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(dst));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(src) : "memory");
        }
        asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
        return;
    }
#endif
    for (int i = threadIdx.x; i < N * packs; i += kThreads) {
        const int row = i / packs;
        const int k = i % packs * 8;
        const L* src = weight + row * K + k0 + k;
        L* dst = tile + row * (KTile + kSkew) + k;
        if (aligned) {
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e)
                dst[e] = src[e];
        }
    }
}

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
struct MmaFragments {
    struct A { unsigned r0, r1, r2, r3; };
    struct B { unsigned r0, r1; };
    struct Acc { float p00, p01, p10, p11; };
};

template <class L>
__device__ __forceinline__ MmaFragments::A mma_load_a(const L* a, int pitch, int lane) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(a + lane % 16 * pitch + lane / 16 * 8));
    MmaFragments::A a_frag;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a_frag.r0), "=r"(a_frag.r1), "=r"(a_frag.r2), "=r"(a_frag.r3) : "r"(addr));
    return a_frag;
}

template <class L>
__device__ __forceinline__ MmaFragments::B mma_load_b(const L* b, int pitch, int lane) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(b + lane % 8 * pitch + (lane / 8 % 2) * 8));
    MmaFragments::B b_frag;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(b_frag.r0), "=r"(b_frag.r1) : "r"(addr));
    return b_frag;
}

template <class L>
__device__ __forceinline__ void mma(MmaFragments::Acc& d, MmaFragments::A a, MmaFragments::B b) {
    if constexpr (std::is_same_v<L, __half>) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(d.p00), "+f"(d.p01), "+f"(d.p10), "+f"(d.p11)
                     : "r"(a.r0), "r"(a.r1), "r"(a.r2), "r"(a.r3), "r"(b.r0), "r"(b.r1));
    } else {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(d.p00), "+f"(d.p01), "+f"(d.p10), "+f"(d.p11)
                     : "r"(a.r0), "r"(a.r1), "r"(a.r2), "r"(a.r3), "r"(b.r0), "r"(b.r1));
    }
}
#endif

template <int Rows, int N, int K, int KTile, bool Resident, bool UseWmma,
          bool OverwriteInput = false, class L, class Epilogue>
__device__ __forceinline__ void gemm(const L* a, const L* weight, L* tile,
                                     float* wmma_scratch, const Epilogue& store) {
    constexpr int m_warps = Rows / 16;
    constexpr int n_warps = kThreads / 32 / m_warps;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int m = warp % m_warps * 16;
    constexpr int a_pitch = K + kSkew;
    constexpr int b_pitch = KTile + kSkew;
    const int n = warp / m_warps * (N / n_warps);
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
    if constexpr (!UseWmma) {
        constexpr int fragments = N / n_warps / 8;
        MmaFragments::Acc acc[fragments]{};
#pragma unroll 1
        for (int k0 = 0; k0 < K; k0 += KTile) {
            if constexpr (!Resident) {
                load_weights<N, K, KTile>(weight, tile, k0);
                __syncthreads();
            }
#pragma unroll 2
            for (int k = 0; k < KTile; k += 16) {
                const auto af = mma_load_a(a + m * a_pitch + k0 + k, a_pitch, lane);
#pragma unroll
                for (int j = 0; j < fragments; ++j) {
                    const auto bf = mma_load_b(tile + (n + j * 8) * b_pitch + k, b_pitch, lane);
                    mma<L>(acc[j], af, bf);
                }
            }
            if constexpr (!Resident)
                __syncthreads();
        }
        if constexpr (Resident && OverwriteInput)
            __syncthreads();
        const int row = m + lane / 4;
#pragma unroll
        for (int j = 0; j < fragments; ++j) {
            const int col = n + j * 8 + lane % 4 * 2;
            store(row, col, acc[j].p00);
            store(row, col + 1, acc[j].p01);
            store(row + 8, col, acc[j].p10);
            store(row + 8, col + 1, acc[j].p11);
        }
    } else
#endif
    {
        constexpr int fragments = N / n_warps / 16;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[fragments];
#pragma unroll
        for (int j = 0; j < fragments; ++j)
            wmma::fill_fragment(acc[j], 0.f);
#pragma unroll 1
        for (int k0 = 0; k0 < K; k0 += KTile) {
            if constexpr (!Resident) {
                load_weights<N, K, KTile>(weight, tile, k0);
                __syncthreads();
            }
#pragma unroll 2
            for (int k = 0; k < KTile; k += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, L, wmma::row_major> af;
                wmma::load_matrix_sync(af, a + m * a_pitch + k0 + k, a_pitch);
#pragma unroll
                for (int j = 0; j < fragments; ++j) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, L, wmma::col_major> bf;
                    wmma::load_matrix_sync(bf, tile + (n + j * 16) * b_pitch + k, b_pitch);
                    wmma::mma_sync(acc[j], af, bf, acc[j]);
                }
            }
            if constexpr (!Resident)
                __syncthreads();
        }
        if constexpr (Resident && OverwriteInput)
            __syncthreads();
        float* scratch = wmma_scratch + warp * 256;
#pragma unroll
        for (int j = 0; j < fragments; ++j) {
            wmma::store_matrix_sync(scratch, acc[j], 16, wmma::mem_row_major);
            __syncwarp();
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int i = lane + q * 32;
                store(m + i / 16, n + j * 16 + i % 16, scratch[i]);
            }
            __syncwarp();
        }
    }
}

template <class L, class R, int C, int Rows, Operation Op, bool Nchw, int V>
struct Shared {
    static constexpr bool pre = Op == Operation::Pre;
    static constexpr bool post = Op == Operation::Post;
    static constexpr bool mega = Op == Operation::PostFfn;
    static constexpr bool load_post = post || mega;
    static constexpr bool resident = V >= Preload32 && V <= WmmaPreload32;
    static constexpr bool persistent = V == Persistent32 || V == Persistent64;
    static constexpr bool use_wmma = V == Wmma || V == WmmaPreload32;
    static constexpr int k_tile =
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 750)
        16;
#else
        V == WideK64 ? 64 : C == 192 || (C == 128 && (post || use_wmma)) ? 16 : 32;
#endif
    static constexpr int a_bytes = post ? 0 : align32(Rows * (C + kSkew) * sizeof(L));
    static constexpr int hidden_bytes = pre ? 0 : align32(Rows * (2 * C + kSkew) * sizeof(L));
    static constexpr int res_bytes = mega ? align32(Rows * (C + kSkew) * sizeof(R)) : 0;
    static constexpr int stage1_bytes =
        (post ? C : 2 * C) * ((resident ? (post ? 2 * C : C) : k_tile) + kSkew) * sizeof(L);
    static constexpr int stage2_bytes =
        (pre || post || !resident) ? 0 : C * (2 * C + kSkew) * sizeof(L);
    static constexpr int wmma_bytes = kThreads * sizeof(float) * 8;
    static constexpr int trans_bytes = Nchw ? align32(
        pre ? 2 * C * transpose_pitch<Rows, L> * sizeof(L) :
              C * transpose_pitch<Rows, R> * sizeof(R)) : 0;
    // Each GEMM consumes its full input tile before writing the next tile.
    static constexpr int activation_bytes = max_size(max_size(a_bytes, hidden_bytes), trans_bytes) + res_bytes;
    static constexpr int bytes_for(bool wmma) {
        return activation_bytes + stage1_bytes + stage2_bytes + (wmma ? wmma_bytes : 0);
    }
};

template <class L, class R, int C, int Rows, Operation Op, bool Nchw, int V>
__global__
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 750)
__launch_bounds__(kThreads, 1)
#else
__launch_bounds__(kThreads, (Op == Operation::Post && V == Wmma && C >= 128) ? 1 : 0)
#endif
void fused_tile(Arguments arg, int tiles_per_image) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    if constexpr (std::is_same_v<L, __nv_bfloat16>) return;
    else
#endif
    {
        using S = Shared<L, R, C, Rows, Op, Nchw, V>;
        extern __shared__ __align__(32) unsigned char shared[];
        auto* a = reinterpret_cast<L*>(shared);
        auto* hidden = a;
        auto* mid_shared = reinterpret_cast<R*>(shared + S::activation_bytes - S::res_bytes);
        auto* weight_tile = reinterpret_cast<L*>(shared + S::activation_bytes);
        auto* project_tile = reinterpret_cast<L*>(reinterpret_cast<char*>(weight_tile) + S::stage1_bytes);
        auto* scratch = reinterpret_cast<float*>(shared + S::bytes_for(false));
        const auto* w1 = static_cast<const L*>(arg.expand_weight);
        const auto* w2 = static_cast<const L*>(arg.project_weight);
        const auto* wp = static_cast<const L*>(arg.pre_weight);
        if constexpr (S::resident && !S::mega) {
            if constexpr (S::post) {
                load_weights<C, 2 * C, 2 * C>(wp, weight_tile, 0);
            } else {
                load_weights<2 * C, C, C>(w1, weight_tile, 0);
                if constexpr (!S::pre)
                    load_weights<C, 2 * C, 2 * C>(w2, project_tile, 0);
            }
        }
        const int tile_count = arg.batch * tiles_per_image;
        for (int tile = blockIdx.x; tile < tile_count;) {
            const int b = tile / tiles_per_image;
            const int pixel = (tile % tiles_per_image) * Rows;
            const int valid = min(Rows, arg.spatial - pixel);
            const size_t start = size_t(b) * arg.spatial + pixel;
            const auto* x = static_cast<const R*>(arg.x) + start * C;
            const R* mid = x;
            if constexpr (S::load_post) {
                constexpr bool preloaded_post = S::resident && S::post;
                constexpr int k_post = preloaded_post ? 2 * C : S::k_tile;
                const auto* y = static_cast<const L*>(arg.y) + size_t(b) * (2 * C) * arg.spatial + pixel;
                gelu_nchw_to_tile<Rows, 2 * C>(y, hidden, valid, arg.spatial);
                __syncthreads();
                gemm<Rows, C, 2 * C, k_post, preloaded_post, S::use_wmma>(
                    hidden, wp, weight_tile, scratch, [&](int row, int c, float acc) {
                        if (row >= valid) return;
                        const float branch = acc + arg.pre_bias[c];
                        const R value = cast_low<R>(fmaf(arg.pre_alpha[c], branch, fp32(x[row * C + c])));
                        if constexpr (S::post) {
                            static_cast<R*>(arg.out)[start * C + row * C + c] = value;
                        } else {
                            mid_shared[row * (C + kSkew) + c] = value;
                        }
                    });
            }
            if constexpr (S::mega) {
                mid = mid_shared;
                load_weights<2 * C, C, C>(w1, weight_tile, 0);
                load_weights<C, 2 * C, 2 * C>(w2, project_tile, 0);
                __syncthreads();
            }
            if constexpr (!S::post) {
                if constexpr (S::pre && std::is_same_v<L, R>) {
                    if (arg.apply_norm) {
                        layernorm<C, Rows, C>(x, a, valid, arg.norm_weight, arg.norm_bias, arg.eps);
                    } else {
                        copy_nhwc<Rows, C>(x, a, valid);
                    }
                } else {
                    layernorm<C, Rows, S::mega ? C + kSkew : C>(
                        mid, a, valid, arg.norm_weight, arg.norm_bias, arg.eps);
                }
                __syncthreads();
                constexpr int k_expand = S::resident ? C : S::k_tile;
                gemm<Rows, 2 * C, C, k_expand, S::resident, S::use_wmma, true>(
                    a, w1, weight_tile, scratch, [&](int row, int c, float acc) {
                        const L value = cast_low<L>(gelu(acc + arg.expand_bias[c]));
                        if constexpr (S::pre)
                            a[c * transpose_pitch<Rows, L> + row] = value;
                        else
                            hidden[row * (2 * C + kSkew) + c] = value;
                    });
                __syncthreads();
                if constexpr (S::pre) {
                    auto* out = static_cast<L*>(arg.out) + size_t(b) * (2 * C) * arg.spatial + pixel;
                    write_nchw<Rows, 2 * C>(out, a, valid, arg.spatial);
                } else {
                    constexpr int k_project = S::resident ? 2 * C : S::k_tile;
                    gemm<Rows, C, 2 * C, k_project, S::resident, S::use_wmma, Nchw>(
                        hidden, w2, S::resident ? project_tile : weight_tile, scratch,
                        [&](int row, int c, float acc) {
                            if (row >= valid) return;
                            constexpr int pitch = S::mega ? C + kSkew : C;
                            const float branch = acc + arg.project_bias[c];
                            const R value = cast_low<R>(fmaf(arg.project_alpha[c], branch, fp32(mid[row * pitch + c])));
                            if constexpr (Nchw) {
                                reinterpret_cast<R*>(a)[c * transpose_pitch<Rows, R> + row] = value;
                            } else {
                                static_cast<R*>(arg.out)[start * C + row * C + c] = value;
                            }
                        });
                    if constexpr (Nchw) {
                        __syncthreads();
                        auto* out = static_cast<R*>(arg.out) + size_t(b) * C * arg.spatial + pixel;
                        write_nchw<Rows, C>(out, reinterpret_cast<R*>(a), valid, arg.spatial);
                    }
                }
            }
            if constexpr (!S::persistent) break;
            __syncthreads();
            tile += gridDim.x;
        }
    }
}

template <class L, class R, int C, int Rows, Operation Op, bool Nchw, int V>
cudaError_t launch_tile(int sm_count, const Arguments& arg, cudaStream_t stream) {
    using S = Shared<L, R, C, Rows, Op, Nchw, V>;
    constexpr auto kernel = fused_tile<L, R, C, Rows, Op, Nchw, V>;
    // Turing uses 16-wide weight panels; host layout reserves an upper bound.
    const int bytes = S::bytes_for(S::use_wmma || arg.turing);
    if (const auto status = configure_tc_smem<kernel>(bytes, stream, arg.device))
        return status;
    const int tiles_per_image = (arg.spatial - 1) / Rows + 1;
    const int count = arg.batch * tiles_per_image;
    constexpr int target_blocks_per_sm = Rows == 64 ? 1 : 2;
    const int grid = S::persistent ? min(count, sm_count * target_blocks_per_sm) : count;
    kernel<<<grid, kThreads, bytes, stream>>>(arg, tiles_per_image);
    return cudaGetLastError();
}

template <class L, class R, int C, bool Nchw>
cudaError_t launch_ffn(int v, int sm_count, const Arguments& arg, cudaStream_t stream) {
    if (v == Wmma) return launch_tile<L, R, C, 32, Operation::Ffn, Nchw, Wmma>(sm_count, arg, stream);
    if constexpr (C == 64) {
        switch (v) {
        case Preload32: return launch_tile<L, R, C, 32, Operation::Ffn, Nchw, Preload32>(sm_count, arg, stream);
        case Persistent32: return launch_tile<L, R, C, 32, Operation::Ffn, Nchw, Persistent32>(sm_count, arg, stream);
        case Persistent64: return launch_tile<L, R, C, 64, Operation::Ffn, Nchw, Persistent64>(sm_count, arg, stream);
        case Preload64: return launch_tile<L, R, C, 64, Operation::Ffn, Nchw, Preload64>(sm_count, arg, stream);
        case WmmaPreload32: return launch_tile<L, R, C, 32, Operation::Ffn, Nchw, WmmaPreload32>(sm_count, arg, stream);
        }
    } else {
        if (v == Wide64) return launch_tile<L, R, C, 64, Operation::Ffn, Nchw, Wide64>(sm_count, arg, stream);
        if (v == WideK64) return launch_tile<L, R, C, 32, Operation::Ffn, Nchw, WideK64>(sm_count, arg, stream);
    }
    return launch_tile<L, R, C, 32, Operation::Ffn, Nchw, Mma>(sm_count, arg, stream);
}

template <class L, class R, int C>
cudaError_t dispatch_op(Operation op, bool nchw, int v, int sm_count, int cc,
                        const Arguments& arg, cudaStream_t stream) {
    switch (op) {
    case Operation::Pre:
        if (arg.turing)
            return launch_tile<L, R, C, 32, Operation::Pre, true, Wmma>(sm_count, arg, stream);
        if constexpr (C == 64)
            return launch_tile<L, R, C, 32, Operation::Pre, true, Preload32>(sm_count, arg, stream);
        return launch_tile<L, R, C, 32, Operation::Pre, true, Mma>(sm_count, arg, stream);
    case Operation::Post:
        if (arg.turing)
            return launch_tile<L, R, C, 32, Operation::Post, false, Wmma>(sm_count, arg, stream);
        if constexpr (C == 64)
            return launch_tile<L, R, C, 32, Operation::Post, false, Preload32>(sm_count, arg, stream);
        return launch_tile<L, R, C, 32, Operation::Post, false, Mma>(sm_count, arg, stream);
    case Operation::Ffn:
        if (v < 0) {
            if constexpr (C == 64) {
                // Five-generation empirical Roofline/occupancy law:
                // - Turing (sm_75) & Ada (sm_89): Persistent32 maximizes weight reuse.
                // - Ampere (sm_80) & Hopper (sm_90) / high-SM HBM: Preload32 avoids tail imbalance.
                // - Blackwell consumer (sm_120): Persistent32 <= 12288 rows, else streamed Mma.
                if (cc < 80 || cc == 89)
                    v = Persistent32;
                else if (cc == 80 || cc == 90 || sm_count >= 100)
                    v = Preload32;
                else
                    v = (int64_t(arg.batch) * arg.spatial <= 12288) ? Persistent32 : Mma;
            } else {
                v = arg.turing ? Wmma : Mma;
            }
        }
        return nchw ? launch_ffn<L, R, C, true>(v, sm_count, arg, stream) :
                      launch_ffn<L, R, C, false>(v, sm_count, arg, stream);
    case Operation::PostFfn:
        if constexpr (C == 64) {
            return nchw ? launch_tile<L, R, C, 32, Operation::PostFfn, true, Preload32>(sm_count, arg, stream) :
                          launch_tile<L, R, C, 32, Operation::PostFfn, false, Preload32>(sm_count, arg, stream);
        }
        return cudaErrorInvalidValue;
    }
    return cudaErrorInvalidValue;
}

template <class L, class R>
cudaError_t dispatch_channels(Operation op, int c, bool nchw, int v, int sm_count, int cc,
                              const Arguments& arg, cudaStream_t stream) {
    switch (c) {
    case 64: return dispatch_op<L, R, 64>(op, nchw, v, sm_count, cc, arg, stream);
    case 128: return dispatch_op<L, R, 128>(op, nchw, v, sm_count, cc, arg, stream);
    case 192: return dispatch_op<L, R, 192>(op, nchw, v, sm_count, cc, arg, stream);
    }
    return cudaErrorInvalidValue;
}

} // namespace

cudaError_t launch(Operation op, Precision low, bool float_residual, int c,
                   bool nchw, int v, int sm_count, int cc, const Arguments& args,
                   cudaStream_t stream) {
    if (low == Precision::Fp16) {
        return float_residual ? dispatch_channels<__half, float>(op, c, nchw, v, sm_count, cc, args, stream) :
                                dispatch_channels<__half, __half>(op, c, nchw, v, sm_count, cc, args, stream);
    }
    return float_residual ? dispatch_channels<__nv_bfloat16, float>(op, c, nchw, v, sm_count, cc, args, stream) :
                            dispatch_channels<__nv_bfloat16, __nv_bfloat16>(op, c, nchw, v, sm_count, cc, args, stream);
}

} // namespace converse2d::peripheral::tc
