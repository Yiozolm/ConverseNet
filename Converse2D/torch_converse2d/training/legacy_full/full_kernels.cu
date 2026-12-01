#include "../../core/common.h"
#include <climits>
#include "full_training.h"
#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/complex.h>
#include <ATen/CPUGeneratorImpl.h>
#include <c10/core/GradMode.h>
#include <c10/cuda/CUDAFunctions.h>
#include <cuda_runtime.h>
#include <array>
#include <cstdlib>
#include <mutex>
#include <type_traits>
#include <vector>

namespace converse2d::full_training {
using at::Tensor;
using I = int64_t;
template <class T> using Z = c10::complex<T>;
template <class T> __device__ Z<T> cj(Z<T> z) { return {z.real(), -z.imag()}; }
template <class T> __device__ T add_rn(T a, T b);
template <> __device__ float add_rn(float a, float b) {
    return __fadd_rn(a, b);
}
template <class T> __device__ T mul_rn(T a, T b);
template <> __device__ float mul_rn(float a, float b) {
    return __fmul_rn(a, b);
}
template <class T> __device__ Z<T> add(Z<T> a, Z<T> b) {
    return {add_rn(a.real(), b.real()), add_rn(a.imag(), b.imag())};
}
template <class T> __device__ T fma_rn(T a, T b, T c);
template <> __device__ float fma_rn(float a, float b, float c) {
    return __fmaf_rn(a, b, c);
}
// ATen's FP32 complex multiply rounds each component once, as one FMA, but
// which of the two products the SASS fuses differs between architectures
// (tools/v4_release_a100/aten_rounding_probe.py: sm_120 fuses ai*br in the
// imaginary part, sm_80 fuses ar*bi; both fuse ar*br in the real part). The
// fused kernels reproduce the frozen Python FP32 expression operation for
// operation, so they follow the pattern measured against at::mul on the
// current device at first use (ensure_product_pattern). Bit 0: the real part
// fuses ai*bi instead of ar*br; bit 1: the imaginary part fuses ar*bi instead
// of ai*br. Keeping the boundaries explicit prevents negation/conjugation from
// changing which term fuses.
__constant__ int c_product_pattern = 0;
template <class T> __device__ Z<T> product(Z<T> a, Z<T> b) {
    const int pattern = c_product_pattern;
    return {(pattern & 1) ? fma_rn(-a.imag(), b.imag(), mul_rn(a.real(), b.real()))
                          : fma_rn(a.real(), b.real(), -mul_rn(a.imag(), b.imag())),
            (pattern & 2) ? fma_rn(a.real(), b.imag(), mul_rn(a.imag(), b.real()))
                          : fma_rn(a.imag(), b.real(), mul_rn(a.real(), b.imag()))};
}

namespace {
struct ProductPatternState {
    int pattern = -1;  // -1: not yet measured on this device
    bool forced = false;
    int64_t matches[4] = {0, 0, 0, 0};  // real fuses ar*br, real fuses ai*bi, imag fuses ai*br, imag fuses ar*bi
};
std::mutex product_pattern_mutex;
std::array<ProductPatternState, 64> product_pattern_states;

// Compare at::mul on this device with the two single-FMA roundings of each
// component, computed in FP64 where FP32 products are exact. Deterministic
// sample; 65536 elements separate the patterns with certainty.
ProductPatternState measure_product_pattern(c10::Device device) {
    c10::NoGradGuard no_grad;
    auto gen = at::detail::createCPUGenerator(20261012);
    const auto opts = at::TensorOptions().dtype(at::kFloat);
    const int64_t n = 1 << 16;
    auto ar = at::randn({n}, gen, opts).to(device), ai = at::randn({n}, gen, opts).to(device),
         br = at::randn({n}, gen, opts).to(device), bi = at::randn({n}, gen, opts).to(device);
    auto m = at::view_as_real(at::complex(ar, ai) * at::complex(br, bi));
    const auto re = m.select(-1, 0).contiguous(), im = m.select(-1, 1).contiguous();
    const auto A = ar.to(at::kDouble), B = ai.to(at::kDouble), C = br.to(at::kDouble), D = bi.to(at::kDouble);
    const auto r = [](const at::Tensor &t) { return t.to(at::kFloat); };
    const auto d = [](const at::Tensor &t) { return t.to(at::kDouble); };
    ProductPatternState state;
    state.matches[0] = at::equal(re, r(A * C - d(r(B * D))));
    state.matches[1] = at::equal(re, r(d(r(A * C)) - B * D));
    state.matches[2] = at::equal(im, r(d(r(A * D)) + B * C));
    state.matches[3] = at::equal(im, r(A * D + d(r(B * C))));
    int pattern = 0;
    if (state.matches[1] && !state.matches[0])
        pattern |= 1;
    if (state.matches[3] && !state.matches[2])
        pattern |= 2;
    state.pattern = pattern;  // no or ambiguous match keeps the historical sm_120 pattern
    return state;
}
} // namespace

void ensure_product_pattern() {
    const auto index = c10::cuda::current_device();
    TORCH_CHECK(index >= 0 && index < int(product_pattern_states.size()), "unsupported CUDA device index");
    std::lock_guard<std::mutex> lock(product_pattern_mutex);
    auto &state = product_pattern_states[index];
    if (state.pattern >= 0)
        return;
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    C10_CUDA_CHECK(cudaStreamIsCapturing(c10::cuda::getCurrentCUDAStream(), &status));
    TORCH_CHECK(status == cudaStreamCaptureStatusNone,
                "converse2d: the ATen complex product pattern of this device is measured at first "
                "use and cannot be measured inside CUDA graph capture; run one differentiable call "
                "outside capture first");
    ProductPatternState measured;
    const char *forced = std::getenv("CONVERSE2D_PRODUCT_PATTERN");
    if (forced && *forced) {
        measured.pattern = std::atoi(forced) & 3;
        measured.forced = true;
    } else {
        measured = measure_product_pattern(c10::Device(c10::kCUDA, static_cast<c10::DeviceIndex>(index)));
    }
    C10_CUDA_CHECK(cudaMemcpyToSymbol(c_product_pattern, &measured.pattern, sizeof(int)));
    state = measured;
}

// [pattern, forced, real fuses ar*br, real fuses ai*bi, imag fuses ai*br, imag fuses ar*bi]
at::Tensor product_pattern_report() {
    ensure_product_pattern();
    std::lock_guard<std::mutex> lock(product_pattern_mutex);
    const auto &s = product_pattern_states[c10::cuda::current_device()];
    return at::tensor({int64_t(s.pattern), int64_t(s.forced), s.matches[0], s.matches[1], s.matches[2],
                       s.matches[3]}, at::kLong);
}
template <class T> __device__ T norm(Z<T> z);
template <> __device__ float norm(Z<float> z) {
    return __fadd_rn(__fmul_rn(z.real(), z.real()),
                     __fmul_rn(z.imag(), z.imag()));
}
__device__ I kc(I bc, I C, I KB, I KC) {
    return (KB == 1 ? 0 : bc / C) * KC + (KC == 1 ? 0 : bc % C);
}
Tensor plain(Tensor t) { return t.resolve_conj().resolve_neg().contiguous(); }
// Undefined outputs encode a uniform gradient mask without allocating dummy
// storage. Inputs needed only for a masked output are not materialized either.
template <class T> T *optional_data(const Tensor &t) {
    return t.defined() ? t.data_ptr<T>() : nullptr;
}
template <class T>
__global__ void prepare(const Z<T> *p, const Z<T> *k, Z<T> *pm, T *pw, I n,
                        I kn, I C, I HW, I KB, I KC) {
    I i = I(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    I ki = kc(i / HW, C, KB, KC) * HW + i % HW;
    pm[i] = product(k[ki], p[i]);
    if (i < kn)
        pw[i] = norm(k[i]);
}
template <class T>
__global__ void output(const Z<T> *y, const Z<T> *pm, const Z<T> *p,
                       const Z<T> *k, const T *d, Z<T> *out, Z<T> *q, I n, I C,
                       I H, I W, I s, I KB, I KC) {
    I i = I(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    I hw = H * W, bc = i / hw, h = (i / W) % H, w = i % W,
      kbc = kc(bc, C, KB, KC),
      di = ((KB == 1 ? 0 : bc / C) * C + bc % C) * hw + h * W + w;
    auto v = add(y[i], -pm[i]) / Z<T>(d[di], 0);
    q[i] = v;
    for (I a = 0; a < s; ++a)
        for (I b = 0; b < s; ++b) {
            I pos = (h + a * H) * (W * s) + w + b * W,
              j = bc * hw * s * s + pos, ki = kbc * hw * s * s + pos;
            out[j] = add(p[j], product(cj(k[ki]), v));
        }
}
template <class T>
__global__ void adj_output(const Z<T> *g, const Z<T> *k, const Z<T> *q, Z<T> *t,
                           Z<T> *direct, I n, I C, I H, I W, I s, I KB, I KC) {
    I i = I(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    I hs = H * s, ws = W * s, bc = i / (hs * ws), h = (i / ws) % hs, w = i % ws,
      ki = kc(bc, C, KB, KC) * hs * ws + h * ws + w,
      qi = (bc * H + h % H) * W + w % W;
    t[i] = product(g[i], k[ki]);
    if (direct)
        direct[i] = product(g[i], cj(q[qi]));
}
template <class T>
__global__ void adj_div(const Z<T> *t, const Z<T> *q, const T *d, Z<T> *gy,
                        Z<T> *gd, I n, I HW, I C, I KB) {
    I i = I(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    I bc = i / HW, di = ((KB == 1 ? 0 : bc / C) * C + bc % C) * HW + i % HW;
    Z<T> den(d[di], 0);
    if (gy)
        gy[i] = t[i] / den;
    if (gd)
        gd[i] = product(-t[i], cj(q[i] / den));
}
template <class T>
__global__ void adj_prediction(const Z<T> *g, const Z<T> *p, const Z<T> *k,
                               const Z<T> *gm, Z<T> *gp, Z<T> *gk, I n, I C,
                               I H, I W, I s, I KB, I KC, bool shared) {
    I i = I(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    I hs = H * s, ws = W * s, bc = i / (hs * ws), h = (i / ws) % hs, w = i % ws,
      ki = kc(bc, C, KB, KC) * hs * ws + h * ws + w,
      qi = (bc * H + h % H) * W + w % W;
    if (gp)
        gp[i] =
            add(shared ? add(g[i], -gm[qi]) : g[i], product(gm[qi], cj(k[ki])));
    if (gk)
        gk[i] = product(gm[qi], cj(p[i]));
}
template <class T>
__global__ void adj_kernel(const Z<T> *k, const Z<T> *a, const Z<T> *b,
                           const T *power, Z<T> *out, I n, I H, I W, I s) {
    I i = I(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    I hs = H * s, ws = W * s, bc = i / (hs * ws), h = (i / ws) % hs, w = i % ws;
    T v = power[(bc * H + h % H) * W + w % W];
    Z<T> c(mul_rn(v, mul_rn(T(2), k[i].real())),
           mul_rn(v, mul_rn(T(2), k[i].imag())));
    out[i] = add(add(add(a[i], b[i]), Z<T>(0, c.imag())), Z<T>(c.real(), 0));
}
std::vector<Tensor> full_prepare_cuda(Tensor p0, Tensor k0) {
    auto p = plain(p0), k = plain(k0), pm = at::empty(p.sizes(), p.options()),
         pw =
             at::empty(k.sizes(),
                       k.options().dtype(at::toRealValueType(k.scalar_type())));
    auto stream = c10::cuda::getCurrentCUDAStream();
    CONVERSE_DISPATCH_FP32(pw.scalar_type(), "full_prepare", [&] {
        prepare<scalar_t><<<(p.numel() + 255) / 256, 256, 0, stream>>>(
            p.data_ptr<Z<scalar_t>>(), k.data_ptr<Z<scalar_t>>(),
            pm.data_ptr<Z<scalar_t>>(), pw.data_ptr<scalar_t>(), p.numel(),
            k.numel(), p.size(1), p.size(2) * p.size(3), k.size(0), k.size(1));
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {pm, pw};
}
std::vector<Tensor> full_output_cuda(Tensor y0, Tensor pm0, Tensor p0,
                                     Tensor k0, Tensor d0, I s) {
    auto y = plain(y0), pm = plain(pm0), p = plain(p0), k = plain(k0),
         d = plain(d0), out = at::empty(p.sizes(), p.options()),
         q = at::empty(y.sizes(), y.options());
    auto stream = c10::cuda::getCurrentCUDAStream();
    CONVERSE_DISPATCH_FP32(d.scalar_type(), "full_output", [&] {
        output<scalar_t><<<(y.numel() + 255) / 256, 256, 0, stream>>>(
            y.data_ptr<Z<scalar_t>>(), pm.data_ptr<Z<scalar_t>>(),
            p.data_ptr<Z<scalar_t>>(), k.data_ptr<Z<scalar_t>>(),
            d.data_ptr<scalar_t>(), out.data_ptr<Z<scalar_t>>(),
            q.data_ptr<Z<scalar_t>>(), y.numel(), y.size(1), y.size(2),
            y.size(3), s, k.size(0), k.size(1));
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, q};
}
std::vector<Tensor> full_adjoint_output_cuda(Tensor g0, Tensor k0, Tensor q0,
                                             I s, bool need_k) {
    auto g = plain(g0), k = plain(k0), q = need_k ? plain(q0) : Tensor(),
         t = at::empty(g.sizes(), g.options()),
         d = need_k ? at::empty_like(t) : Tensor();
    auto stream = c10::cuda::getCurrentCUDAStream();
    CONVERSE_DISPATCH_FP32(
        at::toRealValueType(g.scalar_type()), "full_adj_output", [&] {
            adj_output<scalar_t><<<(g.numel() + 255) / 256, 256, 0, stream>>>(
                g.data_ptr<Z<scalar_t>>(), k.data_ptr<Z<scalar_t>>(),
                optional_data<Z<scalar_t>>(q), t.data_ptr<Z<scalar_t>>(),
                optional_data<Z<scalar_t>>(d), g.numel(), g.size(1), q0.size(2),
                q0.size(3), s, k.size(0), k.size(1));
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {t, d};
}
std::vector<Tensor> full_adjoint_div_cuda(Tensor t0, Tensor q0, Tensor d0,
                                          bool need_gy, bool need_gd) {
    auto t = plain(t0), q = need_gd ? plain(q0) : Tensor(), d = plain(d0);
    auto gy = need_gy ? at::empty(t.sizes(), t.options()) : Tensor(),
         gd = need_gd ? at::empty(t.sizes(), t.options()) : Tensor();
    auto stream = c10::cuda::getCurrentCUDAStream();
    CONVERSE_DISPATCH_FP32(d.scalar_type(), "full_adj_div", [&] {
        adj_div<scalar_t><<<(t.numel() + 255) / 256, 256, 0, stream>>>(
            t.data_ptr<Z<scalar_t>>(), optional_data<Z<scalar_t>>(q),
            d.data_ptr<scalar_t>(), optional_data<Z<scalar_t>>(gy),
            optional_data<Z<scalar_t>>(gd), t.numel(), t.size(2) * t.size(3),
            t.size(1), d.size(0));
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {gy, gd};
}
std::vector<Tensor> full_adjoint_prediction_cuda(Tensor g0, Tensor p0,
                                                 Tensor k0, Tensor gm0, I s,
                                                 bool shared, bool need_p,
                                                 bool need_k) {
    auto g = need_p ? plain(g0) : Tensor(), p = need_k ? plain(p0) : Tensor(),
         k = need_p ? plain(k0) : Tensor(), gm = plain(gm0);
    auto gp = need_p ? at::empty(p0.sizes(), p0.options()) : Tensor(),
         gk = need_k ? at::empty(p0.sizes(), p0.options()) : Tensor();
    auto stream = c10::cuda::getCurrentCUDAStream();
    CONVERSE_DISPATCH_FP32(
        at::toRealValueType(g0.scalar_type()), "full_adj_pred", [&] {
            adj_prediction<scalar_t>
                <<<(p0.numel() + 255) / 256, 256, 0, stream>>>(
                    optional_data<Z<scalar_t>>(g),
                    optional_data<Z<scalar_t>>(p),
                    optional_data<Z<scalar_t>>(k), gm.data_ptr<Z<scalar_t>>(),
                    optional_data<Z<scalar_t>>(gp),
                    optional_data<Z<scalar_t>>(gk), p0.numel(), p0.size(1),
                    gm.size(2), gm.size(3), s, k0.size(0), k0.size(1), shared);
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {gp, gk};
}
Tensor full_adjoint_kernel_cuda(Tensor k0, Tensor a0, Tensor b0, Tensor power0,
                                I s) {
    auto k = plain(k0), a = plain(a0), b = plain(b0), power = plain(power0),
         out = at::empty(k.sizes(), k.options());
    auto stream = c10::cuda::getCurrentCUDAStream();
    CONVERSE_DISPATCH_FP32(power.scalar_type(), "full_adj_kernel", [&] {
        adj_kernel<scalar_t><<<(k.numel() + 255) / 256, 256, 0, stream>>>(
            k.data_ptr<Z<scalar_t>>(), a.data_ptr<Z<scalar_t>>(),
            b.data_ptr<Z<scalar_t>>(), power.data_ptr<scalar_t>(),
            out.data_ptr<Z<scalar_t>>(), k.numel(), power.size(2),
            power.size(3), s);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
// --- Inlined from recompute_q.cuh ---
// Per-element s1 checkpoint recomputation. Inputs are from this exact call.
// Preserve the original complex division; do not replace it with scalar divide.
template<class T>__device__ Z<T> scale1_recompute_q(Z<T> y,Z<T> p,Z<T> k,T d) {
    const Z<T> pm=product(k,p);
    return add(y,-pm)/Z<T>(d,0);
}


// --- Inlined from batch_reduce.cuh ---
// Included inside converse2d::full_training, after the generic CUDA helpers.
// Only s1/B2 or B4/KB1/KC=C with an input VJP and a kernel VJP may use this.

template<class T>__global__ void scale1_batch_prepare(
    const Z<T>*g,const Z<T>*p,const Z<T>*k,const Z<T>*y,const T*d,Z<T>*gy,Z<T>*gd,I n,I m) {
    const I i=I(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=n)return;
    const Z<T>t=product(g[i],k[i%m]),den(d[i%m],0);
    // These are exactly the original scale1_adjoint expressions. The gy
    // output may temporarily be gp; the second launch then completes gp.
    gy[i]=t/den;
    const Z<T> qi=scale1_recompute_q(y[i],p[i],k[i%m],d[i%m]);
    gd[i]=product(-t,cj(qi/den));
}

template<class T,int Batch>__global__ void scale1_batch_kernel(
    const Z<T>*g,const Z<T>*p,const Z<T>*k,const Z<T>*y,const T*d,
    const Z<T>*gy,Z<T>*gp,const T*power,Z<T>*out,I m,bool shared) {
    const I i=I(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=m)return;
    const Z<T>zero(0,0),ki=k[i];
    Z<T>direct[4]={zero,zero,zero,zero};
    Z<T>prediction[4]={zero,zero,zero,zero};
    #pragma unroll
    for(int b=0;b<Batch;++b) {
        const I j=I(b)*m+i;
        const Z<T>gi=g[j],gyi=gy[j],gm=-gyi;
        // sum_to's ATen reduction is non-fastest-axis, with four independent
        // accumulators initialized to +0. Do not combine direct and prediction
        // before their reductions, and do not conjugate before summing direct.
        const Z<T> qi=scale1_recompute_q(y[j],p[j],ki,d[i]);
        direct[b]=add(zero,product(gi,cj(qi)));
        prediction[b]=add(zero,product(gm,cj(p[j])));
        if(gp) {
            // A unique (C,H,W) owner consumes every batch's intermediate gy
            // before writing that element's final gp, even when gy==gp.
            gp[j]=add(shared?add(gi,-gm):gi,product(gm,cj(ki)));
        }
    }
    // B2 must also execute the trailing +0,+0 combinations; omitting them
    // changes signed-zero behavior relative to Reduce.cuh::thread_reduce_impl.
    const Z<T>sum_direct=add(add(add(direct[0],direct[1]),direct[2]),direct[3]);
    const Z<T>sum_prediction=add(add(add(prediction[0],prediction[1]),prediction[2]),prediction[3]);
    const T v=power[i];
    const Z<T>power_value(mul_rn(v,mul_rn(T(2),ki.real())),
                           mul_rn(v,mul_rn(T(2),ki.imag())));
    out[i]=add(add(add(cj(sum_direct),sum_prediction),Z<T>(0,power_value.imag())),
               Z<T>(power_value.real(),0));
}

Scale1BatchAdjoint full_scale1_batch_prepare_cuda(
    Tensor g0,Tensor p0,Tensor k0,Tensor y0,Tensor d0,bool need_independent_y,bool need_prior) {
    TORCH_CHECK(need_independent_y||need_prior,"batch reduction needs a reusable input-gradient output");
    Scale1BatchAdjoint stage;
    // Materialize once, and retain all four read-only inputs until stage two.
    stage.g=plain(g0);stage.p=plain(p0);stage.k=plain(k0);
    stage.y=y0.is_same(p0)?stage.p:plain(y0);stage.d=plain(d0);
    auto d=stage.d;
    if(need_independent_y)stage.gy=at::empty(stage.g.sizes(),stage.g.options());
    if(need_prior)stage.gp=at::empty(stage.p.sizes(),stage.p.options());
    stage.intermediate_gy=stage.gy.defined()?stage.gy:stage.gp;
    // Keep the complex allocation: host real(gd) must have stride two for
    // precisely the same B reduction and subsequent regularizer reduction.
    stage.gd=at::empty(stage.g.sizes(),stage.g.options());
    auto stream=c10::cuda::getCurrentCUDAStream();
    CONVERSE_DISPATCH_FP32(d.scalar_type(),"full_scale1_batch_prepare",[&]{
        scale1_batch_prepare<scalar_t><<<(stage.g.numel()+255)/256,256,0,stream>>>(
            stage.g.data_ptr<Z<scalar_t>>(),stage.p.data_ptr<Z<scalar_t>>(),stage.k.data_ptr<Z<scalar_t>>(),stage.y.data_ptr<Z<scalar_t>>(),
            d.data_ptr<scalar_t>(),stage.intermediate_gy.data_ptr<Z<scalar_t>>(),stage.gd.data_ptr<Z<scalar_t>>(),
            stage.g.numel(),stage.k.numel());
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return stage;
}

Tensor full_scale1_batch_kernel_cuda(const Scale1BatchAdjoint& stage,Tensor power0,bool shared) {
    TORCH_CHECK(stage.g.size(0)==2||stage.g.size(0)==4,"batch reduction supports B2/B4 only");
    auto power=plain(power0),out=at::empty(stage.k.sizes(),stage.k.options());
    auto stream=c10::cuda::getCurrentCUDAStream();
    CONVERSE_DISPATCH_FP32(power.scalar_type(),"full_scale1_batch_kernel",[&]{
        auto launch=[&](auto tag) {
            constexpr int Batch=decltype(tag)::value;
            scale1_batch_kernel<scalar_t,Batch><<<(stage.k.numel()+255)/256,256,0,stream>>>(
                stage.g.data_ptr<Z<scalar_t>>(),stage.p.data_ptr<Z<scalar_t>>(),stage.k.data_ptr<Z<scalar_t>>(),
                stage.y.data_ptr<Z<scalar_t>>(),stage.d.data_ptr<scalar_t>(),stage.intermediate_gy.data_ptr<Z<scalar_t>>(),
                optional_data<Z<scalar_t>>(stage.gp),power.data_ptr<scalar_t>(),out.data_ptr<Z<scalar_t>>(),
                stage.k.numel(),shared);
        };
        if(stage.g.size(0)==2)launch(std::integral_constant<int,2>{});
        else launch(std::integral_constant<int,4>{});
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// --- Inlined from psf.cuh ---
// Included within converse2d::full_training by full_fusion.cu. Both kernels
// only move FP32 values; no reduction, arithmetic reassociation or atomics.
template<class Index> __global__ void psf_pad_roll_kernel(
    const float* source, float* output, Index n, Index C, Index H, Index W,
    Index kh, Index kw, I s0, I s1, I s2, I s3) {
    const Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Index bc = i / (H * W);
    const Index h = ((i / W) % H + kh / 2) % H;
    const Index w = (i % W + kw / 2) % W;
    output[i] = h < kh && w < kw
        ? source[I(bc / C) * s0 + I(bc % C) * s1 + I(h) * s2 + I(w) * s3]
        : 0.0f;
}

template<class Index> __global__ void psf_pad_roll_backward_kernel(
    const float* gradient, float* output, Index n, Index C, Index H, Index W,
    Index kh, Index kw, I s0, I s1, I s2, I s3) {
    const Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Index bc = i / (kh * kw);
    Index h = (i / kw) % kh - kh / 2;
    Index w = i % kw - kw / 2;
    if (h < 0) h += H;
    if (w < 0) w += W;
    output[i] = gradient[I(bc / C) * s0 + I(bc % C) * s1 + I(h) * s2 + I(w) * s3];
}

Tensor psf_pad_roll_cuda(const Tensor& weight, I h, I w) {
    auto source = weight.resolve_conj().resolve_neg();
    auto output = at::empty({weight.size(0), weight.size(1), h, w}, weight.options());
    const I n = output.numel(), c = weight.size(1), kh = weight.size(2), kw = weight.size(3);
    const auto stream = c10::cuda::getCurrentCUDAStream(weight.get_device());
    const auto blocks = (n + 255) / 256;
    TORCH_CHECK(blocks <= INT_MAX, "PSF launch exceeds CUDA grid limit");
    if (n <= INT_MAX - 256 && h <= INT_MAX / 2 && w <= INT_MAX / 2) {
        psf_pad_roll_kernel<int><<<blocks, 256, 0, stream>>>(
            source.data_ptr<float>(), output.data_ptr<float>(), int(n), int(c), int(h), int(w), int(kh), int(kw),
            source.stride(0), source.stride(1), source.stride(2), source.stride(3));
    } else {
        psf_pad_roll_kernel<I><<<blocks, 256, 0, stream>>>(
            source.data_ptr<float>(), output.data_ptr<float>(), n, c, h, w, kh, kw,
            source.stride(0), source.stride(1), source.stride(2), source.stride(3));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

Tensor psf_pad_roll_backward_cuda(const Tensor& incoming, I kh, I kw) {
    auto gradient = incoming.resolve_conj().resolve_neg();
    auto output = at::empty({gradient.size(0), gradient.size(1), kh, kw}, gradient.options());
    const I n = output.numel(), c = gradient.size(1), h = gradient.size(2), w = gradient.size(3);
    const auto stream = c10::cuda::getCurrentCUDAStream(gradient.get_device());
    const auto blocks = (n + 255) / 256;
    TORCH_CHECK(blocks <= INT_MAX, "PSF backward launch exceeds CUDA grid limit");
    if (n <= INT_MAX - 256 && h <= INT_MAX && w <= INT_MAX) {
        psf_pad_roll_backward_kernel<int><<<blocks, 256, 0, stream>>>(
            gradient.data_ptr<float>(), output.data_ptr<float>(), int(n), int(c), int(h), int(w), int(kh), int(kw),
            gradient.stride(0), gradient.stride(1), gradient.stride(2), gradient.stride(3));
    } else {
        psf_pad_roll_backward_kernel<I><<<blocks, 256, 0, stream>>>(
            gradient.data_ptr<float>(), output.data_ptr<float>(), n, c, h, w, kh, kw,
            gradient.stride(0), gradient.stride(1), gradient.stride(2), gradient.stride(3));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

// --- Inlined from scale1.cuh ---
// Included within converse2d::full_training, after the generic CUDA helpers.
// Preserve the generic path's explicit FP32/FP64 rounding boundaries. s1 has
// no alias reductions, so only its pointwise stages are fused here.
template <class T>
__global__ void scale1_forward(const Z<T> *y, const Z<T> *p, const Z<T> *k,
                               const T *l, Z<T> *out, T *d, I n, I C,
                               I HW, I KB, I KC) {
    I i = I(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const I bc = i / HW, b = bc / C, c = bc % C, offset = i % HW;
    const I ki = kc(bc, C, KB, KC) * HW + offset;
    const I di = ((KB == 1 ? 0 : b) * C + c) * HW + offset;
    const Z<T> ki_value = k[ki], pi_value = p[i];
    const Z<T> pm = product(ki_value, pi_value);
    const T denominator = add_rn(norm(ki_value), l[c]);
    const Z<T> qi_value = add(y[i], -pm) / Z<T>(denominator, 0);

    out[i] = add(pi_value, product(cj(ki_value), qi_value));
    // D is (KB,C,H,W), including broadcast KC==1. Give each element exactly
    // one writer even when all batches compute the same denominator.
    if (KB != 1 || b == 0)
        d[di] = denominator;
}

// One thread per D element (kb,c,offset), looping over every batch that uses
// that kernel plane. k, l and the denominator are loaded or computed once and
// D gets one store; blockIdx.y = kb*C+c replaces per-element 64-bit div/mod.
// Each output element sees exactly the same FP32 operations as scale1_forward.
template <class T>
__global__ void scale1_forward_planes(const Z<T> *y, const Z<T> *p,
                                      const Z<T> *k, const T *l, Z<T> *out,
                                      T *d, int HW, int C, int B, int KB,
                                      int KC) {
    const int offset = blockIdx.x * blockDim.x + threadIdx.x;
    if (offset >= HW)
        return;
    const int row = blockIdx.y, kb = row / C, c = row - kb * C;
    const Z<T> ki_value = k[(I(kb) * KC + (KC == 1 ? 0 : c)) * HW + offset];
    const T denominator = add_rn(norm(ki_value), l[c]);
    d[I(row) * HW + offset] = denominator;
    const int first = KB == 1 ? 0 : kb, last = KB == 1 ? B : kb + 1;
    for (int b = first; b < last; ++b) {
        const I i = (I(b) * C + c) * HW + offset;
        const Z<T> pi_value = p[i];
        const Z<T> pm = product(ki_value, pi_value);
        const Z<T> qi_value = add(y[i], -pm) / Z<T>(denominator, 0);
        out[i] = add(pi_value, product(cj(ki_value), qi_value));
    }
}

template <class T, bool FuseKernel>
__global__ void
scale1_adjoint(const Z<T> *g, const Z<T> *p, const Z<T> *k, const Z<T> *y,
               const T *d, Z<T> *gy, Z<T> *gp, Z<T> *direct, Z<T> *prediction,
               Z<T> *gd, Z<T> *gk, I n, I C, I HW, I KB, I KC, bool shared) {
    I i = I(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const I bc = i / HW, offset = i % HW;
    const I ki = kc(bc, C, KB, KC) * HW + offset;
    const I di = ((KB == 1 ? 0 : bc / C) * C + bc % C) * HW + offset;
    const Z<T> gi = g[i], ki_value = k[ki], den(d[di], 0);
    const Z<T> t = product(gi, ki_value);
    Z<T> gyi, gm;
    if (gy || gp || direct || FuseKernel) {
        gyi = t / den;
        gm = -gyi;
    }
    // Shared inputs return gp as their combined gradient; keep gyi only in a
    // register and omit the unused independent-y output allocation/store.
    if (gy)
        gy[i] = gyi;
    // Keep complex storage: at::real(gd) must retain its stride-2 layout for
    // precisely the same broadcast and lambda reduction behavior as before.
    Z<T> qi,gd_value;
    if(gd||direct||FuseKernel)qi=scale1_recompute_q(y[i],p[i],ki_value,d[di]);
    if (gd || FuseKernel) {
        gd_value = product(-t, cj(qi / den));
        if (gd)
            gd[i] = gd_value;
    }
    if (gp)
        gp[i] = add(shared ? add(gi, -gm) : gi, product(gm, cj(ki_value)));
    if constexpr (FuseKernel) {
        // KB==B && KC==C: sum_to has no reduced dimensions. Match the
        // separate adj_kernel's conj, two mul_rn and nested-add boundaries.
        const T v = gd_value.real();
        const Z<T> direct_value = product(gi, cj(qi));
        const Z<T> prediction_value = product(gm, cj(p[i]));
        const Z<T> power_value(mul_rn(v, mul_rn(T(2), ki_value.real())),
                               mul_rn(v, mul_rn(T(2), ki_value.imag())));
        gk[i] = add(add(add(cj(direct_value), prediction_value),
                        Z<T>(0, power_value.imag())),
                    Z<T>(power_value.real(), 0));
    } else {
        // Do not conjugate direct before the host-side broadcast reduction.
        if (direct)
            direct[i] = product(gi, cj(qi));
        if (prediction)
            prediction[i] = product(gm, cj(p[i]));
    }
}

std::vector<Tensor> full_scale1_forward_cuda(Tensor y0, Tensor p0, Tensor k0,
                                             Tensor l0) {
    // Tensor identity is tested before resolving lazy flags/layout. The same
    // read-only spectrum then needs at most one materialization per call.
    auto y = plain(y0), p = y0.is_same(p0) ? y : plain(p0), k = plain(k0),
         l = plain(l0);
    auto out = at::empty(p.sizes(), p.options());
    auto d =
        at::empty({k.size(0), y.size(1), y.size(2), y.size(3)}, l.options());
    auto stream = c10::cuda::getCurrentCUDAStream();
    const int64_t HW = y.size(2) * y.size(3), rows = k.size(0) * y.size(1);
    if (HW <= INT32_MAX - 255 && rows <= 65535 && y.size(0) <= INT32_MAX) {
        const dim3 grid(unsigned((HW + 255) / 256), unsigned(rows));
        CONVERSE_DISPATCH_FP32(l.scalar_type(), "full_scale1_forward", [&] {
            scale1_forward_planes<scalar_t><<<grid, 256, 0, stream>>>(
                y.data_ptr<Z<scalar_t>>(), p.data_ptr<Z<scalar_t>>(),
                k.data_ptr<Z<scalar_t>>(), l.data_ptr<scalar_t>(),
                out.data_ptr<Z<scalar_t>>(), d.data_ptr<scalar_t>(), int(HW),
                int(y.size(1)), int(y.size(0)), int(k.size(0)),
                int(k.size(1)));
        });
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {out, Tensor(), d};
    }
    CONVERSE_DISPATCH_FP32(l.scalar_type(), "full_scale1_forward", [&] {
        scale1_forward<scalar_t><<<(y.numel() + 255) / 256, 256, 0, stream>>>(
            y.data_ptr<Z<scalar_t>>(), p.data_ptr<Z<scalar_t>>(),
            k.data_ptr<Z<scalar_t>>(), l.data_ptr<scalar_t>(),
            out.data_ptr<Z<scalar_t>>(),
            d.data_ptr<scalar_t>(), y.numel(), y.size(1), y.size(2) * y.size(3),
            k.size(0), k.size(1));
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, Tensor(), d};
}

std::vector<Tensor> full_scale1_adjoint_cuda(Tensor g0, Tensor p0, Tensor k0,
                                             Tensor y0, Tensor d0, bool shared,
                                             bool need_y, bool need_p,
                                             bool need_k, bool need_l) {
    auto g = plain(g0), p = (need_k ||need_l)? plain(p0) : Tensor(), k = plain(k0),
         y = (need_k || need_l) ? (y0.is_same(p0)?p:plain(y0)) : Tensor(), d = plain(d0);
    const bool fuse_kernel =
        need_k && k.size(0) == g.size(0) && k.size(1) == g.size(1);
    auto gy = need_y ? at::empty(g.sizes(), g.options()) : Tensor(),
         gp = need_p ? at::empty(p0.sizes(), p0.options()) : Tensor();
    auto direct =
        need_k && !fuse_kernel ? at::empty(g.sizes(), g.options()) : Tensor();
    auto prediction =
        need_k && !fuse_kernel ? at::empty(p0.sizes(), p0.options()) : Tensor();
    auto gd = (need_l || (need_k && !fuse_kernel))
                  ? at::empty(g.sizes(), g.options())
                  : Tensor();
    auto gk = fuse_kernel ? at::empty(k.sizes(), k.options()) : Tensor();
    auto stream = c10::cuda::getCurrentCUDAStream();
    CONVERSE_DISPATCH_FP32(d.scalar_type(), "full_scale1_adjoint", [&] {
        auto launch = [&](auto tag) {
            constexpr bool FuseKernel = decltype(tag)::value;
            scale1_adjoint<scalar_t, FuseKernel>
                <<<(g.numel() + 255) / 256, 256, 0, stream>>>(
                    g.data_ptr<Z<scalar_t>>(), optional_data<Z<scalar_t>>(p),
                    k.data_ptr<Z<scalar_t>>(), optional_data<Z<scalar_t>>(y),
                    d.data_ptr<scalar_t>(), optional_data<Z<scalar_t>>(gy),
                    optional_data<Z<scalar_t>>(gp),
                    optional_data<Z<scalar_t>>(direct),
                    optional_data<Z<scalar_t>>(prediction),
                    optional_data<Z<scalar_t>>(gd),
                    optional_data<Z<scalar_t>>(gk), g.numel(), g.size(1),
                    g.size(2) * g.size(3), k.size(0), k.size(1), shared);
        };
        if (fuse_kernel)
            launch(std::true_type{});
        else
            launch(std::false_type{});
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {gy, gp, direct, prediction, gd, gk};
}

// --- Inlined from scale2.cuh ---
// Included within converse2d::full_training, after the generic CUDA helpers.
// Only W>1 and ATen 32-bit-byte-offset alias reductions use this candidate.
// For contiguous B,C,2,H,2,W input those reductions visit 00,01,10,11 in
// one thread and combine four accumulators from left to right. Each value
// first adds the +0 identity, exactly as Reduce.cuh::thread_reduce_impl.
template <class T> __device__ Z<T> scale2_sum4(Z<T> a, Z<T> b, Z<T> c, Z<T> d) {
    const Z<T> zero(0, 0);
    return add(add(add(add(zero, a), add(zero, b)), add(zero, c)),
               add(zero, d));
}
template <class T> __device__ T scale2_sum4_real(T a, T b, T c, T d) {
    return add_rn(
        add_rn(add_rn(add_rn(T(0), a), add_rn(T(0), b)), add_rn(T(0), c)),
        add_rn(T(0), d));
}
template <class T>
__device__ Z<T> scale2_mean4(Z<T> a, Z<T> b, Z<T> c, Z<T> d) {
    const auto sum = scale2_sum4(a, b, c, d);
    return {mul_rn(sum.real(), T(0.25)), mul_rn(sum.imag(), T(0.25))};
}

template <class T>
__global__ void scale2_forward(const Z<T> *y, const Z<T> *p, const Z<T> *k,
                               const T *l, Z<T> *out, Z<T> *q, T *d, I n, I C,
                               I H, I W, I KB, I KC) {
    const I i = I(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const I hw = H * W, bc = i / hw, batch = bc / C, c = bc % C,
            h = (i / W) % H, w = i % W;
    const I kbc = kc(bc, C, KB, KC),
            di = ((KB == 1 ? 0 : batch) * C + c) * hw + i % hw;
    Z<T> filters[4], priors[4], products[4];
    T powers[4];
    I offsets[4];
#pragma unroll
    for (int a = 0; a < 2; ++a) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int j = 2 * a + b;
            offsets[j] = (h + a * H) * (2 * W) + w + b * W;
            filters[j] = k[kbc * (4 * hw) + offsets[j]];
            priors[j] = p[bc * (4 * hw) + offsets[j]];
            products[j] = product(filters[j], priors[j]);
            powers[j] = norm(filters[j]);
        }
    }
    const Z<T> prediction =
        scale2_mean4(products[0], products[1], products[2], products[3]);
    const T km = mul_rn(
        scale2_sum4_real(powers[0], powers[1], powers[2], powers[3]), T(0.25));
    const T denominator = add_rn(km, l[c]);
    const Z<T> correction = add(y[i], -prediction) / Z<T>(denominator, 0);
    q[i] = correction;
    if (KB != 1 || batch == 0)
        d[di] = denominator;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        out[bc * (4 * hw) + offsets[j]] =
            add(priors[j], product(cj(filters[j]), correction));
}

template <class T, bool FuseKernel>
__global__ void scale2_adjoint(const Z<T> *g, const Z<T> *p, const Z<T> *k,
                               const Z<T> *q, const T *d, Z<T> *gy, Z<T> *gp,
                               Z<T> *direct, Z<T> *prediction, Z<T> *gd,
                               Z<T> *gk, I n, I C, I H, I W, I KB, I KC) {
    const I i = I(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const I hw = H * W, bc = i / hw, h = (i / W) % H, w = i % W,
            kbc = kc(bc, C, KB, KC);
    const I di = ((KB == 1 ? 0 : bc / C) * C + bc % C) * hw + i % hw;
    Z<T> filters[4], grads[4], products[4];
    I offsets[4];
#pragma unroll
    for (int a = 0; a < 2; ++a) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int j = 2 * a + b;
            offsets[j] = (h + a * H) * (2 * W) + w + b * W;
            filters[j] = k[kbc * (4 * hw) + offsets[j]];
            grads[j] = g[bc * (4 * hw) + offsets[j]];
            products[j] = product(grads[j], filters[j]);
        }
    }
    const Z<T> t =
        scale2_sum4(products[0], products[1], products[2], products[3]);
    const Z<T> den(d[di], 0);
    Z<T> gyi;
    if (gy || gp || prediction || FuseKernel)
        gyi = t / den;
    if (gy)
        gy[i] = gyi;
    // Complex storage retains the real-view stride seen by sum_to(gd).
    Z<T> gd_value;
    if (gd || FuseKernel) {
        gd_value = product(-t, cj(q[i] / den));
        if (gd)
            gd[i] = gd_value;
    }
    // ATen's CPU-scalar division multiplies by a complex reciprocal. Keep
    // the complex multiply's explicit FMA boundaries, including zero terms.
    if (gp || direct || prediction || FuseKernel) {
        const Z<T> gm = product(-gyi, Z<T>(T(0.25), T(0)));
        // With no kernel broadcast all kernel-gradient sum_to operations are
        // identities. Preserve the real power / 4 rounding separately from
        // both the complex gm / 4 and the subsequent 2*k multiplications.
        T power_scale;
        if constexpr (FuseKernel)
            power_scale = mul_rn(gd_value.real(), T(0.25));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const I index = bc * (4 * hw) + offsets[j];
            if (gp)
                gp[index] = add(grads[j], product(gm, cj(filters[j])));
            if constexpr (FuseKernel) {
                const Z<T> direct_value = product(grads[j], cj(q[i]));
                const Z<T> prediction_value = product(gm, cj(p[index]));
                const Z<T> power_value(
                    mul_rn(power_scale, mul_rn(T(2), filters[j].real())),
                    mul_rn(power_scale, mul_rn(T(2), filters[j].imag())));
                // Match the separate conj materialization and adj_kernel's
                // nested adds, including the zero real/imaginary components.
                gk[index] = add(add(add(cj(direct_value), prediction_value),
                                    Z<T>(0, power_value.imag())),
                                Z<T>(power_value.real(), 0));
            } else {
                if (direct)
                    direct[index] = product(grads[j], cj(q[i]));
                if (prediction)
                    prediction[index] = product(gm, cj(p[index]));
            }
        }
    }
}

std::vector<Tensor> full_scale2_forward_cuda(Tensor y0, Tensor p0, Tensor k0,
                                             Tensor l0) {
    auto y = plain(y0), p = plain(p0), k = plain(k0), l = plain(l0);
    auto out = at::empty(p.sizes(), p.options()),
         q = at::empty(y.sizes(), y.options());
    auto d =
        at::empty({k.size(0), y.size(1), y.size(2), y.size(3)}, l.options());
    auto stream = c10::cuda::getCurrentCUDAStream();
    CONVERSE_DISPATCH_FP32(l.scalar_type(), "full_scale2_forward", [&] {
        scale2_forward<scalar_t><<<(y.numel() + 255) / 256, 256, 0, stream>>>(
            y.data_ptr<Z<scalar_t>>(), p.data_ptr<Z<scalar_t>>(),
            k.data_ptr<Z<scalar_t>>(), l.data_ptr<scalar_t>(),
            out.data_ptr<Z<scalar_t>>(), q.data_ptr<Z<scalar_t>>(),
            d.data_ptr<scalar_t>(), y.numel(), y.size(1), y.size(2), y.size(3),
            k.size(0), k.size(1));
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, q, d};
}

std::vector<Tensor> full_scale2_adjoint_cuda(Tensor g0, Tensor p0, Tensor k0,
                                             Tensor q0, Tensor d0, bool need_y,
                                             bool need_p, bool need_k,
                                             bool need_l) {
    auto g = plain(g0), p = need_k ? plain(p0) : Tensor(), k = plain(k0),
         q = (need_k || need_l) ? plain(q0) : Tensor(), d = plain(d0);
    const bool fuse_kernel =
        need_k && k.size(0) == g.size(0) && k.size(1) == g.size(1);
    auto gy = need_y ? at::empty(q0.sizes(), q0.options()) : Tensor(),
         gp = need_p ? at::empty(p0.sizes(), p0.options()) : Tensor();
    auto direct =
        need_k && !fuse_kernel ? at::empty(g.sizes(), g.options()) : Tensor();
    auto prediction =
        need_k && !fuse_kernel ? at::empty(p0.sizes(), p0.options()) : Tensor();
    auto gd = (need_l || (need_k && !fuse_kernel))
                  ? at::empty(q0.sizes(), q0.options())
                  : Tensor();
    auto gk = fuse_kernel ? at::empty(k.sizes(), k.options()) : Tensor();
    auto stream = c10::cuda::getCurrentCUDAStream();
    CONVERSE_DISPATCH_FP32(d.scalar_type(), "full_scale2_adjoint", [&] {
        auto launch = [&](auto tag) {
            constexpr bool FuseKernel = decltype(tag)::value;
            scale2_adjoint<scalar_t, FuseKernel>
                <<<(q0.numel() + 255) / 256, 256, 0, stream>>>(
                    g.data_ptr<Z<scalar_t>>(), optional_data<Z<scalar_t>>(p),
                    k.data_ptr<Z<scalar_t>>(), optional_data<Z<scalar_t>>(q),
                    d.data_ptr<scalar_t>(), optional_data<Z<scalar_t>>(gy),
                    optional_data<Z<scalar_t>>(gp),
                    optional_data<Z<scalar_t>>(direct),
                    optional_data<Z<scalar_t>>(prediction),
                    optional_data<Z<scalar_t>>(gd),
                    optional_data<Z<scalar_t>>(gk), q0.numel(), q0.size(1),
                    q0.size(2), q0.size(3), k.size(0), k.size(1));
        };
        if (fuse_kernel)
            launch(std::true_type{});
        else
            launch(std::false_type{});
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {gy, gp, direct, prediction, gd, gk};
}

// --- Inlined from scale3.cuh ---
// Included within converse2d::full_training, after the generic CUDA helpers.
// For contiguous B,C,3,H,3,W with W>1 and a 32-bit ATen iterator, each
// output's nine aliases stay within one reduction thread. Reduce.cuh uses
// four accumulators: (0,4,8), (1,5), (2,6), (3,7), then combines them from
// left to right. A sequential sum of all nine values changes FP32 rounding.

template<class T>__device__ Z<T> scale3_combine(const Z<T>*values) {
    return add(add(add(values[0],values[1]),values[2]),values[3]);
}

template<class T>__device__ T scale3_combine_real(const T*values) {
    return add_rn(add_rn(add_rn(values[0],values[1]),values[2]),values[3]);
}

template<class T>__global__ void scale3_forward(
    const Z<T>*y,const Z<T>*p,const Z<T>*k,const T*l,
    Z<T>*out,Z<T>*q,T*d,I n,I C,I H,I W,I KB,I KC,
    T prediction_factor,T power_factor) {
    const I i=I(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=n)return;
    const I hw=H*W,bc=i/hw,batch=bc/C,c=bc%C,h=(i/W)%H,w=i%W;
    const I kbc=kc(bc,C,KB,KC),di=((KB==1?0:batch)*C+c)*hw+i%hw;
    Z<T>filters[9],priors[9];
    Z<T>prediction_sums[4]={Z<T>(0,0),Z<T>(0,0),Z<T>(0,0),Z<T>(0,0)};
    T power_sums[4]={T(0),T(0),T(0),T(0)};
    #pragma unroll
    for(int j=0;j<9;++j) {
        const I offset=(h+(j/3)*H)*(3*W)+w+(j%3)*W;
        filters[j]=k[kbc*(9*hw)+offset];
        priors[j]=p[bc*(9*hw)+offset];
        prediction_sums[j%4]=add(prediction_sums[j%4],product(filters[j],priors[j]));
        power_sums[j%4]=add_rn(power_sums[j%4],norm(filters[j]));
    }
    const Z<T>prediction_sum=scale3_combine(prediction_sums);
    const Z<T>prediction(mul_rn(prediction_sum.real(),prediction_factor),
                          mul_rn(prediction_sum.imag(),prediction_factor));
    const T km=mul_rn(scale3_combine_real(power_sums),power_factor);
    const T denominator=add_rn(km,l[c]);
    const Z<T>correction=add(y[i],-prediction)/Z<T>(denominator,0);
    q[i]=correction;
    // D has shape (KB,C,H,W), also when the kernel broadcasts channels.
    if(KB!=1||batch==0)d[di]=denominator;
    #pragma unroll
    for(int j=0;j<9;++j) {
        const I offset=(h+(j/3)*H)*(3*W)+w+(j%3)*W;
        out[bc*(9*hw)+offset]=add(priors[j],product(cj(filters[j]),correction));
    }
}

template<class T>__global__ void scale3_adjoint(
    const Z<T>*g,const Z<T>*p,const Z<T>*k,const Z<T>*q,const T*d,
    Z<T>*gy,Z<T>*gp,Z<T>*direct,Z<T>*prediction,Z<T>*gd,
    I n,I C,I H,I W,I KB,I KC,T inverse_aliases) {
    const I i=I(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=n)return;
    const I hw=H*W,bc=i/hw,h=(i/W)%H,w=i%W,kbc=kc(bc,C,KB,KC);
    const I di=((KB==1?0:bc/C)*C+bc%C)*hw+i%hw;
    Z<T>filters[9],grads[9];
    Z<T>adjoint_sums[4]={Z<T>(0,0),Z<T>(0,0),Z<T>(0,0),Z<T>(0,0)};
    #pragma unroll
    for(int j=0;j<9;++j) {
        const I offset=(h+(j/3)*H)*(3*W)+w+(j%3)*W;
        filters[j]=k[kbc*(9*hw)+offset];
        grads[j]=g[bc*(9*hw)+offset];
        adjoint_sums[j%4]=add(adjoint_sums[j%4],product(grads[j],filters[j]));
    }
    const Z<T>t=scale3_combine(adjoint_sums),den(d[di],0);
    Z<T>gyi;
    if(gy||gp||prediction)gyi=t/den;
    if(gy)gy[i]=gyi;
    // Keep complex storage so real(gd) has the original stride-2 layout at
    // every subsequent batch/channel and regularizer reduction boundary.
    if(gd)gd[i]=product(-t,cj(q[i]/den));
    if(gp||direct||prediction) {
        // This is ATen's complex CPU-scalar division by nine. Do not replace
        // it with componentwise real scaling or the forward mean's factor.
        const Z<T>gm=product(-gyi,Z<T>(inverse_aliases,T(0)));
        #pragma unroll
        for(int j=0;j<9;++j) {
            const I offset=(h+(j/3)*H)*(3*W)+w+(j%3)*W,index=bc*(9*hw)+offset;
            if(direct)direct[index]=product(grads[j],cj(q[i]));
            if(gp)gp[index]=add(grads[j],product(gm,cj(filters[j])));
            if(prediction)prediction[index]=product(gm,cj(p[index]));
        }
    }
}

std::vector<Tensor> full_scale3_forward_cuda(Tensor y0,Tensor p0,Tensor k0,Tensor l0) {
    auto y=plain(y0),p=plain(p0),k=plain(k0),l=plain(l0);
    auto out=at::empty(p.sizes(),p.options()),q=at::empty(y.sizes(),y.options());
    auto d=at::empty({k.size(0),y.size(1),y.size(2),y.size(3)},l.options());
    // Match MeanOps' host-side float(num_output_elements) / numel exactly.
    // Counts above 2**24 can make this differ from float(1/9), and the
    // prediction and power iterators have different counts with broadcasting.
    const float prediction_factor=static_cast<float>(y.numel())/p.numel();
    const float power_factor=static_cast<float>(k.numel()/9)/k.numel();
    auto stream=c10::cuda::getCurrentCUDAStream();
    CONVERSE_DISPATCH_FP32(l.scalar_type(),"full_scale3_forward",[&]{
        scale3_forward<scalar_t><<<(y.numel()+255)/256,256,0,stream>>>(
            y.data_ptr<Z<scalar_t>>(),p.data_ptr<Z<scalar_t>>(),k.data_ptr<Z<scalar_t>>(),l.data_ptr<scalar_t>(),
            out.data_ptr<Z<scalar_t>>(),q.data_ptr<Z<scalar_t>>(),d.data_ptr<scalar_t>(),
            y.numel(),y.size(1),y.size(2),y.size(3),k.size(0),k.size(1),prediction_factor,power_factor);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out,q,d};
}

std::vector<Tensor> full_scale3_adjoint_cuda(Tensor g0,Tensor p0,Tensor k0,Tensor q0,Tensor d0,bool need_y,bool need_p,bool need_k,bool need_l) {
    auto g=plain(g0),p=need_k?plain(p0):Tensor(),k=plain(k0),q=(need_k||need_l)?plain(q0):Tensor(),d=plain(d0);
    auto gy=need_y?at::empty(q0.sizes(),q0.options()):Tensor(),gp=need_p?at::empty(p0.sizes(),p0.options()):Tensor();
    auto direct=need_k?at::empty(g.sizes(),g.options()):Tensor(),prediction=need_k?at::empty(p0.sizes(),p0.options()):Tensor();
    auto gd=(need_k||need_l)?at::empty(q0.sizes(),q0.options()):Tensor();
    const float inverse_aliases=1.0f/9.0f;
    auto stream=c10::cuda::getCurrentCUDAStream();
    CONVERSE_DISPATCH_FP32(d.scalar_type(),"full_scale3_adjoint",[&]{
        scale3_adjoint<scalar_t><<<(q0.numel()+255)/256,256,0,stream>>>(
            g.data_ptr<Z<scalar_t>>(),optional_data<Z<scalar_t>>(p),k.data_ptr<Z<scalar_t>>(),optional_data<Z<scalar_t>>(q),d.data_ptr<scalar_t>(),
            optional_data<Z<scalar_t>>(gy),optional_data<Z<scalar_t>>(gp),optional_data<Z<scalar_t>>(direct),optional_data<Z<scalar_t>>(prediction),optional_data<Z<scalar_t>>(gd),
            q0.numel(),q0.size(1),q0.size(2),q0.size(3),k.size(0),k.size(1),inverse_aliases);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {gy,gp,direct,prediction,gd};
}


// --- Inlined from circular_pad.cuh ---
// Included inside converse2d::full_training by full_fusion.cu, after its
// ATen, CUDAGuard, CUDAStream and CUDAException headers. These kernels keep
// ATen's circular-pad CopySlices accumulation order without atomics.
template<class Index> __global__ void circular_pad_complex_forward_kernel(
    const float* source, Z<float>* output, Index n, Index h, Index w, Index pad) {
    const Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Index hp = h + 2 * pad, wp = w + 2 * pad;
    const Index bc = i / (hp * wp);
    Index row = (i / wp) % hp - pad;
    Index col = i % wp - pad;
    if (row < 0) row += h;
    else if (row >= h) row -= h;
    if (col < 0) col += w;
    else if (col >= w) col -= w;
    output[i] = Z<float>(source[(bc * h + row) * w + col], 0.0f);
}

template<class Index> __device__ __forceinline__ float circular_pad_vertical_fold(
    const Z<float>* gradient, Index base, Index row, Index col,
    Index h, Index wp, Index pad) {
    const float center = gradient[base + (pad + row) * wp + col].real();
    const float bottom = row < pad
        ? gradient[base + (pad + h + row) * wp + col].real() : 0.0f;
    const float after_bottom = __fadd_rn(center, bottom);
    // The top source first crosses the preceding bottom VJP's zero-add.
    // Do not drop these additions: they also define the signed-zero result.
    const float top = row >= h - pad
        ? __fadd_rn(gradient[base + (row - (h - pad)) * wp + col].real(), 0.0f)
        : 0.0f;
    return __fadd_rn(after_bottom, top);
}

template<class Index> __global__ void circular_pad_complex_backward_kernel(
    const Z<float>* gradient, float* output, Index n, Index h, Index w, Index pad) {
    const Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Index hp = h + 2 * pad, wp = w + 2 * pad;
    const Index bc = i / (h * w), row = (i / w) % h, col = i % w;
    const Index base = bc * hp * wp;
    const float center = circular_pad_vertical_fold(gradient, base, row, pad + col, h, wp, pad);
    const float right = col < pad
        ? circular_pad_vertical_fold(gradient, base, row, pad + w + col, h, wp, pad)
        : 0.0f;
    const float after_right = __fadd_rn(center, right);
    const float left = col >= w - pad
        ? __fadd_rn(circular_pad_vertical_fold(
            gradient, base, row, col - (w - pad), h, wp, pad), 0.0f)
        : 0.0f;
    output[i] = __fadd_rn(after_right, left);
}

Tensor circular_pad_complex_cuda(const Tensor& input, I pad) {
    TORCH_CHECK(input.is_cuda() && input.layout() == c10::kStrided &&
                input.scalar_type() == at::kFloat,
                "circular_pad_complex requires a CUDA FP32 strided input");
    TORCH_CHECK(input.dim() == 4 && input.numel() > 0 && input.is_contiguous() &&
                !input.is_neg() && !input.is_conj(),
                "circular_pad_complex requires a nonempty contiguous NCHW input without lazy flags");
    const I h = input.size(2), w = input.size(3);
    TORCH_CHECK(pad > 0 && pad <= h && pad <= w,
                "circular_pad_complex requires 1 <= padding <= min(H,W)");
    TORCH_CHECK(pad <= (INT64_MAX - h) / 2 && pad <= (INT64_MAX - w) / 2,
                "circular_pad_complex output size overflow");
    c10::cuda::CUDAGuard guard(input.device());
    auto output = at::empty({input.size(0), input.size(1), h + 2 * pad, w + 2 * pad},
                            input.options().dtype(at::kComplexFloat));
    const I n = output.numel(), blocks = (n - 1) / 256 + 1;
    TORCH_CHECK(blocks <= INT_MAX, "circular_pad_complex launch exceeds CUDA grid limit");
    const auto stream = c10::cuda::getCurrentCUDAStream(input.get_device());
    if (n <= INT_MAX - 256) {
        circular_pad_complex_forward_kernel<int><<<blocks, 256, 0, stream>>>(
            input.data_ptr<float>(), output.data_ptr<Z<float>>(),
            int(n), int(h), int(w), int(pad));
    } else {
        circular_pad_complex_forward_kernel<I><<<blocks, 256, 0, stream>>>(
            input.data_ptr<float>(), output.data_ptr<Z<float>>(), n, h, w, pad);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

Tensor circular_pad_complex_backward_cuda(const Tensor& incoming, I h, I w, I pad) {
    TORCH_CHECK(incoming.is_cuda() && incoming.layout() == c10::kStrided &&
                incoming.scalar_type() == at::kComplexFloat,
                "circular_pad_complex backward requires a CUDA complex64 strided gradient");
    TORCH_CHECK(h > 0 && w > 0 && pad > 0 && pad <= h && pad <= w &&
                pad <= (INT64_MAX - h) / 2 && pad <= (INT64_MAX - w) / 2,
                "circular_pad_complex backward received invalid dimensions or padding");
    TORCH_CHECK(incoming.dim() == 4 && incoming.numel() > 0 &&
                incoming.size(2) == h + 2 * pad && incoming.size(3) == w + 2 * pad,
                "circular_pad_complex backward gradient has the wrong shape");
    c10::cuda::CUDAGuard guard(incoming.device());
    auto gradient = incoming.resolve_conj().resolve_neg().contiguous();
    auto output = at::empty({gradient.size(0), gradient.size(1), h, w},
                            gradient.options().dtype(at::kFloat));
    const I n = output.numel(), blocks = (n - 1) / 256 + 1;
    TORCH_CHECK(blocks <= INT_MAX, "circular_pad_complex backward launch exceeds CUDA grid limit");
    const auto stream = c10::cuda::getCurrentCUDAStream(gradient.get_device());
    if (gradient.numel() <= INT_MAX - 256) {
        circular_pad_complex_backward_kernel<int><<<blocks, 256, 0, stream>>>(
            gradient.data_ptr<Z<float>>(), output.data_ptr<float>(),
            int(n), int(h), int(w), int(pad));
    } else {
        circular_pad_complex_backward_kernel<I><<<blocks, 256, 0, stream>>>(
            gradient.data_ptr<Z<float>>(), output.data_ptr<float>(), n, h, w, pad);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

// --- Inlined from real_crop.cuh ---
// Included inside converse2d::full_training by full_fusion.cu. Each output
// element has one writer: crop gradients are copied without floating-point
// arithmetic, and both components outside the crop are positive zero.
template<class Index> __global__ void real_crop_backward_kernel(
    const float* gradient, Z<float>* output,
    Index n, Index c, Index h, Index w, Index pad,
    Index stride_b, Index stride_c, Index stride_h, Index stride_w) {
    const Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Index bc = i / (h * w);
    const Index row = (i / w) % h, col = i % w;
    float real = 0.0f;
    if (row >= pad && row < h - pad && col >= pad && col < w - pad) {
        const Index offset = (bc / c) * stride_b + (bc % c) * stride_c
            + (row - pad) * stride_h + (col - pad) * stride_w;
        real = gradient[offset];
    }
    output[i] = Z<float>(real, 0.0f);
}

Tensor real_crop_cuda_backward(const Tensor& incoming, I b, I c, I h, I w, I pad) {
    TORCH_CHECK(incoming.is_cuda() && incoming.layout() == c10::kStrided &&
                incoming.scalar_type() == at::kFloat,
                "real_crop backward requires a CUDA FP32 strided gradient");
    // Subtraction-based bounds avoid overflowing 2 * pad before validation.
    TORCH_CHECK(b >= 0 && c >= 0 && h > 0 && w > 0 && pad >= 0 &&
                pad <= (h - 1) / 2 && pad <= (w - 1) / 2,
                "real_crop backward received invalid dimensions or padding");
    TORCH_CHECK(incoming.dim() == 4 && incoming.size(0) == b && incoming.size(1) == c &&
                incoming.size(2) == h - 2 * pad && incoming.size(3) == w - 2 * pad,
                "real_crop backward gradient has the wrong shape");
    I n = 1;
    for (const I size : {b, c, h, w}) {
        TORCH_CHECK(size == 0 || n <= INT64_MAX / size,
                    "real_crop backward output size overflow");
        n *= size;
    }
    TORCH_CHECK(n <= INT64_MAX / I(sizeof(Z<float>)),
                "real_crop backward output storage size overflow");
    const I blocks = n == 0 ? 0 : (n - 1) / 256 + 1;
    TORCH_CHECK(blocks <= INT_MAX, "real_crop backward launch exceeds CUDA grid limit");
    c10::cuda::CUDAGuard guard(incoming.device());
    // Lazy flags must be resolved before raw pointer access. Ordinary strided,
    // transposed and expanded gradients are read directly, without a copy.
    auto gradient = incoming.resolve_conj().resolve_neg();
    auto output = at::empty({b, c, h, w}, gradient.options().dtype(at::kComplexFloat));
    if (n == 0) return output;
    I strides[4], max_offset = 0;
    for (int dim = 0; dim < 4; ++dim) {
        // A singleton dimension never contributes an offset; its arbitrary
        // stride must not prevent otherwise valid 32-bit indexing.
        strides[dim] = gradient.size(dim) > 1 ? gradient.stride(dim) : 0;
        TORCH_CHECK(strides[dim] >= 0,
                    "real_crop backward does not support negative storage strides");
        const I extent = gradient.size(dim) - 1;
        TORCH_CHECK(extent == 0 || strides[dim] <= (INT64_MAX - max_offset) / extent,
                    "real_crop backward gradient offset overflow");
        max_offset += extent * strides[dim];
    }
    const auto stream = c10::cuda::getCurrentCUDAStream(gradient.get_device());
    if (n <= INT_MAX - 256 && max_offset <= INT_MAX) {
        real_crop_backward_kernel<int><<<blocks, 256, 0, stream>>>(
            gradient.data_ptr<float>(), output.data_ptr<Z<float>>(),
            int(n), int(c), int(h), int(w), int(pad),
            int(strides[0]), int(strides[1]), int(strides[2]), int(strides[3]));
    } else {
        real_crop_backward_kernel<I><<<blocks, 256, 0, stream>>>(
            gradient.data_ptr<float>(), output.data_ptr<Z<float>>(), n, c, h, w, pad,
            strides[0], strides[1], strides[2], strides[3]);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}


} // namespace converse2d::full_training
