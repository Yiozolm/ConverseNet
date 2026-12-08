#include "layernorm.h"
#include "../core/mixed_io.cuh"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <tuple>
#include <type_traits>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

namespace converse2d::peripheral {
namespace {

__device__ __forceinline__ float left_combine(float a,float b,float c,float d) {
    return __fadd_rn(__fadd_rn(__fadd_rn(a,b),c),d);
}

template<bool Variance>
__device__ __forceinline__ float term(float value,float mean) {
    if constexpr(Variance) {
        const float delta=__fsub_rn(value,mean);
        return __fmul_rn(delta,delta);
    }
    return value;
}

template<int Channels,int Stride,bool Variance>
__device__ __forceinline__ float lane_reduce(const float (*tile)[33],int x,int lane,float mean) {
    static_assert(Channels % (4 * Stride) == 0);
    float a0=0.f,a1=0.f,a2=0.f,a3=0.f;
    #pragma unroll 1
    for(int c=lane;c<Channels;c+=4*Stride) {
        a0=__fadd_rn(a0,term<Variance>(tile[c][x],mean));
        a1=__fadd_rn(a1,term<Variance>(tile[c+Stride][x],mean));
        a2=__fadd_rn(a2,term<Variance>(tile[c+2*Stride][x],mean));
        a3=__fadd_rn(a3,term<Variance>(tile[c+3*Stride][x],mean));
    }
    return left_combine(a0,a1,a2,a3);
}

template<int Channels,bool Variance>
__device__ __forceinline__ float partial(const float (*tile)[33],int x,int stride,int lane,float mean) {
    if constexpr (Channels >= 64) {
        if(stride==4)return lane_reduce<Channels,4,Variance>(tile,x,lane,mean);
    }
    if constexpr (Channels >= 128) {
        if(stride==8)return lane_reduce<Channels,8,Variance>(tile,x,lane,mean);
    }
    return lane_reduce<Channels,1,Variance>(tile,x,lane,mean);
}

int floor_power_two(int value) {
    int result=1;
    while(result<=value/2)result*=2;
    return result;
}

// Same source-derived ReduceConfig as the frozen serial variant.
int reduction_stride(int channels,int pixels,int hw,uintptr_t pointer,size_t elem_size=sizeof(float)) {
    int vector=4;
    while((pointer/elem_size)%vector || hw%vector)vector/=2;
    const int max_threads=512/vector;
    const int dim0=std::min(floor_power_two(pixels/vector),max_threads);
    const int dim1=std::min(floor_power_two(channels),max_threads);
    const int width=std::min(dim0,32);
    const int height=std::min(dim1,max_threads/width);
    return channels>=std::min(height*16,256) ? height : 1;
}

template<int Channels,bool OutputNHWC,typename InT=float,typename OutT=float>
__global__ void full_layernorm_parallel_two_pass(
    const InT* __restrict__ input,const float* __restrict__ weight,
    const float* __restrict__ bias,OutT* __restrict__ output,
    float* __restrict__ mean_out,float* __restrict__ denominator_out,
    int pixels,int hw,int mean_stride,int variance_stride,float factor,float eps) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    if constexpr (std::is_same_v<InT,__nv_bfloat16> || std::is_same_v<OutT,__nv_bfloat16>) return;
#endif
    using InTraits = converse2d::IoTraits<InT>;
    using OutTraits = converse2d::IoTraits<OutT>;
    __shared__ float tile[Channels][33];
    __shared__ float scratch[8][32];
    __shared__ float means[32];
    __shared__ float denominators[32];
    const int x=int(threadIdx.x),y=int(threadIdx.y);
    const int pixel=int(blockIdx.x)*32+x;
    const bool valid=pixel<pixels;
    const int base=valid ? (pixel/hw)*Channels*hw+pixel%hw : 0;
    if(valid) {
        #pragma unroll 1
        for(int c=y;c<Channels;c+=int(blockDim.y))
            tile[c][x]=InTraits::load(input,static_cast<size_t>(base+c*hw));
    }
    __syncthreads();

    float local=0.f;
    if(valid && y<mean_stride)
        local=partial<Channels,false>(tile,x,mean_stride,y,0.f);
    if(y<mean_stride)scratch[y][x]=local;
    __syncthreads();
    for(int offset=mean_stride/2;offset>0;offset>>=1) {
        if(y<offset)scratch[y][x]=__fadd_rn(scratch[y][x],scratch[y+offset][x]);
        __syncthreads();
    }
    if(y==0)means[x]=valid ? __fmul_rn(scratch[0][x],factor) : 0.f;
    __syncthreads();

    const float mean=means[x];
    local=0.f;
    if(valid && y<variance_stride)
        local=partial<Channels,true>(tile,x,variance_stride,y,mean);
    if(y<variance_stride)scratch[y][x]=local;
    __syncthreads();
    for(int offset=variance_stride/2;offset>0;offset>>=1) {
        if(y<offset)scratch[y][x]=__fadd_rn(scratch[y][x],scratch[y+offset][x]);
        __syncthreads();
    }
    if(y==0) {
        if(valid) {
            const float variance=__fmul_rn(scratch[0][x],factor);
            const float denominator=__fsqrt_rn(__fadd_rn(variance,eps));
            denominators[x]=denominator;
            if(denominator_out) {
                mean_out[pixel]=mean;
                denominator_out[pixel]=denominator;
            }
        } else denominators[x]=1.f;
    }
    __syncthreads();

    if constexpr (!OutputNHWC) {
        if(!valid)return;
        const float denominator=denominators[x];
        #pragma unroll 1
        for(int c=y;c<Channels;c+=int(blockDim.y)) {
            const int index=base+c*hw;
            const float normalized=__fdiv_rn(__fsub_rn(tile[c][x],mean),denominator);
            OutTraits::store(output,static_cast<size_t>(index),__fadd_rn(__fmul_rn(weight[c],normalized),bias[c]));
        }
    } else {
        if(valid) {
            const float denominator=denominators[x];
            #pragma unroll 1
            for(int c=y;c<Channels;c+=int(blockDim.y)) {
                const float normalized=__fdiv_rn(__fsub_rn(tile[c][x],mean),denominator);
                tile[c][x]=__fadd_rn(__fmul_rn(weight[c],normalized),bias[c]);
            }
        }
        __syncthreads();
        const int tid=y*32+x;
        const int nthreads=int(blockDim.y)*32;
        const int pix0=int(blockIdx.x)*32;
        for(int e=tid;e<32*Channels;e+=nthreads) {
            const int p_local=e/Channels;
            const int c_out=e-p_local*Channels;
            const int p_global=pix0+p_local;
            if(p_global<pixels) {
                OutTraits::store(output,size_t(p_global)*Channels+c_out,tile[c_out][p_local]);
            }
        }
    }
}

// Knuth TwoSum: hi+lo == hi_old+lo_old+value exactly (barring overflow); every
// operation is an explicit IEEE round so no contraction can reorder it.
__device__ __forceinline__ void two_sum_accumulate(float& hi,float& lo,float value) {
    const float s=__fadd_rn(hi,value);
    const float bb=__fsub_rn(s,hi);
    const float err=__fadd_rn(__fsub_rn(hi,__fsub_rn(s,bb)),__fsub_rn(value,bb));
    hi=s;
    lo=__fadd_rn(lo,err);
}

template<int Channels,typename IoT,typename GradT,typename KernelT>
void configure_max_smem_carveout_once(KernelT kernel,int device) {
    static std::atomic<uint8_t> configured[64]{};
    if(device>=0 && device<64 &&
       configured[device].load(std::memory_order_acquire)!=0) {
        return;
    }
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kernel,cudaFuncAttributePreferredSharedMemoryCarveout,cudaSharedmemCarveoutMaxShared));
    if(device>=0 && device<64) {
        configured[device].store(1,std::memory_order_release);
    }
}

// Single-pass register-cached LayerNorm backward for C <= 64 (32, 48, 64).
// Uses 64 threads (2 warps = 64 pixels/CTA) and 4-way batched global loads
// for memory-level parallelism. Each pixel reads input and grad ONCE and
// computes xhat = (input - m) / d ONCE, keeping exact bitwise-identical dx
// with STACK:0 / LOCAL:0 across sm_75, sm_80, sm_89 and sm_120.
template<typename IoT,typename GradT>
constexpr int reg64_min_blocks() {
    return (std::is_same_v<IoT,float> && std::is_same_v<GradT,float>) ? 6 : 4;
}

template<int Channels,bool GradNHWC,typename IoT=float,typename GradT=float>
__global__ void __launch_bounds__(64, reg64_min_blocks<IoT,GradT>()) full_layernorm_backward_reg64(
    const GradT* __restrict__ grad,const IoT* __restrict__ input,
    const float* __restrict__ mean,const float* __restrict__ denominator,
    const float* __restrict__ weight,const IoT* __restrict__ res_grad,
    IoT* __restrict__ grad_input,float* __restrict__ partials,
    int pixels,int hw,bool needs_input,bool needs_params) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    if constexpr (std::is_same_v<IoT,__nv_bfloat16> || std::is_same_v<GradT,__nv_bfloat16>) return;
#endif
    using IoTr = converse2d::IoTraits<IoT>;
    using GTr = converse2d::IoTraits<GradT>;
    __shared__ float w[Channels];
    __shared__ float sums[2][2][Channels];
    __shared__ float s_g[GradNHWC ? Channels : 1][GradNHWC ? 65 : 1];

    const int tid=int(threadIdx.x),lane=tid&31,warp=tid>>5;
    for(int c=tid;c<Channels;c+=64)w[c]=weight[c];
    if constexpr (GradNHWC) {
        constexpr int C4=Channels/4;
        const int pix0=int(blockIdx.x)*64;
        const bool vec_ok=((reinterpret_cast<uintptr_t>(grad)&(GTr::vec4_align-1u))==0u);
        if(vec_ok) {
            #pragma unroll 4
            for(int e=tid;e<64*C4;e+=64) {
                const int p_local=e/C4;
                const int v4=e-p_local*C4;
                const int p_global=pix0+p_local;
                const float4 gv=(p_global<pixels)
                    ? GTr::load4(grad,(size_t(p_global)*Channels+v4*4)/4)
                    : make_float4(0.f,0.f,0.f,0.f);
                s_g[v4*4+0][p_local]=gv.x;
                s_g[v4*4+1][p_local]=gv.y;
                s_g[v4*4+2][p_local]=gv.z;
                s_g[v4*4+3][p_local]=gv.w;
            }
        } else {
            for(int e=tid;e<64*Channels;e+=64) {
                const int p_local=e/Channels;
                const int c_in=e-p_local*Channels;
                const int p_global=pix0+p_local;
                s_g[c_in][p_local]=(p_global<pixels) ? GTr::load(grad,size_t(p_global)*Channels+c_in) : 0.f;
            }
        }
    }
    __syncthreads();

    const int pixel=int(blockIdx.x)*64+tid;
    const bool valid=pixel<pixels;
    const int base=valid ? (pixel/hw)*Channels*hw+pixel%hw : 0;
    const float m=valid ? mean[pixel] : 0.f;
    const float d=valid ? denominator[pixel] : 1.f;

    float r_xhat[Channels];
    float r_gw[Channels];
    float sum_g=0.f,sum_g_lo=0.f,sum_gx=0.f,sum_gx_lo=0.f;

    #pragma unroll
    for(int c=0;c<Channels;c+=4) {
        float gs[4]={0.f,0.f,0.f,0.f};
        float xs[4]={0.f,0.f,0.f,0.f};
        if(valid) {
            if constexpr (GradNHWC) {
                gs[0]=s_g[c+0][tid]; gs[1]=s_g[c+1][tid];
                gs[2]=s_g[c+2][tid]; gs[3]=s_g[c+3][tid];
            } else {
                gs[0]=GTr::load(grad,static_cast<size_t>(base+(c+0)*hw));
                gs[1]=GTr::load(grad,static_cast<size_t>(base+(c+1)*hw));
                gs[2]=GTr::load(grad,static_cast<size_t>(base+(c+2)*hw));
                gs[3]=GTr::load(grad,static_cast<size_t>(base+(c+3)*hw));
            }
            xs[0]=IoTr::load(input,static_cast<size_t>(base+(c+0)*hw));
            xs[1]=IoTr::load(input,static_cast<size_t>(base+(c+1)*hw));
            xs[2]=IoTr::load(input,static_cast<size_t>(base+(c+2)*hw));
            xs[3]=IoTr::load(input,static_cast<size_t>(base+(c+3)*hw));
        }
        #pragma unroll
        for(int k=0;k<4;++k) {
            const float xhat=valid ? __fdiv_rn(__fsub_rn(xs[k],m),d) : 0.f;
            const float gw=__fmul_rn(gs[k],w[c+k]);
            r_xhat[c+k]=xhat;
            r_gw[c+k]=gw;
            two_sum_accumulate(sum_g,sum_g_lo,gw);
            two_sum_accumulate(sum_gx,sum_gx_lo,__fmul_rn(gw,xhat));
            if(needs_params) {
                float pw=__fmul_rn(gs[k],xhat),pb=gs[k];
                #pragma unroll
                for(int offset=16;offset>0;offset>>=1) {
                    pw=__fadd_rn(pw,__shfl_xor_sync(0xffffffffu,pw,offset));
                    pb=__fadd_rn(pb,__shfl_xor_sync(0xffffffffu,pb,offset));
                }
                if(lane==0) {
                    sums[warp][0][c+k]=pw;
                    sums[warp][1][c+k]=pb;
                }
            }
        }
    }

    if(needs_input && valid) {
        constexpr float factor=1.f/Channels;
        const float a=__fmul_rn(__fadd_rn(sum_g,sum_g_lo),factor);
        const float b=__fmul_rn(__fadd_rn(sum_gx,sum_gx_lo),factor);
        if(res_grad) {
            #pragma unroll
            for(int c=0;c<Channels;c+=4) {
                const float r0=IoTr::ldg(res_grad,static_cast<size_t>(base+(c+0)*hw));
                const float r1=IoTr::ldg(res_grad,static_cast<size_t>(base+(c+1)*hw));
                const float r2=IoTr::ldg(res_grad,static_cast<size_t>(base+(c+2)*hw));
                const float r3=IoTr::ldg(res_grad,static_cast<size_t>(base+(c+3)*hw));
                IoTr::store(grad_input,static_cast<size_t>(base+(c+0)*hw),__fadd_rn(__fdiv_rn(__fsub_rn(__fsub_rn(r_gw[c+0],a),__fmul_rn(r_xhat[c+0],b)),d),r0));
                IoTr::store(grad_input,static_cast<size_t>(base+(c+1)*hw),__fadd_rn(__fdiv_rn(__fsub_rn(__fsub_rn(r_gw[c+1],a),__fmul_rn(r_xhat[c+1],b)),d),r1));
                IoTr::store(grad_input,static_cast<size_t>(base+(c+2)*hw),__fadd_rn(__fdiv_rn(__fsub_rn(__fsub_rn(r_gw[c+2],a),__fmul_rn(r_xhat[c+2],b)),d),r2));
                IoTr::store(grad_input,static_cast<size_t>(base+(c+3)*hw),__fadd_rn(__fdiv_rn(__fsub_rn(__fsub_rn(r_gw[c+3],a),__fmul_rn(r_xhat[c+3],b)),d),r3));
            }
        } else {
            #pragma unroll
            for(int c=0;c<Channels;++c) {
                IoTr::store(grad_input,static_cast<size_t>(base+c*hw),__fdiv_rn(__fsub_rn(__fsub_rn(r_gw[c],a),__fmul_rn(r_xhat[c],b)),d));
            }
        }
    }

    if(needs_params) {
        __syncthreads();
        for(int t=tid;t<2*Channels;t+=64) {
            const int k=t/Channels,c=t%Channels;
            partials[(size_t(blockIdx.x)*2+k)*Channels+c]=__fadd_rn(sums[0][k][c],sums[1][k][c]);
        }
    }
}

template<int Channels,bool GradNHWC,typename IoT=float,typename GradT=float>
__global__ void __launch_bounds__(128) full_layernorm_backward_ilp4(
    const GradT* __restrict__ grad,const IoT* __restrict__ input,
    const float* __restrict__ mean,const float* __restrict__ denominator,
    const float* __restrict__ weight,const IoT* __restrict__ res_grad,
    IoT* __restrict__ grad_input,float* __restrict__ partials,
    int pixels,int hw,bool needs_input,bool needs_params) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    if constexpr (std::is_same_v<IoT,__nv_bfloat16> || std::is_same_v<GradT,__nv_bfloat16>) return;
#endif
    using IoTr = converse2d::IoTraits<IoT>;
    using GTr = converse2d::IoTraits<GradT>;
    __shared__ float w[Channels];
    __shared__ float sums[4][2][Channels];
    __shared__ float s_g[GradNHWC ? 32 : 1][GradNHWC ? 129 : 1];

    const int tid=int(threadIdx.x),lane=tid&31,warp=tid>>5;
    for(int c=tid;c<Channels;c+=128)w[c]=weight[c];
    __syncthreads();

    const int pix0=int(blockIdx.x)*128;
    const int pixel=pix0+tid;
    const bool valid=pixel<pixels;
    const int base=valid ? (pixel/hw)*Channels*hw+pixel%hw : 0;
    const float m=valid ? mean[pixel] : 0.f;
    const float d=valid ? denominator[pixel] : 1.f;

    float sum_g=0.f,sum_g_lo=0.f,sum_gx=0.f,sum_gx_lo=0.f;
    for(int c_blk=0;c_blk<Channels;c_blk+=32) {
        if constexpr (GradNHWC) {
            for(int e=tid;e<128*32;e+=128) {
                const int p_local=e>>5;
                const int c_off=e&31;
                const int p_global=pix0+p_local;
                s_g[c_off][p_local]=(p_global<pixels) ? GTr::load(grad,size_t(p_global)*Channels+c_blk+c_off) : 0.f;
            }
            __syncthreads();
        }
        for(int c_off=0;c_off<32;c_off+=4) {
            const int c=c_blk+c_off;
            float gs[4]={0.f,0.f,0.f,0.f};
            float xs[4]={0.f,0.f,0.f,0.f};
            if(valid) {
                if constexpr (GradNHWC) {
                    gs[0]=s_g[c_off+0][tid]; gs[1]=s_g[c_off+1][tid];
                    gs[2]=s_g[c_off+2][tid]; gs[3]=s_g[c_off+3][tid];
                } else {
                    gs[0]=GTr::load(grad,static_cast<size_t>(base+(c+0)*hw));
                    gs[1]=GTr::load(grad,static_cast<size_t>(base+(c+1)*hw));
                    gs[2]=GTr::load(grad,static_cast<size_t>(base+(c+2)*hw));
                    gs[3]=GTr::load(grad,static_cast<size_t>(base+(c+3)*hw));
                }
                xs[0]=IoTr::load(input,static_cast<size_t>(base+(c+0)*hw));
                xs[1]=IoTr::load(input,static_cast<size_t>(base+(c+1)*hw));
                xs[2]=IoTr::load(input,static_cast<size_t>(base+(c+2)*hw));
                xs[3]=IoTr::load(input,static_cast<size_t>(base+(c+3)*hw));
            }
            #pragma unroll
            for(int k=0;k<4;++k) {
                const float xhat=valid ? __fdiv_rn(__fsub_rn(xs[k],m),d) : 0.f;
                const float gw=__fmul_rn(gs[k],w[c+k]);
                two_sum_accumulate(sum_g,sum_g_lo,gw);
                two_sum_accumulate(sum_gx,sum_gx_lo,__fmul_rn(gw,xhat));
                if(needs_params) {
                    float pw=__fmul_rn(gs[k],xhat),pb=gs[k];
                    #pragma unroll
                    for(int offset=16;offset>0;offset>>=1) {
                        pw=__fadd_rn(pw,__shfl_xor_sync(0xffffffffu,pw,offset));
                        pb=__fadd_rn(pb,__shfl_xor_sync(0xffffffffu,pb,offset));
                    }
                    if(lane==0) {
                        sums[warp][0][c+k]=pw;
                        sums[warp][1][c+k]=pb;
                    }
                }
            }
        }
        if constexpr (GradNHWC) __syncthreads();
    }

    if(needs_input) {
        constexpr float factor=1.f/Channels;
        const float a=__fmul_rn(__fadd_rn(sum_g,sum_g_lo),factor);
        const float b=__fmul_rn(__fadd_rn(sum_gx,sum_gx_lo),factor);
        for(int c_blk=0;c_blk<Channels;c_blk+=32) {
            if constexpr (GradNHWC) {
                for(int e=tid;e<128*32;e+=128) {
                    const int p_local=e>>5;
                    const int c_off=e&31;
                    const int p_global=pix0+p_local;
                    s_g[c_off][p_local]=(p_global<pixels) ? GTr::load(grad,size_t(p_global)*Channels+c_blk+c_off) : 0.f;
                }
                __syncthreads();
            }
            if(valid) {
                for(int c_off=0;c_off<32;c_off+=4) {
                    const int c=c_blk+c_off;
                    float gs[4];
                    if constexpr (GradNHWC) {
                        gs[0]=s_g[c_off+0][tid]; gs[1]=s_g[c_off+1][tid];
                        gs[2]=s_g[c_off+2][tid]; gs[3]=s_g[c_off+3][tid];
                    } else {
                        gs[0]=GTr::load(grad,static_cast<size_t>(base+(c+0)*hw));
                        gs[1]=GTr::load(grad,static_cast<size_t>(base+(c+1)*hw));
                        gs[2]=GTr::load(grad,static_cast<size_t>(base+(c+2)*hw));
                        gs[3]=GTr::load(grad,static_cast<size_t>(base+(c+3)*hw));
                    }
                    const float x0=IoTr::load(input,static_cast<size_t>(base+(c+0)*hw));
                    const float x1=IoTr::load(input,static_cast<size_t>(base+(c+1)*hw));
                    const float x2=IoTr::load(input,static_cast<size_t>(base+(c+2)*hw));
                    const float x3=IoTr::load(input,static_cast<size_t>(base+(c+3)*hw));
                    const float xs[4]={x0,x1,x2,x3};
                    #pragma unroll
                    for(int k=0;k<4;++k) {
                        const size_t i=static_cast<size_t>(base+(c+k)*hw);
                        const float xhat=__fdiv_rn(__fsub_rn(xs[k],m),d);
                        const float gw=__fmul_rn(gs[k],w[c+k]);
                        const float dx_val=__fdiv_rn(__fsub_rn(__fsub_rn(gw,a),__fmul_rn(xhat,b)),d);
                        IoTr::store(grad_input,i,res_grad ? __fadd_rn(dx_val,IoTr::load(res_grad,i)) : dx_val);
                    }
                }
            }
            if constexpr (GradNHWC) __syncthreads();
        }
    }

    if(needs_params) {
        __syncthreads();
        for(int t=tid;t<2*Channels;t+=128) {
            const int k=t/Channels,c=t%Channels;
            float s=sums[0][k][c];
            #pragma unroll
            for(int i=1;i<4;++i)s=__fadd_rn(s,sums[i][k][c]);
            partials[(size_t(blockIdx.x)*2+k)*Channels+c]=s;
        }
    }
}

int device_sm_count(int dev) {
    static std::atomic<int> cache[64]{};
    if (dev >= 0 && dev < 64) {
        const int v = cache[dev].load(std::memory_order_relaxed);
        if (v > 0) return v;
    }
    int sm = 0;
    if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sm <= 0) {
        sm = 32;
    }
    if (dev >= 0 && dev < 64) {
        cache[dev].store(sm, std::memory_order_relaxed);
    }
    return sm;
}

template<int Channels>
__global__ void __launch_bounds__(256) layernorm_reduce_params(
    const float* __restrict__ partials,
    float* __restrict__ grad_weight,
    float* __restrict__ grad_bias,
    int blocks) {
    constexpr int BX=(Channels%32==0) ? 32 : 16;
    constexpr int BY=256/BX;
    __shared__ float s_hi[BY][BX];
    __shared__ float s_lo[BY][BX];
    const int k=int(blockIdx.y);
    float* out=(k==0) ? grad_weight : grad_bias;
    if(!out)return;
    const int x=int(threadIdx.x);
    const int y=int(threadIdx.y);
    const int c=int(blockIdx.x)*BX+x;
    float hi=0.f,lo=0.f;
    for(int b=y;b<blocks;b+=BY) {
        two_sum_accumulate(hi,lo,partials[(size_t(b)*2+k)*Channels+c]);
    }
    s_hi[y][x]=hi;
    s_lo[y][x]=lo;
    __syncthreads();
    if(y==0) {
        float total_hi=0.f,total_lo=0.f;
        #pragma unroll
        for(int r=0;r<BY;++r) {
            two_sum_accumulate(total_hi,total_lo,s_hi[r][x]);
            two_sum_accumulate(total_hi,total_lo,s_lo[r][x]);
        }
        out[c]=__fadd_rn(total_hi,total_lo);
    }
}

template<int Channels>
__global__ void __launch_bounds__(256) layernorm_reduce_stage1(
    const float* __restrict__ partials,
    float* __restrict__ stage2,
    int blocks, int chunks,
    bool need_weight, bool need_bias) {
    constexpr int BX=(Channels%32==0) ? 32 : 16;
    constexpr int BY=256/BX;
    __shared__ float s_hi[BY][BX];
    __shared__ float s_lo[BY][BX];
    const int k=int(blockIdx.y);
    if((k==0 && !need_weight) || (k==1 && !need_bias)) return;
    const int chunk=int(blockIdx.z);
    const int chunk_size=(blocks+chunks-1)/chunks;
    const int b_start=chunk*chunk_size;
    const int b_end=min(b_start+chunk_size,blocks);
    const int x=int(threadIdx.x);
    const int y=int(threadIdx.y);
    const int c=int(blockIdx.x)*BX+x;
    float hi=0.f,lo=0.f;
    for(int b=b_start+y;b<b_end;b+=BY) {
        two_sum_accumulate(hi,lo,partials[(size_t(b)*2+k)*Channels+c]);
    }
    s_hi[y][x]=hi;
    s_lo[y][x]=lo;
    __syncthreads();
    if(y==0) {
        float total_hi=0.f,total_lo=0.f;
        #pragma unroll
        for(int r=0;r<BY;++r) {
            two_sum_accumulate(total_hi,total_lo,s_hi[r][x]);
            two_sum_accumulate(total_hi,total_lo,s_lo[r][x]);
        }
        const size_t base=(size_t(chunk)*2+k)*2;
        stage2[(base+0)*Channels+c]=total_hi;
        stage2[(base+1)*Channels+c]=total_lo;
    }
}

template<int Channels>
__global__ void __launch_bounds__(256) layernorm_reduce_stage2(
    const float* __restrict__ stage2,
    float* __restrict__ grad_weight,
    float* __restrict__ grad_bias,
    int chunks) {
    constexpr int BX=(Channels%32==0) ? 32 : 16;
    constexpr int BY=256/BX;
    __shared__ float s_hi[BY][BX];
    __shared__ float s_lo[BY][BX];
    const int k=int(blockIdx.y);
    float* out=(k==0) ? grad_weight : grad_bias;
    if(!out) return;
    const int x=int(threadIdx.x);
    const int y=int(threadIdx.y);
    const int c=int(blockIdx.x)*BX+x;
    float hi=0.f,lo=0.f;
    for(int ch=y;ch<chunks;ch+=BY) {
        const size_t base=(size_t(ch)*2+k)*2;
        two_sum_accumulate(hi,lo,stage2[(base+0)*Channels+c]);
        two_sum_accumulate(hi,lo,stage2[(base+1)*Channels+c]);
    }
    s_hi[y][x]=hi;
    s_lo[y][x]=lo;
    __syncthreads();
    if(y==0) {
        float total_hi=0.f,total_lo=0.f;
        #pragma unroll
        for(int r=0;r<BY;++r) {
            two_sum_accumulate(total_hi,total_lo,s_hi[r][x]);
            two_sum_accumulate(total_hi,total_lo,s_lo[r][x]);
        }
        out[c]=__fadd_rn(total_hi,total_lo);
    }
}

template<class Launch>
void dispatch_channels(int64_t channels, const Launch& launch) {
    switch(channels) {
        case 32: launch(std::integral_constant<int,32>{}); break;
        case 48: launch(std::integral_constant<int,48>{}); break;
        case 64: launch(std::integral_constant<int,64>{}); break;
        case 96: launch(std::integral_constant<int,96>{}); break;
        case 128: launch(std::integral_constant<int,128>{}); break;
        case 192: launch(std::integral_constant<int,192>{}); break;
        default: TORCH_CHECK(false,"Unsupported channel LayerNorm channel count");
    }
}

template<int Channels>
void launch_layernorm_param_reduction(
    const at::Tensor& partials, at::Tensor& grad_weight, at::Tensor& grad_bias,
    int blocks, int sm, cudaStream_t stream) {
    constexpr int BX = (Channels % 32 == 0) ? 32 : 16;
    constexpr int BY = 256 / BX;
    const dim3 rblock(BX, BY);
    const dim3 rgrid(unsigned(Channels / BX), 2);
    float* dw = grad_weight.defined() ? grad_weight.data_ptr<float>() : nullptr;
    float* db = grad_bias.defined() ? grad_bias.data_ptr<float>() : nullptr;
    if (blocks > 256) {
        const int base_blocks = (Channels / BX) * 2;
        const int target_chunks = (sm * 4 + base_blocks - 1) / base_blocks;
        const int chunks = std::clamp(target_chunks, 2, std::min((blocks + 63) / 64, 64));
        auto stage2 = at::empty({chunks, 2, 2, Channels}, partials.options());
        const dim3 s1grid(rgrid.x, rgrid.y, unsigned(chunks));
        layernorm_reduce_stage1<Channels><<<s1grid, rblock, 0, stream>>>(
            partials.const_data_ptr<float>(), stage2.data_ptr<float>(), blocks, chunks,
            dw != nullptr, db != nullptr);
        layernorm_reduce_stage2<Channels><<<rgrid, rblock, 0, stream>>>(
            stage2.const_data_ptr<float>(), dw, db, chunks);
    } else {
        layernorm_reduce_params<Channels><<<rgrid, rblock, 0, stream>>>(
            partials.const_data_ptr<float>(), dw, db, blocks);
    }
}

template<class Fn>
void dispatch_ln_channels_and_io(int64_t channels, at::ScalarType io_st, at::ScalarType other_st, Fn&& fn) {
    dispatch_channels(channels, [&](auto c_tag) {
        if (io_st == at::kFloat && other_st == at::kFloat) {
            fn(c_tag, static_cast<float*>(nullptr), static_cast<float*>(nullptr));
        } else if (io_st == at::kFloat && other_st == at::kHalf) {
            fn(c_tag, static_cast<float*>(nullptr), static_cast<__half*>(nullptr));
        } else if (io_st == at::kFloat && other_st == at::kBFloat16) {
            fn(c_tag, static_cast<float*>(nullptr), static_cast<__nv_bfloat16*>(nullptr));
        } else if (io_st == at::kHalf && other_st == at::kHalf) {
            fn(c_tag, static_cast<__half*>(nullptr), static_cast<__half*>(nullptr));
        } else if (io_st == at::kBFloat16 && other_st == at::kBFloat16) {
            fn(c_tag, static_cast<__nv_bfloat16*>(nullptr), static_cast<__nv_bfloat16*>(nullptr));
        } else {
            TORCH_CHECK(false, "Unsupported LayerNorm dtype pair");
        }
    });
}

template<int C>
__host__ __device__ constexpr int pure_nhwc_tp() {
    if constexpr (C == 48) return 4;
    else if constexpr (C <= 96) return 8;
    else return 16;
}

template<typename IoT, bool Vec4>
__global__ void __launch_bounds__(256) layout_nchw_to_nhwc_kernel(
    const IoT* __restrict__ x_nchw, IoT* __restrict__ y_nhwc, int B, int C, int hw) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    if constexpr (std::is_same_v<IoT, __nv_bfloat16>) return;
#endif
    using Tr = converse2d::IoTraits<IoT>;
    __shared__ float tile[32][33];
    const int tid = int(threadIdx.y) * 32 + int(threadIdx.x);
    const int p0 = int(blockIdx.x) * 32, c0 = int(blockIdx.y) * 32, b = int(blockIdx.z);
    if constexpr (Vec4) {
        const int row = tid >> 3;
        const int col4 = tid & 7;
        const int c = c0 + row;
        const int p4 = (p0 >> 2) + col4;
        const int hw4 = hw >> 2;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (c < C && p4 < hw4) {
            v = Tr::load4(x_nchw, (size_t(b) * C + c) * hw4 + p4);
        }
        tile[row][col4 * 4 + 0] = v.x;
        tile[row][col4 * 4 + 1] = v.y;
        tile[row][col4 * 4 + 2] = v.z;
        tile[row][col4 * 4 + 3] = v.w;
        __syncthreads();
        const int p_local = tid >> 3;
        const int c4_loc = tid & 7;
        const int p = p0 + p_local;
        const int c4 = (c0 >> 2) + c4_loc;
        const int C4 = C >> 2;
        if (p < hw && c4 < C4) {
            const float4 out_v = make_float4(
                tile[c4_loc * 4 + 0][p_local], tile[c4_loc * 4 + 1][p_local],
                tile[c4_loc * 4 + 2][p_local], tile[c4_loc * 4 + 3][p_local]);
            Tr::store4(y_nhwc, (size_t(b) * hw + p) * C4 + c4, out_v);
        }
    } else {
        const int x = int(threadIdx.x), y = int(threadIdx.y);
        const int p_in = p0 + x;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = y + i * 8, c = c0 + row;
            tile[row][x] = (p_in < hw && c < C) ? Tr::load(x_nchw, (size_t(b) * C + c) * hw + p_in) : 0.f;
        }
        __syncthreads();
        const int c_out = c0 + x;
        if (c_out < C) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = y + i * 8, p = p0 + row;
                if (p < hw) Tr::store(y_nhwc, (size_t(b) * hw + p) * C + c_out, tile[x][row]);
            }
        }
    }
}

template<typename IoT, bool Vec4>
__global__ void __launch_bounds__(256) layout_nhwc_to_nchw_kernel(
    const IoT* __restrict__ x_nhwc, IoT* __restrict__ y_nchw, int B, int C, int hw) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    if constexpr (std::is_same_v<IoT, __nv_bfloat16>) return;
#endif
    using Tr = converse2d::IoTraits<IoT>;
    __shared__ float tile[32][33];
    const int tid = int(threadIdx.y) * 32 + int(threadIdx.x);
    const int p0 = int(blockIdx.x) * 32, c0 = int(blockIdx.y) * 32, b = int(blockIdx.z);
    if constexpr (Vec4) {
        const int p_local = tid >> 3;
        const int c4_loc = tid & 7;
        const int p = p0 + p_local;
        const int c4 = (c0 >> 2) + c4_loc;
        const int C4 = C >> 2;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (p < hw && c4 < C4) {
            v = Tr::load4(x_nhwc, (size_t(b) * hw + p) * C4 + c4);
        }
        tile[p_local][c4_loc * 4 + 0] = v.x;
        tile[p_local][c4_loc * 4 + 1] = v.y;
        tile[p_local][c4_loc * 4 + 2] = v.z;
        tile[p_local][c4_loc * 4 + 3] = v.w;
        __syncthreads();
        const int c_local = tid >> 3;
        const int p4_loc = tid & 7;
        const int c = c0 + c_local;
        const int p4 = (p0 >> 2) + p4_loc;
        const int hw4 = hw >> 2;
        if (c < C && p4 < hw4) {
            const float4 out_v = make_float4(
                tile[p4_loc * 4 + 0][c_local], tile[p4_loc * 4 + 1][c_local],
                tile[p4_loc * 4 + 2][c_local], tile[p4_loc * 4 + 3][c_local]);
            Tr::store4(y_nchw, (size_t(b) * C + c) * hw4 + p4, out_v);
        }
    } else {
        const int x = int(threadIdx.x), y = int(threadIdx.y);
        const int c_in = c0 + x;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = y + i * 8, p = p0 + row;
            tile[row][x] = (p < hw && c_in < C) ? Tr::load(x_nhwc, (size_t(b) * hw + p) * C + c_in) : 0.f;
        }
        __syncthreads();
        const int p_out = p0 + x;
        if (p_out < hw) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = y + i * 8, c = c0 + row;
                if (c < C) Tr::store(y_nchw, (size_t(b) * C + c) * hw + p_out, tile[x][row]);
            }
        }
    }
}

template<int TP>
__device__ __forceinline__ float sub_warp_sum(float v, int tid) {
    const unsigned sub_mask = ((1u << TP) - 1u) << ((tid & 31) & ~(TP - 1));
    #pragma unroll
    for (int off = TP / 2; off > 0; off >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(sub_mask, v, off, TP));
    }
    return v;
}

template<int Channels, typename InT, typename OutT, bool Vec8>
__global__ void __launch_bounds__(256, 4) pure_nhwc_layernorm_fwd_kernel(
    const InT* __restrict__ input, const float* __restrict__ weight,
    const float* __restrict__ bias, OutT* __restrict__ output,
    float* __restrict__ mean_out, float* __restrict__ den_out,
    int pixels, float eps) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    if constexpr (std::is_same_v<InT, __nv_bfloat16> || std::is_same_v<OutT, __nv_bfloat16>) return;
#endif
    using InTr = converse2d::IoTraits<InT>;
    using OutTr = converse2d::IoTraits<OutT>;
    constexpr int TP = pure_nhwc_tp<Channels>();
    constexpr int C4 = Channels / 4;
    constexpr int V4 = C4 / TP;
    static_assert(!Vec8 || V4 == 2);
    constexpr int PIX_PER_BLK = 256 / TP;
    constexpr float inv_c = 1.f / float(Channels);

    __shared__ float sw[Channels];
    __shared__ float sb[Channels];
    const int tid = int(threadIdx.x);
    for (int c = tid; c < Channels; c += 256) {
        sw[c] = weight[c];
        sb[c] = bias[c];
    }
    __syncthreads();

    const int p_in_blk = tid / TP;
    const int sub_lane = tid & (TP - 1);
    const int pixel = int(blockIdx.x) * PIX_PER_BLK + p_in_blk;
    if (pixel >= pixels) return;

    const size_t base4 = size_t(pixel) * C4;
    float4 vals[V4];
    if constexpr (Vec8)
        converse2d::load_io_vectors<8>(input, base4 + 2 * sub_lane, vals);
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < V4; ++i) {
        const float4 v = Vec8 ? vals[i] : InTr::load4(input, base4 + sub_lane + i * TP);
        vals[i] = v;
        sum = __fadd_rn(sum, __fadd_rn(__fadd_rn(v.x, v.y), __fadd_rn(v.z, v.w)));
    }
    const float mean = __fmul_rn(sub_warp_sum<TP>(sum, tid), inv_c);

    float vsum = 0.f;
    #pragma unroll
    for (int i = 0; i < V4; ++i) {
        const float d0 = __fsub_rn(vals[i].x, mean);
        const float d1 = __fsub_rn(vals[i].y, mean);
        const float d2 = __fsub_rn(vals[i].z, mean);
        const float d3 = __fsub_rn(vals[i].w, mean);
        vals[i] = make_float4(d0, d1, d2, d3);
        vsum = __fadd_rn(vsum, __fadd_rn(__fadd_rn(__fmul_rn(d0, d0), __fmul_rn(d1, d1)),
                                         __fadd_rn(__fmul_rn(d2, d2), __fmul_rn(d3, d3))));
    }
    const float den = __fsqrt_rn(__fadd_rn(__fmul_rn(sub_warp_sum<TP>(vsum, tid), inv_c), eps));
    const float inv_den = __fdiv_rn(1.f, den);
    if (sub_lane == 0 && den_out) {
        mean_out[pixel] = mean;
        den_out[pixel] = den;
    }

    float4 ov8[V4];
    #pragma unroll
    for (int i = 0; i < V4; ++i) {
        const int idx4 = Vec8 ? 2 * sub_lane + i : sub_lane + i * TP;
        const int c0 = idx4 * 4;
        const float4 ov = make_float4(
            __fadd_rn(__fmul_rn(sw[c0 + 0], __fmul_rn(vals[i].x, inv_den)), sb[c0 + 0]),
            __fadd_rn(__fmul_rn(sw[c0 + 1], __fmul_rn(vals[i].y, inv_den)), sb[c0 + 1]),
            __fadd_rn(__fmul_rn(sw[c0 + 2], __fmul_rn(vals[i].z, inv_den)), sb[c0 + 2]),
            __fadd_rn(__fmul_rn(sw[c0 + 3], __fmul_rn(vals[i].w, inv_den)), sb[c0 + 3]));
        if constexpr (Vec8) ov8[i] = ov;
        else OutTr::store4(output, base4 + idx4, ov);
    }
    if constexpr (Vec8)
        converse2d::store_io_vectors<8>(output, base4 + 2 * sub_lane, ov8);
}

template<int Channels, typename BranchT, typename ResT, bool Vec8>
__global__ void __launch_bounds__(256) pure_nhwc_alpha_res_layernorm_fwd_kernel(
    const float* __restrict__ alpha, const BranchT* __restrict__ branch,
    const ResT* __restrict__ residual, const float* __restrict__ ln_w,
    const float* __restrict__ ln_b, ResT* __restrict__ x_out,
    BranchT* __restrict__ ln_out, float* __restrict__ mean_out,
    float* __restrict__ den_out, int pixels, float eps) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    if constexpr (std::is_same_v<BranchT, __nv_bfloat16> || std::is_same_v<ResT, __nv_bfloat16>) return;
#endif
    using BTr = converse2d::IoTraits<BranchT>;
    using RTr = converse2d::IoTraits<ResT>;
    constexpr int TP = pure_nhwc_tp<Channels>();
    constexpr int C4 = Channels / 4;
    constexpr int V4 = C4 / TP;
    static_assert(!Vec8 || V4 == 2);
    constexpr int PIX_PER_BLK = 256 / TP;
    constexpr float inv_c = 1.f / float(Channels);

    __shared__ float sa[Channels];
    __shared__ float sw[Channels];
    __shared__ float sb[Channels];
    const int tid = int(threadIdx.x);
    for (int c = tid; c < Channels; c += 256) {
        sa[c] = alpha[c];
        sw[c] = ln_w[c];
        sb[c] = ln_b[c];
    }
    __syncthreads();

    const int p_in_blk = tid / TP;
    const int sub_lane = tid & (TP - 1);
    const unsigned sub_mask = ((1u << TP) - 1u) << ((tid & 31) & ~(TP - 1));
    const int pixel = int(blockIdx.x) * PIX_PER_BLK + p_in_blk;
    if (pixel >= pixels) return;

    const size_t base4 = size_t(pixel) * C4;
    float vals[V4 * 4];
    float4 bv8[V4], rv8[V4], xv8[V4];
    if constexpr (Vec8) {
        converse2d::load_io_vectors<8>(branch, base4 + 2 * sub_lane, bv8);
        converse2d::load_io_vectors<8>(residual, base4 + 2 * sub_lane, rv8);
    }
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < V4; ++i) {
        const int idx4 = Vec8 ? 2 * sub_lane + i : sub_lane + i * TP;
        const int c0 = idx4 * 4;
        const float4 bv = Vec8 ? bv8[i] : BTr::load4(branch, base4 + idx4);
        const float4 rv = Vec8 ? rv8[i] : RTr::load4(residual, base4 + idx4);
        const float y0 = __fadd_rn(__fmul_rn(sa[c0 + 0], bv.x), rv.x);
        const float y1 = __fadd_rn(__fmul_rn(sa[c0 + 1], bv.y), rv.y);
        const float y2 = __fadd_rn(__fmul_rn(sa[c0 + 2], bv.z), rv.z);
        const float y3 = __fadd_rn(__fmul_rn(sa[c0 + 3], bv.w), rv.w);
        const float4 xv = make_float4(y0, y1, y2, y3);
        if constexpr (Vec8) xv8[i] = xv;
        else RTr::store4(x_out, base4 + idx4, xv);
        if constexpr (!std::is_same_v<ResT, float>) {
            vals[i * 4 + 0] = RTr::to_float(RTr::from_float(y0));
            vals[i * 4 + 1] = RTr::to_float(RTr::from_float(y1));
            vals[i * 4 + 2] = RTr::to_float(RTr::from_float(y2));
            vals[i * 4 + 3] = RTr::to_float(RTr::from_float(y3));
        } else {
            vals[i * 4 + 0] = y0;
            vals[i * 4 + 1] = y1;
            vals[i * 4 + 2] = y2;
            vals[i * 4 + 3] = y3;
        }
        sum = __fadd_rn(sum, __fadd_rn(__fadd_rn(vals[i * 4 + 0], vals[i * 4 + 1]),
                                       __fadd_rn(vals[i * 4 + 2], vals[i * 4 + 3])));
    }
    if constexpr (Vec8)
        converse2d::store_io_vectors<8>(x_out, base4 + 2 * sub_lane, xv8);
    #pragma unroll
    for (int off = TP / 2; off > 0; off >>= 1) {
        sum = __fadd_rn(sum, __shfl_xor_sync(sub_mask, sum, off, TP));
    }
    const float mean = __fmul_rn(sum, inv_c);

    float vsum = 0.f;
    #pragma unroll
    for (int k = 0; k < V4 * 4; ++k) {
        const float d = __fsub_rn(vals[k], mean);
        vals[k] = d;
        vsum = __fadd_rn(vsum, __fmul_rn(d, d));
    }
    #pragma unroll
    for (int off = TP / 2; off > 0; off >>= 1) {
        vsum = __fadd_rn(vsum, __shfl_xor_sync(sub_mask, vsum, off, TP));
    }
    const float den = __fsqrt_rn(__fadd_rn(__fmul_rn(vsum, inv_c), eps));
    const float inv_den = __fdiv_rn(1.f, den);
    if (sub_lane == 0 && den_out) {
        mean_out[pixel] = mean;
        den_out[pixel] = den;
    }

    float4 ov8[V4];
    #pragma unroll
    for (int i = 0; i < V4; ++i) {
        const int idx4 = Vec8 ? 2 * sub_lane + i : sub_lane + i * TP;
        const int c0 = idx4 * 4;
        const float4 ov = make_float4(
            __fadd_rn(__fmul_rn(sw[c0 + 0], __fmul_rn(vals[i * 4 + 0], inv_den)), sb[c0 + 0]),
            __fadd_rn(__fmul_rn(sw[c0 + 1], __fmul_rn(vals[i * 4 + 1], inv_den)), sb[c0 + 1]),
            __fadd_rn(__fmul_rn(sw[c0 + 2], __fmul_rn(vals[i * 4 + 2], inv_den)), sb[c0 + 2]),
            __fadd_rn(__fmul_rn(sw[c0 + 3], __fmul_rn(vals[i * 4 + 3], inv_den)), sb[c0 + 3]));
        if constexpr (Vec8) ov8[i] = ov;
        else BTr::store4(ln_out, base4 + idx4, ov);
    }
    if constexpr (Vec8)
        converse2d::store_io_vectors<8>(ln_out, base4 + 2 * sub_lane, ov8);
}

template<int Channels, typename IoT, typename GradT, bool Vec8>
__global__ void __launch_bounds__(256, 2) pure_nhwc_layernorm_bwd_kernel(
    const GradT* __restrict__ grad, const IoT* __restrict__ input,
    const float* __restrict__ mean, const float* __restrict__ den,
    const float* __restrict__ weight, const IoT* __restrict__ res_grad,
    IoT* __restrict__ grad_input, float* __restrict__ partials,
    int pixels, bool needs_input, bool needs_params) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    if constexpr (std::is_same_v<IoT, __nv_bfloat16> || std::is_same_v<GradT, __nv_bfloat16>) return;
#endif
    using IoTr = converse2d::IoTraits<IoT>;
    using GTr = converse2d::IoTraits<GradT>;
    constexpr int TP = pure_nhwc_tp<Channels>();
    constexpr int C4 = Channels / 4;
    constexpr int V4 = C4 / TP;
    static_assert(!Vec8 || V4 == 2);
    constexpr int PIX_PER_BLK = 256 / TP;
    constexpr float inv_c = 1.f / float(Channels);

    __shared__ float sw[Channels];
    __shared__ float s_red[PIX_PER_BLK][Channels + 1];
    const int tid = int(threadIdx.x);
    for (int c = tid; c < Channels; c += 256)
        sw[c] = weight[c];
    __syncthreads();

    const int p_in_blk = tid / TP;
    const int sub_lane = tid & (TP - 1);
    const unsigned sub_mask = ((1u << TP) - 1u) << ((tid & 31) & ~(TP - 1));
    float pw[V4 * 4];
    float pb[V4 * 4];
    #pragma unroll
    for (int k = 0; k < V4 * 4; ++k) {
        pw[k] = 0.f;
        pb[k] = 0.f;
    }

    const int stride = int(gridDim.x) * PIX_PER_BLK;
    for (int pixel = int(blockIdx.x) * PIX_PER_BLK + p_in_blk; pixel < pixels; pixel += stride) {
        const size_t base4 = size_t(pixel) * C4;
        const float m = mean[pixel];
        const float inv_d = __fdiv_rn(1.f, den[pixel]);
        float4 xv8[V4], gv8[V4];
        if constexpr (Vec8) {
            converse2d::load_io_vectors<8>(input, base4 + 2 * sub_lane, xv8);
            converse2d::load_io_vectors<8>(grad, base4 + 2 * sub_lane, gv8);
        }
        float xhat[V4 * 4];
        float gw[V4 * 4];
        float sg_hi = 0.f, sg_lo = 0.f, sgx_hi = 0.f, sgx_lo = 0.f;
        #pragma unroll
        for (int i = 0; i < V4; ++i) {
            const int idx4 = Vec8 ? 2 * sub_lane + i : sub_lane + i * TP;
            const int c0 = idx4 * 4;
            const float4 xv = Vec8 ? xv8[i] : IoTr::load4(input, base4 + idx4);
            const float4 gv = Vec8 ? gv8[i] : GTr::load4(grad, base4 + idx4);
            const float xs[4] = {xv.x, xv.y, xv.z, xv.w};
            const float gs[4] = {gv.x, gv.y, gv.z, gv.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float xh = __fmul_rn(__fsub_rn(xs[k], m), inv_d);
                const float gwv = __fmul_rn(gs[k], sw[c0 + k]);
                xhat[i * 4 + k] = xh;
                gw[i * 4 + k] = gwv;
                two_sum_accumulate(sg_hi, sg_lo, gwv);
                two_sum_accumulate(sgx_hi, sgx_lo, __fmul_rn(gwv, xh));
                if (needs_params) {
                    pw[i * 4 + k] = __fadd_rn(pw[i * 4 + k], __fmul_rn(gs[k], xh));
                    pb[i * 4 + k] = __fadd_rn(pb[i * 4 + k], gs[k]);
                }
            }
        }
        if (needs_input) {
            #pragma unroll
            for (int off = TP / 2; off > 0; off >>= 1) {
                const float o_sgh = __shfl_xor_sync(sub_mask, sg_hi, off, TP);
                const float o_sgl = __shfl_xor_sync(sub_mask, sg_lo, off, TP);
                two_sum_accumulate(sg_hi, sg_lo, o_sgh);
                sg_lo = __fadd_rn(sg_lo, o_sgl);
                const float o_gxh = __shfl_xor_sync(sub_mask, sgx_hi, off, TP);
                const float o_gxl = __shfl_xor_sync(sub_mask, sgx_lo, off, TP);
                two_sum_accumulate(sgx_hi, sgx_lo, o_gxh);
                sgx_lo = __fadd_rn(sgx_lo, o_gxl);
            }
            const float a = __fmul_rn(__fadd_rn(sg_hi, sg_lo), inv_c);
            const float b = __fmul_rn(__fadd_rn(sgx_hi, sgx_lo), inv_c);
            float4 rv8[V4], dx8[V4];
            if constexpr (Vec8) {
                if (res_grad)
                    converse2d::load_io_vectors<8>(res_grad, base4 + 2 * sub_lane, rv8);
            }
            #pragma unroll
            for (int i = 0; i < V4; ++i) {
                const int idx4 = Vec8 ? 2 * sub_lane + i : sub_lane + i * TP;
                float dx0 = __fmul_rn(__fsub_rn(__fsub_rn(gw[i * 4 + 0], a), __fmul_rn(xhat[i * 4 + 0], b)), inv_d);
                float dx1 = __fmul_rn(__fsub_rn(__fsub_rn(gw[i * 4 + 1], a), __fmul_rn(xhat[i * 4 + 1], b)), inv_d);
                float dx2 = __fmul_rn(__fsub_rn(__fsub_rn(gw[i * 4 + 2], a), __fmul_rn(xhat[i * 4 + 2], b)), inv_d);
                float dx3 = __fmul_rn(__fsub_rn(__fsub_rn(gw[i * 4 + 3], a), __fmul_rn(xhat[i * 4 + 3], b)), inv_d);
                if (res_grad) {
                    const float4 rv = Vec8 ? rv8[i] : IoTr::load4(res_grad, base4 + idx4);
                    dx0 = __fadd_rn(dx0, rv.x);
                    dx1 = __fadd_rn(dx1, rv.y);
                    dx2 = __fadd_rn(dx2, rv.z);
                    dx3 = __fadd_rn(dx3, rv.w);
                }
                const float4 dx = make_float4(dx0, dx1, dx2, dx3);
                if constexpr (Vec8) dx8[i] = dx;
                else IoTr::store4(grad_input, base4 + idx4, dx);
            }
            if constexpr (Vec8)
                converse2d::store_io_vectors<8>(grad_input, base4 + 2 * sub_lane, dx8);
        }
    }

    if (needs_params) {
        #pragma unroll
        for (int i = 0; i < V4; ++i) {
            const int c0 = ((Vec8 ? 2 * sub_lane + i : sub_lane + i * TP)) * 4;
            s_red[p_in_blk][c0 + 0] = pw[i * 4 + 0];
            s_red[p_in_blk][c0 + 1] = pw[i * 4 + 1];
            s_red[p_in_blk][c0 + 2] = pw[i * 4 + 2];
            s_red[p_in_blk][c0 + 3] = pw[i * 4 + 3];
        }
        __syncthreads();
        if (tid < Channels) {
            float hi = 0.f, lo = 0.f;
            #pragma unroll
            for (int r = 0; r < PIX_PER_BLK; ++r)
                two_sum_accumulate(hi, lo, s_red[r][tid]);
            partials[(size_t(blockIdx.x) * 2 + 0) * Channels + tid] = __fadd_rn(hi, lo);
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < V4; ++i) {
            const int c0 = ((Vec8 ? 2 * sub_lane + i : sub_lane + i * TP)) * 4;
            s_red[p_in_blk][c0 + 0] = pb[i * 4 + 0];
            s_red[p_in_blk][c0 + 1] = pb[i * 4 + 1];
            s_red[p_in_blk][c0 + 2] = pb[i * 4 + 2];
            s_red[p_in_blk][c0 + 3] = pb[i * 4 + 3];
        }
        __syncthreads();
        if (tid < Channels) {
            float hi = 0.f, lo = 0.f;
            #pragma unroll
            for (int r = 0; r < PIX_PER_BLK; ++r)
                two_sum_accumulate(hi, lo, s_red[r][tid]);
            partials[(size_t(blockIdx.x) * 2 + 1) * Channels + tid] = __fadd_rn(hi, lo);
        }
    }
}

template<class Fn>
void dispatch_ln_io_single(at::ScalarType st, Fn&& fn) {
    if (st == at::kFloat) fn(static_cast<float*>(nullptr));
    else if (st == at::kHalf) fn(static_cast<__half*>(nullptr));
    else if (st == at::kBFloat16) fn(static_cast<__nv_bfloat16*>(nullptr));
    else TORCH_CHECK(false, "Unsupported dtype in layout bridge");
}

} // namespace

at::Tensor channel_layernorm_cuda(const at::Tensor& input,const at::Tensor& weight,
                                  const at::Tensor& bias,double eps,
                                  at::Tensor* mean_out,at::Tensor* denominator_out,
                                  bool output_nhwc,
                                  c10::optional<at::ScalarType> out_dtype) {
    const auto hw=input.size(2)*input.size(3);
    const auto pixels=input.size(0)*hw;
    const auto target_dt=out_dtype.value_or(input.scalar_type());
    const auto out_opts=input.options().dtype(target_dt);
    const auto fp32_opts=weight.options();
    auto output=output_nhwc ? at::empty({pixels,input.size(1)},out_opts)
                            : at::empty(input.sizes(),out_opts);
    float* mean_pointer=nullptr;
    float* denominator_pointer=nullptr;
    if(mean_out && denominator_out) {
        *mean_out=at::empty({pixels},fp32_opts);
        *denominator_out=at::empty({pixels},fp32_opts);
        mean_pointer=mean_out->data_ptr<float>();
        denominator_pointer=denominator_out->data_ptr<float>();
    }
    const float factor=static_cast<float>(pixels)/static_cast<float>(input.numel());
    const int mean_stride=reduction_stride(int(input.size(1)),int(pixels),int(hw),
        reinterpret_cast<uintptr_t>(input.const_data_ptr()),input.element_size());
    const int variance_stride=reduction_stride(int(input.size(1)),int(pixels),int(hw),0,input.element_size());
    const int lanes=std::max(mean_stride,variance_stride);
    TORCH_CHECK((mean_stride==1 || mean_stride==4 || mean_stride==8) &&
                (variance_stride==1 || variance_stride==4 || variance_stride==8),"Unexpected reduction configuration");
    const int block_y=std::max(lanes,4);
    const dim3 block(32,unsigned(block_y));
    const dim3 grid(unsigned((pixels+31)/32));
    const auto stream=c10::cuda::getCurrentCUDAStream(input.get_device());
    dispatch_ln_channels_and_io(input.size(1),input.scalar_type(),target_dt,[&](auto tag,auto* in_tag,auto* out_tag) {
        constexpr int C=decltype(tag)::value;
        using InT=std::remove_pointer_t<decltype(in_tag)>;
        using OutT=std::remove_pointer_t<decltype(out_tag)>;
        if(output_nhwc) {
            full_layernorm_parallel_two_pass<C,true,InT,OutT><<<grid,block,0,stream>>>(
                static_cast<const InT*>(input.const_data_ptr()),weight.const_data_ptr<float>(),
                bias.const_data_ptr<float>(),static_cast<OutT*>(output.data_ptr()),mean_pointer,denominator_pointer,
                int(pixels),int(hw),mean_stride,variance_stride,factor,float(eps));
        } else if constexpr (std::is_same_v<InT,OutT>) {
            full_layernorm_parallel_two_pass<C,false,InT,OutT><<<grid,block,0,stream>>>(
                static_cast<const InT*>(input.const_data_ptr()),weight.const_data_ptr<float>(),
                bias.const_data_ptr<float>(),static_cast<OutT*>(output.data_ptr()),mean_pointer,denominator_pointer,
                int(pixels),int(hw),mean_stride,variance_stride,factor,float(eps));
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

std::tuple<at::Tensor,at::Tensor,at::Tensor> channel_layernorm_backward_cuda(
    const at::Tensor& grad_output,const at::Tensor& input,const at::Tensor& mean,
    const at::Tensor& denominator,const at::Tensor& weight,
    bool needs_input,bool needs_weight,bool needs_bias,
    bool grad_nhwc,const at::Tensor* residual_grad,at::Tensor* out_dx_opt) {
    const auto channels=input.size(1);
    const auto hw=input.size(2)*input.size(3);
    const auto pixels=input.size(0)*hw;
    const bool needs_params=needs_weight || needs_bias;
    const auto fp32_opts=weight.options();
    at::Tensor grad_input,grad_weight,grad_bias,partials;
    if(needs_input) {
        grad_input=(out_dx_opt && out_dx_opt->defined()) ? *out_dx_opt : at::empty(input.sizes(),input.options());
    }
    const int pix_per_block=(channels<=64) ? 64 : 128;
    const int blocks=int((pixels+pix_per_block-1)/pix_per_block);
    if(needs_params)partials=at::empty({blocks,2,channels},fp32_opts);
    const int device=input.get_device();
    const auto stream=c10::cuda::getCurrentCUDAStream(device);
    const void* res_raw=(residual_grad && residual_grad->defined())
        ? residual_grad->const_data_ptr() : nullptr;

    dispatch_ln_channels_and_io(channels,input.scalar_type(),grad_output.scalar_type(),[&](auto tag,auto* io_tag,auto* g_tag) {
        constexpr int C=decltype(tag)::value;
        using IoT=std::remove_pointer_t<decltype(io_tag)>;
        using GradT=std::remove_pointer_t<decltype(g_tag)>;
        const IoT* res_ptr=static_cast<const IoT*>(res_raw);
        IoT* dx_ptr=needs_input ? static_cast<IoT*>(grad_input.data_ptr()) : nullptr;
        if constexpr (C<=64) {
            if(grad_nhwc) {
                configure_max_smem_carveout_once<C,IoT,GradT>(full_layernorm_backward_reg64<C,true,IoT,GradT>,device);
                full_layernorm_backward_reg64<C,true,IoT,GradT><<<blocks,64,0,stream>>>(
                    static_cast<const GradT*>(grad_output.const_data_ptr()),
                    static_cast<const IoT*>(input.const_data_ptr()),
                    mean.const_data_ptr<float>(),denominator.const_data_ptr<float>(),
                    weight.const_data_ptr<float>(),res_ptr,dx_ptr,
                    needs_params ? partials.data_ptr<float>() : nullptr,
                    int(pixels),int(hw),needs_input,needs_params);
            } else if constexpr (std::is_same_v<IoT,float> && std::is_same_v<GradT,float>) {
                full_layernorm_backward_reg64<C,false,float,float><<<blocks,64,0,stream>>>(
                    grad_output.const_data_ptr<float>(),input.const_data_ptr<float>(),
                    mean.const_data_ptr<float>(),denominator.const_data_ptr<float>(),
                    weight.const_data_ptr<float>(),static_cast<const float*>(res_raw),
                    needs_input ? grad_input.data_ptr<float>() : nullptr,
                    needs_params ? partials.data_ptr<float>() : nullptr,
                    int(pixels),int(hw),needs_input,needs_params);
            }
        } else {
            if(grad_nhwc) {
                configure_max_smem_carveout_once<C,IoT,GradT>(full_layernorm_backward_ilp4<C,true,IoT,GradT>,device);
                full_layernorm_backward_ilp4<C,true,IoT,GradT><<<blocks,128,0,stream>>>(
                    static_cast<const GradT*>(grad_output.const_data_ptr()),
                    static_cast<const IoT*>(input.const_data_ptr()),
                    mean.const_data_ptr<float>(),denominator.const_data_ptr<float>(),
                    weight.const_data_ptr<float>(),res_ptr,dx_ptr,
                    needs_params ? partials.data_ptr<float>() : nullptr,
                    int(pixels),int(hw),needs_input,needs_params);
            } else if constexpr (std::is_same_v<IoT,float> && std::is_same_v<GradT,float>) {
                full_layernorm_backward_ilp4<C,false,float,float><<<blocks,128,0,stream>>>(
                    grad_output.const_data_ptr<float>(),input.const_data_ptr<float>(),
                    mean.const_data_ptr<float>(),denominator.const_data_ptr<float>(),
                    weight.const_data_ptr<float>(),static_cast<const float*>(res_raw),
                    needs_input ? grad_input.data_ptr<float>() : nullptr,
                    needs_params ? partials.data_ptr<float>() : nullptr,
                    int(pixels),int(hw),needs_input,needs_params);
            }
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if(needs_params) {
        if(needs_weight)grad_weight=at::empty({channels},fp32_opts);
        if(needs_bias)grad_bias=at::empty({channels},fp32_opts);
        const int sm = blocks > 256 ? device_sm_count(device) : 0;
        dispatch_channels(channels, [&](auto tag) {
            constexpr int C=decltype(tag)::value;
            launch_layernorm_param_reduction<C>(partials, grad_weight, grad_bias, blocks, sm, stream);
        });
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {grad_input,grad_weight,grad_bias};
}

at::Tensor layout_nchw_to_nhwc_cuda(const at::Tensor& x_nchw) {
    const int B = int(x_nchw.size(0)), C = int(x_nchw.size(1));
    const int hw = int(x_nchw.size(2) * x_nchw.size(3));
    auto y_nhwc = at::empty({int64_t(B) * hw, C}, x_nchw.options());
    if (y_nhwc.numel() == 0) return y_nhwc;
    const dim3 grid(unsigned((hw + 31) / 32), unsigned((C + 31) / 32), unsigned(B));
    const dim3 block(32, 8);
    const auto stream = c10::cuda::getCurrentCUDAStream(x_nchw.get_device());
    dispatch_ln_io_single(x_nchw.scalar_type(), [&](auto* tag) {
        using IoT = std::remove_pointer_t<decltype(tag)>;
        constexpr uintptr_t mask = converse2d::IoTraits<IoT>::vec4_align - 1u;
        const bool vec4 = (C % 4 == 0) && (hw % 4 == 0) &&
            ((reinterpret_cast<uintptr_t>(x_nchw.const_data_ptr()) & mask) == 0u) &&
            ((reinterpret_cast<uintptr_t>(y_nhwc.data_ptr()) & mask) == 0u);
        if (vec4) {
            layout_nchw_to_nhwc_kernel<IoT, true><<<grid, block, 0, stream>>>(
                static_cast<const IoT*>(x_nchw.const_data_ptr()),
                static_cast<IoT*>(y_nhwc.data_ptr()), B, C, hw);
        } else {
            layout_nchw_to_nhwc_kernel<IoT, false><<<grid, block, 0, stream>>>(
                static_cast<const IoT*>(x_nchw.const_data_ptr()),
                static_cast<IoT*>(y_nhwc.data_ptr()), B, C, hw);
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y_nhwc;
}

at::Tensor layout_nhwc_to_nchw_cuda(const at::Tensor& x_nhwc, int64_t B, int64_t H, int64_t W) {
    const int C = int(x_nhwc.size(1)), hw = int(H * W);
    auto y_nchw = at::empty({B, C, H, W}, x_nhwc.options());
    if (y_nchw.numel() == 0) return y_nchw;
    const dim3 grid(unsigned((hw + 31) / 32), unsigned((C + 31) / 32), unsigned(B));
    const dim3 block(32, 8);
    const auto stream = c10::cuda::getCurrentCUDAStream(x_nhwc.get_device());
    dispatch_ln_io_single(x_nhwc.scalar_type(), [&](auto* tag) {
        using IoT = std::remove_pointer_t<decltype(tag)>;
        constexpr uintptr_t mask = converse2d::IoTraits<IoT>::vec4_align - 1u;
        const bool vec4 = (C % 4 == 0) && (hw % 4 == 0) &&
            ((reinterpret_cast<uintptr_t>(x_nhwc.const_data_ptr()) & mask) == 0u) &&
            ((reinterpret_cast<uintptr_t>(y_nchw.data_ptr()) & mask) == 0u);
        if (vec4) {
            layout_nhwc_to_nchw_kernel<IoT, true><<<grid, block, 0, stream>>>(
                static_cast<const IoT*>(x_nhwc.const_data_ptr()),
                static_cast<IoT*>(y_nchw.data_ptr()), int(B), C, hw);
        } else {
            layout_nhwc_to_nchw_kernel<IoT, false><<<grid, block, 0, stream>>>(
                static_cast<const IoT*>(x_nhwc.const_data_ptr()),
                static_cast<IoT*>(y_nchw.data_ptr()), int(B), C, hw);
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y_nchw;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> channel_layernorm_pure_nhwc_forward_cuda(
    const at::Tensor& x_nhwc, const at::Tensor& weight, const at::Tensor& bias, double eps,
    at::ScalarType out_dtype, bool return_stats) {
    const int64_t pixels = x_nhwc.size(0), C = x_nhwc.size(1);
    auto out = at::empty({pixels, C}, x_nhwc.options().dtype(out_dtype));
    at::Tensor mean_t, den_t;
    if (return_stats) {
        mean_t = at::empty({pixels}, weight.options());
        den_t = at::empty({pixels}, weight.options());
    }
    if (pixels == 0) return {out, mean_t, den_t};
    const auto stream = c10::cuda::getCurrentCUDAStream(x_nhwc.get_device());
    dispatch_ln_channels_and_io(C, x_nhwc.scalar_type(), out_dtype, [&](auto c_tag, auto* in_tag, auto* out_tag) {
        constexpr int CH = decltype(c_tag)::value;
        using InT = std::remove_pointer_t<decltype(in_tag)>;
        using OutT = std::remove_pointer_t<decltype(out_tag)>;
        constexpr int PIX_PER_BLK = 256 / pure_nhwc_tp<CH>();
        const int blocks = int((pixels + PIX_PER_BLK - 1) / PIX_PER_BLK);
        auto kernel = pure_nhwc_layernorm_fwd_kernel<CH, InT, OutT, false>;
        if constexpr (CH == 8 * pure_nhwc_tp<CH>() && (sizeof(InT) == 2 || sizeof(OutT) == 2)) {
            if (((reinterpret_cast<uintptr_t>(x_nhwc.const_data_ptr())) & 15u) == 0u)
                kernel = pure_nhwc_layernorm_fwd_kernel<CH, InT, OutT, true>;
        }
        kernel<<<blocks, 256, 0, stream>>>(
            static_cast<const InT*>(x_nhwc.const_data_ptr()),
            weight.const_data_ptr<float>(), bias.const_data_ptr<float>(),
            static_cast<OutT*>(out.data_ptr()),
            return_stats ? mean_t.data_ptr<float>() : nullptr,
            return_stats ? den_t.data_ptr<float>() : nullptr,
            int(pixels), float(eps));
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, mean_t, den_t};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> channel_layernorm_pure_nhwc_backward_cuda(
    const at::Tensor& grad_nhwc, const at::Tensor& x_nhwc, const at::Tensor& mean,
    const at::Tensor& denominator, const at::Tensor& weight,
    bool needs_input, bool needs_weight, bool needs_bias,
    const at::Tensor* residual_grad_nhwc, at::Tensor* out_dx_opt) {
    const int64_t pixels = x_nhwc.size(0), C = x_nhwc.size(1);
    const bool needs_params = needs_weight || needs_bias;
    const auto fp32_opts = weight.options();
    at::Tensor grad_input, grad_weight, grad_bias;
    if (needs_input) {
        grad_input = (out_dx_opt && out_dx_opt->defined()) ? *out_dx_opt : at::empty_like(x_nhwc);
    }
    if (pixels == 0) {
        if (needs_weight) grad_weight = at::zeros({C}, fp32_opts);
        if (needs_bias) grad_bias = at::zeros({C}, fp32_opts);
        return {grad_input, grad_weight, grad_bias};
    }
    const auto stream = c10::cuda::getCurrentCUDAStream(x_nhwc.get_device());
    const void* res_raw = (residual_grad_nhwc && residual_grad_nhwc->defined())
        ? residual_grad_nhwc->const_data_ptr() : nullptr;

    const int sm = needs_params ? device_sm_count(x_nhwc.get_device()) : 0;
    const int max_param_blocks = std::max(256, sm * 6);
    at::Tensor partials;
    int launched_blocks = 0;
    dispatch_ln_channels_and_io(C, x_nhwc.scalar_type(), grad_nhwc.scalar_type(), [&](auto c_tag, auto* io_tag, auto* g_tag) {
        constexpr int CH = decltype(c_tag)::value;
        using IoT = std::remove_pointer_t<decltype(io_tag)>;
        using GradT = std::remove_pointer_t<decltype(g_tag)>;
        constexpr int PIX_PER_BLK = 256 / pure_nhwc_tp<CH>();
        const int full_blocks = int((pixels + PIX_PER_BLK - 1) / PIX_PER_BLK);
        launched_blocks = needs_params ? std::min(full_blocks, max_param_blocks) : full_blocks;
        if (needs_params) partials = at::empty({launched_blocks, 2, C}, fp32_opts);
        auto kernel = pure_nhwc_layernorm_bwd_kernel<CH, IoT, GradT, false>;
        if constexpr (CH == 8 * pure_nhwc_tp<CH>() && (sizeof(IoT) == 2 || sizeof(GradT) == 2)) {
            if (((reinterpret_cast<uintptr_t>(x_nhwc.const_data_ptr()) |
                 reinterpret_cast<uintptr_t>(grad_nhwc.const_data_ptr()) |
                 reinterpret_cast<uintptr_t>(res_raw) |
                 (needs_input ? reinterpret_cast<uintptr_t>(grad_input.data_ptr()) : 0u)) & 15u) == 0u)
                kernel = pure_nhwc_layernorm_bwd_kernel<CH, IoT, GradT, true>;
        }
        kernel<<<launched_blocks, 256, 0, stream>>>(
            static_cast<const GradT*>(grad_nhwc.const_data_ptr()),
            static_cast<const IoT*>(x_nhwc.const_data_ptr()),
            mean.const_data_ptr<float>(), denominator.const_data_ptr<float>(),
            weight.const_data_ptr<float>(), static_cast<const IoT*>(res_raw),
            needs_input ? static_cast<IoT*>(grad_input.data_ptr()) : nullptr,
            needs_params ? partials.data_ptr<float>() : nullptr,
            int(pixels), needs_input, needs_params);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (needs_params) {
        if (needs_weight) grad_weight = at::empty({C}, fp32_opts);
        if (needs_bias) grad_bias = at::empty({C}, fp32_opts);
        dispatch_channels(C, [&](auto c_tag) {
            constexpr int CH = decltype(c_tag)::value;
            launch_layernorm_param_reduction<CH>(
                partials, grad_weight, grad_bias, launched_blocks, sm, stream);
        });
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {grad_input, grad_weight, grad_bias};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
alpha_residual_layernorm_pure_nhwc_forward_cuda(
    const at::Tensor& alpha, const at::Tensor& branch_nhwc, const at::Tensor& residual_nhwc,
    const at::Tensor& ln_weight, const at::Tensor& ln_bias, double eps,
    at::ScalarType out_dtype, bool return_stats) {
    const int64_t pixels = residual_nhwc.size(0), C = residual_nhwc.size(1);
    auto x_out = at::empty_like(residual_nhwc);
    auto ln_out = at::empty({pixels, C}, branch_nhwc.options().dtype(out_dtype));
    at::Tensor mean_t, den_t;
    if (return_stats) {
        mean_t = at::empty({pixels}, ln_weight.options());
        den_t = at::empty({pixels}, ln_weight.options());
    }
    if (pixels == 0) return {x_out, ln_out, mean_t, den_t};
    const auto stream = c10::cuda::getCurrentCUDAStream(residual_nhwc.get_device());
    dispatch_ln_channels_and_io(C, residual_nhwc.scalar_type(), branch_nhwc.scalar_type(), [&](auto c_tag, auto* r_tag, auto* b_tag) {
        constexpr int CH = decltype(c_tag)::value;
        using ResT = std::remove_pointer_t<decltype(r_tag)>;
        using BranchT = std::remove_pointer_t<decltype(b_tag)>;
        constexpr int PIX_PER_BLK = 256 / pure_nhwc_tp<CH>();
        const int blocks = int((pixels + PIX_PER_BLK - 1) / PIX_PER_BLK);
        auto kernel = pure_nhwc_alpha_res_layernorm_fwd_kernel<CH, BranchT, ResT, false>;
        if constexpr (CH == 8 * pure_nhwc_tp<CH>() && (sizeof(BranchT) == 2 || sizeof(ResT) == 2)) {
            if (((reinterpret_cast<uintptr_t>(branch_nhwc.const_data_ptr()) |
                 reinterpret_cast<uintptr_t>(residual_nhwc.const_data_ptr())) & 15u) == 0u)
                kernel = pure_nhwc_alpha_res_layernorm_fwd_kernel<CH, BranchT, ResT, true>;
        }
        kernel<<<blocks, 256, 0, stream>>>(
            alpha.const_data_ptr<float>(),
            static_cast<const BranchT*>(branch_nhwc.const_data_ptr()),
            static_cast<const ResT*>(residual_nhwc.const_data_ptr()),
            ln_weight.const_data_ptr<float>(), ln_bias.const_data_ptr<float>(),
            static_cast<ResT*>(x_out.data_ptr()),
            static_cast<BranchT*>(ln_out.data_ptr()),
            return_stats ? mean_t.data_ptr<float>() : nullptr,
            return_stats ? den_t.data_ptr<float>() : nullptr,
            int(pixels), float(eps));
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {x_out, ln_out, mean_t, den_t};
}

} // namespace converse2d::peripheral
