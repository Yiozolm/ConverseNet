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
        const auto reduce=[&](auto tag) {
            constexpr int C=decltype(tag)::value;
            constexpr int BX=(C%32==0) ? 32 : 16;
            constexpr int BY=256/BX;
            const dim3 rblock(BX,BY);
            if(blocks>256) {
                const int sm=device_sm_count(device);
                const int base_blocks=(C/BX)*2;
                const int target_chunks=(sm*4+base_blocks-1)/base_blocks;
                const int chunks=std::clamp(target_chunks,2,std::min((blocks+63)/64,64));
                auto stage2=at::empty({chunks,2,2,C},fp32_opts);
                const dim3 s1grid(unsigned(C/BX),2,unsigned(chunks));
                layernorm_reduce_stage1<C><<<s1grid,rblock,0,stream>>>(
                    partials.const_data_ptr<float>(),stage2.data_ptr<float>(),
                    blocks,chunks,needs_weight,needs_bias);
                const dim3 s2grid(unsigned(C/BX),2);
                layernorm_reduce_stage2<C><<<s2grid,rblock,0,stream>>>(
                    stage2.const_data_ptr<float>(),
                    needs_weight ? grad_weight.data_ptr<float>() : nullptr,
                    needs_bias ? grad_bias.data_ptr<float>() : nullptr,
                    chunks);
            } else {
                const dim3 rgrid(unsigned(C/BX),2);
                layernorm_reduce_params<C><<<rgrid,rblock,0,stream>>>(
                    partials.const_data_ptr<float>(),
                    needs_weight ? grad_weight.data_ptr<float>() : nullptr,
                    needs_bias ? grad_bias.data_ptr<float>() : nullptr,
                    blocks);
            }
        };
        dispatch_channels(channels,reduce);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {grad_input,grad_weight,grad_bias};
}

} // namespace converse2d::peripheral
