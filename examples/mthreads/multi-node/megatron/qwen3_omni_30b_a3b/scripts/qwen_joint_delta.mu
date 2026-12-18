#include <musa_bf16.h>
#include <musa_runtime.h>
struct alignas(16) Pack { __mt_bfloat162_raw pair[4]; };
template<int groups,bool fuse>
__global__ void dot128(const uint4* out,const uint4* dy,float* delta,uint4* dq) {
    __shared__ float tile[groups][17];
    int j=threadIdx.x;
    int index=blockIdx.x*(groups*16)+j;
    auto x=__builtin_bit_cast(Pack,out[index]);
    auto y=__builtin_bit_cast(Pack,dy[index]);
    if(fuse) {
        dq[2*index]=uint4{};
        dq[2*index+1]=uint4{};
    }
    float t=0;
#pragma unroll
    for(int i=0;i<4;++i) {
        auto a=__bfloat1622float2(x.pair[i]);
        auto b=__bfloat1622float2(y.pair[i]);
        t+=a.x*b.x;
        t+=a.y*b.y;
    }
    tile[j/16][j%16]=t;
    __syncthreads();
    if (j<groups) {
        float sum=tile[j][0];
#pragma unroll
        for(int k=1;k<16;++k) sum+=tile[j][k];
        int row=blockIdx.x*groups+j;
        delta[(row%64)*8192+row/64]=sum;
    }
}
extern "C" int run(const uint4* out,const uint4* dy,float* delta,uint4* dq,musaStream_t stream,int kind) {
#define DELTA_CASE(k,n,f) case k: dot128<n,f><<<524288/n,n*16,0,stream>>>(out,dy,delta,dq); break
    switch(kind) {
        DELTA_CASE(0,8,false); DELTA_CASE(1,16,false); DELTA_CASE(2,32,false); DELTA_CASE(3,64,false);
        DELTA_CASE(4,8,true); DELTA_CASE(5,16,true); DELTA_CASE(6,32,true); DELTA_CASE(7,64,true);
        default: return -1;
    }
    return musaGetLastError();
}
#if __has_include("qwen_dot_pack.muh")
#include "qwen_dot_pack.muh"
#endif
