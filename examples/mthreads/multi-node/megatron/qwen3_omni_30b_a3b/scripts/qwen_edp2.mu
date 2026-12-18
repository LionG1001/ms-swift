#include <musa_runtime.h>
#include <musa_bf16.h>
#include <cstdint>
#include <cstring>
#include <new>
namespace {
constexpr int cards=8,bad=-1;
struct Boxes {uint4* at[cards];};
struct State {int rank; int capacity; Boxes p;};
#define CHECK(call) do {auto err=(call); if (err!=musaSuccess) return (int)err;} while(0)
struct alignas(16) Pack { __mt_bfloat162_raw b[4]; };
template<bool pull, bool reduce>
__global__ void route(Boxes p, const uint4* src, uint4* dst, int rank, int n, int stride) {
    const int lane=blockIdx.x%8, from=pull ? (rank^4) : rank;
    const int offset=lane*stride;
    uint4* bank=p.at[from^lane]+offset;
    int span=(n+7)/8;
    int begin=lane*span;
    for(int k=(blockIdx.x/8)*blockDim.x+threadIdx.x; k<span && begin+k<n; k+=(gridDim.x/8)*blockDim.x) {
        if(!pull) {bank[k]=src[begin+k];continue;}
        auto b=bank[k];
        if(reduce) {
            Pack a0=__builtin_bit_cast(Pack,dst[begin+k]);
            Pack b0=__builtin_bit_cast(Pack,b);
#pragma unroll
            for(int j=0;j<4;++j)
                b0.b[j]=static_cast<__mt_bfloat162_raw>(__hadd2(__mt_bfloat162(a0.b[j]),__mt_bfloat162(b0.b[j])));
            b=__builtin_bit_cast(uint4,b0);
        }
        dst[begin+k]=b;
    }
}
}
extern "C" size_t handle_size(){return sizeof(musaIpcMemHandle_t);}
extern "C" int create(State** out,int rank,int words,void* handle) {
    int device=-1;
    CHECK(musaGetDevice(&device));
    if(rank<0 || rank>=cards || rank!=device || words<8 || words>33554432 || words%8) return bad;
    State* s=new(std::nothrow) State{};
    if(!s)return bad;
    *out=s;s->rank=rank;s->capacity=words;
    CHECK(musaMalloc(&s->p.at[rank],words*sizeof(uint4)));
    musaIpcMemHandle_t token{};
    CHECK(musaIpcGetMemHandle(&token,s->p.at[rank]));
    std::memcpy(handle,&token,sizeof(token));
    return 0;
}
extern "C" int attach(State* s,const char* handles) {
    for(int j=0;j<8;++j)if(j!=s->rank){
        int can=0;
        CHECK(musaDeviceCanAccessPeer(&can,s->rank,j));
        if(!can)return bad;
        musaIpcMemHandle_t token{};
        std::memcpy(&token,handles+j*sizeof(token),sizeof(token));
        void* ptr=nullptr;
        CHECK(musaIpcOpenMemHandle(&ptr,token,musaIpcMemLazyEnablePeerAccess));
        s->p.at[j]=static_cast<uint4*>(ptr);
    }
    return 0;
}
extern "C" int transfer(State* s,const uint4* src,uint4* dst,int n,int phase,int blocks,musaStream_t stream){
    if(!src || !dst || uintptr_t(src)%16 || uintptr_t(dst)%16 || n<=0 || n>s->capacity ||
       blocks<8 || blocks%8 || blocks>1920) return bad;
    int q=s->capacity/8;
    switch(phase) {
        case 0:route<false,false><<<blocks,256,0,stream>>>(s->p,src,dst,s->rank,n,q);break;
        case 1:route<true,false><<<blocks,256,0,stream>>>(s->p,src,dst,s->rank,n,q);break;
        case 2:route<true,true><<<blocks,256,0,stream>>>(s->p,src,dst,s->rank,n,q);break;
        default:return bad;
    }
    return musaGetLastError();
}
extern "C" int detach(State* s){
    for(int j=0;j<8;++j)if(j!=s->rank && s->p.at[j]){
        CHECK(musaIpcCloseMemHandle(s->p.at[j]));
        s->p.at[j]=nullptr;
    }
    return 0;
}
extern "C" int dispose(State* s){
    CHECK(musaFree(s->p.at[s->rank]));
    delete s;
    return 0;
}
