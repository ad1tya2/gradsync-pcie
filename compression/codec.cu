#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cfloat>
#include <cmath>

__global__ void pack_kernel(const float* x, int8_t* q, int32_t* ex, int64_t n,
                            int64_t shard, int64_t padded, int B) {
    __shared__ float maxima[256];
    __shared__ int exponent;
    int t=threadIdx.x;
    int64_t b=blockIdx.x, offset=b*B, dest=offset/padded;
    int64_t local=offset%padded+t, i=dest*shard+local;
    float v=(local<shard && i<n) ? x[i] : 0.f;
    maxima[t]=isfinite(v) ? fabsf(v) : 0.f;
    __syncthreads();
    for(int d=B/2;d;d/=2){ if(t<d) maxima[t]=fmaxf(maxima[t],maxima[t+d]); __syncthreads(); }
    if(t==0){
        int p=0; frexpf(maxima[0],&p);
        int e=p-7;
        if(ldexp(127.0,e)<(double)maxima[0]) ++e;
        exponent=maxima[0]==0.f ? 0 : e;
        ex[b]=exponent;
    }
    __syncthreads();
    q[offset+t]=isfinite(v) ? (int8_t)max(-127,min(127,__float2int_rn(scalbnf(v,-exponent)))) : (int8_t)-128;
}

__device__ float decode(int8_t q, int e){
    if(q==-128) return nanf("");
    float v=scalbnf((float)q,e);
    return fminf(FLT_MAX,fmaxf(-FLT_MAX,v));
}

__global__ void unpack_kernel(const int8_t* q,const int32_t* e,float* out,int64_t n,int B){
    int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) out[i]=decode(q[i],e[i/B]);
}

__global__ void sum_kernel(const int8_t* q,const int32_t* e,float* out,int64_t shard,
                           int64_t padded,int B,int world,bool average){
    int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=shard)return;
    float v=0.f;
    for(int r=0;r<world;++r) v+=decode(q[r*padded+i],e[r*(padded/B)+i/B]);
    out[i]=average ? v/(float)world : v;
}

void check(torch::Tensor x, at::ScalarType dt){
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim()==1 && x.scalar_type()==dt,"flat contiguous CUDA tensor with expected dtype required");
}
void pack_into(torch::Tensor x,torch::Tensor q,torch::Tensor e,int64_t B,int64_t world){
    check(x,at::kFloat); check(q,at::kChar); check(e,at::kInt);
    TORCH_CHECK((B==64 || B==256) && world>0,"invalid layout");
    TORCH_CHECK(x.device()==q.device() && x.device()==e.device(),"same device required");
    int64_t shard=(x.numel()+world-1)/world, padded=(shard+B-1)/B*B;
    TORCH_CHECK(q.numel()==world*padded && e.numel()==q.numel()/B,"buffer size mismatch");
    c10::cuda::CUDAGuard guard(x.device());
    if(q.numel())pack_kernel<<<q.numel()/B,B,0,at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(),q.data_ptr<int8_t>(),e.data_ptr<int32_t>(),x.numel(),shard,padded,B);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void unpack_into(torch::Tensor q,torch::Tensor e,torch::Tensor out,int64_t B){
    check(q,at::kChar);check(e,at::kInt);check(out,at::kFloat);
    TORCH_CHECK((B==64 || B==256) && q.numel()%B==0 && e.numel()==q.numel()/B && out.numel()==q.numel(),"invalid layout");
    TORCH_CHECK(q.device()==e.device() && q.device()==out.device(),"same device required");
    c10::cuda::CUDAGuard guard(q.device());
    if(out.numel())unpack_kernel<<<(out.numel()+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>(q.data_ptr<int8_t>(),e.data_ptr<int32_t>(),out.data_ptr<float>(),out.numel(),B);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void sum_into(torch::Tensor q,torch::Tensor e,torch::Tensor out,int64_t B,int64_t world,bool average){
    check(q,at::kChar);check(e,at::kInt);check(out,at::kFloat);
    TORCH_CHECK((B==64 || B==256) && world>0 && q.numel()%world==0,"invalid layout");
    int64_t padded=q.numel()/world;
    TORCH_CHECK(padded%B==0 && out.numel()<=padded && e.numel()==q.numel()/B,"buffer size mismatch");
    TORCH_CHECK(q.device()==e.device() && q.device()==out.device(),"same device required");
    c10::cuda::CUDAGuard guard(q.device());
    if(out.numel())sum_kernel<<<(out.numel()+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>(q.data_ptr<int8_t>(),e.data_ptr<int32_t>(),out.data_ptr<float>(),out.numel(),padded,B,world,average);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
