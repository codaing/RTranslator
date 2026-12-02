// ARM64 CPU custom op. FP16 storage, FP32 accumulation, explicit original
// half rounding between MatMul, bias and ReLU. No independent thread pool.
#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"
#include <arm_neon.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <limits>

using Half=Ort::Float16_t;
static_assert(sizeof(Half)==2,"unexpected half representation");

static float dot(const Half* a,const Half* b,size_t n){
    const auto* ap=reinterpret_cast<const uint16_t*>(a);
    const auto* bp=reinterpret_cast<const uint16_t*>(b);
    float32x4_t s0=vdupq_n_f32(0),s1=s0,s2=s0,s3=s0;
    size_t i=0;
    auto pair=[&](size_t j,float32x4_t& lo,float32x4_t& hi){
        float16x8_t x=vreinterpretq_f16_u16(vld1q_u16(ap+j));
        float16x8_t y=vreinterpretq_f16_u16(vld1q_u16(bp+j));
#if defined(__ARM_FEATURE_FP16_FML)
        lo=vfmlalq_low_f16(lo,x,y);
        hi=vfmlalq_high_f16(hi,x,y);
#else
        lo=vfmaq_f32(lo,vcvt_f32_f16(vget_low_f16(x)),vcvt_f32_f16(vget_low_f16(y)));
        hi=vfmaq_f32(hi,vcvt_f32_f16(vget_high_f16(x)),vcvt_f32_f16(vget_high_f16(y)));
#endif
    };
    for(;i+16<=n;i+=16){pair(i,s0,s1);pair(i+8,s2,s3);}
    if(i+8<=n){pair(i,s0,s1);i+=8;}
    float s=vaddvq_f32(vaddq_f32(vaddq_f32(s0,s1),vaddq_f32(s2,s3)));
    for(;i<n;++i)s+=a[i].ToFloat()*b[i].ToFloat();
    return s;
}
struct Pass{
    const Half *x,*w,*bias;Half* y;size_t rows,k,n;bool relu;
    static void work(void* data,size_t block){
        auto& p=*static_cast<Pass*>(data);
        size_t begin=block*16,end=std::min(begin+16,p.n);
        // Keep a contiguous weight-row block hot across prefill positions.
        for(size_t j=begin;j<end;++j){
            const Half* w=p.w+j*p.k;
            for(size_t i=0;i<p.rows;++i){
                Half product(dot(p.x+i*p.k,w,p.k));
                Half added(product.ToFloat()+p.bias[j].ToFloat());
                p.y[i*p.n+j]=p.relu&&added.ToFloat()<0?Half(0.f):added;
            }
        }
    }
};
struct Kernel{
    const OrtApi& api;
    Kernel(const OrtApi& a,const OrtKernelInfo*):api(a){}
    OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept{
        try{
            Ort::KernelContext ctx(raw);
            auto x=ctx.GetInput(0),w1=ctx.GetInput(1),b1=ctx.GetInput(2),w2=ctx.GetInput(3),b2=ctx.GetInput(4);
            auto sx=x.GetTensorTypeAndShapeInfo();auto shape=sx.GetShape();
            auto a=w1.GetTensorTypeAndShapeInfo().GetShape(),b=w2.GetTensorTypeAndShapeInfo().GetShape();
            if(shape.empty()||a.size()!=2||b.size()!=2||a[0]<=0||a[1]<=0||
                b[0]!=a[1]||b[1]!=a[0]||shape.back()!=a[1]||
                b1.GetTensorTypeAndShapeInfo().GetShape()!=std::vector<int64_t>{a[0]}||
                b2.GetTensorTypeAndShapeInfo().GetShape()!=std::vector<int64_t>{a[1]})
                throw std::runtime_error("invalid HalfFFN dimensions");
            size_t k=a[1],h=a[0],m=sx.GetElementCount()/k;
            if(!m||m>std::numeric_limits<size_t>::max()/h)throw std::runtime_error("invalid token rows");
            auto y=ctx.GetOutput(0,shape);
            std::vector<Half> tmp(m*h);
            Pass p{x.GetTensorData<Half>(),w1.GetTensorData<Half>(),b1.GetTensorData<Half>(),tmp.data(),m,k,h,true};
            ctx.ParallelFor(Pass::work,(h+15)/16,0,&p);
            Pass q{tmp.data(),w2.GetTensorData<Half>(),b2.GetTensorData<Half>(),y.GetTensorMutableData<Half>(),m,h,k,false};
            ctx.ParallelFor(Pass::work,(k+15)/16,0,&q);
            return nullptr;
        }catch(const std::exception& e){return api.CreateStatus(ORT_FAIL,e.what());}
        catch(...){return api.CreateStatus(ORT_FAIL,"unknown native FFN error");}
    }
};
struct Op:Ort::CustomOpBase<Op,Kernel,true>{
    const char* GetName()const{return "HalfFFN";}
    size_t GetInputTypeCount()const{return 5;}
    size_t GetOutputTypeCount()const{return 1;}
    ONNXTensorElementDataType GetInputType(size_t)const{return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;}
    ONNXTensorElementDataType GetOutputType(size_t)const{return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;}
    OrtStatusPtr CreateKernelV2(const OrtApi& api,const OrtKernelInfo* info,void** out)const noexcept{
        try{*out=new Kernel(api,info);return nullptr;}
        catch(const std::exception& e){return api.CreateStatus(ORT_FAIL,e.what());}
    }
};
extern "C" __attribute__((visibility("default"))) OrtStatus* ORT_API_CALL RegisterCustomOps(OrtSessionOptions* options,const OrtApiBase* base){
    const OrtApi* api=base->GetApi(ORT_API_VERSION);
    if(!api)return nullptr;
    Ort::InitApi(api);
    try{
        static Op op;
        static Ort::CustomOpDomain domain("seamless.neon");
        static bool added=(domain.Add(&op),true);(void)added;
        Ort::UnownedSessionOptions(options).Add(domain);
        return nullptr;
    }catch(const std::exception& e){return api->CreateStatus(ORT_FAIL,e.what());}
}
