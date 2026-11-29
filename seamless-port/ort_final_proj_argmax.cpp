// Fused FP16 vocabulary projection + argmax. Original weights are read-only.
#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"
#undef ORT_API_MANUAL_INIT
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {
constexpr const char* kDomain = "seamless.finalproj";

template<bool HalfActivation>
struct Kernel {
    const OrtApi& api;
    const Ort::Float16_t* weights = nullptr;
    int64_t vocab = 0, dim = 0, threads = 4;
    bool round_fp16 = false;

    Kernel(const OrtApi& a, const OrtKernelInfo* info) : api(a) {
        Ort::ThrowOnError(api.KernelInfoGetAttribute_int64(info, "vocab", &vocab));
        Ort::ThrowOnError(api.KernelInfoGetAttribute_int64(info, "dim", &dim));
        Ort::ThrowOnError(api.KernelInfoGetAttribute_int64(info, "threads", &threads));
        int64_t round = 0;
        Ort::ThrowOnError(api.KernelInfoGetAttribute_int64(info, "round_fp16", &round));
        round_fp16 = round != 0;
        if (vocab < 10000 || dim < 128 || dim % 16 || threads < 1 || threads > 8)
            throw std::runtime_error("invalid fused final projection attributes");

        int is_constant = 0;
        const OrtValue* raw = nullptr;
        Ort::ThrowOnError(api.KernelInfoGetConstantInput_tensor(info, 1, &is_constant, &raw));
        if (!is_constant || !raw) throw std::runtime_error("final projection weights must be constant");
        Ort::ConstValue value(raw);
        auto shape = value.GetTensorTypeAndShapeInfo();
        if (shape.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 ||
            shape.GetShape() != std::vector<int64_t>{vocab, dim})
            throw std::runtime_error("expected original [vocab,dim] FP16 weight initializer");
        weights = value.GetTensorData<Ort::Float16_t>();
        if (!weights) throw std::runtime_error("null final projection weights");
    }

    static float half_to_float(const Ort::Float16_t& value) { return value.ToFloat(); }

#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    static float dot_row(const Ort::Float16_t* w, const float* x, int64_t n) {
        const uint16_t* wp = reinterpret_cast<const uint16_t*>(w);
        float32x4_t a0=vdupq_n_f32(0),a1=vdupq_n_f32(0),a2=vdupq_n_f32(0),a3=vdupq_n_f32(0);
        for (int64_t i=0;i<n;i+=16) {
            float16x8_t w0=vreinterpretq_f16_u16(vld1q_u16(wp+i));
            float16x8_t w1=vreinterpretq_f16_u16(vld1q_u16(wp+i+8));
            float32x4_t wl0=vcvt_f32_f16(vget_low_f16(w0));
            float32x4_t wh0=vcvt_f32_f16(vget_high_f16(w0));
            float32x4_t wl1=vcvt_f32_f16(vget_low_f16(w1));
            float32x4_t wh1=vcvt_f32_f16(vget_high_f16(w1));
            a0=vfmaq_f32(a0,wl0,vld1q_f32(x+i));
            a1=vfmaq_f32(a1,wh0,vld1q_f32(x+i+4));
            a2=vfmaq_f32(a2,wl1,vld1q_f32(x+i+8));
            a3=vfmaq_f32(a3,wh1,vld1q_f32(x+i+12));
        }
        return vaddvq_f32(vaddq_f32(vaddq_f32(a0,a1),vaddq_f32(a2,a3)));
    }
    static float dot_row(const Ort::Float16_t* w, const Ort::Float16_t* x, int64_t n) {
        const uint16_t* wp = reinterpret_cast<const uint16_t*>(w);
        const uint16_t* xp = reinterpret_cast<const uint16_t*>(x);
        float32x4_t a0=vdupq_n_f32(0),a1=vdupq_n_f32(0),a2=vdupq_n_f32(0),a3=vdupq_n_f32(0);
        for (int64_t i=0;i<n;i+=16) {
            float16x8_t w0=vreinterpretq_f16_u16(vld1q_u16(wp+i));
            float16x8_t w1=vreinterpretq_f16_u16(vld1q_u16(wp+i+8));
            float16x8_t x0=vreinterpretq_f16_u16(vld1q_u16(xp+i));
            float16x8_t x1=vreinterpretq_f16_u16(vld1q_u16(xp+i+8));
            float32x4_t wl0=vcvt_f32_f16(vget_low_f16(w0));
            float32x4_t wh0=vcvt_f32_f16(vget_high_f16(w0));
            float32x4_t wl1=vcvt_f32_f16(vget_low_f16(w1));
            float32x4_t wh1=vcvt_f32_f16(vget_high_f16(w1));
            a0=vfmaq_f32(a0,wl0,vcvt_f32_f16(vget_low_f16(x0)));
            a1=vfmaq_f32(a1,wh0,vcvt_f32_f16(vget_high_f16(x0)));
            a2=vfmaq_f32(a2,wl1,vcvt_f32_f16(vget_low_f16(x1)));
            a3=vfmaq_f32(a3,wh1,vcvt_f32_f16(vget_high_f16(x1)));
        }
        return vaddvq_f32(vaddq_f32(vaddq_f32(a0,a1),vaddq_f32(a2,a3)));
    }
#else
    static float dot_row(const Ort::Float16_t* w, const float* x, int64_t n) {
        float sum=0;
        for(int64_t i=0;i<n;++i)sum+=half_to_float(w[i])*x[i];
        return sum;
    }
    static float dot_row(const Ort::Float16_t* w, const Ort::Float16_t* x, int64_t n) {
        float sum=0;
        for(int64_t i=0;i<n;++i)sum+=half_to_float(w[i])*half_to_float(x[i]);
        return sum;
    }
#endif

    struct Best { float score=-std::numeric_limits<float>::infinity(); int64_t index=0; bool finite=true; };
    struct WorkData {
        Kernel* kernel;
        const float* xf;
        const Ort::Float16_t* xh;
        std::vector<Best>* best;
        int64_t worker_count;
    };
    static void run_chunk(void* raw,size_t worker) {
        auto& data=*static_cast<WorkData*>(raw);
        Kernel& self=*data.kernel;
        int64_t id=static_cast<int64_t>(worker);
        int64_t begin=self.vocab*id/data.worker_count;
        int64_t end=self.vocab*(id+1)/data.worker_count;
        Best local;
        for(int64_t row=begin;row<end;++row) {
            float score;
            if constexpr (HalfActivation) score=dot_row(self.weights+row*self.dim,data.xh,self.dim);
            else score=dot_row(self.weights+row*self.dim,data.xf,self.dim);
            if(self.round_fp16)score=Ort::Float16_t(score).ToFloat();
            if(!std::isfinite(score)){local.finite=false;break;}
            if(score>local.score){local.score=score;local.index=row;}
        }
        (*data.best)[worker]=local;
    }

    OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
        try {
            Ort::KernelContext ctx(raw);
            auto input=ctx.GetInput(0);
            auto info=input.GetTensorTypeAndShapeInfo();
            auto shape=info.GetShape();
            if(shape.empty() || shape.back()!=dim || info.GetElementCount()!=size_t(dim))
                throw std::runtime_error("final projection activation must contain exactly one model vector");

            const float* xf=nullptr;
            const Ort::Float16_t* xh=nullptr;
            if constexpr (HalfActivation) {
                if(info.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16)
                    throw std::runtime_error("expected FP16 final projection activation");
                xh=input.GetTensorData<Ort::Float16_t>();
            } else {
                if(info.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
                    throw std::runtime_error("expected FP32 final projection activation");
                xf=input.GetTensorData<float>();
            }

            const int64_t worker_count=std::min<int64_t>(threads,vocab);
            std::vector<Best> best(static_cast<size_t>(worker_count));
            WorkData data{this,xf,xh,&best,worker_count};
            ctx.ParallelFor(&Kernel::run_chunk,static_cast<size_t>(worker_count),
                            static_cast<size_t>(worker_count),&data);

            float score=-std::numeric_limits<float>::infinity();
            int64_t token=0;
            for(const auto& item:best) {
                if(!item.finite)throw std::runtime_error("non-finite final projection score");
                if(item.score>score || (item.score==score && item.index<token)) {
                    score=item.score;token=item.index;
                }
            }
            auto output=ctx.GetOutput(0,{1,1});
            output.GetTensorMutableData<int64_t>()[0]=token;
            return nullptr;
        } catch(const std::exception& e) {
            return api.CreateStatus(ORT_FAIL,e.what());
        } catch(...) {
            return api.CreateStatus(ORT_FAIL,"unknown fused final projection failure");
        }
    }
};

template<bool HalfActivation>
struct Op : Ort::CustomOpBase<Op<HalfActivation>,Kernel<HalfActivation>,true> {
    const char* GetName() const { return HalfActivation ? "FinalProjArgMaxFp16" : "FinalProjArgMaxFp32"; }
    size_t GetInputTypeCount() const { return 2; }
    ONNXTensorElementDataType GetInputType(size_t index) const {
        if(index==0)return HalfActivation?ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
    }
    size_t GetOutputTypeCount() const { return 1; }
    ONNXTensorElementDataType GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64; }
    OrtStatusPtr CreateKernelV2(const OrtApi& api,const OrtKernelInfo* info,void** kernel) const noexcept {
        try { *kernel=new Kernel<HalfActivation>(api,info); return nullptr; }
        catch(const std::exception& e) { return api.CreateStatus(ORT_FAIL,e.what()); }
        catch(...) { return api.CreateStatus(ORT_FAIL,"unknown final projection kernel construction failure"); }
    }
};

}

extern "C" __attribute__((visibility("default"))) OrtStatus* ORT_API_CALL
RegisterCustomOps(OrtSessionOptions* options,const OrtApiBase* base) {
    const OrtApi* api=base->GetApi(ORT_API_VERSION);
    if(!api)return nullptr;
    Ort::InitApi(api);
    try {
        static Op<true> fp16_op;
        static Op<false> fp32_op;
        static Ort::CustomOpDomain domain(kDomain);
        static bool initialized=(domain.Add(&fp16_op),domain.Add(&fp32_op),true);
        (void)initialized;
        Ort::UnownedSessionOptions(options).Add(domain);
        return nullptr;
    } catch(const std::exception& e) {
        return api->CreateStatus(ORT_FAIL,e.what());
    } catch(...) {
        return api->CreateStatus(ORT_FAIL,"unknown custom-op registration failure");
    }
}
