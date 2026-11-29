// Direct NNAPI precision capability probe. No TFLite, ORT or model package.
#include <android/NeuralNetworks.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

template<class T, void(*Free)(T*)> using Ptr=std::unique_ptr<T,decltype(Free)>;
struct Failure:std::runtime_error {
    int code;
    Failure(const char* stage,int n):std::runtime_error(stage),code(n){}
};
static void check(int code,const char* stage){if(code!=ANEURALNETWORKS_NO_ERROR)throw Failure(stage,code);}
enum class Precision{F32,RELAXED,F16,I8};
static const char* label(Precision p){
    switch(p){case Precision::F32:return "fp32";case Precision::RELAXED:return "fp32_relaxed_fp16";
    case Precision::F16:return "true_fp16";case Precision::I8:return "int8_control";}
    return "unknown";
}
using Half=_Float16;
static_assert(sizeof(Half)==2);
static uint32_t rng=1;
static int sample(int radius){rng=rng*1664525u+1013904223u;return int((rng>>16)%uint32_t(2*radius+1))-radius;}
static double ms(std::chrono::steady_clock::time_point a,std::chrono::steady_clock::time_point b){
    return std::chrono::duration<double,std::milli>(b-a).count();
}
static void test(const ANeuralNetworksDevice* device,Precision p,bool conv,uint32_t m,uint32_t k,uint32_t n){
    const char* op=conv?"CONV_2D_1x1":"FULLY_CONNECTED";
    std::printf("CASE op=%s precision=%s M=%u K=%u N=%u\n",op,label(p),m,k,n);
    std::fflush(stdout);
    const bool half=p==Precision::F16, integer=p==Precision::I8;
    try{
        std::vector<float> x(m*k),w(n*k),b(n),reference(m*n),yf(m*n);
        std::vector<Half> xh(m*k),wh(n*k),bh(n),yh(m*n);
        std::vector<int8_t> xi(m*k),wi(n*k),yi(m*n);
        std::vector<int32_t> bi(n);
        rng=12345;
        for(size_t i=0;i<x.size();++i){xi[i]=int8_t(sample(6));x[i]=xi[i]/8.f;xh[i]=Half(x[i]);}
        for(size_t i=0;i<w.size();++i){wi[i]=int8_t(sample(4));w[i]=wi[i]/16.f;wh[i]=Half(w[i]);}
        for(size_t i=0;i<b.size();++i){bi[i]=sample(4);b[i]=bi[i]/128.f;bh[i]=Half(b[i]);}
        for(uint32_t row=0;row<m;++row)for(uint32_t col=0;col<n;++col){
            int32_t sum=bi[col];
            for(uint32_t j=0;j<k;++j)sum+=int(xi[row*k+j])*int(wi[col*k+j]);
            reference[row*n+col]=sum/128.f;
        }
        const int tensor=integer?ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED:
                         half?ANEURALNETWORKS_TENSOR_FLOAT16:ANEURALNETWORKS_TENSOR_FLOAT32;
        const int biasType=integer?ANEURALNETWORKS_TENSOR_INT32:tensor;
        const size_t width=integer?1:half?2:4;
        const void* xdata=integer?static_cast<const void*>(xi.data()):half?static_cast<const void*>(xh.data()):x.data();
        const void* wdata=integer?static_cast<const void*>(wi.data()):half?static_cast<const void*>(wh.data()):w.data();
        const void* bdata=integer?static_cast<const void*>(bi.data()):half?static_cast<const void*>(bh.data()):b.data();
        void* ydata=integer?static_cast<void*>(yi.data()):half?static_cast<void*>(yh.data()):yf.data();
        ANeuralNetworksModel* raw=nullptr;check(ANeuralNetworksModel_create(&raw),"model_create");
        Ptr<ANeuralNetworksModel,ANeuralNetworksModel_free> model(raw,ANeuralNetworksModel_free);
        auto operand=[&](int type,const std::vector<uint32_t>& dims,float scale=0.f,int zero=0){
            ANeuralNetworksOperandType t{type,uint32_t(dims.size()),dims.empty()?nullptr:dims.data(),scale,zero};
            check(ANeuralNetworksModel_addOperand(model.get(),&t),"add_operand");
        };
        operand(tensor,conv?std::vector<uint32_t>{1,1,m,k}:std::vector<uint32_t>{m,k},integer?1.f/8:0);
        operand(tensor,conv?std::vector<uint32_t>{n,1,1,k}:std::vector<uint32_t>{n,k},integer?1.f/16:0);
        operand(biasType,{n},integer?1.f/128:0);
        // Slightly wider output range avoids saturation; compare to exact
        // independent reference with a one-quantum tolerance.
        operand(tensor,conv?std::vector<uint32_t>{1,1,m,n}:std::vector<uint32_t>{m,n},integer?1.f/8:0);
        check(ANeuralNetworksModel_setOperandValue(model.get(),1,wdata,w.size()*width),"set_weights");
        check(ANeuralNetworksModel_setOperandValue(model.get(),2,bdata,b.size()*(integer?4:width)),"set_bias");
        std::vector<uint32_t> inputs={0,1,2};
        auto scalar=[&](int value){
            uint32_t id=4+uint32_t(inputs.size()-3);
            operand(ANEURALNETWORKS_INT32,{});
            int32_t v=value;
            check(ANeuralNetworksModel_setOperandValue(model.get(),int32_t(id),&v,sizeof(v)),"set_scalar");
            inputs.push_back(id);
        };
        if(conv){scalar(ANEURALNETWORKS_PADDING_VALID);scalar(1);scalar(1);}
        scalar(ANEURALNETWORKS_FUSED_NONE);
        uint32_t out=3,in=0;
        check(ANeuralNetworksModel_addOperation(model.get(),conv?ANEURALNETWORKS_CONV_2D:ANEURALNETWORKS_FULLY_CONNECTED,
              uint32_t(inputs.size()),inputs.data(),1,&out),"add_operation");
        check(ANeuralNetworksModel_identifyInputsAndOutputs(model.get(),1,&in,1,&out),"identify_io");
        if(p==Precision::RELAXED)check(ANeuralNetworksModel_relaxComputationFloat32toFloat16(model.get(),true),"relax_fp16");
        check(ANeuralNetworksModel_finish(model.get()),"model_finish");
        const ANeuralNetworksDevice* devices[]={device};
        bool supported=false;
        check(ANeuralNetworksModel_getSupportedOperationsForDevices(model.get(),devices,1,&supported),"query_support");
        std::printf("  driver_supported=%s\n",supported?"true":"false");
        if(!supported){std::puts("  RESULT=UNSUPPORTED");return;}
        auto c0=std::chrono::steady_clock::now();
        ANeuralNetworksCompilation* cr=nullptr;
        check(ANeuralNetworksCompilation_createForDevices(model.get(),devices,1,&cr),"create_compilation");
        Ptr<ANeuralNetworksCompilation,ANeuralNetworksCompilation_free> compilation(cr,ANeuralNetworksCompilation_free);
        check(ANeuralNetworksCompilation_setPreference(compilation.get(),ANEURALNETWORKS_PREFER_SUSTAINED_SPEED),"set_preference");
        check(ANeuralNetworksCompilation_finish(compilation.get()),"compile");
        auto c1=std::chrono::steady_clock::now();
        std::vector<double> times;double maxAbs=0,nrms=0;
        for(int iter=0;iter<15;++iter){
            auto a=std::chrono::steady_clock::now();
            ANeuralNetworksExecution* er=nullptr;
            check(ANeuralNetworksExecution_create(compilation.get(),&er),"create_execution");
            Ptr<ANeuralNetworksExecution,ANeuralNetworksExecution_free> ex(er,ANeuralNetworksExecution_free);
            check(ANeuralNetworksExecution_setInput(ex.get(),0,nullptr,xdata,x.size()*width),"set_input");
            check(ANeuralNetworksExecution_setOutput(ex.get(),0,nullptr,ydata,reference.size()*width),"set_output");
            check(ANeuralNetworksExecution_compute(ex.get()),"execute");
            ex.reset();
            auto z=std::chrono::steady_clock::now();
            if(iter>=3)times.push_back(ms(a,z));
            double sq=0,base=0;
            for(size_t j=0;j<reference.size();++j){
                float y=integer?yi[j]/8.f:half?float(yh[j]):yf[j];
                if(!std::isfinite(y))throw std::runtime_error("nonfinite output");
                float expected=reference[j];
                if(integer)expected=std::clamp(expected,-16.f,15.875f);
                double d=double(y)-expected;
                maxAbs=std::max(maxAbs,std::abs(d));sq+=d*d;base+=double(expected)*expected;
            }
            nrms=std::max(nrms,std::sqrt(sq/std::max(base,1e-12)));
        }
        std::sort(times.begin(),times.end());
        bool pass=integer?maxAbs<=0.125001:(p==Precision::F32?maxAbs<=0.001:maxAbs<=0.05);
        std::printf("  RESULT=%s compile_ms=%.3f median_ms=%.3f min_ms=%.3f max_ms=%.3f max_abs=%.8g nrms=%.8g measured_runs=%zu\n",
                    pass?"EXECUTED_PARITY_PASS":"EXECUTED_PARITY_FAIL",ms(c0,c1),times[times.size()/2],times.front(),times.back(),maxAbs,nrms,times.size());
    }catch(const Failure& e){std::printf("  RESULT=ERROR stage=%s nnapi_code=%d\n",e.what(),e.code);}
    catch(const std::exception& e){std::printf("  RESULT=ERROR detail=%s\n",e.what());}
    std::fflush(stdout);
}
int main(){
    std::puts("DIRECT NNAPI FLOAT CAPABILITY PROBE; named device only; no CPU fallback; synthetic matrices, not translation RTF");
    try{
        uint32_t count=0;check(ANeuralNetworks_getDeviceCount(&count),"device_count");
        const ANeuralNetworksDevice* tpu=nullptr;
        for(uint32_t i=0;i<count;++i){
            ANeuralNetworksDevice* d=nullptr;check(ANeuralNetworks_getDevice(i,&d),"get_device");
            const char* name=nullptr;const char* version=nullptr;int32_t type=0;int64_t feature=0;
            check(ANeuralNetworksDevice_getName(d,&name),"device_name");
            check(ANeuralNetworksDevice_getVersion(d,&version),"device_version");
            check(ANeuralNetworksDevice_getType(d,&type),"device_type");
            check(ANeuralNetworksDevice_getFeatureLevel(d,&feature),"feature_level");
            std::printf("DEVICE %u name=%s version=%s type=%d feature=%lld\n",i,name,version,type,(long long)feature);
            if(std::strcmp(name,"google-edgetpu")==0)tpu=d;
        }
        if(!tpu){std::puts("RESULT=NO_GOOGLE_EDGETPU");return 2;}
        // Positive integer control first, then exact/relaxed/native floats.
        for(auto p:{Precision::I8,Precision::F32,Precision::RELAXED,Precision::F16}){
            test(tpu,p,true,32,1024,1024);
            test(tpu,p,false,32,1024,1024);
        }
        // Decoder-like single row shape only for float modes which the driver
        // can query; no assumed equivalence across shapes.
        for(auto p:{Precision::F32,Precision::RELAXED,Precision::F16}){
            test(tpu,p,true,1,1024,8192);
            test(tpu,p,false,1,1024,8192);
        }
        std::puts("PROBE_COMPLETE");return 0;
    }catch(const Failure& e){std::printf("RESULT=ERROR stage=%s nnapi_code=%d\n",e.what(),e.code);return 1;}
}
