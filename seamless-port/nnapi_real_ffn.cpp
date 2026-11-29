// Real two-layer decoder FFN; one compilation and execution per input case.
#include <android/NeuralNetworks.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
using Half=_Float16;
static_assert(sizeof(Half)==2);
template<class T,void(*Free)(T*)>using Ptr=std::unique_ptr<T,decltype(Free)>;
void ck(int r,const char* stage){if(r)throw std::runtime_error(std::string(stage)+" NNAPI="+std::to_string(r));}
using Clock=std::chrono::steady_clock;
double ms(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
template<class T>std::vector<T> read(std::ifstream& f,size_t n){
    std::vector<T> v(n);
    if(!f.read(reinterpret_cast<char*>(v.data()),n*sizeof(T)))throw std::runtime_error("truncated fixture");
    return v;
}
void magic(std::ifstream& f,const char* expected){
    auto v=read<char>(f,4);if(std::memcmp(v.data(),expected,4))throw std::runtime_error("fixture magic");
}
void eof(std::ifstream& f){if(f.peek()!=std::ifstream::traits_type::eof())throw std::runtime_error("trailing fixture bytes");}
struct Weights{
    std::vector<Half>w1,b1,w2,b2;
    Weights(const std::string& dir){
        std::ifstream f(dir+"/ffn.weights.bin",std::ios::binary);magic(f,"FFW1");
        auto d=read<uint32_t>(f,2);if(d[0]!=1024||d[1]!=8192)throw std::runtime_error("weight shape");
        w1=read<Half>(f,1024*8192);b1=read<Half>(f,8192);
        w2=read<Half>(f,1024*8192);b2=read<Half>(f,1024);eof(f);
    }
};
struct Cases{
    uint32_t m,n;std::vector<Half>x;std::vector<float>y;
    Cases(const std::string& dir,uint32_t rows):m(rows){
        std::ifstream f(dir+"/ffn-m"+std::to_string(m)+".cases.bin",std::ios::binary);magic(f,"FFC1");
        auto d=read<uint32_t>(f,2);n=d[1];
        if(d[0]!=m||n==0||n>24)throw std::runtime_error("case shape");
        x=read<Half>(f,size_t(n)*m*1024);y=read<float>(f,size_t(n)*m*1024);eof(f);
    }
};
template<class T>std::vector<T> convert(const std::vector<Half>& h){
    std::vector<T> v;v.reserve(h.size());for(Half x:h)v.push_back(T(x));return v;
}
template<class T>void test(const ANeuralNetworksDevice* dev,const Weights& w,const Cases& c,bool relaxed){
    std::printf("CASE M=%u real_calls=%u precision=%s\n",c.m,c.n,relaxed?"relaxed_fp16":"native_fp16");std::fflush(stdout);
    try{
        auto w1=convert<T>(w.w1),b1=convert<T>(w.b1),w2=convert<T>(w.w2),b2=convert<T>(w.b2),x=convert<T>(c.x);
        std::vector<T> y(size_t(c.m)*1024);
        ANeuralNetworksModel* mr=nullptr;ck(ANeuralNetworksModel_create(&mr),"model_create");
        Ptr<ANeuralNetworksModel,ANeuralNetworksModel_free> model(mr,ANeuralNetworksModel_free);
        int dtype=relaxed?ANEURALNETWORKS_TENSOR_FLOAT32:ANEURALNETWORKS_TENSOR_FLOAT16;
        auto add=[&](int type,std::vector<uint32_t> dims){
            ANeuralNetworksOperandType t{type,uint32_t(dims.size()),dims.empty()?nullptr:dims.data(),0,0};
            ck(ANeuralNetworksModel_addOperand(model.get(),&t),"operand");
        };
        auto weight=[&](int index,const std::vector<T>& a){
            ck(ANeuralNetworksModel_setOperandValue(model.get(),index,a.data(),a.size()*sizeof(T)),"constant");
        };
        add(dtype,{c.m,1024}); // 0 input
        add(dtype,{8192,1024});weight(1,w1);
        add(dtype,{8192});weight(2,b1);
        add(ANEURALNETWORKS_INT32,{});int32_t relu=ANEURALNETWORKS_FUSED_RELU;
        ck(ANeuralNetworksModel_setOperandValue(model.get(),3,&relu,sizeof(relu)),"relu");
        add(dtype,{c.m,8192}); // 4 internal activation, never transferred
        add(dtype,{1024,8192});weight(5,w2);
        add(dtype,{1024});weight(6,b2);
        add(ANEURALNETWORKS_INT32,{});int32_t none=ANEURALNETWORKS_FUSED_NONE;
        ck(ANeuralNetworksModel_setOperandValue(model.get(),7,&none,sizeof(none)),"none");
        add(dtype,{c.m,1024}); // 8 output
        uint32_t in1[]={0,1,2,3},out1=4,in2[]={4,5,6,7},out2=8,input=0;
        ck(ANeuralNetworksModel_addOperation(model.get(),ANEURALNETWORKS_FULLY_CONNECTED,4,in1,1,&out1),"expansion");
        ck(ANeuralNetworksModel_addOperation(model.get(),ANEURALNETWORKS_FULLY_CONNECTED,4,in2,1,&out2),"contraction");
        ck(ANeuralNetworksModel_identifyInputsAndOutputs(model.get(),1,&input,1,&out2),"io");
        if(relaxed)ck(ANeuralNetworksModel_relaxComputationFloat32toFloat16(model.get(),true),"relax");
        ck(ANeuralNetworksModel_finish(model.get()),"finish_model");
        const ANeuralNetworksDevice* devices[]={dev};bool support[2]={false,false};
        ck(ANeuralNetworksModel_getSupportedOperationsForDevices(model.get(),devices,1,support),"supported");
        std::printf("  supported_ops=%d/2\n",int(support[0])+int(support[1]));
        if(!support[0]||!support[1]){std::puts("  RESULT=UNSUPPORTED");return;}
        auto start=Clock::now();ANeuralNetworksCompilation* cr=nullptr;
        ck(ANeuralNetworksCompilation_createForDevices(model.get(),devices,1,&cr),"compilation_create");
        Ptr<ANeuralNetworksCompilation,ANeuralNetworksCompilation_free> comp(cr,ANeuralNetworksCompilation_free);
        ck(ANeuralNetworksCompilation_setPreference(comp.get(),ANEURALNETWORKS_PREFER_SUSTAINED_SPEED),"preference");
        ck(ANeuralNetworksCompilation_finish(comp.get()),"compile");
        double compile=ms(start);size_t size=y.size();std::vector<double> timings;double worst=0,maxabs=0,first=0;
        // Warmup three, then 4 full passes through distinct real activations.
        for(unsigned i=0;i<3+4*c.n;++i){
            unsigned k=i<3?i%c.n:(i-3)%c.n;
            auto t=Clock::now();ANeuralNetworksExecution* er=nullptr;
            ck(ANeuralNetworksExecution_create(comp.get(),&er),"execution_create");
            Ptr<ANeuralNetworksExecution,ANeuralNetworksExecution_free> ex(er,ANeuralNetworksExecution_free);
            ck(ANeuralNetworksExecution_setInput(ex.get(),0,nullptr,x.data()+size*k,size*sizeof(T)),"input");
            ck(ANeuralNetworksExecution_setOutput(ex.get(),0,nullptr,y.data(),size*sizeof(T)),"output");
            ck(ANeuralNetworksExecution_compute(ex.get()),"execute");
            ex.reset();double elapsed=ms(t);if(i==0)first=elapsed;if(i>=3)timings.push_back(elapsed);
            double err=0,base=0;
            for(size_t j=0;j<size;++j){
                double a=y[j],b=c.y[k*size+j];if(!std::isfinite(a))throw std::runtime_error("nonfinite TPU output");
                double d=a-b;err+=d*d;base+=b*b;maxabs=std::max(maxabs,std::abs(d));
            }
            worst=std::max(worst,std::sqrt(err/std::max(base,1e-12)));
        }
        std::sort(timings.begin(),timings.end());
        std::printf("  RESULT=%s compile_ms=%.3f first_ms=%.3f median_ms=%.3f p95_ms=%.3f max_ms=%.3f worst_call_nrms=%.8g max_abs=%.8g measured_runs=%zu\n",
             worst<=.05?"PARITY_PASS":"PARITY_FAIL",compile,first,timings[timings.size()/2],
             timings[(timings.size()*95+99)/100-1],timings.back(),worst,maxabs,timings.size());
    }catch(const std::exception& e){std::printf("  RESULT=ERROR %s\n",e.what());}
    std::fflush(stdout);
}
int main(int argc,char** argv){
    try{
        if(argc!=2)throw std::runtime_error("usage: nnapi_real_ffn FIXTURE_DIRECTORY");
        uint32_t n=0;ck(ANeuralNetworks_getDeviceCount(&n),"device_count");
        const ANeuralNetworksDevice* tpu=nullptr;
        for(uint32_t i=0;i<n;++i){
            ANeuralNetworksDevice* d=nullptr;const char* name=nullptr;
            ck(ANeuralNetworks_getDevice(i,&d),"device");ck(ANeuralNetworksDevice_getName(d,&name),"name");
            std::printf("DEVICE %s\n",name);if(!std::strcmp(name,"google-edgetpu"))tpu=d;
        }
        if(!tpu)throw std::runtime_error("no google-edgetpu");
        Weights w(argv[1]);
        for(uint32_t m:{1u,32u}){
            Cases c(argv[1],m);
            test<Half>(tpu,w,c,false);test<float>(tpu,w,c,true);
        }
        std::puts("PROBE_COMPLETE");return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"FATAL %s\n",e.what());return 1;}
}
