// ORT custom op dispatches the complete position-wise FFN to named NNAPI TPU.
// Compile each layer once at session creation; fixed M1 reused for all token rows.
#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"
#include <android/NeuralNetworks.h>
#include <android/log.h>
#include <jni.h>
#include <atomic>
#include <chrono>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#include <array>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

using Clock=std::chrono::steady_clock;
template<class T,void(*Free)(T*)>using Ptr=std::unique_ptr<T,decltype(Free)>;
static std::atomic<long long> compiled{0},calls{0},rows{0},compile_us{0},execute_us{0};
static std::atomic<long long> slots{0},min_available_kib{std::numeric_limits<long long>::max()};
static std::string model_directory;
static std::atomic<long long> mapped_bytes{0},reusable_layers{0};
static constexpr long long kMinAvailableKiB=1LL*1024*1024; // warning threshold only
static long long sampleMemory(const char* stage){
    std::ifstream f("/proc/meminfo");
    std::string line;
    long long available=-1;
    while(std::getline(f,line)){
        if(line.compare(0,13,"MemAvailable:")==0){
            try{available=std::stoll(line.substr(13));}catch(...){available=-1;}
            break;
        }
    }
    if(available<0){
        __android_log_print(ANDROID_LOG_WARN,"SeamlessTPU","Memory telemetry unavailable at %s; continuing diagnostic",stage);
        return available;
    }
    auto prev=min_available_kib.load();
    while(available<prev&&!min_available_kib.compare_exchange_weak(prev,available)){}
    if(available<kMinAvailableKiB)
        __android_log_print(ANDROID_LOG_WARN,"SeamlessTPU","Memory warning at %s: available KiB=%lld; continuing diagnostic",stage,available);
    return available;
}
static void ck(int r,const char* stage){if(r)throw std::runtime_error(std::string(stage)+" NNAPI="+std::to_string(r));}
static long long elapsed(Clock::time_point t){return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-t).count();}
static const ANeuralNetworksDevice* tpu(){
    uint32_t n=0;ck(ANeuralNetworks_getDeviceCount(&n),"device_count");
    for(uint32_t i=0;i<n;++i){
        ANeuralNetworksDevice* d=nullptr;const char* name=nullptr;
        ck(ANeuralNetworks_getDevice(i,&d),"device");ck(ANeuralNetworksDevice_getName(d,&name),"name");
        if(!std::strcmp(name,"google-edgetpu"))return d;
    }
    throw std::runtime_error("named google-edgetpu unavailable");
}
struct Kernel{
    const OrtApi& api;
    // Destruction order: execution, compilation, model, then backing memory.
    std::vector<Ptr<ANeuralNetworksMemory,ANeuralNetworksMemory_free>> weights;
    Ptr<ANeuralNetworksModel,ANeuralNetworksModel_free> model{nullptr,ANeuralNetworksModel_free};
    Ptr<ANeuralNetworksCompilation,ANeuralNetworksCompilation_free> comp{nullptr,ANeuralNetworksCompilation_free};
    std::array<Ort::Float16_t,1024> input{},output{};
    Ptr<ANeuralNetworksExecution,ANeuralNetworksExecution_free> reusable{nullptr,ANeuralNetworksExecution_free};
    std::mutex mutex;
    Kernel(const OrtApi& a,const OrtKernelInfo* info):api(a){
        auto start=Clock::now();
        int64_t layer=-1;Ort::ThrowOnError(api.KernelInfoGetAttribute_int64(info,"layer",&layer));
        if((layer!=0&&layer!=12)||slots.fetch_add(1)>=2)
            throw std::runtime_error("TPU safety cap: only layers 0 and 12, at most 2 compilations per session");
        auto before=sampleMemory("before model creation");
        ANeuralNetworksModel* mr=nullptr;ck(ANeuralNetworksModel_create(&mr),"model_create");model.reset(mr);
        auto add=[&](int type,std::vector<uint32_t> dims){
            ANeuralNetworksOperandType t{type,uint32_t(dims.size()),dims.empty()?nullptr:dims.data(),0,0};
            ck(ANeuralNetworksModel_addOperand(model.get(),&t),"operand");
        };
        auto bias=[&](size_t input,int index,std::vector<int64_t> shape){
            int constant=0;const OrtValue* v=nullptr;
            Ort::ThrowOnError(api.KernelInfoGetConstantInput_tensor(info,input,&constant,&v));
            if(!constant||!v)throw std::runtime_error("FFN weight is not constant");
            Ort::ConstValue value(v);auto s=value.GetTensorTypeAndShapeInfo();
            if(s.GetShape()!=shape||s.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16)
                throw std::runtime_error("FFN constant shape or dtype");
            ck(ANeuralNetworksModel_setOperandValue(model.get(),index,value.GetTensorData<Ort::Float16_t>(),s.GetElementCount()*2),"weight");
        };
        auto matrix=[&](const char* prefix,int index,size_t bytes){
            std::string fileAttr=std::string(prefix)+"_file",offAttr=std::string(prefix)+"_offset",lenAttr=std::string(prefix)+"_length";
            size_t n=0;
            Ort::ThrowOnError(api.KernelInfoGetAttribute_string(info,fileAttr.c_str(),nullptr,&n));
            if(n<2||n>256)throw std::runtime_error("invalid weight filename length");
            std::vector<char> file(n);
            Ort::ThrowOnError(api.KernelInfoGetAttribute_string(info,fileAttr.c_str(),file.data(),&n));
            std::string name(file.data());
            if(name.empty()||name=="."||name==".."||name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.:-")!=std::string::npos||model_directory.empty())
                throw std::runtime_error("invalid weight path");
            int64_t offset=0,length=0;
            Ort::ThrowOnError(api.KernelInfoGetAttribute_int64(info,offAttr.c_str(),&offset));
            Ort::ThrowOnError(api.KernelInfoGetAttribute_int64(info,lenAttr.c_str(),&length));
            if(offset<0||offset%2||length!=int64_t(bytes))throw std::runtime_error("weight range mismatch");
            int fd=open((model_directory+"/"+name).c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW);
            if(fd<0)throw std::runtime_error("cannot open model sidecar");
            struct stat st{};
            long page=sysconf(_SC_PAGESIZE);
            if(fstat(fd,&st)!=0||!S_ISREG(st.st_mode)||page<=0||offset>st.st_size||length>st.st_size-offset){
                close(fd);throw std::runtime_error("invalid sidecar bounds");
            }
            size_t base=size_t(offset)-size_t(offset)%size_t(page),delta=size_t(offset)-base;
            ANeuralNetworksMemory* mem=nullptr;
            int result=ANeuralNetworksMemory_createFromFd(delta+bytes,PROT_READ,fd,base,&mem);
            close(fd);
            ck(result,"file-backed weight memory");
            weights.emplace_back(mem,ANeuralNetworksMemory_free);
            ck(ANeuralNetworksModel_setOperandValueFromMemory(model.get(),index,mem,delta,bytes),"file-backed matrix");
            mapped_bytes+=bytes;
        };
        constexpr int half=ANEURALNETWORKS_TENSOR_FLOAT16;
        add(half,{1,1024});
        add(half,{8192,1024});matrix("w1",1,8192*1024*2);
        add(half,{8192});bias(1,2,{8192});
        add(ANEURALNETWORKS_INT32,{});int32_t relu=ANEURALNETWORKS_FUSED_RELU;
        ck(ANeuralNetworksModel_setOperandValue(model.get(),3,&relu,sizeof(relu)),"relu");
        add(half,{1,8192});
        add(half,{1024,8192});matrix("w2",5,8192*1024*2);
        add(half,{1024});bias(2,6,{1024});
        add(ANEURALNETWORKS_INT32,{});int32_t none=ANEURALNETWORKS_FUSED_NONE;
        ck(ANeuralNetworksModel_setOperandValue(model.get(),7,&none,sizeof(none)),"none");
        add(half,{1,1024});
        uint32_t in1[]={0,1,2,3},out1=4,in2[]={4,5,6,7},out2=8,input_index=0;
        ck(ANeuralNetworksModel_addOperation(model.get(),ANEURALNETWORKS_FULLY_CONNECTED,4,in1,1,&out1),"expansion");
        ck(ANeuralNetworksModel_addOperation(model.get(),ANEURALNETWORKS_FULLY_CONNECTED,4,in2,1,&out2),"contraction");
        ck(ANeuralNetworksModel_identifyInputsAndOutputs(model.get(),1,&input_index,1,&out2),"io");
        ck(ANeuralNetworksModel_finish(model.get()),"model_finish");
        const ANeuralNetworksDevice* devices[]={tpu()};bool support[2]={};
        ck(ANeuralNetworksModel_getSupportedOperationsForDevices(model.get(),devices,1,support),"supported");
        if(!support[0]||!support[1])throw std::runtime_error("FFN not fully supported by named TPU");
        ANeuralNetworksCompilation* cr=nullptr;ck(ANeuralNetworksCompilation_createForDevices(model.get(),devices,1,&cr),"create_compilation");
        comp.reset(cr);
        ck(ANeuralNetworksCompilation_setPreference(comp.get(),ANEURALNETWORKS_PREFER_SUSTAINED_SPEED),"preference");
        sampleMemory("before driver compilation");
        ck(ANeuralNetworksCompilation_finish(comp.get()),"compile");
        // Keep bound buffers stable for every sequential inference. If the
        // driver rejects reusable execution, retain the original named-device path.
        ANeuralNetworksExecution* er=nullptr;
        int reuse=ANeuralNetworksExecution_create(comp.get(),&er);
        if(reuse==ANEURALNETWORKS_NO_ERROR){
            reusable.reset(er);
            reuse=ANeuralNetworksExecution_setReusable(reusable.get(),true);
            if(!reuse)reuse=ANeuralNetworksExecution_setInput(reusable.get(),0,nullptr,input.data(),2048);
            if(!reuse)reuse=ANeuralNetworksExecution_setOutput(reusable.get(),0,nullptr,output.data(),2048);
            if(reuse)reusable.reset();else ++reusable_layers;
        }
        if(reuse)__android_log_print(ANDROID_LOG_WARN,"SeamlessTPU","Reusable execution unavailable: %d",reuse);
        auto after=sampleMemory("after driver compilation");
        ++compiled;compile_us+=elapsed(start);
        __android_log_print(ANDROID_LOG_INFO,"SeamlessTPU","layer=%lld compiled FP16 2/2, system MemAvailable before=%lld after=%lld KiB",(long long)layer,before,after);
    }
    OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept{
        try{
            std::lock_guard<std::mutex> lock(mutex);
            Ort::KernelContext ctx(raw);
            auto x=ctx.GetInput(0);
            auto s=x.GetTensorTypeAndShapeInfo();auto shape=s.GetShape();
            if(shape.empty()||shape.back()!=1024||s.GetElementCount()%1024)
                throw std::runtime_error("invalid FFN activation shape");
            size_t m=s.GetElementCount()/1024;
            auto y=ctx.GetOutput(0,shape);
            auto* xp=x.GetTensorData<Ort::Float16_t>();
            auto* yp=y.GetTensorMutableData<Ort::Float16_t>();
            if(calls.load()%16==0)sampleMemory("during TPU inference");
            auto start=Clock::now();
            // FFN is independently applied to every token position.
            // Use one fixed-size compilation even during multi-token prefill.
            for(size_t row=0;row<m;++row){
                if(reusable){
                    std::memcpy(input.data(),xp+1024*row,2048);
                    ck(ANeuralNetworksExecution_compute(reusable.get()),"reusable execute");
                    std::memcpy(yp+1024*row,output.data(),2048);
                    continue;
                }
                ANeuralNetworksExecution* er=nullptr;ck(ANeuralNetworksExecution_create(comp.get(),&er),"execution_create");
                Ptr<ANeuralNetworksExecution,ANeuralNetworksExecution_free> ex(er,ANeuralNetworksExecution_free);
                ck(ANeuralNetworksExecution_setInput(ex.get(),0,nullptr,xp+1024*row,2048),"input");
                ck(ANeuralNetworksExecution_setOutput(ex.get(),0,nullptr,yp+1024*row,2048),"output");
                ck(ANeuralNetworksExecution_compute(ex.get()),"execute");
            }
            ++calls;rows+=m;execute_us+=elapsed(start);
            return nullptr;
        }catch(const std::exception& e){return api.CreateStatus(ORT_FAIL,e.what());}
        catch(...){return api.CreateStatus(ORT_FAIL,"unknown direct TPU FFN failure");}
    }
};
struct Op:Ort::CustomOpBase<Op,Kernel,true>{
    const char* GetName() const{return "FusedFFN";}
    size_t GetInputTypeCount() const{return 3;}
    size_t GetOutputTypeCount() const{return 1;}
    ONNXTensorElementDataType GetInputType(size_t)const{return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;}
    ONNXTensorElementDataType GetOutputType(size_t)const{return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;}
    OrtStatusPtr CreateKernelV2(const OrtApi& api,const OrtKernelInfo* info,void** kernel)const noexcept{
        try{*kernel=new Kernel(api,info);return nullptr;}
        catch(const std::exception& e){return api.CreateStatus(ORT_FAIL,e.what());}
        catch(...){return api.CreateStatus(ORT_FAIL,"unknown TPU compilation error");}
    }
};
extern "C" __attribute__((visibility("default"))) OrtStatus* ORT_API_CALL RegisterCustomOps(OrtSessionOptions* options,const OrtApiBase* base){
    const OrtApi* api=base->GetApi(ORT_API_VERSION);
    if(!api)return nullptr; // same pinned header/runtime; build gates this contract
    Ort::InitApi(api);
    try{
        static Op op;
        static Ort::CustomOpDomain domain("seamless.tpu");
        static bool added=(domain.Add(&op),true);(void)added;
        Ort::UnownedSessionOptions(options).Add(domain);
        return nullptr;
    }catch(const std::exception& e){return api->CreateStatus(ORT_FAIL,e.what());}
}
extern "C" JNIEXPORT void JNICALL Java_nie_translator_seamless_TpuFfnRuntime_resetNative(JNIEnv*,jclass){
    compiled=0;calls=0;rows=0;compile_us=0;execute_us=0;slots=0;
    min_available_kib=std::numeric_limits<long long>::max();
    mapped_bytes=0;reusable_layers=0;model_directory.clear();
}
extern "C" JNIEXPORT void JNICALL Java_nie_translator_seamless_TpuFfnRuntime_setModelDirectory(JNIEnv* env,jclass,jstring path){
    const char* chars=env->GetStringUTFChars(path,nullptr);
    if(chars){model_directory=chars;env->ReleaseStringUTFChars(path,chars);}
}
extern "C" JNIEXPORT jstring JNICALL Java_nie_translator_seamless_TpuFfnRuntime_reportNative(JNIEnv* env,jclass){
    std::string s="Direct TPU FFN: compiled layers="+std::to_string(compiled.load())+
       " | graph calls="+std::to_string(calls.load())+" | token rows="+std::to_string(rows.load())+
       " | compile ms="+std::to_string(compile_us.load()/1000.0)+" | execute ms="+std::to_string(execute_us.load()/1000.0)+
       " | file-backed matrix MiB="+std::to_string(mapped_bytes.load()/1048576.0)+
       " | reusable execution layers="+std::to_string(reusable_layers.load())+
       " | min sampled system MemAvailable MiB="+std::to_string(min_available_kib.load()==std::numeric_limits<long long>::max()?0:min_available_kib.load()/1024)+
       " | named google-edgetpu FP16, no fallback; two-layer cap; memory telemetry advisory";
    return env->NewStringUTF(s.c_str());
}
