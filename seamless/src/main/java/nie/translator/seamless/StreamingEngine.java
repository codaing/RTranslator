package nie.translator.seamless;

import ai.onnxruntime.*;
import java.io.File;
import java.nio.LongBuffer;
import java.util.*;

/** Experimental full-prefix Seamless streaming inference. Single worker owns sessions. */
final class StreamingEngine implements AutoCloseable {
    interface Sink { void audio(float[] samples) throws Exception; }
    static final int MAX_FRAMES=6000, MIN_FRAMES=192, UPDATE_INTERVAL_FRAMES=64, MAX_TOKENS=100;
    private final OrtEnvironment env=OrtEnvironment.getEnvironment();
    private OrtSession encoder,decoder,units,projection;
    private Fp16Encoder fp16Encoder;
    private EnglishUnitVocoder vocoder;
    private final TokenMetadata tokens;
    private DecoderCache.Layout cacheLayout;
    String decoderMode(){return projectedModel?"incremental-fp16-source-projections":cacheLayout==null?"full-prefix-int8":"incremental-fp16-kv-cache";}
    private final boolean projectedModel,staged,lowMemory;
    private final File modelDir;
    private long stagedLoadNanos,stagedCloseNanos;
    private final StringBuilder lifecycle=new StringBuilder();
    private final StreamingFbank fbank=new StreamingFbank();
    private final List<float[]> frames=new ArrayList<>();
    private final List<Long> accepted=new ArrayList<>();
    private int durationStart=0, lastFrameCount=0, rollovers=0;
    private final boolean adaptive;
    private final boolean xnnpackFp32Stages;
    private final boolean nnapiEncoder;
    private final boolean quietCpu;
    private final GpuTuning gpu;
    private final int updateFrames;
    private final ProviderProfile providerProfile;
    private final ExecutionProfile executionProfile;
    String providerReport(){
        String report=providerProfile==null?"Provider tracing: off":providerProfile.finish();
        if(gpu==GpuTuning.DIRECT_TPU_FFN)return report+"\n"+TpuFfnRuntime.report();
        if(fp16Encoder!=null)report+="\n"+fp16Encoder.report();
        if(staged||lowMemory)report+="\n"+TpuFfnRuntime.memoryReport();
        if(staged)report+="\nStaged session lifecycle (included in processing RTF): load "+
            String.format(Locale.US,"%.3f s | release %.3f s",stagedLoadNanos/1e9,stagedCloseNanos/1e9)+
            "\n"+lifecycle;
        return report;
    }
    private OrtSession.SessionOptions tpuOptions;
    private boolean finalEos;
    boolean finalEos(){return finalEos;}
    final StageStats stats=new StageStats();
    private final ContextBoundary boundary=new ContextBoundary();
    int contextFrames(){return frames.size();}
    int targetTokens(){return accepted.size()-tokens.prefix.length;}
    String tokenFingerprint(){return GpuTuning.fingerprint(prefix(false));}
    int rollovers(){return rollovers;}
    StreamingEngine(File dir,boolean adaptive)throws Exception{
        this(dir,adaptive,false,false,false);
    }
    StreamingEngine(File dir,boolean adaptive,boolean xnnpackFp32Stages,boolean nnapiEncoder)throws Exception{
        this(dir,adaptive,xnnpackFp32Stages,nnapiEncoder,false);
    }
    StreamingEngine(File dir,boolean adaptive,boolean xnnpackFp32Stages,boolean nnapiEncoder,boolean quietCpu)throws Exception{
        this(dir,adaptive,xnnpackFp32Stages,nnapiEncoder,quietCpu,GpuTuning.CPU);
    }
    StreamingEngine(File dir,boolean adaptive,boolean xnnpackFp32Stages,boolean nnapiEncoder,boolean quietCpu,GpuTuning gpu)throws Exception{
        this(dir,adaptive,xnnpackFp32Stages,nnapiEncoder,quietCpu,gpu,UPDATE_INTERVAL_FRAMES);
    }
    StreamingEngine(File dir,boolean adaptive,boolean xnnpackFp32Stages,boolean nnapiEncoder,boolean quietCpu,GpuTuning gpu,int updateFrames)throws Exception{
        this(dir,adaptive,xnnpackFp32Stages,nnapiEncoder,quietCpu,gpu,updateFrames,null);
    }
    StreamingEngine(File dir,boolean adaptive,boolean xnnpackFp32Stages,boolean nnapiEncoder,boolean quietCpu,GpuTuning gpu,int updateFrames,ProviderProfile profile)throws Exception{
        this(dir,adaptive,xnnpackFp32Stages,nnapiEncoder,quietCpu,gpu,updateFrames,profile,ExecutionProfile.standard(gpu));
    }
    StreamingEngine(File dir,boolean adaptive,boolean xnnpackFp32Stages,boolean nnapiEncoder,boolean quietCpu,GpuTuning gpu,int updateFrames,ProviderProfile profile,ExecutionProfile executionProfile)throws Exception{
        this.providerProfile=profile;
        this.executionProfile=Objects.requireNonNull(executionProfile);
        if(executionProfile.gpu!=gpu)throw new IllegalArgumentException("execution profile/provider mismatch");
        if(updateFrames<0)throw new IllegalArgumentException("negative update interval");
        this.updateFrames=updateFrames;
        this.adaptive=adaptive;this.quietCpu=quietCpu;this.gpu=Objects.requireNonNull(gpu);
        modelDir=dir;projectedModel=ModelPack.projected(dir);
        staged=gpu==GpuTuning.CPU_STAGED||gpu==GpuTuning.FP16_ENCODER_CHAIN;lowMemory=gpu==GpuTuning.CPU_LOW_MEMORY;
        if(staged&&(updateFrames!=0||adaptive||!projectedModel||profile!=null))
            throw new IllegalArgumentException("Staged memory requires EOF-only, projected model and provider tracing off");
        if(staged||lowMemory)TpuFfnRuntime.resetMemorySamples();
        if(gpu!=GpuTuning.CPU&&(xnnpackFp32Stages||nnapiEncoder))
            throw new IllegalArgumentException("Disable XNNPACK and NNAPI for WebGPU comparisons");
        gpu.requireAvailable();
        if(gpu==GpuTuning.DIRECT_TPU_FFN){
            if(!ModelPack.projected(dir))throw new IllegalArgumentException("Direct TPU requires the validated projected model pack");
            TpuFfnRuntime.reset();
        }
        android.util.Log.i("SeamlessModels","benchmark GPU profile="+gpu);
        this.xnnpackFp32Stages=xnnpackFp32Stages;
        this.nnapiEncoder=nnapiEncoder;
        tokens=new TokenMetadata(new File(dir,"tokenizer.json"));
        for(long x:tokens.prefix)accepted.add(x);
        try{
            if(gpu==GpuTuning.FP16_ENCODER_CHAIN){
                if(!projectedModel||updateFrames!=0||adaptive)throw new IllegalArgumentException("FP16 encoder chain requires projected model and EOF-only");
                fp16Encoder=new Fp16Encoder(dir,executionProfile.encoderThreads);
            }else encoder=open(dir,"encoder.int8.onnx");
            tpuMemory("after encoder load");
            if(staged){
                // No decoder or synthesis weights overlap the encoder phase.
                cacheLayout=new DecoderCache.Layout(dir);
                return;
            }
            if(ModelPack.incremental(dir)){
                cacheLayout=new DecoderCache.Layout(dir);
                if(ModelPack.projected(dir)){
                    projection=open(dir,DecoderCache.SOURCE);
                    tpuMemory("after source projection load");
                    decoder=open(dir,DecoderCache.STEP);
                    tpuMemory("after decoder load");
                }else decoder=open(dir,DecoderCache.GRAPH);
                cacheLayout.check(decoder,projection);
            }else decoder=open(dir,"decoder.int8.onnx");
            units=open(dir,"units.onnx");
            tpuMemory("after acoustic unit load");
            vocoder=new EnglishUnitVocoder(new File(dir,"vocoder.onnx").getAbsolutePath(),quietCpu,gpu,providerProfile,executionProfile.vocoderThreads);
            tpuMemory("after vocoder load");
        }catch(Exception|OutOfMemoryError e){try{close();}catch(Exception ignored){}throw e;}
    }
    private void tpuMemory(String stage){
        if(gpu==GpuTuning.DIRECT_TPU_FFN)TpuFfnRuntime.checkMemory(stage);
        else if(staged||lowMemory)TpuFfnRuntime.sampleMemory(stage,false);
    }
    private OrtSession open(File dir,String name)throws Exception{
        tpuMemory("before "+name);
        if(gpu==GpuTuning.DIRECT_TPU_FFN&&name.equals(DecoderCache.STEP)){
            tpuOptions=new OrtSession.SessionOptions();
            tpuOptions.setIntraOpNumThreads(executionProfile.decoderThreads);tpuOptions.setInterOpNumThreads(1);
            if(quietCpu)CpuTuning.quiet(tpuOptions,false);
            if(providerProfile!=null)providerProfile.configure(tpuOptions,name);
            OrtSession session=TpuFfnRuntime.open(env,dir,tpuOptions);
            if(providerProfile!=null)providerProfile.register(name,session);
            return session;
        }
        try(OrtSession.SessionOptions o=new OrtSession.SessionOptions()){
            o.setIntraOpNumThreads(executionProfile.threadsFor(name));o.setInterOpNumThreads(1);
            if(name.equals("decoder.int8.onnx")||(lowMemory&&
                    (name.equals(DecoderCache.GRAPH)||name.equals(DecoderCache.STEP)||name.equals(DecoderCache.SOURCE)))){
                // Match the validated native INT8 host session; avoid a second
                // packed-weight copy and allocator high-water retention.
                o.setCPUArenaAllocator(false);
                o.setMemoryPatternOptimization(false);
                o.addConfigEntry("session.disable_prepacking","1");
            }
            if(name.equals("encoder.int8.onnx")&&nnapiEncoder){
                // Experimental: Android NNAPI may claim supported encoder nodes;
                // unsupported operators remain on the default CPU provider.
                o.addNnapi();
                android.util.Log.i("SeamlessModels","NNAPI requested for encoder");
            }
            boolean xnn=xnnpackFp32Stages&&name.equals("units.onnx");
            if(quietCpu)CpuTuning.quiet(o,xnn);
            if(xnn){
                // XNNPACK owns its thread pool; avoid contention with ORT's pool.
                o.setIntraOpNumThreads(1);
                if(!quietCpu)o.addConfigEntry("session.intra_op.allow_spinning","0");
                o.addXnnpack(Collections.singletonMap("intra_op_num_threads",Integer.toString(executionProfile.synthesisThreads)));
                android.util.Log.i("SeamlessModels","XNNPACK requested for "+name);
            }
            gpu.configure(o,name);
            if(providerProfile!=null)providerProfile.configure(o,name);
            long start=android.os.SystemClock.elapsedRealtime();
            OrtSession session=env.createSession(new File(dir,name).getAbsolutePath(),o);
            if(providerProfile!=null)providerProfile.register(name,session);
            android.util.Log.i("SeamlessModels","loaded "+name+" in "+(android.os.SystemClock.elapsedRealtime()-start)+" ms, PSS="+android.os.Debug.getPss()+" KiB");
            return session;
        }
    }
    private OrtSession stagedOpen(String name)throws Exception{
        long t=System.nanoTime();
        if(fp16Encoder!=null)DeviceDiagnostics.checkpoint("Loading "+name);
        OrtSession session=open(modelDir,name);
        if(fp16Encoder!=null)DeviceDiagnostics.checkpoint("Loaded "+name);
        stagedLoadNanos+=System.nanoTime()-t;
        lifecycle.append("Loaded ").append(name).append("\n");
        return session;
    }
    private void stagedRelease(String name,AutoCloseable session)throws Exception{
        if(session==null)return;
        long t=System.nanoTime();
        session.close();
        stagedCloseNanos+=System.nanoTime()-t;
        lifecycle.append("Released ").append(name).append("\n");
        tpuMemory("released "+name);
        if(fp16Encoder!=null)DeviceDiagnostics.checkpoint("Released "+name);
    }
    private long[] prefix(boolean comma){
        long[] t=new long[accepted.size()+(comma?1:0)];
        for(int i=0;i<accepted.size();i++)t[i]=accepted.get(i);
        if(comma)t[t.length-1]=tokens.comma;
        return t;
    }
    private OnnxTensor longs(long[] v)throws OrtException{
        return OnnxTensor.createTensor(env,LongBuffer.wrap(v),new long[]{1,v.length});
    }
    private static Object value(OrtSession.Result r,String name)throws OrtException{
        return r.get(name).orElseThrow(()->new IllegalStateException("missing output "+name)).getValue();
    }
    static final class Prediction {
        final int token;final float p;final float[][][] features;
        Prediction(int t,float p,float[][][] f){token=t;this.p=p;features=f;}
    }
    private Prediction predict(long[] prefix,float[][][] encoded,int phase)throws Exception{
        long started=System.nanoTime();
        try(OnnxTensor t=longs(prefix);OnnxTensor e=OnnxTensor.createTensor(env,encoded);
            OrtSession.Result r=decoder.run(Map.of("tokens",t,"encoded",e))){
            float[][][] logits=(float[][][])value(r,"logits");
            return new Prediction(StreamingPolicy.argmax(logits[0][logits[0].length-1]),
                StreamingPolicy.probability((float[][][])value(r,"p_choose")),
                (float[][][])value(r,"features"));
        }finally{stats.add(phase,started,prefix.length);}
    }
    private Prediction cachedStep(DecoderCache cache,long[] ids,int phase)throws Exception{
        long started=System.nanoTime();
        try{return cache.step(ids);}finally{stats.add(phase,started,ids.length);}
    }
    private OrtSession.Result project(float[][][] encoded)throws OrtException{
        if(projection==null)return null;
        long started=System.nanoTime();
        try(OnnxTensor e=OnnxTensor.createTensor(env,encoded)){
            return projection.run(Collections.singletonMap("encoded",e));
        }finally{stats.add(StageStats.PROJECTION,started,encoded[0].length);}
    }
    void push(short[] pcm,boolean finished,Sink sink)throws Exception{
        tpuMemory("before source update");
        long fbankStart=System.nanoTime();
        boundary.observe(pcm);
        frames.addAll(fbank.push(pcm));
        stats.add(StageStats.FBANK,fbankStart,pcm.length);
        if(frames.size()>MAX_FRAMES)throw new IllegalStateException("60-second experimental context limit reached; no audio silently discarded");
        int count=frames.size()&~1;
        if(!StreamingPolicy.shouldUpdate(count,lastFrameCount,updateFrames,finished))return;
        lastFrameCount=count;
        float[][][] encoded;
        long encoderStart=System.nanoTime();
        try{
            if(fp16Encoder!=null)encoded=fp16Encoder.run(frames,count);
            else try(OnnxTensor x=OnnxTensor.createTensor(env,new float[][][]{frames.subList(0,count).toArray(new float[0][])});
                    OrtSession.Result r=encoder.run(Collections.singletonMap("fbank",x))){
                encoded=(float[][][])value(r,"encoded");
            }
        }finally{stats.add(StageStats.ENCODER,encoderStart,count);}
        if(staged){
            // Encoder result is already copied into Java; no native tensor
            // from the encoder remains live.
            stagedRelease("encoder",encoder);encoder=null;
            projection=stagedOpen(DecoderCache.SOURCE);
            decoder=stagedOpen(DecoderCache.STEP);
            cacheLayout.check(decoder,projection);
            tpuMemory("decoder and projection resident");
        }
        float[][][] stagedFeatures=null;
        int oldSize=accepted.size();
        boolean eos=false;float eosProbability=0;
        // Cache is valid only for this encoder output. Native result tensors
        // are held until the next ORT call finishes, then closed.
        if(fp16Encoder!=null)DeviceDiagnostics.checkpoint("Source projections and decoder prefill");
        try(OrtSession.Result projected=project(encoded);
            DecoderCache cache=cacheLayout==null?null:new DecoderCache(env,decoder,cacheLayout,encoded,projected)){
        Prediction p=cache==null?null:cachedStep(cache,prefix(false),StageStats.PREFILL);
        // EOF-only benchmark starts with no accepted tokens; allow the full
        // existing context budget, rather than silently truncating at 50.
        int stepLimit=finished&&updateFrames==0?MAX_TOKENS+1:50;
        if(fp16Encoder!=null)DeviceDiagnostics.checkpoint("Decoder autoregressive token steps");
        for(int i=0;i<stepLimit;i++){
            if(cache==null)p=predict(prefix(false),encoded,StageStats.PREFILL);
            if(p.token==tokens.eos){eos=true;eosProbability=p.p;break;}
            if(!StreamingPolicy.write(p.p,p.token,tokens.eos,finished))break;
            if(accepted.size()-tokens.prefix.length>=MAX_TOKENS)
                throw new IllegalStateException("100-token experimental context limit reached");
            accepted.add((long)p.token);
            if(cache!=null)p=cachedStep(cache,new long[]{p.token},StageStats.STEP);
        }
        if(finished)finalEos=eos;
        boolean rollover=!finished&&boundary.candidate(adaptive,count,targetTokens(),eos,eosProbability);
        if(targetTokens()<2||(!finished&&!rollover&&oldSize==accepted.size()))return;
        if(staged){
            // Materialize decoder features, then release native cache and
            // projection results before closing their owning sessions.
            if(tokens.map(prefix(true)).chars.length>0)stagedFeatures=synthesisFeatures(encoded,cache);
        }else{
            boolean flushed=synthesize(encoded,cache,finished||rollover,sink);
            // Original streaming policy unchanged.
            if(rollover&&flushed){
                frames.subList(0,count).clear();
                accepted.clear();for(long x:tokens.prefix)accepted.add(x);
                durationStart=0;lastFrameCount=0;boundary.reset();rollovers++;
            }
        }
        }
        if(staged){
            stagedRelease("decoder",decoder);decoder=null;
            stagedRelease("source projections",projection);projection=null;
            if(stagedFeatures!=null){
                units=stagedOpen("units.onnx");
                tpuMemory("acoustic units resident");
                render(stagedFeatures,true,sink);
            }
        }
    }
    private float[][][] synthesisFeatures(float[][][] encoded,DecoderCache cache)throws Exception{
        long[] t=prefix(true);
        float[][][] features;
        if(cache!=null){cachedStep(cache,new long[]{tokens.comma},StageStats.COMMA);features=cache.allFeatures();}
        else features=predict(t,encoded,StageStats.COMMA).features;
        if(features[0].length!=t.length)throw new IllegalStateException("decoder feature alignment");
        return features;
    }
    private boolean synthesize(float[][][] encoded,DecoderCache cache,boolean flush,Sink sink)throws Exception{
        if(tokens.map(prefix(true)).chars.length==0)return false;
        return render(synthesisFeatures(encoded,cache),flush,sink);
    }
    private boolean render(float[][][] features,boolean flush,Sink sink)throws Exception{
        TokenMetadata.Mapping m=tokens.map(prefix(true));
        if(fp16Encoder!=null)DeviceDiagnostics.checkpoint("UnitY2 acoustic-unit inference");
        long unitStart=System.nanoTime();
        long[] u;
        int nextDuration;
        try(OnnxTensor f=OnnxTensor.createTensor(env,features);OnnxTensor ch=longs(m.chars);
            OnnxTensor len=longs(m.lengths);OrtSession.Result r=units.run(Map.of("features",f,"chars",ch,"char_lens",len))){
            long[] d=((long[][])value(r,"durations"))[0];
            if(durationStart>d.length)throw new IllegalStateException("duration prefix shrank");
            int total=StreamingPolicy.offset(d,d.length),start=StreamingPolicy.offset(d,durationStart);
            if(total-start==0)return flush;
            if(total-start<(flush?1:50))return false;
            u=StreamingPolicy.units(((float[][][])value(r,"logits"))[0],d,durationStart);
            nextDuration=flush?d.length:Math.max(0,d.length-1);
        }finally{stats.add(StageStats.UNITS,unitStart,m.chars.length);}
        if(staged){
            // Unit IDs are Java-owned; release UnitY2 before vocoder load.
            stagedRelease("units",units);units=null;
            tpuMemory("before vocoder load");
            long t=System.nanoTime();
            if(fp16Encoder!=null)DeviceDiagnostics.checkpoint("Loading vocoder");
            vocoder=new EnglishUnitVocoder(new File(modelDir,"vocoder.onnx").getAbsolutePath(),quietCpu,gpu,null,executionProfile.vocoderThreads);
            stagedLoadNanos+=System.nanoTime()-t;
            lifecycle.append("Loaded vocoder\n");
            tpuMemory("vocoder resident");
        }
        if(fp16Encoder!=null)DeviceDiagnostics.checkpoint("Vocoder inference");
        long vocoderStart=System.nanoTime();
        float[] waveform;
        try{waveform=vocoder.decode(u);}finally{stats.add(StageStats.VOCODER,vocoderStart,u.length);}
        if(waveform.length==0)throw new IllegalStateException("empty synthesized output");
        if(staged){stagedRelease("vocoder",vocoder);vocoder=null;}
        sink.audio(waveform);
        durationStart=nextDuration;
        return true;
    }
    @Override public void close()throws Exception{
        Exception first=null;
        if(providerProfile!=null)providerProfile.finish();
        for(AutoCloseable c:new AutoCloseable[]{vocoder,units,decoder,tpuOptions,projection,encoder,fp16Encoder})if(c!=null)try{c.close();}catch(Exception e){if(first==null)first=e;}
        if(first!=null)throw first;
    }
}
