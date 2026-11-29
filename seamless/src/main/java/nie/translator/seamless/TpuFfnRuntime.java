package nie.translator.seamless;

import android.content.Context;
import android.app.ActivityManager;
import ai.onnxruntime.*;
import java.io.*;
import java.security.MessageDigest;
import java.util.Locale;
import org.json.JSONObject;

/** Optional build asset: original model files stay untouched. Fail closed on mismatched pack. */
final class TpuFfnRuntime {
    private static Context context;
    private static final String GRAPH="decoder-tpu-ffn.onnx", META="decoder-tpu-ffn.json";
    private static boolean loaded;
    private static final long SYSTEM_RESERVE_BYTES=1024L*1024*1024;
    private static long minAvailableBytes=Long.MAX_VALUE;
    static void resetMemorySamples(){minAvailableBytes=Long.MAX_VALUE;sampleMemory("initial",false);}
    static String memoryReport(){return "Minimum sampled ActivityManager available MiB="+
            (minAvailableBytes==Long.MAX_VALUE?"unavailable":Long.toString(minAvailableBytes>>20));}
    static void checkMemory(String stage){sampleMemory(stage,true);}
    static void sampleMemory(String stage,boolean guard){
        if(context==null){android.util.Log.w("SeamlessTPU","Memory telemetry unavailable");return;}
        ActivityManager manager=(ActivityManager)context.getSystemService(Context.ACTIVITY_SERVICE);
        if(manager==null){android.util.Log.w("SeamlessTPU","Memory telemetry unavailable");return;}
        ActivityManager.MemoryInfo memory=new ActivityManager.MemoryInfo();
        manager.getMemoryInfo(memory);
        minAvailableBytes=Math.min(minAvailableBytes,memory.availMem);
        android.util.Log.i("SeamlessTPU","Memory "+stage+": available="+(memory.availMem>>20)+" MiB, lowMemory="+memory.lowMemory);
        // Explicit experimental policy: monitor but do not reject based on
        // available memory or Android lowMemory. Android still manages its RAM.
        if(guard&&(memory.lowMemory||memory.availMem<Math.max(SYSTEM_RESERVE_BYTES,memory.threshold)))
            android.util.Log.w("SeamlessTPU","Memory warning: "+stage+" has "+(memory.availMem>>20)+" MiB available; continuing diagnostic");
    }
    static void configure(Context c){context=c.getApplicationContext();}
    static boolean available(){
        if(context==null||android.os.Build.VERSION.SDK_INT<31)return false;
        try(InputStream ignored=context.getAssets().open(META)){
            return new File(context.getApplicationInfo().nativeLibraryDir,"libseamless_tpu_ffn.so").isFile();
        }catch(IOException e){return false;}
    }
    static void requireAvailable(){
        if(!available())throw new IllegalStateException("Direct TPU FFN assets not in this APK");
    }
    static synchronized void reset(){
        requireAvailable();
        if(!loaded){System.load(new File(context.getApplicationInfo().nativeLibraryDir,"libseamless_tpu_ffn.so").getAbsolutePath());loaded=true;}
        minAvailableBytes=Long.MAX_VALUE;
        checkMemory("before loading sessions");
        resetNative();
    }
    private static String hash(InputStream stream)throws Exception{
        try(InputStream in=stream){
            MessageDigest d=MessageDigest.getInstance("SHA-256");
            byte[] b=new byte[65536];int n;while((n=in.read(b))!=-1)d.update(b,0,n);
            StringBuilder s=new StringBuilder();for(byte x:d.digest())s.append(String.format(Locale.ROOT,"%02x",x&255));return s.toString();
        }
    }
    static OrtSession open(OrtEnvironment env,File dir,OrtSession.SessionOptions options)throws Exception{
        JSONObject meta;
        try(InputStream in=context.getAssets().open(META);ByteArrayOutputStream b=new ByteArrayOutputStream()){
            byte[] a=new byte[4096];int n;while((n=in.read(a))!=-1)b.write(a,0,n);
            meta=new JSONObject(b.toString("UTF-8"));
        }
        if(!"file-backed-v1".equals(meta.getString("weight_mode"))||meta.getInt("ffns")!=2||meta.getJSONArray("layers").length()!=2||
           meta.getJSONArray("layers").getInt(0)!=0||meta.getJSONArray("layers").getInt(1)!=12||
           !meta.getString("model_manifest_sha256").equals(hash(new FileInputStream(new File(dir,"sha256.json"))))||
           !meta.getString("original_graph_sha256").equals(hash(new FileInputStream(new File(dir,DecoderCache.STEP)))))
            throw new IOException("Direct TPU graph requires the exact projected FP16 model package");
        File tmp=File.createTempFile("decoder-tpu-",".onnx",dir);
        try{
            try(InputStream in=context.getAssets().open(GRAPH);OutputStream out=new FileOutputStream(tmp)){
                byte[] b=new byte[65536];int n;while((n=in.read(b))!=-1)out.write(b,0,n);
            }
            if(!meta.getString("patched_graph_sha256").equals(hash(new FileInputStream(tmp))))throw new IOException("TPU graph asset hash mismatch");
            setModelDirectory(dir.getCanonicalPath());
            options.registerCustomOpLibrary(new File(context.getApplicationInfo().nativeLibraryDir,"libseamless_tpu_ffn.so").getAbsolutePath());
            return env.createSession(tmp.getAbsolutePath(),options);
        }finally{
            if(!tmp.delete())android.util.Log.w("SeamlessTPU","could not delete temporary graph metadata "+tmp.getName());
        }
    }
    static String report(){return reportNative()+" | minimum ActivityManager available MiB="+
        (minAvailableBytes==Long.MAX_VALUE?0:minAvailableBytes>>20);}
    private static native void resetNative();
    private static native void setModelDirectory(String path);
    private static native String reportNative();
}
