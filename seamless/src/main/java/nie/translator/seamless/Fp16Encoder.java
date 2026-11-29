package nie.translator.seamless;

import java.io.*;
import java.nio.*;
import java.util.*;
import java.util.zip.*;
import org.json.*;
import org.tensorflow.lite.DataType;
import org.tensorflow.lite.Interpreter;
import org.tensorflow.lite.Tensor;
import org.tensorflow.lite.nnapi.NnApiDelegate;

/** Whole fixed-shape encoder, not an isolated kernel benchmark.
 * FP16 weights + relaxed FP16 NNAPI request; undelegated TFLite CPU nodes
 * are possible. Open and close one interpreter at a time; all lifecycle costs count.
 */
final class Fp16Encoder implements AutoCloseable {
    static final int FRAMES=1332, OUTPUT_FRAMES=84, WIDTH=1024, PARTS=17;
    static final String BASE_MANIFEST="155a98d195871cb43d7b4e025033948037c390bec8e6338617ec83c90c015107";
    static final String MANIFEST="manifest.json";
    private final File modelDirectory;
    private final int threads;
    private final JSONArray partitions;
    private final ByteBuffer input=buffer(FRAMES*80*4);
    private final StringBuilder timings=new StringBuilder();
    private static ByteBuffer buffer(int bytes){return ByteBuffer.allocateDirect(bytes).order(ByteOrder.nativeOrder());}
    static File directory(File base){return new File(base.getParentFile(),"encoder-fp16");}
    static boolean present(File base){return new File(directory(base),MANIFEST).isFile();}
    static int frameCount(int samples){return samples<400?0:((samples-400)/160+1)&~1;}
    static void checkInput(int samples,int updateFrames,String baseHash){
        if(updateFrames!=0||frameCount(samples)!=FRAMES)
            throw new IllegalArgumentException("FP16 encoder requires EOF-only and exactly 1332 filterbank frames; select reference 1.wav");
        if(!BASE_MANIFEST.equals(baseHash))throw new IllegalArgumentException("FP16 encoder requires the original projected FP16 model manifest");
    }
    private static JSONObject read(File f)throws Exception{
        if(!f.isFile()||f.length()>1024*1024)throw new IOException("missing/oversized encoder manifest");
        try(InputStream in=new FileInputStream(f); ByteArrayOutputStream out=new ByteArrayOutputStream()){
            byte[] b=new byte[8192];int n;while((n=in.read(b))!=-1)out.write(b,0,n);
            return new JSONObject(out.toString("UTF-8"));
        }
    }
    private static List<String> names(JSONArray a)throws JSONException{
        List<String> result=new ArrayList<>();for(int i=0;i<a.length();i++){
            String name=a.getString(i);if(name.isEmpty()||result.contains(name))throw new JSONException("duplicate/empty activation or signature");
            result.add(name);
        }return result;
    }
    private static JSONArray validate(File dir)throws Exception{
        JSONObject m=read(new File(dir,MANIFEST));
        if(!"fp16-weights".equals(m.getString("profile"))||!m.getBoolean("host_screen_pass")||
                !Double.isFinite(m.getDouble("candidate_nrms"))||m.getDouble("candidate_nrms")>0.05||
                !BASE_MANIFEST.equals(m.getString("base_model_manifest_sha256")))
            throw new IOException("wrong or unvalidated FP16 encoder add-on");
        JSONArray rows=m.getJSONArray("partitions");
        if(rows.length()!=PARTS)throw new IOException("expected 17 encoder partitions");
        Set<String> live=new HashSet<>(Collections.singleton("fbank"));
        for(int i=0;i<PARTS;i++){
            JSONObject row=rows.getJSONObject(i);
            String filename=String.format(Locale.ROOT,"encoder-part-%02d.tflite",i);
            if(!filename.equals(row.getString("file")))throw new IOException("encoder partition order");
            File f=new File(dir,filename);
            if(!f.isFile()||f.length()<=0||f.length()!=row.getLong("bytes"))throw new IOException("encoder partition file size: "+filename);
            List<String> ins=names(row.getJSONArray("input_names")),outs=names(row.getJSONArray("output_names"));
            List<String> is=names(row.getJSONArray("input_signature")),os=names(row.getJSONArray("output_signature"));
            Set<String> next=new HashSet<>(names(row.getJSONArray("live_after")));
            if(ins.isEmpty()||outs.isEmpty()||ins.size()!=is.size()||outs.size()!=os.size()||!live.containsAll(ins))
                throw new IOException("invalid encoder input frontier: "+filename);
            live.addAll(outs);
            if(!live.containsAll(next)||!next.containsAll(outs))throw new IOException("invalid encoder output frontier: "+filename);
            live=next;
        }
        if(!live.equals(Collections.singleton("encoded")))throw new IOException("missing final encoded output");
        return rows;
    }
    static void importZip(InputStream in,File base)throws Exception{
        File dir=directory(base), tmp=new File(dir.getParentFile(),"encoder-fp16-import"), backup=new File(dir.getParentFile(),"encoder-fp16-old");
        ModelPack.clear(tmp);if(!tmp.mkdir())throw new IOException("cannot create encoder staging directory");
        Set<String> seen=new HashSet<>();
        try{
            try(ZipInputStream zip=new ZipInputStream(in)){
                ZipEntry e;byte[] b=new byte[256*1024];
                while((e=zip.getNextEntry())!=null){
                    String n=e.getName();
                    if(e.isDirectory()||!n.matches("encoder-part-(0[0-9]|1[0-6])\\.tflite|manifest\\.json|sha256\\.json|MODEL-LICENSE\\.txt")||!seen.add(n))
                        throw new IOException("invalid or duplicate encoder add-on entry: "+n);
                    try(OutputStream out=new BufferedOutputStream(new FileOutputStream(new File(tmp,n)))){
                        int k;while((k=zip.read(b))!=-1)out.write(b,0,k);
                    }
                }
            }
            validate(tmp);
            ModelPack.verify(tmp);
            ModelPack.clear(backup);
            if(dir.exists()&&!dir.renameTo(backup))throw new IOException("cannot stage previous encoder");
            if(!tmp.renameTo(dir)){backup.renameTo(dir);throw new IOException("cannot activate encoder");}
            ModelPack.clear(backup);
        }finally{ModelPack.clear(tmp);}
    }
    private static void expect(Tensor t,int[] shape){
        if(t.dataType()!=DataType.FLOAT32||!Arrays.equals(t.shape(),shape))throw new IllegalArgumentException("FP16 encoder float32 boundary mismatch");
    }
    private static final class Part implements AutoCloseable {
        final NnApiDelegate delegate;
        final Interpreter interpreter;
        final String name,signature;
        final List<String> ins,outs,is,os;
        final Set<String> live;
        final Map<String,ByteBuffer> outputBuffers=new LinkedHashMap<>();
        final Map<String,Object> inputArgs=new LinkedHashMap<>(),outputArgs=new LinkedHashMap<>();
        Part(File dir,JSONObject row,int threads,Map<String,int[]> shapes)throws Exception{
            name=row.getString("file");ins=names(row.getJSONArray("input_names"));outs=names(row.getJSONArray("output_names"));
            is=names(row.getJSONArray("input_signature"));os=names(row.getJSONArray("output_signature"));
            live=new HashSet<>(names(row.getJSONArray("live_after")));
            NnApiDelegate d=null;Interpreter t=null;
            try{
                d=new NnApiDelegate(new NnApiDelegate.Options()
                        .setAcceleratorName("google-edgetpu").setUseNnapiCpu(false)
                        .setAllowFp16(true).setExecutionPreference(NnApiDelegate.Options.EXECUTION_PREFERENCE_SUSTAINED_SPEED));
                android.util.Log.i("SeamlessFP16Encoder","Preparing "+name+" with named NNAPI delegate (CPU fallback possible)");
                t=new Interpreter(new File(dir,name),new Interpreter.Options().setNumThreads(threads).setUseXNNPACK(false).addDelegate(d));
                t.allocateTensors();
                String[] signatures=t.getSignatureKeys();
                if(signatures.length!=1)throw new IOException("expected single signature: "+name);
                signature=signatures[0];
                if(!new HashSet<>(Arrays.asList(t.getSignatureInputs(signature))).equals(new HashSet<>(is))||
                        !new HashSet<>(Arrays.asList(t.getSignatureOutputs(signature))).equals(new HashSet<>(os)))
                    throw new IOException("signature mapping differs: "+name);
                for(int i=0;i<ins.size();i++)expect(t.getInputTensorFromSignature(is.get(i),signature),shapes.get(ins.get(i)));
                for(int i=0;i<outs.size();i++){
                    Tensor tensor=t.getOutputTensorFromSignature(os.get(i),signature);
                    if(tensor.dataType()!=DataType.FLOAT32||tensor.numBytes()<=0)throw new IOException("non-float or empty encoder output");
                    shapes.put(outs.get(i),tensor.shape().clone());
                    ByteBuffer buf=buffer(tensor.numBytes());
                    outputBuffers.put(outs.get(i),buf);outputArgs.put(os.get(i),buf);
                }
                shapes.keySet().retainAll(live);
                delegate=d;interpreter=t;
            }catch(Exception|Error e){try{if(t!=null)t.close();}finally{if(d!=null)d.close();}throw e;}
        }
        void run(Map<String,ByteBuffer> values){
            inputArgs.clear();
            for(int i=0;i<ins.size();i++){
                ByteBuffer b=values.get(ins.get(i));
                if(b==null)throw new IllegalStateException("missing live encoder activation "+ins.get(i));
                b.rewind();inputArgs.put(is.get(i),b);
            }
            for(ByteBuffer b:outputBuffers.values())b.clear();
            interpreter.runSignature(inputArgs,outputArgs,signature);
            values.putAll(outputBuffers);
            values.keySet().retainAll(live);
        }
        @Override public void close(){try{interpreter.close();}finally{delegate.close();}}
    }
    Fp16Encoder(File base,int threads)throws Exception{
        this.modelDirectory=directory(base);
        this.partitions=validate(modelDirectory);
        this.threads=threads;
    }

    float[][][] run(List<float[]> frames,int count)throws Exception{
        if(count!=FRAMES)throw new IllegalArgumentException("FP16 encoder input must be 1332 frames");
        input.clear();FloatBuffer f=input.asFloatBuffer();
        for(int i=0;i<count;i++){float[] row=frames.get(i);if(row.length!=80)throw new IllegalArgumentException("filterbank width");f.put(row);}
        Map<String,ByteBuffer> values=new HashMap<>();values.put("fbank",input);
        Map<String,int[]> shapes=new HashMap<>();shapes.put("fbank",new int[]{1,FRAMES,80});
        timings.setLength(0);
        for(int i=0;i<PARTS;i++){
            String name=partitions.getJSONObject(i).getString("file");
            DeviceDiagnostics.checkpoint("Preparing encoder "+name);
            long begin=System.nanoTime();
            long ready,computed;
            try(Part part=new Part(modelDirectory,partitions.getJSONObject(i),threads,shapes)){
                ready=System.nanoTime();
                DeviceDiagnostics.checkpoint("Executing encoder "+name);
                part.run(values);
                computed=System.nanoTime();
            }
            long closed=System.nanoTime();
            timings.append(String.format(Locale.US,"%s: open %.3f s | run %.3f s | close %.3f s\n",
                    name,(ready-begin)/1e9,(computed-ready)/1e9,(closed-computed)/1e9));
            DeviceDiagnostics.checkpoint("Released encoder "+name);
        }
        if(!Arrays.equals(shapes.get("encoded"),new int[]{1,OUTPUT_FRAMES,WIDTH}))
            throw new IllegalStateException("final FP16 encoder shape mismatch");
        ByteBuffer output=values.get("encoded");
        if(output==null)throw new IllegalStateException("missing final encoded activation");
        output.rewind();FloatBuffer y=output.asFloatBuffer();
        float[][][] result=new float[1][OUTPUT_FRAMES][WIDTH];
        for(float[] row:result[0]){y.get(row);for(float v:row)if(!Float.isFinite(v))throw new IllegalStateException("nonfinite encoder output");}
        return result;
    }
    String report(){return "Encoder: 17 FP16-weight partitions; one TFLite interpreter/NNAPI delegate loaded at a time; named google-edgetpu, relaxed FP16 requested, NNAPI CPU disabled. TFLite CPU fallback possible; actual delegation/native FP16 arithmetic not verified by Java API.\n"+timings;}
    @Override public void close(){}

}
