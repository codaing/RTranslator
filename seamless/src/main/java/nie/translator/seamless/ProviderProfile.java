package nie.translator.seamless;

import ai.onnxruntime.OrtSession;
import ai.onnxruntime.OrtException;
import android.util.JsonReader;
import android.util.JsonToken;
import java.io.*;
import java.util.*;

/** Optional ORT node-event tracing, limited to the currently relevant hot path. */
final class ProviderProfile {
    private final File directory;
    private final List<String> targets;
    private final Map<String,OrtSession> sessions=new LinkedHashMap<>();
    private String report;

    ProviderProfile(File parent,GpuTuning gpu)throws IOException{
        directory=new File(parent,"provider-profiles");
        if(!directory.isDirectory()&&!directory.mkdirs())throw new IOException("Cannot create app-private profile directory");
        targets=targetsFor(gpu);
    }

    static List<String> targetsFor(GpuTuning gpu){
        if(gpu==GpuTuning.NNAPI_SYNTHESIS||gpu==GpuTuning.NNAPI_RELAXED_SYNTHESIS)
            return Collections.unmodifiableList(Arrays.asList("units.onnx","vocoder.onnx"));
        return Collections.singletonList(DecoderCache.STEP);
    }

    private boolean target(String name){return targets.contains(name);}

    void configure(OrtSession.SessionOptions options,String name)throws OrtException{
        if(target(name)){
            String prefix=name.replace(".onnx","").replace('.','-');
            options.enableProfiling(new File(directory,prefix+"-"+UUID.randomUUID()).getAbsolutePath());
        }
    }
    void register(String name,OrtSession session){if(target(name))sessions.put(name,session);}

    String finish(){
        if(report!=null)return report;
        StringBuilder out=new StringBuilder("Targeted ORT node-event summary (summed kernel-event duration; not wall time or proof of accelerator placement):");
        out.append("\nProfiled models: ").append(String.join(", ",targets));
        if(sessions.isEmpty())return out.append("\nNo targeted model sessions were captured.").toString();
        for(Map.Entry<String,OrtSession> entry:sessions.entrySet()){
            out.append("\n").append(entry.getKey()).append(": ");
            File file=null;
            try{
                file=new File(entry.getValue().endProfiling());
                TraceSummary summary=readTrace(file);
                Map<String,long[]> counts=summary.providers;
                if(counts.isEmpty())out.append("no provider-tagged node events; placement unverified");
                for(Map.Entry<String,long[]> row:counts.entrySet()){
                    out.append(String.format(Locale.US,"%s %d events / %.3f s; ",row.getKey(),row.getValue()[0],row.getValue()[1]/1e6));
                }
                appendTop(out,"operator types by provider",summary.operators,12);
                appendTop(out,"individual hot nodes",summary.nodes,16);
            }catch(Exception e){out.append("trace unavailable: ").append(e.getMessage());}
            finally{if(file!=null&&directory.equals(file.getParentFile()))file.delete();}
        }
        sessions.clear();
        report=out.toString();
        return report;
    }

    private static final class TraceSummary {
        final Map<String,long[]> providers=new TreeMap<>(),operators=new TreeMap<>(),nodes=new TreeMap<>();
    }
    private static void add(Map<String,long[]> map,String key,long duration){
        long[] c=map.computeIfAbsent(key,k->new long[2]);c[0]++;c[1]+=duration;
    }
    private static void appendTop(StringBuilder out,String title,Map<String,long[]> counts,int limit){
        List<Map.Entry<String,long[]>> ranked=new ArrayList<>(counts.entrySet());
        ranked.sort((a,b)->Long.compare(b.getValue()[1],a.getValue()[1]));
        out.append("\n  ").append(title).append(" (summed event times):");
        for(int i=0;i<Math.min(limit,ranked.size());i++){
            Map.Entry<String,long[]> row=ranked.get(i);
            out.append(String.format(Locale.US,"\n    %s: %d events / %.3f s",row.getKey(),row.getValue()[0],row.getValue()[1]/1e6));
        }
    }
    static Map<String,long[]> summarize(File file)throws IOException{return readTrace(file).providers;}
    private static TraceSummary readTrace(File file)throws IOException{
        TraceSummary summary=new TraceSummary();
        try(JsonReader r=new JsonReader(new BufferedReader(new FileReader(file)))){
            r.beginArray();
            while(r.hasNext()){
                String category="",name="",provider="",operator="";
                long duration=0;
                r.beginObject();
                while(r.hasNext()){
                    String key=r.nextName();
                    switch(key){
                        case "cat":category=r.nextString();break;
                        case "name":name=r.nextString();break;
                        case "dur":duration=r.nextLong();break;
                        case "args":
                            if(r.peek()!=JsonToken.BEGIN_OBJECT){r.skipValue();break;}
                            r.beginObject();
                            while(r.hasNext()){
                                String arg=r.nextName();
                                if(arg.equals("provider")&&r.peek()==JsonToken.STRING)provider=r.nextString();
                                else if(arg.equals("op_name")&&r.peek()==JsonToken.STRING)operator=r.nextString();
                                else r.skipValue();
                            }
                            r.endObject();break;
                        default:r.skipValue();
                    }
                }
                r.endObject();
                if(category.equals("Node")&&name.endsWith("_kernel_time")&&!provider.isEmpty()&&duration>=0){
                    add(summary.providers,provider,duration);
                    add(summary.operators,provider+" / "+(operator.isEmpty()?"unknown":operator),duration);
                    add(summary.nodes,provider+" / "+name,duration);
                }
            }
            r.endArray();
        }
        return summary;
    }
}