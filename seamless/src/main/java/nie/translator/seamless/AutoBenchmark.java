package nie.translator.seamless;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.CancellationException;
import java.util.function.BooleanSupplier;

/** One-tap, balanced, on-device speed sweep. No manual thermal intervention is required. */
final class AutoBenchmark {
    interface InputFactory { InputStream open() throws IOException; }
    private static final class Pair {
        OfflineBenchmark.Result first,second;
        double firstNrms,secondNrms;
        boolean firstParity,secondParity;
    }
    private AutoBenchmark() {}

    static String run(File modelDir,InputFactory audio,BooleanSupplier cancelled,LiveAudio.Status status,
                      String wavName,boolean includeTpu) throws Exception {
        List<ExecutionProfile> profiles=ExecutionProfile.autoCandidates(includeTpu&&ModelPack.projected(modelDir));
        Pair[] results=new Pair[profiles.size()];
        for(int i=0;i<results.length;i++)results[i]=new Pair();
        int total=profiles.size()*2;
        for(int round=0;round<2;round++){
            for(int step=0;step<profiles.size();step++){
                if(cancelled.getAsBoolean())throw new CancellationException("Automatic speed sweep cancelled");
                int index=round==0?step:profiles.size()-1-step;
                ExecutionProfile plan=profiles.get(index);
                int ordinal=round*profiles.size()+step+1;
                status.report(String.format(Locale.US,"Automatic speed sweep %d/%d: %s",ordinal,total,plan.label));
                OfflineBenchmark.Result result;
                try(InputStream in=audio.open()){
                    if(in==null)throw new IOException("Cannot reopen selected WAV for automatic sweep");
                    result=OfflineBenchmark.runDetailed(modelDir,in,cancelled,status,false,false,false,
                            plan.gpu,wavName,0,false,plan);
                }
                if(round==0)results[index].first=result;else results[index].second=result;
            }
            OfflineBenchmark.Result reference=round==0?results[0].first:results[0].second;
            for(int i=0;i<profiles.size();i++){
                OfflineBenchmark.Result candidate=round==0?results[i].first:results[i].second;
                double nrms=waveformNrms(reference.waveform,candidate.waveform);
                boolean parity=reference.finalEos&&candidate.finalEos&&reference.generatedSamples>0&&
                        candidate.generatedSamples>0&&reference.tokenFingerprint.equals(candidate.tokenFingerprint)&&
                        relativeDifference(reference.generatedSamples,candidate.generatedSamples)<=0.02&&nrms<=0.02;
                if(round==0){results[i].firstNrms=nrms;results[i].firstParity=parity;}
                else{results[i].secondNrms=nrms;results[i].secondParity=parity;}
                if(i!=0)candidate.waveform=null;
            }
            reference.waveform=null;
        }

        StringBuilder report=new StringBuilder();
        report.append("AUTOMATIC WAV SPEED SWEEP\n")
              .append("One button · two balanced passes · EOF-only full-utterance inference\n")
              .append("WAV: ").append(wavName).append("\n")
              .append("Tests: ").append(total).append(" complete model runs; every session closed before the next\n")
              .append("Parity gate: EOS, identical token SHA-256, output duration within 2%, waveform NRMS <= 2% against same-pass CPU reference\n\n")
              .append(String.format(Locale.US,"%-27s %8s %15s %13s %9s\n","PROFILE","MEAN RTF","RANGE","WAVE NRMS","STATUS"));
        int best=-1;double bestRtf=Double.POSITIVE_INFINITY;
        for(int i=0;i<profiles.size();i++){
            Pair p=results[i];
            double mean=(p.first.processingRtf+p.second.processingRtf)/2.0;
            double min=Math.min(p.first.processingRtf,p.second.processingRtf);
            double max=Math.max(p.first.processingRtf,p.second.processingRtf);
            boolean parity=p.firstParity&&p.secondParity;
            report.append(String.format(Locale.US,"%-27s %8.3f %6.3f–%-6.3f %5s / %5s %9s\n",
                    profiles.get(i).label,mean,min,max,formatNrms(p.firstNrms),formatNrms(p.secondNrms),
                    parity?"PASS":"REJECT"));
            report.append(String.format(Locale.US,"  stages mean: encoder %.2f s | prefill %.2f s | token steps %.2f s | units %.2f s | vocoder %.2f s\n",
                    (p.first.encoderSeconds+p.second.encoderSeconds)/2.0,
                    (p.first.prefillSeconds+p.second.prefillSeconds)/2.0,
                    (p.first.tokenSeconds+p.second.tokenSeconds)/2.0,
                    (p.first.unitsSeconds+p.second.unitsSeconds)/2.0,
                    (p.first.vocoderSeconds+p.second.vocoderSeconds)/2.0));
            if(parity&&mean<bestRtf){best=i;bestRtf=mean;}
        }
        report.append("\n");
        if(best>=0){
            report.append("BEST PARITY-SAFE PROFILE: ").append(profiles.get(best).label)
                    .append(" · mean RTF ").append(String.format(Locale.US,"%.3f",bestRtf)).append("\n");
        }else{
            report.append("No candidate passed the parity gate. Keep the standard CPU profile; do not promote an inaccurate or incomplete result.\n");
        }
        report.append("\nAutomatic thermal, RAM and CPU-frequency snapshots are recorded for every run; no temperature action is expected from you.\n\n");
        OfflineBenchmark.Result firstRef=results[0].first,secondRef=results[0].second;
        report.append("Reference CPU pass 1 conditions:\n").append(extractConditions(firstRef.report)).append("\n");
        report.append("Reference CPU pass 2 conditions:\n").append(extractConditions(secondRef.report)).append("\n");
        report.append("Reference token SHA-256: ").append(firstRef.tokenFingerprint).append("\n");
        return report.toString();
    }

    private static String extractConditions(String report){
        int i=report.indexOf("Device conditions:");
        if(i<0)return "unavailable";
        int end=report.indexOf("\n\nStage timing",i);
        return report.substring(i,end<0?report.length():end);
    }
    private static double relativeDifference(int a,int b){
        return Math.abs((double)a-b)/Math.max(1,Math.max(a,b));
    }
    private static double waveformNrms(float[] reference,float[] candidate){
        if(reference==null||candidate==null||reference.length==0||candidate.length==0)return Double.POSITIVE_INFINITY;
        if(relativeDifference(reference.length,candidate.length)>0.02)return Double.POSITIVE_INFINITY;
        int n=Math.min(reference.length,candidate.length);
        double error=0,signal=0;
        for(int i=0;i<n;i++){
            double a=reference[i],d=a-candidate[i];error+=d*d;signal+=a*a;
        }
        return Math.sqrt(error/Math.max(signal,1e-20));
    }
    private static String formatNrms(double v){
        return Double.isFinite(v)?String.format(Locale.US,"%.3f",v):"n/a";
    }
}
