package nie.translator.seamless;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.CancellationException;
import java.util.function.BooleanSupplier;

/** Focused end-to-end comparison: one CPU control and at most one selected candidate. */
final class AutoBenchmark {
    interface InputFactory { InputStream open() throws IOException; }
    private AutoBenchmark() {}

    static String run(File modelDir,InputFactory audio,BooleanSupplier cancelled,LiveAudio.Status status,
                      String wavName,GpuTuning selected,int updateFrames,boolean quiet) throws Exception {
        List<ExecutionProfile> profiles=ExecutionProfile.comparisonCandidates(selected);
        OfflineBenchmark.Result reference=null;
        StringBuilder report=new StringBuilder("FOCUSED WAV COMPARISON\n")
                .append("WAV: ").append(wavName).append("\n")
                .append("Tests: ").append(profiles.size()).append(" complete model runs; no automatic repeats\n")
                .append("Schedule: ").append(updateFrames==0?"EOF-only (not streaming)":String.format(Locale.US,"%.2f s nominal updates",updateFrames/100.0))
                .append("\nQuiet CPU: ").append(quiet)
                .append("\nProvider tracing: off for timing; use the single-run button for tracing.\n")
                .append("Timing is a single observation per profile, not a controlled repeatability result.\n");
        for(int i=0;i<profiles.size();i++){
            if(cancelled.getAsBoolean())throw new CancellationException("Focused WAV comparison cancelled");
            ExecutionProfile profile=profiles.get(i);
            status.report(String.format(Locale.US,"Focused comparison %d/%d: %s",i+1,profiles.size(),profile.gpu));
            OfflineBenchmark.Result result;
            try(InputStream in=audio.open()){
                if(in==null)throw new IOException("Cannot reopen selected WAV");
                result=OfflineBenchmark.runDetailed(modelDir,in,cancelled,status,false,false,quiet,
                        profile.gpu,wavName,updateFrames,false,profile);
            }
            report.append("\n").append(result.report).append("\n");
            if(i==0){reference=result;continue;}
            double nrms=waveformNrms(reference.waveform,result.waveform);
            double durationDifference=relativeDifference(reference.generatedSamples,result.generatedSamples);
            boolean complete=reference.finalEos&&result.finalEos&&reference.generatedSamples>0&&result.generatedSamples>0;
            boolean sameTokens=reference.tokenFingerprint.equals(result.tokenFingerprint);
            boolean parity=complete&&sameTokens&&durationDifference<=0.02&&nrms<=0.02;
            report.append(String.format(Locale.US,"\nCOMPARISON\nCPU RTF %.3f | candidate RTF %.3f\n",reference.processingRtf,result.processingRtf))
                  .append("Both EOS and nonempty audio: ").append(complete).append("\n")
                  .append("Identical token SHA-256: ").append(sameTokens).append("\n")
                  .append(String.format(Locale.US,"Output sample count difference: %.2f%%\n",100*durationDifference))
                  .append("Sample-aligned waveform NRMS: ").append(Double.isFinite(nrms)?String.format(Locale.US,"%.3f",nrms):"n/a").append("\n")
                  .append("Strict waveform parity gate (2% duration and 2% NRMS): ").append(parity?"PASS":"REJECT").append("\n")
                  .append("Waveform parity is not a perceptual speech-quality test; a timing shift can change NRMS. No automatic profile promotion.\n");
            result.waveform=null;
        }
        if(reference!=null)reference.waveform=null;
        return report.toString();
    }

    private static double relativeDifference(int a,int b){
        return Math.abs((double)a-b)/Math.max(1,Math.max(a,b));
    }
    private static double waveformNrms(float[] reference,float[] candidate){
        if(reference==null||candidate==null||reference.length==0||candidate.length==0)return Double.POSITIVE_INFINITY;
        int n=Math.min(reference.length,candidate.length);
        double error=0,signal=0;
        for(int i=0;i<n;i++){
            double a=reference[i],d=a-candidate[i];error+=d*d;signal+=a*a;
        }
        return Math.sqrt(error/Math.max(signal,1e-20));
    }
}
