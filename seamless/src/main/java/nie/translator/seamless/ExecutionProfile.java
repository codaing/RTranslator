package nie.translator.seamless;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/** Per-stage CPU thread plan used by the automatic, one-tap benchmark sweep. */
final class ExecutionProfile {
    final String id;
    final String label;
    final GpuTuning gpu;
    final int encoderThreads;
    final int decoderThreads;
    final int synthesisThreads;
    final int vocoderThreads;

    ExecutionProfile(String id,String label,GpuTuning gpu,int encoder,int decoder,int synthesis,int vocoder) {
        if(id==null||id.isEmpty()||label==null||encoder<1||encoder>8||decoder<1||decoder>8||
                synthesis<1||synthesis>8||vocoder<1||vocoder>8)throw new IllegalArgumentException("invalid execution profile");
        this.id=id;this.label=label;this.gpu=gpu;
        this.encoderThreads=encoder;this.decoderThreads=decoder;
        this.synthesisThreads=synthesis;this.vocoderThreads=vocoder;
    }

    static ExecutionProfile standard(GpuTuning gpu) {
        return new ExecutionProfile("standard","standard 4/4/4/4",gpu,4,4,4,4);
    }

    int threadsFor(String model) {
        if("encoder.int8.onnx".equals(model))return encoderThreads;
        if("units.onnx".equals(model))return synthesisThreads;
        if("vocoder.onnx".equals(model))return vocoderThreads;
        if("decoder.int8.onnx".equals(model)||DecoderCache.GRAPH.equals(model)||
                DecoderCache.STEP.equals(model)||DecoderCache.SOURCE.equals(model))return decoderThreads;
        throw new IllegalArgumentException("unknown model for thread plan: "+model);
    }

    @Override public String toString() {
        return label+" [encoder="+encoderThreads+", decoder="+decoderThreads+
                ", units="+synthesisThreads+", vocoder="+vocoderThreads+"]";
    }

    static List<ExecutionProfile> autoCandidates(boolean includeTpu) {
        ArrayList<ExecutionProfile> profiles=new ArrayList<>();
        profiles.add(new ExecutionProfile("cpu-4","CPU balanced 4/4/4/4",GpuTuning.CPU,4,4,4,4));
        profiles.add(new ExecutionProfile("cpu-8-2","CPU encoder-heavy 8/2/4/2",GpuTuning.CPU,8,2,4,2));
        profiles.add(new ExecutionProfile("cpu-6-1","CPU decoder-light 6/1/2/2",GpuTuning.CPU,6,1,2,2));
        profiles.add(new ExecutionProfile("cpu-2","CPU compact 2/2/2/2",GpuTuning.CPU,2,2,2,2));
        if(includeTpu)profiles.add(new ExecutionProfile("tpu-2ffn","FP16 TPU two FFNs 4/4/4/4",
                GpuTuning.DIRECT_TPU_FFN,4,4,4,4));
        return Collections.unmodifiableList(profiles);
    }
}
