package nie.translator.seamless;
import org.junit.Test;
import static org.junit.Assert.*;
public class BenchmarkScheduleTest {
    @Test public void focusedComparisonNeverRunsUnselectedProfiles(){
        for(GpuTuning selected:GpuTuning.values()){
            java.util.List<ExecutionProfile> profiles=ExecutionProfile.comparisonCandidates(selected);
            assertEquals(selected==GpuTuning.CPU?1:2,profiles.size());
            assertEquals(GpuTuning.CPU,profiles.get(0).gpu);
            assertEquals(selected,profiles.get(profiles.size()-1).gpu);
            for(ExecutionProfile p:profiles){
                assertEquals(4,p.encoderThreads);
                assertEquals(4,p.decoderThreads);
                assertEquals(4,p.synthesisThreads);
                assertEquals(4,p.vocoderThreads);
            }
        }
    }
    @Test public void baselineMatchesOldConditions(){
        for(int count=0;count<=3000;count+=2)for(int prev=0;prev<=count;prev+=64){
            assertEquals(count>=2&&count>=192&&count-prev>=64,StreamingPolicy.shouldUpdate(count,prev,64,false));
            assertEquals(count>=2,StreamingPolicy.shouldUpdate(count,prev,64,true));
        }
    }
    @Test public void fastAndEofSchedules(){
        assertFalse(StreamingPolicy.shouldUpdate(192,0,256,false));
        assertTrue(StreamingPolicy.shouldUpdate(256,0,256,false));
        assertFalse(StreamingPolicy.shouldUpdate(510,256,256,false));
        assertTrue(StreamingPolicy.shouldUpdate(512,256,256,false));
        assertFalse(StreamingPolicy.shouldUpdate(1334,0,0,false));
        assertTrue(StreamingPolicy.shouldUpdate(1334,0,0,true));
        assertFalse(StreamingPolicy.shouldUpdate(0,0,0,true));
    }
}
