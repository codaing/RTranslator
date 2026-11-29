package nie.translator.seamless;
import org.junit.Test;
import static org.junit.Assert.*;
public class Fp16EncoderInputTest {
    @Test public void exactReferenceFrameCountAndNoPadding(){
        assertEquals(1332,Fp16Encoder.frameCount(213440));
        assertEquals(1330,Fp16Encoder.frameCount(213120));
        assertEquals(1334,Fp16Encoder.frameCount(213760));
        Fp16Encoder.checkInput(213440,0,Fp16Encoder.BASE_MANIFEST);
    }
    @Test public void rejectsOtherSchedulesAndModelPacks(){
        assertThrows(IllegalArgumentException.class,()->Fp16Encoder.checkInput(213440,64,Fp16Encoder.BASE_MANIFEST));
        assertThrows(IllegalArgumentException.class,()->Fp16Encoder.checkInput(213120,0,Fp16Encoder.BASE_MANIFEST));
        assertThrows(IllegalArgumentException.class,()->Fp16Encoder.checkInput(213440,0,"wrong"));
    }
}
