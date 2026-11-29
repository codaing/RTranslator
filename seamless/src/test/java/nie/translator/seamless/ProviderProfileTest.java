package nie.translator.seamless;

import org.junit.Test;
import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.Map;
import static org.junit.Assert.*;

public final class ProviderProfileTest {
    @Test public void aggregatesOnlyOrtKernelEvents() throws Exception {
        File trace=File.createTempFile("ort-profile-",".json");
        try {
            String json="["+
                "{\"cat\":\"Node\",\"name\":\"MatMul_1_kernel_time\",\"dur\":1200,\"args\":{\"provider\":\"CPUExecutionProvider\",\"op_name\":\"MatMul\"}},"+
                "{\"cat\":\"Node\",\"name\":\"MatMul_2_kernel_time\",\"dur\":800,\"args\":{\"provider\":\"CPUExecutionProvider\",\"op_name\":\"MatMul\"}},"+
                "{\"cat\":\"Node\",\"name\":\"Softmax_1_kernel_time\",\"dur\":500,\"args\":{\"provider\":\"CPUExecutionProvider\",\"op_name\":\"Softmax\"}},"+
                "{\"cat\":\"Node\",\"name\":\"not_a_kernel\",\"dur\":9000,\"args\":{\"provider\":\"CPUExecutionProvider\",\"op_name\":\"Add\"}},"+
                "{\"cat\":\"X\",\"name\":\"MatMul_3_kernel_time\",\"dur\":9000,\"args\":{\"provider\":\"CPUExecutionProvider\",\"op_name\":\"Add\"}}]";
            Files.write(trace.toPath(),json.getBytes(StandardCharsets.UTF_8));
            Map<String,long[]> totals=ProviderProfile.summarize(trace);
            assertEquals(1,totals.size());
            assertArrayEquals(new long[]{3,2500},totals.get("CPUExecutionProvider"));
        } finally { trace.delete(); }
    }
}
