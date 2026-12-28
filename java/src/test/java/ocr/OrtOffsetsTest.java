package ocr;

import static org.junit.jupiter.api.Assertions.*;

import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;

/** The OrtApi indexes in Ort against the ones a C compiler sees in the 1.32.0 header. */
class OrtOffsetsTest {
    @Test
    void indexesMatchTheHeader() throws Exception {
        Path exe = Files.createTempFile("ort", "off");
        assertEquals(0, new ProcessBuilder("gcc", "-I../vendor/ort/include", "../tools/ort_offsets.c", "-o", exe.toString()).inheritIO().start().waitFor());
        String out = new String(new ProcessBuilder(exe.toString()).start().getInputStream().readAllBytes());
        Files.delete(exe);
        assertEquals(Ort.Fn.values().length, out.lines().count());
        out.lines().forEach(l -> assertEquals(Integer.parseInt(l.split(" ")[1]), Ort.Fn.valueOf(l.split(" ")[0]).index, l));
    }
}
