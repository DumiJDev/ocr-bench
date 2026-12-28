package ocr;

import static org.junit.jupiter.api.Assertions.*;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;

/** The JDK makes code for every C signature at start-up, and the AOT cache does not keep it: one signature is enough. */
class OrtStartTest {
    public static void main(String[] args) {
        new Ort(Path.of(args[0]), null, 1).selfTest(new Worker());
    }

    @Test
    void makesOneNativeStub() throws Exception {
        Path log = Files.createTempFile("ort", "log");
        Process p = new ProcessBuilder(ProcessHandle.current().info().command().orElseThrow(), "-Xlog:class+load", "--enable-native-access=ALL-UNNAMED",
            "-cp", System.getProperty("java.class.path"), "ocr.OrtStartTest", "../vendor/ort/lib/libonnxruntime.so").redirectErrorStream(true).redirectOutput(log.toFile()).start();
        p.getOutputStream().close();
        int status = p.waitFor();
        String out = Files.readString(log, StandardCharsets.ISO_8859_1);
        assertEquals(0, status, () -> out.lines().filter(l -> !l.contains("source:")).toList().toString());
        Files.delete(log);
        assertEquals(1, out.lines().filter(l -> l.contains("DowncallStub/")).count());
    }
}
