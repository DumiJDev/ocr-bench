package ocr;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.net.InetAddress;
import java.net.Socket;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Random;
import java.util.zip.CRC32;
import java.util.zip.Deflater;

/**
 * Training run for the JVM's AOT cache at image build time. The models may not be in an image, so
 * a stand-in answers for them; all other code, HTTP included, is the service's own.
 */
final class Train {
    private Train() {}

    /** Made-up outputs with the shapes, line count and text length of a full page. */
    private static final class Fake implements Infer {
        private static final int LINES = 40, CLASSES = 1698;
        private final Arena arena = Arena.global();
        private final Random r = new Random(1);
        private MemorySegment det, ids, lengths, logits;

        @Override
        public void det(Worker k, int h, int w) {
            k.detH = h / 2;
            k.detW = w / 2;
            long plane = (long) k.detH * k.detW;
            if (det == null) {
                det = arena.allocate(ValueLayout.JAVA_FLOAT, plane * 3);
                for (int y = 0; y < k.detH; y++) {
                    for (int x = 0; x < k.detW; x++) {
                        boolean ink = y % (k.detH / LINES) >= 5 && x > 20 && x < k.detW - 20 - 3 * (y / 16);
                        det.setAtIndex(ValueLayout.JAVA_FLOAT, (long) y * k.detW + x, ink ? 4f : -6f);
                        det.setAtIndex(ValueLayout.JAVA_FLOAT, plane + (long) y * k.detW + x, 7f);
                        det.setAtIndex(ValueLayout.JAVA_FLOAT, 2 * plane + (long) y * k.detW + x, 7f);
                    }
                }
            }
            k.det = det;
        }

        @Override
        public void rec(Worker k, int b, int w) {
            k.steps = w / 8;
            k.classes = CLASSES;
            int steps = 4096 / 8;
            if (ids == null) {
                ids = arena.allocate(ValueLayout.JAVA_LONG, steps);
                lengths = arena.allocate(ValueLayout.JAVA_LONG, 64);
                logits = arena.allocate(ValueLayout.JAVA_FLOAT, (long) steps * CLASSES);
                for (int t = 0; t < steps; t++) {
                    int id = t % 2 == 0 ? 0 : 1 + r.nextInt(CLASSES - 1);
                    ids.setAtIndex(ValueLayout.JAVA_LONG, t, id);
                    for (int c = 0; c < CLASSES; c++) {
                        logits.setAtIndex(ValueLayout.JAVA_FLOAT, (long) t * CLASSES + c, c == id ? 14f : r.nextFloat() * 6 - 6);
                    }
                }
            }
            for (int i = 0; i < b; i++) {
                lengths.setAtIndex(ValueLayout.JAVA_LONG, i, k.steps);
            }
            k.ids = ids;
            k.lengths = lengths;
            k.logits = logits;
        }

        @Override
        public void release(Worker k) {}
    }

    private static void chunk(ByteArrayOutputStream o, String type, byte[] d, int n) {
        ByteBuffer b = ByteBuffer.allocate(n + 12).putInt(n).put(type.getBytes()).put(d, 0, n);
        CRC32 c = new CRC32();
        c.update(b.array(), 4, n + 4);
        o.writeBytes(b.putInt((int) c.getValue()).array());
    }

    /** A noisy page that uses every PNG filter. */
    private static byte[] page(int w, int h) {
        Random r = new Random(2);
        byte[] raw = new byte[(w + 1) * h];
        r.nextBytes(raw);
        for (int y = 0; y < h; y++) {
            raw[y * (w + 1)] = (byte) (y % 5);
        }
        Deflater d = new Deflater(1);
        d.setInput(raw);
        d.finish();
        byte[] z = new byte[raw.length + raw.length / 100 + 1000];
        int n = d.deflate(z);
        var o = new ByteArrayOutputStream();
        o.writeBytes(new byte[] {(byte) 137, 80, 78, 71, 13, 10, 26, 10});
        chunk(o, "IHDR", ByteBuffer.allocate(13).putInt(w).putInt(h).put(new byte[] {8, 0, 0, 0, 0}).array(), 13);
        chunk(o, "IDAT", z, n);
        chunk(o, "IEND", new byte[0], 0);
        return o.toByteArray();
    }

    private static void request(int port, String head, byte[] body, String want) throws IOException {
        try (Socket s = new Socket(InetAddress.getLoopbackAddress(), port)) {
            s.getOutputStream().write((head + " HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Length: " + body.length + "\r\n\r\n").getBytes());
            s.getOutputStream().write(body);
            String reply = new String(s.getInputStream().readAllBytes());
            if (!reply.startsWith("HTTP/1.1 " + want)) {
                throw new IllegalStateException(reply.lines().findFirst().orElse("no reply"));
            }
        }
    }

    /** A metadata file like the model's. */
    private static Path models() throws IOException {
        StringBuilder vocab = new StringBuilder("{\"chars\": [");
        for (int i = 0; i < Fake.CLASSES - 1; i++) {
            vocab.append(i == 0 ? "\"" : ", \"").append(new String(Json.escape(i % 9 == 0 ? "\\alpha" : String.valueOf((char) (32 + i))))).append('"');
        }
        Path dir = Files.createTempDirectory("train");
        Files.writeString(dir.resolve("meta.json"), "{\"det_long_side\": 1024, \"vocab\": \"" + new String(Json.escape(vocab.append("]}").toString())) + "\"}");
        return dir;
    }

    public static void main(String[] args) throws Exception {
        Path models = models();
        var vocab = Server.vocab(models);
        new Ort(Server.library(), null, 1).selfTest(new Worker());
        Server s = new Server(new Pipeline(vocab.get(), new Fake()), "127.0.0.1", 0, 1, 4);
        Files.delete(models.resolve("meta.json"));
        Files.delete(models);
        byte[] page = page(1654, 2339);
        request(s.port(), "GET /health", new byte[0], "200");
        for (int i = 0; i < 60; i++) {
            request(s.port(), "POST /ocr", page, "200");
            request(s.port(), "POST /ocr", new byte[100], "400");
        }
        s.stop();
        System.exit(0);
    }
}
