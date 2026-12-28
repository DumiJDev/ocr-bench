package ocr;

import static org.junit.jupiter.api.Assertions.*;

import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestFactory;

/** The fixtures made by tools/golden.py from the reference implementation. */
class CasesTest {
    static final Path DATA = Path.of("../testdata");
    static final ValueLayout.OfFloat F32 = ValueLayout.JAVA_FLOAT.withOrder(ByteOrder.LITTLE_ENDIAN);

    /** One worker for all cases, so stale scratch data would show. */
    final Worker k = new Worker();

    record In(MemorySegment data, int[] shape) {
        int dim(int i) {
            return shape[i];
        }

        float f(long i) {
            return data.getAtIndex(F32, i);
        }

        int u8(long i) {
            return data.get(ValueLayout.JAVA_BYTE, i) & 255;
        }
    }

    @TestFactory
    @SuppressWarnings("unchecked")
    Stream<DynamicTest> cases() throws IOException {
        List<Object> all = (List<Object>) Json.parse(Files.readAllBytes(DATA.resolve("cases.json")));
        assertTrue(all.size() >= 40);
        List<DynamicTest> tests = new ArrayList<>();
        for (int i = 0; i < all.size(); i++) {
            var c = (Map<String, Object>) all.get(i);
            tests.add(DynamicTest.dynamicTest(i + "-" + c.get("op"), () -> run(c)));
        }
        return tests.stream();
    }

    @SuppressWarnings("unchecked")
    void run(Map<String, Object> c) throws IOException {
        List<In> in = files((List<Object>) c.get("in")), out = files((List<Object>) c.get("out"));
        var p = (Map<String, Object>) c.get("params");
        double tol = num(c.get("tol"));
        switch ((String) c.get("op")) {
            case "resize" -> {
                In src = in.get(0), want = out.get(0);
                int nh = want.dim(0), nw = want.dim(1), stride = nw + 3;
                MemorySegment dst = floats((long) nh * stride);
                Resize.run(k, src.data, src.dim(1), src.dim(0), 0, 0, src.dim(1), src.dim(0), 0, nw, nh, (Boolean) p.get("area"), 0f, 1f, dst, 0, stride);
                for (int y = 0; y < nh; y++) {
                    for (int x = 0; x < stride; x++) {
                        float got = dst.getAtIndex(F32, (long) y * stride + x);
                        assertEquals(x < nw ? want.u8((long) y * nw + x) : 0, got, x < nw ? tol : 0, "y=" + y + " x=" + x);
                    }
                }
            }
            case "det_input" -> {
                In src = in.get(0), want = out.get(0);
                k.tensor.ensure(4L << 22).fill((byte) 64); // what the page before left, as floats of 3.0
                Detect.input(k, src.data, src.dim(1), src.dim(0), (int) num(p.get("long")));
                assertEquals(want.dim(0), k.inH);
                assertEquals(want.dim(1), k.inW);
                assertEquals(num(p.get("scale")), k.scale, 1e-9);
                for (long i = 0; i < (long) k.inH * k.inW; i++) {
                    assertEquals(want.f(i), k.tensor.seg.getAtIndex(F32, i), tol, "at " + i);
                }
            }
            case "decode" -> {
                In src = in.get(0), want = out.get(0);
                Detect.decode(k, src.data, src.dim(1), src.dim(2));
                assertEquals(want.dim(0), k.n);
                for (int i = 0; i < k.n * 5; i++) {
                    assertEquals(want.f(i), k.boxes[i], tol, "at " + i);
                }
            }
            case "crop" -> {
                In src = in.get(0), want = out.get(0);
                box(p);
                assertEquals(p.get("dark"), Crop.isDark(k, src.data, src.dim(1), src.dim(0), 0));
                assertEquals(want.dim(1), Crop.width(k, 0));
                MemorySegment dst = floats((long) want.dim(0) * (want.dim(1) + 3));
                int w = want.dim(1), stride = w + 3;
                dst.fill((byte) 64); // what the page before left, as floats of 3.0
                Crop.into(k, src.data, src.dim(1), src.dim(0), 0, dst, 0, stride);
                for (int y = 0; y < want.dim(0); y++) {
                    for (int x = 0; x < stride; x++) {
                        assertEquals(x < w ? want.f((long) y * w + x) : 0f, dst.getAtIndex(F32, (long) y * stride + x), tol, "at " + x + ", " + y);
                    }
                }
            }
            case "ctc" -> {
                In ids = in.get(0), logits = in.get(1);
                Ctc.greedy(k, ids.data, logits.data, 0, ids.dim(0), logits.dim(1));
                assertEquals(num(p.get("conf")), k.conf, tol);
                k.json.reset();
                vocab().write(k.json, k.kept, k.nKept);
                String text = (String) Json.parse(("\"" + new String(k.json.bytes(), StandardCharsets.UTF_8) + "\"").getBytes(StandardCharsets.UTF_8));
                assertEquals(p.get("text"), text);
            }
            case "order" -> {
                In src = in.get(0);
                k.setBoxes(src.dim(0));
                for (int i = 0; i < k.n * 5; i++) {
                    k.boxes[i] = src.f(i);
                }
                Detect.order(k);
                List<Object> want = (List<Object>) p.get("order");
                for (int i = 0; i < k.n; i++) {
                    int from = (int) num(want.get(i));
                    for (int j = 0; j < 5; j++) {
                        assertEquals(src.f(from * 5L + j), k.boxes[i * 5 + j], "place " + i);
                    }
                }
            }
            case "batches" -> {
                int[] w = ((List<Object>) p.get("widths")).stream().mapToInt(v -> (int) num(v)).toArray();
                List<List<Integer>> got = new ArrayList<>();
                Crop.batches(k, w, w.length);
                for (int b = 0, s = 0; b < k.nBatches; s = k.batchEnd[b++]) {
                    List<Integer> one = new ArrayList<>();
                    for (int i = s; i < k.batchEnd[b]; i++) {
                        one.add(k.byWidth[i]);
                    }
                    got.add(one);
                }
                var want = ((List<Object>) p.get("batches")).stream().map(b -> ((List<Object>) b).stream().map(v -> (int) num(v)).toList()).toList();
                assertEquals(want, got);
            }
            default -> fail("unknown op");
        }
    }

    /** Small vocabulary file of the models folder is not in testdata: tests need the real one. */
    static Vocab vocab() throws IOException {
        String dir = System.getenv("MODEL_DIR");
        assertNotNull(dir, "set MODEL_DIR to the models folder");
        return Vocab.load(Path.of(dir, "meta.json"));
    }

    @SuppressWarnings("unchecked")
    void box(Map<String, Object> p) {
        k.setBoxes(1);
        List<Object> b = (List<Object>) p.get("box");
        for (int i = 0; i < 4; i++) {
            k.boxes[i] = (float) num(b.get(i));
        }
    }

    static double num(Object o) {
        return ((Number) o).doubleValue();
    }

    static MemorySegment floats(long n) {
        return Arena.ofAuto().allocate(ValueLayout.JAVA_FLOAT, n);
    }

    @SuppressWarnings("unchecked")
    static List<In> files(List<Object> l) throws IOException {
        List<In> r = new ArrayList<>();
        for (Object o : l) {
            var m = (Map<String, Object>) o;
            byte[] b = Files.readAllBytes(DATA.resolve((String) m.get("file")));
            MemorySegment s = Arena.ofAuto().allocate(b.length, 64);
            MemorySegment.copy(b, 0, s, ValueLayout.JAVA_BYTE, 0, b.length);
            r.add(new In(s, ((List<Object>) m.get("shape")).stream().mapToInt(v -> (int) num(v)).toArray()));
        }
        return r;
    }

    /** Shrinking against the plain definition, at scales and sizes the fixtures do not have. */
    @Test
    void shrinksLikeTheDefinition() {
        var r = new java.util.Random(3);
        int off = 0, all = 0;
        int[][] sizes = {{1, 1, 1, 1}, {9, 7, 9, 7}, {3000, 40, 8, 5}, {1401, 101, 1320, 96}, {640, 30, 1, 1}, {300, 200, 100, 50}, {257, 129, 31, 17}, {17, 400, 16, 96}, {2339, 64, 1024, 28}};
        for (int[] z : sizes) {
            int w = z[0], h = z[1], nw = z[2], nh = z[3];
            byte[] px = new byte[w * h];
            r.nextBytes(px);
            MemorySegment src = floats((w * h + 3) / 4), dst = floats((long) nw * nh);
            MemorySegment.copy(px, 0, src, java.lang.foreign.ValueLayout.JAVA_BYTE, 0, px.length);
            Resize.run(k, src, w, h, 0, 0, w, h, 0, nw, nh, true, 0f, 1f, dst, 0, nw);
            double sx = (double) w / nw, sy = (double) h / nh;
            for (int y = 0; y < nh; y++) {
                for (int x = 0; x < nw; x++) {
                    double sum = 0;
                    for (int v = (int) (y * sy); v < Math.min(h, (y + 1) * sy); v++) {
                        double part = Math.min(v + 1, (y + 1) * sy) - Math.max(v, y * sy);
                        for (int u = (int) (x * sx); u < Math.min(w, (x + 1) * sx); u++) {
                            sum += (px[v * w + u] & 255) * part * (Math.min(u + 1, (x + 1) * sx) - Math.max(u, x * sx));
                        }
                    }
                    double want = sum / sx / sy, got = dst.getAtIndex(F32, (long) y * nw + x);
                    assertEquals(want, got, 0.76, w + "x" + h + " to " + nw + "x" + nh + " y=" + y + " x=" + x); // slivers are left out
                    all++;
                    off += Math.abs(want - got) > 0.501 ? 1 : 0;
                }
            }
        }
        assertTrue(off < all / 200, off + " of " + all + " pixels rounded the other way");
    }

    @Test
    void sumsExponentials() {
        float[] row = new float[1698];
        var r = new java.util.Random(4);
        for (float max : new float[] {12, 0, -3, 31.5f}) {
            double want = 0;
            for (int i = 0; i < row.length; i++) {
                row[i] = i == 77 ? max : max - r.nextFloat() * 40;
                want += Math.exp(row[i] - max);
            }
            assertEquals(1, Kernels.expSum(row, row.length, max) / want, 1e-3);
        }
        java.util.Arrays.fill(row, -1e9f);
        row[3] = 5;
        assertEquals(1, Kernels.expSum(row, row.length, 5), 1e-3);
    }

    /** Vectors that the compiler fails to keep in registers become objects, at every step of a loop. */
    @Test
    void compiledLoopsLeaveNoGarbage() {
        float[] row = new float[1698];
        row[9] = 12;
        var threads = (com.sun.management.ThreadMXBean) java.lang.management.ManagementFactory.getThreadMXBean();
        double sum = 0;
        long least = Long.MAX_VALUE;
        for (long end = System.nanoTime() + 20_000_000_000L; least > 200 && System.nanoTime() < end; ) {
            long before = threads.getCurrentThreadAllocatedBytes();
            for (int i = 0; i < 10; i++) {
                sum += Kernels.expSum(row, row.length, 12);
            }
            least = Math.min(least, threads.getCurrentThreadAllocatedBytes() - before);
        }
        assertTrue(sum > 0 && least <= 200, least + " bytes in 10 calls");
    }
}
