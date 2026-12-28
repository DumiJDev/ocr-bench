package ocr;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

/** Times this language's own work, stage by stage, without the models. Best of many, in ms per page. See tools/own.sh. */
final class OwnBench {
    interface Stage {
        void run() throws Exception;
    }

    static double best(Stage s) throws Exception {
        long best = Long.MAX_VALUE, end = System.nanoTime() + 1_500_000_000L;
        for (int i = 0; i < 10 || System.nanoTime() < end; i++) {
            long t = System.nanoTime();
            s.run();
            best = Math.min(best, System.nanoTime() - t);
        }
        return best / 1e6;
    }

    @SuppressWarnings("unchecked")
    public static void main(String[] a) throws Exception {
        var golden = (Map<String, Map<String, List<Map<String, List<Double>>>>>) Json.parse(Files.readAllBytes(Path.of("../corpus/golden.json")));
        for (String name : new String[] {"006-dense.png", "007-dense.png"}) {
            byte[] png = Files.readAllBytes(Path.of("../corpus", name));
            MemorySegment body = new Buf().ensure(png.length);
            MemorySegment.copy(png, 0, body, ValueLayout.JAVA_BYTE, 0, png.length);
            Worker k = new Worker();
            Png.decode(k, body, png.length);
            var lines = golden.get(name).get("lines");
            k.setBoxes(lines.size());
            int max = 0;
            for (int i = 0; i < k.n; i++) {
                for (int j = 0; j < 4; j++) {
                    k.boxes[i * 5 + j] = lines.get(i).get("box").get(j).floatValue();
                }
                max = Math.max(max, Crop.width(k, i));
            }
            int w = max, steps = 60 * k.n, classes = 1698;
            MemorySegment crop = new Buf().ensure(4L * Crop.HEIGHT * w), ids = new Buf().ensure(8L * steps), logits = new Buf().ensure(4L * steps * classes);
            fill(ids, logits, steps, classes);
            System.out.printf("%s  decode %6.2f  input %6.2f  crops %6.2f  ctc %6.2f%n", name, best(() -> {
                    // decode overwrites its input, so each run gets a fresh copy, as each request does
                    MemorySegment.copy(png, 0, body, ValueLayout.JAVA_BYTE, 0, png.length);
                    Png.decode(k, body, png.length);
                }),
                best(() -> Detect.input(k, k.gray.seg, k.w, k.h, 1024)), best(() -> {
                    for (int i = 0; i < k.n; i++) {
                        Crop.into(k, k.gray.seg, k.w, k.h, i, crop, 0, w);
                    }
                }), best(() -> Ctc.greedy(k, ids, logits, 0, steps, classes)));
        }
    }

    /** Like the recognizer's: one class at 12, the others spread over -8..4. */
    static void fill(MemorySegment ids, MemorySegment logits, int steps, int classes) {
        int seed = 1;
        for (int t = 0; t < steps; t++) {
            int id = 1 + t % (classes - 1);
            ids.setAtIndex(ValueLayout.JAVA_LONG, t, id);
            for (int c = 0; c < classes; c++) {
                seed = seed * 1664525 + 1013904223;
                logits.setAtIndex(ValueLayout.JAVA_FLOAT, (long) t * classes + c, c == id ? 12f : (seed >>> 20) / 4096f * 12 - 8);
            }
        }
    }
}
