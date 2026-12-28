package ocr;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

/** One page: PNG bytes in, the JSON response out. */
final class Pipeline {
    private static final double MIN_HEIGHT = 9.0, TARGET_HEIGHT = 12.0;
    private static final int MAX_SIDE = 2048, MIN_LINES = 8;

    private final Vocab vocab;
    private final Infer infer;

    Pipeline(Vocab vocab, Infer infer) {
        this.vocab = vocab;
        this.infer = infer;
    }

    byte[] run(Worker k, MemorySegment body, long len) throws BadImage {
        long start = System.nanoTime();
        Png.decode(k, body, len);
        long decoded = System.nanoTime(), pre = 0, inference = 0;
        MemorySegment gray = k.gray.seg;
        int side = vocab.longSide;
        while (true) {
            long t = System.nanoTime();
            Detect.input(k, gray, k.w, k.h, side);
            long t1 = System.nanoTime();
            infer.det(k, k.inH, k.inW);
            pre += t1 - t;
            inference += System.nanoTime() - t1;
            Detect.decode(k, k.det, k.detH, k.detW);
            infer.release(k);
            int finer = side == vocab.longSide ? finerSide(k, side) : 0;
            if (finer <= side) {
                break;
            }
            side = finer;
        }
        Detect.toPage(k, k.w, k.h);
        Detect.order(k);

        int n = k.n, ids = 0;
        k.cropW = Worker.fit(k.cropW, n);
        k.lineAt = Worker.fit(k.lineAt, n);
        k.lineLen = Worker.fit(k.lineLen, n);
        k.lineConf = k.lineConf.length >= n ? k.lineConf : new double[n];
        for (int i = 0; i < n; i++) {
            k.cropW[i] = Crop.width(k, i);
        }
        Crop.batches(k, k.cropW, n);
        for (int b = 0, s = 0; b < k.nBatches; s = k.batchEnd[b++]) {
            long t = System.nanoTime();
            int size = k.batchEnd[b] - s, widest = Math.max(k.cropW[k.byWidth[s + size - 1]], Crop.MIN_BATCH_WIDTH);
            int w = (widest + Crop.WIDTH_MULTIPLE - 1) / Crop.WIDTH_MULTIPLE * Crop.WIDTH_MULTIPLE;
            long plane = (long) Crop.HEIGHT * w, bytes = 4 * plane * size;
            MemorySegment x = k.tensor.ensure(bytes), widths = k.widths.ensure(8L * size);
            for (int i = 0; i < size; i++) {
                int line = k.byWidth[s + i];
                Crop.into(k, gray, k.w, k.h, line, x, plane * i, w);
                widths.setAtIndex(ValueLayout.JAVA_LONG, i, k.cropW[line]);
            }
            long t1 = System.nanoTime();
            infer.rec(k, size, w);
            pre += t1 - t;
            inference += System.nanoTime() - t1;
            for (int i = 0; i < size; i++) {
                int line = k.byWidth[s + i];
                Ctc.greedy(k, k.ids, k.logits, (long) i * k.steps, (int) k.lengths.getAtIndex(ValueLayout.JAVA_LONG, i), k.classes);
                int kept = k.nKept;
                k.lineIds = Worker.keep(k.lineIds, ids + kept);
                System.arraycopy(k.kept, 0, k.lineIds, ids, kept);
                k.lineAt[line] = ids;
                k.lineLen[line] = kept;
                k.lineConf[line] = k.conf;
                ids += kept;
            }
            infer.release(k);
        }
        return write(k, start, decoded - start, pre, inference);
    }

    /** The side for a second pass when the page's lines are too small for the first, else 0. */
    private static int finerSide(Worker k, int side) {
        if (k.n < MIN_LINES) {
            return 0;
        }
        double height = Detect.medianHeight(k);
        return height < MIN_HEIGHT ? (int) Math.min(MAX_SIDE, side * TARGET_HEIGHT / Math.max(height, 1)) / 32 * 32 : 0;
    }

    private byte[] write(Worker k, long start, long decode, long pre, long inference) {
        Json.Out o = k.json.reset().ascii("{\"lines\":[");
        for (int i = 0; i < k.n; i++) {
            o.ascii(i == 0 ? "{\"text\":\"" : ",{\"text\":\"");
            vocab.write(o, k.lineIds, k.lineAt[i], k.lineLen[i]);
            o.ascii("\",\"box\":[");
            for (int j = 0; j < 4; j++) {
                o.fixed(k.boxes[i * 5 + j], 3).ascii(j < 3 ? "," : "],\"score\":");
            }
            o.fixed(k.lineConf[i], 5).ascii("}");
        }
        long total = System.nanoTime() - start;
        return o.ascii("],\"timing\":{\"decode_us\":").integer(decode / 1000)
            .ascii(",\"pre_us\":").integer(pre / 1000)
            .ascii(",\"infer_us\":").integer(inference / 1000)
            .ascii(",\"post_us\":").integer((total - decode - pre - inference) / 1000)
            .ascii(",\"total_us\":").integer(total / 1000).ascii("}}").bytes();
    }
}
