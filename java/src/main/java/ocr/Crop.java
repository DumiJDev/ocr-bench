package ocr;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Arrays;

/** Recognizer inputs: each line with the page above and below it, 96 pixels high. */
final class Crop {
    static final int HEIGHT = 96, WIDTH_MULTIPLE = 8, MAX_WIDTH = 4096, MIN_BATCH_WIDTH = 32;
    private static final double PAD_X = 0.3, PAD_Y = (3 * (1 + 2 * 0.2) - 1) / 2;
    private static final int MAX_BATCH = 64, MIN_WIDTH = 64, MAX_AREA = 4096;

    // MAX_AREA: larger batches are slower on a CPU and hold more memory.
    private Crop() {}

    private static int x0(float[] b, int i, double h) {
        return (int) Math.floor(b[i] - PAD_X * h);
    }

    private static int y0(float[] b, int i, double h) {
        return (int) Math.floor(b[i + 1] - PAD_Y * h);
    }

    private static int cropW(float[] b, int i, double h) {
        return Math.max(1, (int) Math.ceil(b[i + 2] + PAD_X * h) - x0(b, i, h));
    }

    private static int cropH(float[] b, int i, double h) {
        return Math.max(1, (int) Math.ceil(b[i + 3] + PAD_Y * h) - y0(b, i, h));
    }

    private static double height(float[] b, int i) {
        return Math.max(1.0, (double) b[i + 3] - b[i + 1]);
    }

    /** Width of line {@code line} at the recognizer's scale. */
    static int width(Worker k, int line) {
        int i = line * 5;
        double h = height(k.boxes, i);
        return Math.max(WIDTH_MULTIPLE, Math.min(MAX_WIDTH, (int) Math.rint((double) cropW(k.boxes, i, h) * HEIGHT / cropH(k.boxes, i, h))));
    }

    /** Writes the ink map of one line at dst[off] (in floats), rows {@code stride} apart. */
    static void into(Worker k, MemorySegment gray, int w, int h, int line, MemorySegment dst, long off, int stride) {
        int i = line * 5;
        float[] b = k.boxes;
        double lh = height(b, i);
        boolean dark = isDark(k, gray, w, h, line);
        int ch = cropH(b, i, lh), nw = width(k, line);
        Resize.run(k, gray, w, h, x0(b, i, lh), y0(b, i, lh), cropW(b, i, lh), ch, dark ? 0 : 255, nw, HEIGHT, ch > HEIGHT,
            dark ? 0f : 1f, dark ? 1 / 255f : -1 / 255f, dst, off, stride);
        Detect.blank(dst, off, nw, HEIGHT, stride);
    }

    /** Light text on a dark ground: the bright tail of the box's histogram is the longer one. */
    static boolean isDark(Worker k, MemorySegment gray, int w, int h, int line) {
        float[] b = k.boxes;
        int i = line * 5, x0 = Math.max(0, (int) b[i]), x1 = Math.min(w, (int) b[i + 2] + 1);
        int y0 = Math.max(0, (int) b[i + 1]), y1 = Math.min(h, (int) b[i + 3] + 1);
        if (x1 <= x0 || y1 <= y0) {
            return false;
        }
        int[] hist = k.hist;
        Arrays.fill(hist, 0);
        int cw = x1 - x0;
        byte[] row = k.src = Worker.fit(k.src, cw);
        for (int y = y0; y < y1; y++) {
            MemorySegment.copy(gray, ValueLayout.JAVA_BYTE, (long) y * w + x0, row, 0, cw);
            // Four tables: on plain paper one counter would wait for itself at every pixel.
            int x = 0;
            for (; x < (cw & -4); x += 4) {
                hist[row[x] & 255]++;
                hist[256 + (row[x + 1] & 255)]++;
                hist[512 + (row[x + 2] & 255)]++;
                hist[768 + (row[x + 3] & 255)]++;
            }
            for (; x < cw; x++) {
                hist[row[x] & 255]++;
            }
        }
        for (int v = 0; v < 256; v++) {
            hist[v] += hist[256 + v] + hist[512 + v] + hist[768 + v];
        }
        int n = cw * (y1 - y0);
        double lo = percentile(hist, n, 0.02), mid = percentile(hist, n, 0.5), hi = percentile(hist, n, 0.98);
        return hi - mid > 2 * (mid - lo) + 8;
    }

    private static double percentile(int[] hist, int n, double q) {
        double x = q * (n - 1);
        int i = (int) Math.floor(x);
        int lo = value(hist, i), hi = value(hist, Math.min(i + 1, n - 1));
        return lo + (hi - lo) * (x - i);
    }

    /** The i-th smallest pixel. */
    private static int value(int[] hist, int i) {
        int v = 0;
        for (int seen = hist[0]; seen <= i; seen += hist[v]) {
            v++;
        }
        return v;
    }

    /** Groups lines of similar width: k.byWidth holds line numbers, batch b ends at k.batchEnd[b]. */
    static void batches(Worker k, int[] widths, int n) {
        k.keys = k.keys.length >= n ? k.keys : new long[n];
        k.byWidth = Worker.fit(k.byWidth, n);
        k.batchEnd = Worker.fit(k.batchEnd, n);
        for (int i = 0; i < n; i++) {
            k.keys[i] = (long) widths[i] << 32 | i;
        }
        Arrays.sort(k.keys, 0, n);
        k.nBatches = 0;
        int size = 0, first = 0;
        for (int i = 0; i < n; i++) {
            int line = (int) k.keys[i], w = Math.max(widths[line], MIN_WIDTH);
            if (size > 0 && (size >= MAX_BATCH || w > 1.3 * first || (size + 1) * w > MAX_AREA)) {
                k.batchEnd[k.nBatches++] = i;
                size = 0;
            }
            if (size++ == 0) {
                first = w;
            }
            k.byWidth[i] = line;
        }
        if (size > 0) {
            k.batchEnd[k.nBatches++] = n;
        }
    }
}
