package ocr;

import java.lang.foreign.MemorySegment;
import java.util.Arrays;
import java.util.zip.CRC32;

/** Everything one worker thread reuses from page to page. */
final class Worker {
    // page
    final Buf gray = new Buf();
    int w, h;
    final Inflate inflate = new Inflate();
    final CRC32 crc = new CRC32();
    byte[] row = {}, prev = {};

    // resize
    byte[] src = {};
    float[] line = {};
    float[] rowSum = {}, weights = {}; // vector
    long[] acc = {}, sums = {}; // c1
    int[] odd = {};
    float[] shade = {};
    int[] xFrom = {}, xFrac = {}, sum0 = {}, sum1 = {};

    // model inputs and outputs (the segments belong to ONNX Runtime until release)
    final Buf tensor = new Buf(), widths = new Buf(), pointers = new Buf();
    int inH, inW;
    double scale;
    MemorySegment det = MemorySegment.NULL, ids = MemorySegment.NULL, lengths = MemorySegment.NULL, logits = MemorySegment.NULL;
    int detH, detW, steps, classes;

    // boxes: x0, y0, x1, y1, score
    float[] boxes = {}, sorted = {};
    int n;
    float[] heights = {};
    int[] order = {};

    // connected components: one entry per horizontal run
    int[] from = {}, to = {}, parent = {}, area = {}, left = {}, right = {};
    double[] top = {}, bottom = {}, prob = {};
    float[] logit = {}, up = {}, down = {};

    // lines
    final int[] hist = new int[4 * 256];
    int[] cropW = {}, byWidth = {}, batchEnd = {};
    long[] keys = {};
    int nBatches;
    int[] kept = {};
    int nKept;
    double conf;
    int[] lineIds = {}, lineAt = {}, lineLen = {};
    double[] lineConf = {};
    float[] logitRow = {};
    long[] idRow = {};
    final Json.Out json = new Json.Out();

    void setBoxes(int count) {
        n = count;
        boxes = keep(boxes, count * 5);
    }

    /** base + pixel * mul for every pixel value */
    float[] shade(float base, float mul) {
        if (shade.length == 0 || shade[0] != base || shade[1] != base + mul) {
            shade = new float[256];
            for (int v = 0; v < 256; v++) {
                shade[v] = base + v * mul;
            }
        }
        return shade;
    }

    /** Room for an area resize from cw to n columns; the loops work on eight pixels at a time. */
    void areas(int cw, int n) {
        acc = fit(acc, cw / 2 + 4);
        sums = fit(sums, cw + 10);
        xFrac = fit(xFrac, n + 1);
        odd = fit(odd, 2 * n + 2);
    }

    /** Room for a linear resize to n columns. */
    void ints(int n) {
        xFrac = fit(xFrac, n);
        sum0 = fit(sum0, n);
        sum1 = fit(sum1, n);
    }

    static long[] fit(long[] a, int len) {
        return a.length >= len ? a : new long[len];
    }

    static byte[] fit(byte[] a, int len) {
        return a.length >= len ? a : new byte[len];
    }

    static float[] fit(float[] a, int len) {
        return a.length >= len ? a : new float[len];
    }

    static int[] fit(int[] a, int len) {
        return a.length >= len ? a : new int[len];
    }

    static int[] keep(int[] a, int len) {
        return a.length >= len ? a : Arrays.copyOf(a, Math.max(len, a.length * 2));
    }

    static float[] keep(float[] a, int len) {
        return a.length >= len ? a : Arrays.copyOf(a, Math.max(len, a.length * 2));
    }

    static double[] keep(double[] a, int len) {
        return a.length >= len ? a : Arrays.copyOf(a, Math.max(len, a.length * 2));
    }
}
