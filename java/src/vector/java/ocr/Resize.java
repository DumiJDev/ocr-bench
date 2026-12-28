package ocr;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Arrays;

/** OpenCV's INTER_AREA and INTER_LINEAR for gray images, straight into a float tensor. */
final class Resize {
    private Resize() {}

    /**
     * Resizes the window (x0, y0, cw, ch) of a W x H image to nw x nh. Outside the image the window
     * holds {@code pad}. Each pixel, rounded to 0..255, is written as base + pixel * mul to
     * dst[off + y * stride + x] (in floats).
     */
    static void run(Worker k, MemorySegment img, int W, int H, int x0, int y0, int cw, int ch, int pad, int nw, int nh, boolean area,
            float base, float mul, MemorySegment dst, long off, int stride) {
        k.src = Worker.fit(k.src, cw);
        k.line = Worker.fit(k.line, nw);
        k.xFrom = Worker.fit(k.xFrom, nw);
        if (area && cw >= nw && ch >= nh) {
            area(k, img, W, H, x0, y0, cw, ch, pad, nw, nh, base, mul, dst, off, stride);
        } else {
            linear(k, img, W, H, x0, y0, cw, ch, pad, nw, nh, area, base, mul, dst, off, stride);
        }
    }

    private static void load(byte[] row, MemorySegment img, int W, int H, int x0, int y, int cw, int pad) {
        if (y < 0 || y >= H) {
            Arrays.fill(row, 0, cw, (byte) pad);
            return;
        }
        int a = Math.clamp(-(long) x0, 0, cw), b = Math.clamp((long) W - x0, a, cw);
        Arrays.fill(row, 0, a, (byte) pad);
        MemorySegment.copy(img, ValueLayout.JAVA_BYTE, (long) y * W + x0 + a, row, a, b - a);
        Arrays.fill(row, b, cw, (byte) pad);
    }

    /** Rows first (whole source rows added with one weight), then columns once per output row. */
    private static void area(Worker k, MemorySegment img, int W, int H, int x0, int y0, int cw, int ch, int pad, int nw, int nh,
            float base, float mul, MemorySegment dst, long off, int stride) {
        double sx = (double) cw / nw, sy = (double) ch / nh;
        // Under one output pixel lie part of a source pixel, whole ones, and part of one. Four taps cover
        // that up to a scale of 3; larger scales take turns of four.
        int taps = ((int) Math.ceil(sx) + 1 + 3) / 4 * 4;
        k.rowSum = Worker.fit(k.rowSum, cw + taps);
        float[] weights = k.weights = Worker.fit(k.weights, nw * taps);
        int[] at = k.xFrom;
        for (int d = 0; d < nw; d++) {
            double f1 = d * sx, f2 = f1 + sx, cell = Math.min(sx, cw - f1);
            int s2 = Math.min((int) Math.floor(f2), cw - 1), s1 = Math.min((int) Math.ceil(f1), s2);
            boolean first = s1 - f1 > 1e-3, last = f2 - s2 > 1e-3;
            int from = at[d] = first ? s1 - 1 : s1;
            for (int t = 0; t < taps; t++) {
                int s = from + t;
                weights[(t & ~3) * nw + 4 * d + (t & 3)] = s < s1 ? (float) ((s1 - f1) / cell) : s < s2 ? (float) (1 / cell)
                    : s == s2 && last ? (float) (Math.min(Math.min(f2 - s2, 1), cell) / cell) : 0f;
            }
        }
        // For exact halves OpenCV rounds ties up, not to even; sums of four pixels end in .0, .25, .5 or .75.
        float bias = cw == 2 * nw && ch == 2 * nh ? 0.125f : 0;
        byte[] row = k.src;
        float[] acc = k.rowSum, line = k.line;
        Arrays.fill(acc, cw, cw + taps, 0f);
        int loaded = -1;
        for (int d = 0; d < nh; d++) {
            double f1 = d * sy, f2 = f1 + sy, cell = Math.min(sy, ch - f1);
            int s2 = Math.min((int) Math.floor(f2), ch - 1), s1 = Math.min((int) Math.ceil(f1), s2);
            boolean first = true;
            for (int s = s1 - f1 > 1e-3 ? s1 - 1 : s1; s <= s2; s++) {
                double part = s < s1 ? s1 - f1 : s < s2 ? 1 : f2 - s2 > 1e-3 ? Math.min(Math.min(f2 - s2, 1), cell) : 0;
                if (part == 0) {
                    continue;
                }
                if (loaded != s) {
                    load(row, img, W, H, x0, y0 + s, cw, pad);
                    loaded = s;
                }
                Kernels.add(acc, row, cw, (float) (part / cell), first);
                first = false;
            }
            for (int t = 0; t < taps; t += 4) {
                Kernels.taps(acc, at, weights, t, line, nw);
            }
            Kernels.round(line, nw, bias, base, mul);
            MemorySegment.copy(line, 0, dst, ValueLayout.JAVA_FLOAT, (off + (long) d * stride) * 4, nw);
        }
    }

    /** OpenCV's 8-bit linear rule, in the same 11-bit fixed point, so that the pixels are the same ones. */
    private static void linear(Worker k, MemorySegment img, int W, int H, int x0, int y0, int cw, int ch, int pad, int nw, int nh, boolean area,
            float base, float mul, MemorySegment dst, long off, int stride) {
        k.ints(nw);
        int[] at = k.xFrom, frac = k.xFrac, r0 = k.sum0, r1 = k.sum1;
        // From output pixel "inner" on, the right neighbour would be outside.
        int inner = nw;
        for (int d = 0; d < nw; d++) {
            long p = place(d, nw, cw, area);
            at[d] = (int) (p >> 32);
            frac[d] = (int) p;
            if (at[d] < 0) {
                at[d] = frac[d] = 0;
            }
            if (at[d] >= cw - 1) {
                at[d] = cw - 1;
                inner = Math.min(inner, d);
            }
        }
        int have0 = -1, have1 = -1;
        for (int d = 0; d < nh; d++) {
            long p = place(d, nh, ch, area);
            int s = (int) (p >> 32), f = (int) p, s0 = Math.clamp(s, 0, ch - 1), s1 = Math.clamp(s + 1, 0, ch - 1);
            if (have1 == s0 && have0 != s0) {
                int[] t = r0;
                r0 = r1;
                r1 = t;
                have0 = s0;
                have1 = -1;
            }
            if (have0 != s0) {
                load(k.src, img, W, H, x0, y0 + s0, cw, pad);
                columns(k.src, at, frac, inner, nw, r0);
                have0 = s0;
            }
            if (have1 != s1) {
                load(k.src, img, W, H, x0, y0 + s1, cw, pad);
                columns(k.src, at, frac, inner, nw, r1);
                have1 = s1;
            }
            Kernels.blend(r0, r1, f, base, mul, k.line, nw);
            MemorySegment.copy(k.line, 0, dst, ValueLayout.JAVA_FLOAT, (off + (long) d * stride) * 4, nw);
        }
    }

    /** Source position of output pixel d, and the 11-bit weight of the pixel after it in the low half. */
    private static long place(int d, int out, int in, boolean area) {
        double inverse = (double) out / in, scale = 1 / inverse;
        float f;
        int s;
        if (area) { // OpenCV's rule when INTER_AREA has to enlarge an axis
            s = (int) Math.floor(d * scale);
            f = (float) ((d + 1) - (s + 1) * inverse);
            f = f <= 0 ? 0 : f - (float) Math.floor(f);
        } else {
            f = (float) ((d + 0.5) * scale - 0.5);
            s = (int) Math.floor(f);
            f -= s;
        }
        return (long) s << 32 | (int) Math.rint(f * 2048);
    }

    private static void columns(byte[] row, int[] at, int[] frac, int inner, int nw, int[] out) {
        for (int x = 0; x < inner; x++) {
            int s = at[x], a = row[s] & 255, b = row[s + 1] & 255;
            out[x] = (a << 11) + (b - a) * frac[x];
        }
        for (int x = inner; x < nw; x++) {
            out[x] = (row[at[x]] & 255) << 11;
        }
    }
}
