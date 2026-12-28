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
        float[] shade = k.shade(base, mul);
        k.src = Worker.fit(k.src, cw + 8);
        k.line = Worker.fit(k.line, nw);
        k.xFrom = Worker.fit(k.xFrom, nw + 1);
        if (area && cw >= nw && ch >= nh) {
            area(k, img, W, H, x0, y0, cw, ch, pad, nw, nh, shade, dst, off, stride);
        } else {
            linear(k, img, W, H, x0, y0, cw, ch, pad, nw, nh, area, shade, dst, off, stride);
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
            float[] shade, MemorySegment dst, long off, int stride) {
        double sx = (double) cw / nw, sy = (double) ch / nh;
        k.areas(cw, nw);
        // Under one output pixel lie part of a source pixel, whole ones, and part of one. Casts, not
        // Math.floor and the like: C1 has no instruction for those.
        int[] at = k.xFrom, frac = k.xFrac, odd = k.odd;
        // Exact halves are common only when the scales are simple fractions; elsewhere they are noise in OpenCV too.
        // And past a scale of 256 a mean's sum does not fit a long.
        boolean halfUp = cw == 2 * nw && ch == 2 * nh, slow = sx > 200 || (long) (cw / gcd(cw, nw)) * (ch / gcd(ch, nh)) <= 4096;
        int odds = 0;
        for (int d = 0; d <= nw; d++) {
            double f = Math.min(d * sx, cw);
            int s = at[d] = (int) f;
            double part = f - s;
            frac[d] = (int) (part * Kernels.ONE + 0.5);
            // OpenCV leaves out slivers on one side of a place only, so the pixels there go one by one.
            if (part > 0 && (part <= 1e-3 || part >= 1 - 1e-3)) {
                odd[odds++] = d - 1;
                odd[odds++] = d;
            }
        }
        if (slow) {
            for (odds = 0; odds < nw; odds++) {
                odd[odds] = odds;
            }
        }
        int share = (int) (Kernels.ONE / sx + 0.5);
        byte[] row = k.src;
        int loaded = -1;
        for (int d = 0; d < nh; d++) {
            double f1 = d * sy, f2 = f1 + sy, one = Kernels.ONE / Math.min(sy, ch - f1);
            int s2 = Math.min((int) f2, ch - 1), s1 = Math.min(up(f1), s2);
            int lastPart = part(f2 - s2, one), last = lastPart > 0 || s2 == s1 ? s2 : s2 - 1;
            boolean first = true;
            for (int s = s1 > 0 && part(s1 - f1, one) > 0 ? s1 - 1 : s1; s <= last; s++) {
                int weight = s < s1 ? part(s1 - f1, one) : s < s2 ? part(1, one) : lastPart;
                if (loaded != s) {
                    load(row, img, W, H, x0, y0 + s, cw, pad);
                    loaded = s;
                }
                if (first) {
                    Kernels.add(k.acc, row, cw, s == last ? 0 : weight, true);
                    first = false;
                    if (s < last) {
                        continue;
                    }
                }
                if (s < last) {
                    Kernels.add(k.acc, row, cw, weight, false);
                } else {
                    Kernels.addAndSum(k.acc, row, cw, weight, k.sums);
                }
            }
            if (!slow) {
                Kernels.means(k.sums, at, frac, share, shade, k.line, nw);
            }
            for (int i = 0; i < odds; i++) {
                int x = odd[i];
                if (x >= 0 && x < nw) {
                    k.line[x] = mean(k.sums, x, sx, cw, halfUp, shade);
                }
            }
            MemorySegment.copy(k.line, 0, dst, ValueLayout.JAVA_FLOAT, (off + (long) d * stride) * 4, nw);
        }
    }

    private static float mean(long[] sums, int x, double sx, int cw, boolean halfUp, float[] shade) {
        double f1 = x * sx, f2 = f1 + sx, one = Kernels.ONE / Math.min(sx, cw - f1);
        int s2 = Math.min((int) f2, cw - 1), s1 = Math.min(up(f1), s2);
        return Kernels.mean(sums, s1, s2, part(s1 - f1, one), part(1, one), part(f2 - s2, one), halfUp, shade);
    }

    private static int gcd(int a, int b) {
        return b == 0 ? a : gcd(b, a % b);
    }

    /** Math.ceil for what is not negative */
    private static int up(double f) {
        int i = (int) f;
        return i < f ? i + 1 : i;
    }

    /** The weight of this much of a source pixel; OpenCV leaves out slivers. */
    private static int part(double length, double one) {
        return length > 1e-3 ? (int) (Math.min(length, 1) * one + 0.5) : 0;
    }

    /** OpenCV's 8-bit linear rule, in the same 11-bit fixed point, so that the pixels are the same ones. */
    private static void linear(Worker k, MemorySegment img, int W, int H, int x0, int y0, int cw, int ch, int pad, int nw, int nh, boolean area,
            float[] shade, MemorySegment dst, long off, int stride) {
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
            Kernels.blend(r0, r1, f, shade, k.line, nw);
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
