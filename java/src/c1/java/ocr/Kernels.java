package ocr;

import java.lang.invoke.MethodHandles;
import java.lang.invoke.VarHandle;
import java.nio.ByteOrder;

/**
 * The inner loops that take most of this service's own time, written for a compiler that does not
 * vectorise (C1): eight pixels travel in a long, and sums replace weights where they can.
 */
final class Kernels {
    static final VarHandle LONG = MethodHandles.byteArrayViewVarHandle(long[].class, ByteOrder.LITTLE_ENDIAN);
    /** Weights are fractions of this. A pixel times ONE still fits half a long. */
    static final int BITS = 24, ONE = 1 << BITS;
    private static final long HALVES = 0x000000FF000000FFL, LOW = 0xFFFFFFFFL;
    /** What is as close to a half as a float could not tell apart goes to the even neighbour, as in OpenCV. */
    private static final long NEAR = 1L << 2 * BITS - 17, HALF = (1L << 2 * BITS - 1) + NEAR, FRACTION = (1L << 2 * BITS) - 1;
    /** exp(-i / STEPS) */
    private static final int STEPS = 256, END = 18 * STEPS;
    private static final float[] EXP = new float[END + 1];

    static {
        for (int i = 0; i < END; i++) {
            EXP[i] = (float) Math.exp(-i / (double) STEPS);
        }
    }

    private Kernels() {}

    /** acc += row * weight, or = when first. Pixels x and x + 4 share a long: j, j+1, j+2, j+3 for each eight. */
    static void add(long[] acc, byte[] row, int n, int weight, boolean first) {
        long w = weight;
        if (first) {
            for (int x = 0, j = 0; x < n; x += 8, j += 4) {
                long v = (long) LONG.get(row, x);
                acc[j] = (v & HALVES) * w;
                acc[j + 1] = (v >>> 8 & HALVES) * w;
                acc[j + 2] = (v >>> 16 & HALVES) * w;
                acc[j + 3] = (v >>> 24 & HALVES) * w;
            }
            return;
        }
        for (int x = 0, j = 0; x < n; x += 8, j += 4) {
            long v = (long) LONG.get(row, x);
            acc[j] += (v & HALVES) * w;
            acc[j + 1] += (v >>> 8 & HALVES) * w;
            acc[j + 2] += (v >>> 16 & HALVES) * w;
            acc[j + 3] += (v >>> 24 & HALVES) * w;
        }
    }

    /** The last row of a mean: adds it like add, and leaves the sum of the first x pixels in sums[x]. */
    static void addAndSum(long[] acc, byte[] row, int n, int weight, long[] sums) {
        long w = weight, s = 0;
        int x = 0;
        for (int j = 0; x < n; x += 8, j += 4) {
            long v = (long) LONG.get(row, x);
            long a = acc[j] + (v & HALVES) * w, b = acc[j + 1] + (v >>> 8 & HALVES) * w;
            long c = acc[j + 2] + (v >>> 16 & HALVES) * w, d = acc[j + 3] + (v >>> 24 & HALVES) * w;
            sums[x] = s;
            sums[x + 1] = s += a & LOW;
            sums[x + 2] = s += b & LOW;
            sums[x + 3] = s += c & LOW;
            sums[x + 4] = s += d & LOW;
            sums[x + 5] = s += a >>> 32;
            sums[x + 6] = s += b >>> 32;
            sums[x + 7] = s += c >>> 32;
            s += d >>> 32;
        }
        sums[x] = s;
    }

    /**
     * out[x] = shade[the mean of the pixels between places x and x + 1], where place x is at[x] pixels
     * and frac[x] / ONE of the next. One place ends a mean and starts the next one, so each is read once.
     */
    static void means(long[] sums, int[] at, int[] frac, int one, float[] shade, float[] out, int n) {
        long s = sums[at[0]], left = (s << BITS) + (sums[at[0] + 1] - s) * frac[0];
        for (int x = 0; x < n; ) {
            int i = at[x + 1];
            s = sums[i];
            // Past 64 bits, but the difference of two places is not.
            long right = (s << BITS) + (sums[i + 1] - s) * frac[x + 1];
            long v = (right - left >>> BITS) * one + HALF;
            int p = (int) (v >>> 2 * BITS);
            if ((v & FRACTION) < 2 * NEAR) {
                p &= ~1;
            }
            out[x++] = shade[p];
            left = right;
        }
    }

    /** One mean, from the weights of the pixels before from, from .. to, and after it. */
    static float mean(long[] sums, int from, int to, int before, int whole, int after, boolean halfUp, float[] shade) {
        long v = (from > 0 ? (sums[from] - sums[from - 1]) * before : 0) + (sums[to] - sums[from]) * whole + (sums[to + 1] - sums[to]) * after + HALF;
        int p = (int) (v >>> 2 * BITS);
        return shade[(v & FRACTION) < 2 * NEAR && !halfUp ? p & ~1 : p];
    }

    /** out[x] = shade[the pixel between a[x] and b[x], sums with 11 bits of weight, at f / 2048]: OpenCV's order of shifts. */
    static void blend(int[] a, int[] b, int f, float[] shade, float[] out, int n) {
        int g = 2048 - f;
        if (f == 0) {
            for (int x = 0; x < n; x++) {
                out[x] = shade[((a[x] >> 4) * 2048 >> 16) + 2 >> 2];
            }
            return;
        }
        for (int x = 0; x < n; x++) {
            out[x] = shade[((a[x] >> 4) * g >> 16) + ((b[x] >> 4) * f >> 16) + 2 >> 2];
        }
    }

    /** The sum of exp(row[i] - max) for a row whose largest value is max; relative error under 1e-3. */
    static double expSum(float[] row, int n, float max) {
        float top = max * STEPS + 0.5f;
        float sum = 0;
        for (int i = 0; i < n; i++) {
            int d = (int) (top - row[i] * STEPS);
            sum += EXP[d < END ? d : END]; // no branch: which classes are near the best is anyone's guess
        }
        return sum;
    }

    /** row[x] += prev[x] for x in 1..n; both have eight spare bytes. */
    static void addBytes(byte[] row, byte[] prev, int n) {
        final long low = 0x7F7F7F7F7F7F7F7FL;
        for (int x = 1; x <= n; x += 8) {
            long a = (long) LONG.get(row, x), b = (long) LONG.get(prev, x);
            LONG.set(row, x, (a & low) + (b & low) ^ (a ^ b) & ~low);
        }
    }
}
