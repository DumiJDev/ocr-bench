package ocr;

import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/** The inner loops that take most of this service's own time, eight floats at a time. */
final class Kernels {
    private static final VectorSpecies<Float> F = FloatVector.SPECIES_256, Q = FloatVector.SPECIES_128;
    private static final VectorSpecies<Integer> I = IntVector.SPECIES_256;
    private static final VectorSpecies<Byte> B = ByteVector.SPECIES_64;
    private static final int L = 8;
    /** Adding this rounds a small float to an integer (ties to even), left in the low bits. */
    private static final float MAGIC = 0x1.8p23f;

    private Kernels() {}

    /** acc[x] += row[x] * weight, or = when first. */
    static void add(float[] acc, byte[] row, int n, float weight, boolean first) {
        int x = 0;
        for (int end = B.loopBound(n); x < end; x += L) {
            FloatVector p = (FloatVector) ByteVector.fromArray(B, row, x).convertShape(VectorOperators.ZERO_EXTEND_B2I, I, 0).convert(VectorOperators.I2F, 0);
            (first ? p.mul(weight) : p.lanewise(VectorOperators.FMA, weight, FloatVector.fromArray(F, acc, x))).intoArray(acc, x);
        }
        for (; x < n; x++) {
            acc[x] = (first ? 0 : acc[x]) + (row[x] & 255) * weight;
        }
    }

    /** out[x] = base + round(line[x] + bias) * mul, ties to even */
    static void round(float[] line, int n, float bias, float base, float mul) {
        int x = 0;
        for (int end = F.loopBound(n); x < end; x += L) {
            FloatVector.fromArray(F, line, x).add(bias).add(MAGIC).sub(MAGIC).mul(mul).add(base).intoArray(line, x);
        }
        for (; x < n; x++) {
            line[x] = base + (line[x] + bias + MAGIC - MAGIC) * mul;
        }
    }

    /** out[x] = base + mul * the pixel between a[x] and b[x], sums with 11 bits of weight, at f / 2048: OpenCV's order of shifts. */
    static void blend(int[] a, int[] b, int f, float base, float mul, float[] out, int n) {
        int x = 0, g = 2048 - f;
        for (int end = I.loopBound(n); x < end; x += L) {
            IntVector p = IntVector.fromArray(I, a, x).lanewise(VectorOperators.ASHR, 4).mul(g).lanewise(VectorOperators.ASHR, 16);
            IntVector q = IntVector.fromArray(I, b, x).lanewise(VectorOperators.ASHR, 4).mul(f).lanewise(VectorOperators.ASHR, 16);
            ((FloatVector) p.add(q).add(2).lanewise(VectorOperators.ASHR, 2).convert(VectorOperators.I2F, 0)).mul(mul).add(base).intoArray(out, x);
        }
        for (; x < n; x++) {
            out[x] = base + (((a[x] >> 4) * g >> 16) + ((b[x] >> 4) * f >> 16) + 2 >> 2) * mul;
        }
    }

    /** The sum of exp(row[i] - max) for a row whose largest value is max; relative error under 1e-4. */
    static double expSum(float[] row, int n, float max) {
        FloatVector sum = FloatVector.zero(F), more = sum;
        int i = 0;
        for (int end = n & -2 * L; i < end; i += 2 * L) {
            sum = sum.add(exp(FloatVector.fromArray(F, row, i), max));
            more = more.add(exp(FloatVector.fromArray(F, row, i + L), max));
        }
        double total = sum.add(more).reduceLanes(VectorOperators.ADD);
        for (; i < n; i++) {
            total += Math.exp(Math.max(row[i] - max, -18));
        }
        return total;
    }

    /** exp(v - max) for v <= max, as 2^n * 2^f with n whole and f in -0.5..0.5; never under exp(-18). */
    private static FloatVector exp(FloatVector v, float max) {
        FloatVector x = v.sub(max).max(-18f).mul(1.442695f), whole = x.add(MAGIC), f = x.sub(whole.sub(MAGIC));
        FloatVector p = FloatVector.broadcast(F, 0.0013333558f).fma(f, FloatVector.broadcast(F, 0.009618129f))
            .fma(f, FloatVector.broadcast(F, 0.05550411f)).fma(f, FloatVector.broadcast(F, 0.2402265f))
            .fma(f, FloatVector.broadcast(F, 0.6931472f)).fma(f, FloatVector.broadcast(F, 1f));
        // Not reinterpretAsInts and reinterpretAsFloats: on Java 27 C2 leaves an object behind at each of them.
        var shift = whole.convertShape(VectorOperators.REINTERPRET_F2I, I, 0).lanewise(VectorOperators.LSHL, 23);
        return (FloatVector) p.convertShape(VectorOperators.REINTERPRET_F2I, I, 0).add(shift).convertShape(VectorOperators.REINTERPRET_I2F, F, 0);
    }

    /**
     * out[x] = the sum of acc[at[x] + from + t] * weights[from * n + 4 * x + t] for four taps, added to out[x] when from > 0.
     * No gather: native-image has no instruction for it and falls back to objects, a hundred times slower.
     */
    static void taps(float[] acc, int[] at, float[] weights, int from, float[] out, int n) {
        for (int x = 0, w = from * n; x < n; x++, w += 4) {
            float v = FloatVector.fromArray(Q, acc, at[x] + from).mul(FloatVector.fromArray(Q, weights, w)).reduceLanes(VectorOperators.ADD);
            out[x] = from == 0 ? v : out[x] + v;
        }
    }

    /** row[x] += prev[x] for x in 1..n */
    static void addBytes(byte[] row, byte[] prev, int n) {
        for (int x = 1; x <= n; x++) {
            row[x] += prev[x];
        }
    }
}
