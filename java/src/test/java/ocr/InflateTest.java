package ocr;

import static org.junit.jupiter.api.Assertions.*;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.Random;
import java.util.zip.Deflater;
import java.util.zip.Inflater;
import org.junit.jupiter.api.Test;

class InflateTest {
    final Inflate inflate = new Inflate();

    static byte[] deflate(byte[] d, int level, int strategy) {
        Deflater z = new Deflater(level);
        z.setStrategy(strategy);
        z.setInput(d);
        z.finish();
        byte[] out = new byte[d.length + d.length / 10 + 100];
        int n = 0;
        while (!z.finished()) { // a new strategy can take more than one call
            n += z.deflate(out, n, out.length - n);
        }
        z.end();
        return Arrays.copyOf(out, n);
    }

    /** Exactly n bytes from z, between guard bytes; null when refused. */
    byte[] run(byte[] z, int n) {
        MemorySegment in = Arena.ofAuto().allocate(z.length + 16L), out = Arena.ofAuto().allocate(n + 32L);
        MemorySegment.copy(z, 0, in, ValueLayout.JAVA_BYTE, 0, z.length);
        out.fill((byte) 0x5A);
        boolean ok = inflate.run(in.asSlice(0, z.length).asByteBuffer(), out.asSlice(16, n).asByteBuffer());
        for (int i = 0; i < 16; i++) {
            assertEquals(0x5A, out.get(ValueLayout.JAVA_BYTE, i), "wrote before the output");
            assertEquals(0x5A, out.get(ValueLayout.JAVA_BYTE, 16 + n + i), "wrote past the output");
        }
        return ok ? out.asSlice(16, n).toArray(ValueLayout.JAVA_BYTE) : null;
    }

    static byte[][] samples() {
        Random r = new Random(5);
        byte[] noise = new byte[70_000], white = new byte[200_000], few = new byte[50_000], text = new byte[90_000];
        r.nextBytes(noise);
        for (int i = 0; i < few.length; i++) {
            few[i] = (byte) (r.nextGaussian() * 3);
        }
        for (int i = 0; i < text.length; i++) {
            text[i] = (byte) (i > 5000 && r.nextInt(50) > 0 ? text[i - 1 - i % 4999] : r.nextInt(40));
        }
        return new byte[][] {{}, {7}, {1, 2, 3}, noise, white, few, text};
    }

    @Test
    void agreesWithZlibAtEveryLevelAndStrategy() {
        for (byte[] d : samples()) {
            for (int level = 0; level <= 9; level++) {
                for (int s : new int[] {Deflater.DEFAULT_STRATEGY, Deflater.FILTERED, Deflater.HUFFMAN_ONLY}) {
                    assertArrayEquals(d, run(deflate(d, level, s), d.length), d.length + " bytes, level " + level + ", strategy " + s);
                }
            }
        }
    }

    @Test
    void refusesTruncatedInputAndShortOutput() {
        byte[] d = samples()[6], z = deflate(d, 6, 0);
        for (int cut = 0; cut < z.length - 4; cut += 1 + cut / 7) {
            assertNull(run(Arrays.copyOf(z, cut), d.length), "cut to " + cut);
        }
        assertNull(run(z, d.length + 1));
        assertNull(run(z, d.length - 1));
    }

    /** Broken streams must be refused or decoded as zlib does, and never touch memory outside. */
    @Test
    void survivesCorruption() throws Exception {
        Random r = new Random(9);
        for (byte[] d : samples()) {
            for (int i = 0; i < 400; i++) {
                byte[] z = deflate(d, 1 + r.nextInt(9), 0);
                for (int k = r.nextInt(3); k >= 0; k--) {
                    z[r.nextInt(Math.min(z.length, 400))] ^= (byte) (1 << r.nextInt(8));
                }
                byte[] want = new byte[d.length], got = run(z, d.length);
                Inflater inf = new Inflater();
                inf.setInput(z);
                boolean ok;
                try {
                    ok = inf.inflate(want) == d.length && inf.inflate(new byte[1]) == 0 && inf.finished();
                } catch (java.util.zip.DataFormatException e) {
                    ok = false;
                }
                inf.end();
                if (ok) {
                    assertArrayEquals(want, got);
                } else {
                    assertNull(got, "zlib refuses this");
                }
            }
        }
    }

    /** A legal code can put 136 of the 2048 main-table slots on a second level, which zlib's own encoder never does. */
    @Test
    void readsCodesWithManyLongPrefixes() throws Exception {
        int[] lens = new int[286];
        int s = 0, prefixes = 136, left = 2048 - prefixes;
        for (int l = 1; l <= 11; l++) {
            if ((left & 1 << 11 - l) != 0) {
                lens[s++] = l;
            }
        }
        for (int i = 0; i < 2 * (prefixes - 1); i++) {
            lens[s++] = 12;
        }
        for (int l : new int[] {12, 13, 14, 15, 15}) {
            lens[s++] = l;
        }
        int[] codes = new int[286];
        for (int l = 1, code = 0; l <= 15; l++, code <<= 1) {
            for (int i = 0; i < 286; i++) {
                if (lens[i] == l) {
                    codes[i] = code++;
                }
            }
        }
        var b = new Bits();
        b.put(0x0178, 16);
        b.put(1 | 2 << 1, 3); // the last block, dynamic
        b.put(286 - 257, 5);
        b.put(0, 5);
        b.put(19 - 4, 4);
        for (int c : new int[] {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15}) {
            b.put(c < 16 ? 4 : 0, 3);
        }
        for (int l : lens) {
            b.code(l, 4);
        }
        b.code(1, 4);
        byte[] want = new byte[1024];
        for (int i = 0; i < want.length; i++) {
            want[i] = (byte) (i * 7);
            b.code(codes[want[i] & 255], lens[want[i] & 255]);
        }
        b.code(codes[256], lens[256]);
        var adler = new java.util.zip.Adler32();
        adler.update(want);
        byte[] z = b.end((int) adler.getValue()), zlib = new byte[want.length];
        Inflater inf = new Inflater();
        inf.setInput(z);
        assertEquals(want.length, inf.inflate(zlib), "zlib reads it");
        inf.end();
        assertArrayEquals(want, zlib);
        assertArrayEquals(want, run(z, want.length));
    }

    private static final class Bits {
        final java.io.ByteArrayOutputStream out = new java.io.ByteArrayOutputStream();
        int held, n;

        void put(int v, int bits) {
            for (int i = 0; i < bits; i++) {
                held |= (v >> i & 1) << n++;
                if (n == 8) {
                    out.write(held);
                    held = n = 0;
                }
            }
        }

        /** Huffman codes go out from their highest bit. */
        void code(int v, int bits) {
            put(Integer.reverse(v) >>> 32 - bits, bits);
        }

        byte[] end(int sum) {
            put(0, 8 - n & 7);
            for (int i = 24; i >= 0; i -= 8) {
                out.write(sum >> i);
            }
            return out.toByteArray();
        }
    }
}
