package ocr;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.zip.Adler32;

/**
 * One-shot zlib decoder for data whose size is known, which is what a PNG holds. Knowing both ends
 * lets the main loop refill 64 bits at a time and check the bounds once per turn.
 * Memory is read through ByteBuffer: under native-image MemorySegment.get takes twenty times as long.
 */
final class Inflate {
    private static final int LIT_BITS = 11, DIST_BITS = 9;
    // An entry is value << 16 | extra bits << 8 | kind | code length (low 4 bits); 0 is an unused code.
    private static final int LITERAL = 0x10, END = 0x20, LINK = 0x40, COPY = 0x80;
    private static final int[] LENGTHS = new int[288], DISTANCES = new int[32];
    private static final byte[] ORDER = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

    static {
        for (int i = 0; i < 256; i++) {
            LENGTHS[i] = i << 16 | LITERAL;
        }
        LENGTHS[256] = END;
        int[] extra = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
        for (int i = 0, len = 3; i < extra.length; len += 1 << extra[i++]) {
            LENGTHS[257 + i] = (i == 28 ? 258 : len) << 16 | extra[i] << 8 | COPY;
        }
        for (int i = 0, d = 1; i < 30; i++) {
            int e = i < 4 ? 0 : i / 2 - 1;
            DISTANCES[i] = d << 16 | e << 8 | COPY;
            d += 1 << e;
        }
    }

    // Main table plus second-level tables. Each of those serves at least two codes, so 286 and 30 symbols
    // make at most 143 and 15 of them, of 16 and 64 entries.
    private final int[] lit = new int[(1 << LIT_BITS) + 143 * 16], dist = new int[(1 << DIST_BITS) + 15 * 64], pre = new int[1 << 7];
    private final byte[] lens = new byte[288 + 32];
    private final int[] count = new int[16], next = new int[16];
    private final Adler32 adler = new Adler32();
    private boolean fixed;

    // Bit reader state between blocks
    private ByteBuffer src, dst;
    private int in, inEnd;
    private long bits;
    private int have;

    /** Decodes z into exactly the size of result; false when the data is bad. Both from 0 to their limits. */
    boolean run(ByteBuffer z, ByteBuffer result) {
        if (z.limit() < 6) {
            return false;
        }
        src = z.order(ByteOrder.LITTLE_ENDIAN);
        dst = result.order(ByteOrder.LITTLE_ENDIAN);
        try {
            return run();
        } finally {
            src = dst = null;
        }
    }

    private boolean run() {
        int cmf = src.get(0) & 255, flg = src.get(1) & 255;
        if ((cmf & 15) != 8 || cmf >> 4 > 7 || (cmf << 8 | flg) % 31 != 0 || (flg & 32) != 0) {
            return false;
        }
        in = 2;
        inEnd = src.limit();
        bits = 0;
        have = 0;
        fixed = false;
        int out = 0, outEnd = dst.limit();
        boolean last;
        do {
            refill();
            last = (bits & 1) != 0;
            int type = (int) (bits >>> 1) & 3;
            if (!drop(3)) {
                return false;
            }
            if (type == 0) {
                out = stored(out, outEnd);
            } else if (type == 3 || !(type == 1 ? fixedTables() : dynamicTables())) {
                return false;
            } else {
                out = block(out, outEnd);
            }
            if (out < 0) {
                return false;
            }
        } while (!last);
        // Back to whole bytes, then the checksum.
        in -= have >> 3;
        if (out != outEnd || inEnd - in < 4) {
            return false;
        }
        adler.reset();
        adler.update(dst.duplicate().position(0));
        return (int) adler.getValue() == Integer.reverseBytes(src.getInt(in));
    }

    /** At least 56 bits in the buffer, or all there are. */
    private void refill() {
        while (have <= 56 && in < inEnd) {
            bits |= (src.get(in++) & 255L) << have;
            have += 8;
        }
    }

    private boolean drop(int n) {
        bits >>>= n;
        have -= n;
        return have >= 0;
    }

    private int stored(int out, int outEnd) {
        drop(have & 7);
        in -= have >> 3;
        bits = 0;
        have = 0;
        if (inEnd - in < 4) {
            return -1;
        }
        int a = src.getShort(in) & 0xFFFF, b = src.getShort(in + 2) & 0xFFFF;
        in += 4;
        if (a != (~b & 0xFFFF) || a > inEnd - in || a > outEnd - out) {
            return -1;
        }
        dst.put(out, src, in, a);
        in += a;
        return out + a;
    }

    private boolean fixedTables() {
        if (!fixed) {
            Arrays.fill(lens, 0, 144, (byte) 8);
            Arrays.fill(lens, 144, 256, (byte) 9);
            Arrays.fill(lens, 256, 280, (byte) 7);
            Arrays.fill(lens, 280, 288, (byte) 8);
            build(lit, LIT_BITS, 0, 288, LENGTHS);
            Arrays.fill(lens, 0, 32, (byte) 5);
            build(dist, DIST_BITS, 0, 32, DISTANCES);
            fixed = true;
        }
        return true;
    }

    private boolean dynamicTables() {
        fixed = false;
        refill();
        int nLit = (int) (bits & 31) + 257, nDist = (int) (bits >>> 5 & 31) + 1, nPre = (int) (bits >>> 10 & 15) + 4;
        if (!drop(14) || nLit > 286 || nDist > 30) {
            return false;
        }
        Arrays.fill(lens, 0, 19, (byte) 0);
        for (int i = 0; i < nPre; i++) {
            refill();
            lens[ORDER[i]] = (byte) (bits & 7);
            if (!drop(3)) {
                return false;
            }
        }
        if (!build(pre, 7, 0, 19, null)) {
            return false;
        }
        for (int i = 0; i < nLit + nDist; ) {
            refill();
            int e = pre[(int) bits & 127], sym = e >>> 16;
            if (e == 0 || !drop(e & 15)) {
                return false;
            }
            if (sym < 16) {
                lens[i++] = (byte) sym;
                continue;
            }
            int extra = sym == 16 ? 2 : sym == 17 ? 3 : 7, n = (sym == 18 ? 11 : 3) + (int) (bits & (1 << extra) - 1);
            if (!drop(extra) || i + n > nLit + nDist || sym == 16 && i == 0) {
                return false;
            }
            Arrays.fill(lens, i, i + n, sym == 16 ? lens[i - 1] : 0);
            i += n;
        }
        return lens[256] != 0 && build(lit, LIT_BITS, 0, nLit, LENGTHS) && build(dist, DIST_BITS, nLit, nDist, DISTANCES);
    }

    /** Fills a decoding table from the code lengths lens[from..from+n]; false when they make no valid code. */
    private boolean build(int[] table, int bitsWide, int from, int n, int[] symbols) {
        Arrays.fill(count, 0);
        for (int i = 0; i < n; i++) {
            count[lens[from + i]]++;
        }
        count[0] = 0;
        int left = 1, used = 0, longest = 0;
        for (int l = 1; l < 16; l++) {
            left = (left << 1) - count[l];
            if (left < 0) {
                return false;
            }
            used += count[l];
            if (count[l] > 0) {
                longest = l;
            }
        }
        // As zlib: an incomplete code is only good when it is a single 1-bit code (or no distance at all).
        if (left > 0 && (symbols == null || used > 1 || used == 1 && longest != 1 || used == 0 && symbols == LENGTHS)) {
            return false;
        }
        int size = 1 << bitsWide, free = size;
        Arrays.fill(table, 0, size, 0);
        int code = 0;
        for (int l = 1; l < 16; l++) {
            next[l] = code = code + count[l - 1] << 1;
        }
        for (int l = 1; l <= longest; l++) {
            if (count[l] == 0) {
                continue;
            }
            for (int i = 0; i < n; i++) {
                if (lens[from + i] != l) {
                    continue;
                }
                int rev = Integer.reverse(next[l]++) >>> 32 - l;
                int entry = symbols == null ? i << 16 | l : symbols[i] == 0 ? 0 : symbols[i] | l;
                if (l <= bitsWide) {
                    for (int j = rev; j < size; j += 1 << l) {
                        table[j] = entry;
                    }
                    continue;
                }
                // Second level: one table per main-table slot, sized for the longest code.
                int slot = rev & size - 1, sub = longest - bitsWide;
                if (table[slot] == 0) {
                    table[slot] = free << 16 | sub << 8 | LINK | bitsWide;
                    Arrays.fill(table, free, free + (1 << sub), 0);
                    free += 1 << sub;
                }
                int base = table[slot] >>> 16;
                for (int j = rev >>> bitsWide; j < 1 << sub; j += 1 << l - bitsWide) {
                    table[base + j] = entry == 0 ? 0 : entry - bitsWide;
                }
            }
        }
        return true;
    }

    /** Decodes one block's symbols at out; returns the new end, or -1 when the data is bad. */
    private int block(int out, int outEnd) {
        final int[] lit = this.lit, dist = this.dist;
        final ByteBuffer src = this.src, dst = this.dst;
        long bits = this.bits;
        int in = this.in, have = this.have;
        // Fast: both refills of a turn can read 8 bytes, and the longest match plus 8 spare bytes fits.
        final int inSafe = inEnd - 16, outSafe = outEnd - 258 - 8;
        while (in <= inSafe && out <= outSafe) {
            bits |= src.getLong(in) << have;
            in += 63 - have >> 3;
            have |= 56;
            int e = lit[(int) bits & (1 << LIT_BITS) - 1];
            // Up to three literals per refill: 3 x 11 bits, and 15 + 5 + 15 + 13 for a match after the first.
            if ((e & LITERAL) != 0) {
                bits >>>= e & 15;
                have -= e & 15;
                dst.put(out++, (byte) (e >> 16));
                e = lit[(int) bits & (1 << LIT_BITS) - 1];
                if ((e & LITERAL) != 0) {
                    bits >>>= e & 15;
                    have -= e & 15;
                    dst.put(out++, (byte) (e >> 16));
                    e = lit[(int) bits & (1 << LIT_BITS) - 1];
                    if ((e & LITERAL) != 0) {
                        bits >>>= e & 15;
                        have -= e & 15;
                        dst.put(out++, (byte) (e >> 16));
                        continue;
                    }
                }
                bits |= src.getLong(in) << have;
                in += 63 - have >> 3;
                have |= 56;
            }
            if ((e & LINK) != 0) {
                bits >>>= LIT_BITS;
                have -= LIT_BITS;
                e = lit[(e >>> 16) + ((int) bits & (1 << (e >> 8 & 15)) - 1)];
            }
            bits >>>= e & 15;
            have -= e & 15;
            if ((e & LITERAL) != 0) {
                dst.put(out++, (byte) (e >> 16));
                continue;
            }
            if ((e & COPY) == 0) {
                this.in = in;
                this.bits = bits & (1L << have) - 1;
                this.have = have;
                return e == 0 ? -1 : out;
            }
            int extra = e >> 8 & 15, len = (e >>> 16) + ((int) bits & (1 << extra) - 1);
            bits >>>= extra;
            have -= extra;
            int d = dist[(int) bits & (1 << DIST_BITS) - 1];
            if ((d & LINK) != 0) {
                bits >>>= DIST_BITS;
                have -= DIST_BITS;
                d = dist[(d >>> 16) + ((int) bits & (1 << (d >> 8 & 15)) - 1)];
            }
            if (d == 0) {
                return -1;
            }
            bits >>>= d & 15;
            have -= d & 15;
            extra = d >> 8 & 15;
            int back = (d >>> 16) + ((int) bits & (1 << extra) - 1);
            bits >>>= extra;
            have -= extra;
            if (back > out) {
                return -1;
            }
            int from = out - back, end = out + len;
            if (back >= 8) {
                do {
                    dst.putLong(out, dst.getLong(from));
                    out += 8;
                    from += 8;
                } while (out < end);
            } else if (back == 1) {
                long same = (dst.get(from) & 255L) * 0x0101010101010101L;
                do {
                    dst.putLong(out, same);
                    out += 8;
                } while (out < end);
            } else {
                do {
                    dst.put(out++, dst.get(from++));
                } while (out < end);
            }
            out = end;
        }
        this.in = in;
        this.bits = have == 0 ? 0 : bits & -1L >>> 64 - have;
        this.have = have;
        return tail(out, outEnd);
    }

    /** The same, a symbol at a time with every check: near the end of the input or output. */
    private int tail(int out, int outEnd) {
        while (true) {
            refill();
            int e = lit[(int) bits & (1 << LIT_BITS) - 1];
            if ((e & LINK) != 0 && drop(LIT_BITS)) {
                e = lit[(e >>> 16) + ((int) bits & (1 << (e >> 8 & 15)) - 1)];
            }
            if (e == 0 || !drop(e & 15)) {
                return -1;
            }
            if ((e & LITERAL) != 0) {
                if (out == outEnd) {
                    return -1;
                }
                dst.put(out++, (byte) (e >> 16));
                continue;
            }
            if ((e & COPY) == 0) {
                return out;
            }
            int extra = e >> 8 & 15, len = (e >>> 16) + ((int) bits & (1 << extra) - 1);
            if (!drop(extra)) {
                return -1;
            }
            refill();
            int d = dist[(int) bits & (1 << DIST_BITS) - 1];
            if ((d & LINK) != 0 && drop(DIST_BITS)) {
                d = dist[(d >>> 16) + ((int) bits & (1 << (d >> 8 & 15)) - 1)];
            }
            if (d == 0 || !drop(d & 15)) {
                return -1;
            }
            extra = d >> 8 & 15;
            int back = (d >>> 16) + ((int) bits & (1 << extra) - 1);
            if (!drop(extra) || back > out || len > outEnd - out) {
                return -1;
            }
            for (int end = out + len; out < end; out++) {
                dst.put(out, dst.get(out - back));
            }
        }
    }
}
