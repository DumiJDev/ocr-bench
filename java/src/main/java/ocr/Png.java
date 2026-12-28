package ocr;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/** Decoder for 8-bit grayscale, non-interlaced PNG. */
final class Png {
    static final long MAX_PIXELS = 50_000_000;
    static final int MAX_SIDE = 32_768;
    private static final ValueLayout.OfLong BE64 = ValueLayout.JAVA_LONG_UNALIGNED.withOrder(ByteOrder.BIG_ENDIAN);
    private static final ValueLayout.OfInt BE32 = ValueLayout.JAVA_INT_UNALIGNED.withOrder(ByteOrder.BIG_ENDIAN);
    private static final int IHDR = 0x49484452, IDAT = 0x49444154, IEND = 0x49454E44;

    private Png() {}

    /** Leaves the pixels in k.gray and the size in k.w, k.h. Overwrites b. */
    static void decode(Worker k, MemorySegment b, long len) throws BadImage {
        if (len < 33 || b.get(BE64, 0) != 0x89504E470D0A1A0AL || b.get(BE32, 8) != 13 || b.get(BE32, 12) != IHDR) {
            throw new BadImage("not a PNG");
        }
        int w = b.get(BE32, 16), h = b.get(BE32, 20);
        if (w <= 0 || h <= 0 || w > MAX_SIDE || h > MAX_SIDE || (long) w * h > MAX_PIXELS) {
            throw new BadImage("bad dimensions");
        }
        // depth 8, gray, deflate, adaptive filters, not interlaced
        if (b.get(BE32, 24) != 0x08000000 || b.get(ValueLayout.JAVA_BYTE, 28) != 0) {
            throw new BadImage("only 8-bit grayscale, non-interlaced");
        }
        check(k, b, 8, 13);
        long data = join(k, b, len, 33);
        // The filtered rows are one byte longer than the pixels, which then move up in place.
        long filtered = (w + 1L) * h;
        MemorySegment gray = k.gray.ensure(filtered);
        if (!k.inflate.run(b.asSlice(0, data).asByteBuffer(), gray.asSlice(0, filtered).asByteBuffer())) {
            throw new BadImage("corrupt pixel data");
        }
        k.w = w;
        k.h = h;
        byte[] row = k.row = Worker.fit(k.row, w + 9), prev = k.prev = Worker.fit(k.prev, w + 9);
        java.util.Arrays.fill(prev, 0, w + 1, (byte) 0);
        for (int y = 0; y < h; y++) {
            MemorySegment.copy(gray, ValueLayout.JAVA_BYTE, y * (w + 1L), row, 0, w + 1);
            unfilter(row, prev, w);
            MemorySegment.copy(row, 1, gray, ValueLayout.JAVA_BYTE, (long) y * w, w);
            byte[] t = row;
            row = prev;
            prev = t;
        }
    }

    /** Moves the data of all IDAT chunks to the start of b; returns its length. */
    private static long join(Worker k, MemorySegment b, long len, long at) throws BadImage {
        long total = 0;
        while (true) {
            if (at + 12 > len) {
                throw new BadImage("truncated");
            }
            int n = b.get(BE32, at), type = b.get(BE32, at + 4);
            if (n < 0 || at + 12 + n > len) {
                throw new BadImage("truncated");
            }
            check(k, b, at, n);
            if (type == IEND) {
                return total;
            }
            if (type == IDAT) {
                MemorySegment.copy(b, at + 8, b, total, n);
                total += n;
            }
            at += 12L + n;
        }
    }

    private static void check(Worker k, MemorySegment b, long at, int n) throws BadImage {
        ByteBuffer d = b.asSlice(at + 4, n + 4L).asByteBuffer();
        k.crc.reset();
        k.crc.update(d);
        if ((int) k.crc.getValue() != b.get(BE32, at + 8 + n)) {
            throw new BadImage("bad checksum");
        }
    }

    /** Undoes the filter of one row in place; pixels are at 1..w, and index 0 of prev counts as 0. */
    private static void unfilter(byte[] row, byte[] prev, int w) throws BadImage {
        int filter = row[0];
        row[0] = 0;
        prev[0] = 0;
        switch (filter) {
            case 0 -> { }
            case 1 -> {
                int a = 0;
                for (int x = 1; x <= w; x++) {
                    row[x] = (byte) (a += row[x]);
                }
            }
            case 2 -> Kernels.addBytes(row, prev, w);
            case 3 -> {
                int a = 0;
                for (int x = 1; x <= w; x++) {
                    a = (row[x] + ((a + (prev[x] & 255)) >> 1)) & 255;
                    row[x] = (byte) a;
                }
            }
            case 4 -> {
                int a = 0, c = 0;
                for (int x = 1; x <= w; x++) {
                    int up = prev[x] & 255, pa = up - c, pb = a - c, pc = Math.abs(pa + pb);
                    pa = Math.abs(pa);
                    pb = Math.abs(pb);
                    int p = pb < pa ? up : a;
                    p = pc < Math.min(pa, pb) ? c : p;
                    a = (row[x] + p) & 255;
                    row[x] = (byte) a;
                    c = up;
                }
            }
            default -> throw new BadImage("bad filter");
        }
    }
}
