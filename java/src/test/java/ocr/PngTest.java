package ocr;

import static org.junit.jupiter.api.Assertions.*;

import java.io.ByteArrayOutputStream;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.Random;
import java.util.zip.CRC32;
import java.util.zip.Deflater;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

class PngTest {
    final Worker k = new Worker();

    static void chunk(ByteArrayOutputStream o, String type, byte[] d) {
        byte[] t = type.getBytes();
        CRC32 c = new CRC32();
        c.update(t);
        c.update(d);
        o.writeBytes(ByteBuffer.allocate(4).putInt(d.length).array());
        o.writeBytes(t);
        o.writeBytes(d);
        o.writeBytes(ByteBuffer.allocate(4).putInt((int) c.getValue()).array());
    }

    /** raw: filtered scanlines; split into IDAT chunks of 100 bytes. */
    static byte[] png(int w, int h, int depth, int color, int interlace, byte[] raw) {
        var o = new ByteArrayOutputStream();
        o.writeBytes(new byte[] {(byte) 137, 80, 78, 71, 13, 10, 26, 10});
        chunk(o, "IHDR", ByteBuffer.allocate(13).putInt(w).putInt(h).put((byte) depth).put((byte) color).put((byte) 0).put((byte) 0).put((byte) interlace).array());
        Deflater d = new Deflater();
        d.setInput(raw);
        d.finish();
        byte[] z = new byte[raw.length + 1000];
        int n = d.deflate(z);
        for (int i = 0; i < n; i += 100) {
            chunk(o, "IDAT", Arrays.copyOfRange(z, i, Math.min(n, i + 100)));
        }
        chunk(o, "IEND", new byte[0]);
        return o.toByteArray();
    }

    static MemorySegment seg(byte[] b) {
        MemorySegment s = Arena.ofAuto().allocate(b.length + 1L);
        MemorySegment.copy(b, 0, s, ValueLayout.JAVA_BYTE, 0, b.length);
        return s;
    }

    void decode(byte[] b) throws BadImage {
        Png.decode(k, seg(b), b.length);
    }

    @ParameterizedTest
    @ValueSource(ints = {0, 1, 2, 3, 4})
    void undoesEachFilter(int filter) throws BadImage {
        int w = 37, h = 11;
        byte[] px = new byte[w * h], raw = new byte[(w + 1) * h];
        new Random(filter).nextBytes(px);
        for (int y = 0; y < h; y++) {
            raw[y * (w + 1)] = (byte) filter;
            for (int x = 0; x < w; x++) {
                int a = x > 0 ? px[y * w + x - 1] & 255 : 0, b = y > 0 ? px[(y - 1) * w + x] & 255 : 0;
                int c = x > 0 && y > 0 ? px[(y - 1) * w + x - 1] & 255 : 0, p = a + b - c;
                int pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
                int pred = switch (filter) {
                    case 1 -> a;
                    case 2 -> b;
                    case 3 -> (a + b) / 2;
                    case 4 -> pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
                    default -> 0;
                };
                raw[y * (w + 1) + 1 + x] = (byte) (px[y * w + x] - pred);
            }
        }
        decode(png(w, h, 8, 0, 0, raw));
        assertEquals(w, k.w);
        assertEquals(h, k.h);
        assertArrayEquals(px, k.gray.seg.asSlice(0, px.length).toArray(ValueLayout.JAVA_BYTE));
    }

    @Test
    void rejectsWhatItCannotRead() {
        byte[] ok = png(10, 10, 8, 0, 0, new byte[110]);
        byte[] badFilter = new byte[110];
        badFilter[11] = 5;
        assertDoesNotThrow(() -> decode(ok));
        for (byte[] b : new byte[][] {
            {}, "not a png at all, not a png at all, not a png".getBytes(), Arrays.copyOf(ok, 8), Arrays.copyOf(ok, 40), Arrays.copyOf(ok, 50),
            png(10, 10, 8, 0, 0, new byte[109]), png(4, 4, 8, 2, 0, new byte[52]), png(4, 4, 16, 0, 0, new byte[36]), png(10, 10, 8, 0, 1, new byte[110]),
            png(0, 10, 8, 0, 0, new byte[10]), png(-1, 10, 8, 0, 0, new byte[10]), png(100_000, 100_000, 8, 0, 0, new byte[10]), png(50_000_001, 1, 8, 0, 0, new byte[10]),
            png(10, 10, 8, 0, 0, badFilter)
        }) {
            assertThrows(BadImage.class, () -> decode(b));
        }
        assertDoesNotThrow(() -> decode(ok));
    }

    @Test
    void hugeHeaderDoesNotAllocate() {
        assertThrows(BadImage.class, () -> decode(png(100_000, 100_000, 8, 0, 0, new byte[10])));
        assertEquals(0, k.gray.size());
    }
}
