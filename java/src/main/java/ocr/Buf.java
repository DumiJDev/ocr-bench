package ocr;

import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;

/** A growable malloc'd buffer: pixels, tensors and request bodies stay off the Java heap. */
final class Buf {
    private static final MemorySegment ALLOC = Linker.nativeLinker().defaultLookup().findOrThrow("aligned_alloc");
    private static final MemorySegment FREE = Linker.nativeLinker().defaultLookup().findOrThrow("free");

    MemorySegment seg = MemorySegment.NULL;

    long size() {
        return seg.byteSize();
    }

    /** At least this many bytes; the old contents are lost when it grows. */
    MemorySegment ensure(long bytes) {
        if (bytes > size()) {
            free();
            seg = alloc(bytes);
        }
        return seg;
    }

    /** Doubles the buffer, keeping the first {@code used} bytes. */
    void grow(long used) {
        MemorySegment bigger = alloc(Math.max(65536, size() * 2));
        MemorySegment.copy(seg, 0, bigger, 0, used);
        free();
        seg = bigger;
    }

    void free() {
        if (size() > 0) {
            Native.call(FREE, seg.address());
            seg = MemorySegment.NULL;
        }
    }

    private static MemorySegment alloc(long bytes) {
        long n = (bytes + 63) & ~63L;
        long p = Native.call(ALLOC, 64, n);
        if (p == 0) {
            throw new OutOfMemoryError("aligned_alloc " + n);
        }
        return MemorySegment.ofAddress(p).reinterpret(n);
    }
}
