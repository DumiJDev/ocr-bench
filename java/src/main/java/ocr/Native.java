package ocr;

import static java.lang.foreign.ValueLayout.JAVA_LONG;

import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.invoke.MethodHandle;

/**
 * Calls C functions, all through one signature: eight 64-bit integers in, one out.
 *
 * <p>The JDK generates code for each signature when it is first used, and the AOT cache does not keep that code.
 * With a dozen signatures this was most of the start-up time. On x86-64 (System V) every integer and
 * pointer argument has a 64-bit place of its own, the caller cleans up, and a function does not look at places
 * it has no argument for. So this is only for functions without floating-point or struct arguments.
 */
final class Native {
    private static final MethodHandle CALL = Linker.nativeLinker().downcallHandle(FunctionDescriptor.of(JAVA_LONG,
        JAVA_LONG, JAVA_LONG, JAVA_LONG, JAVA_LONG, JAVA_LONG, JAVA_LONG, JAVA_LONG, JAVA_LONG));

    private Native() {}

    /** The result means nothing when the function returns void. */
    static long call(MemorySegment function, long a, long b, long c, long d, long e, long f, long g, long h) {
        try {
            return (long) CALL.invokeExact(function, a, b, c, d, e, f, g, h);
        } catch (Throwable t) {
            throw new AssertionError(t);
        }
    }

    static long call(MemorySegment function, long a, long b, long c, long d) {
        return call(function, a, b, c, d, 0, 0, 0, 0);
    }

    static long call(MemorySegment function, long a, long b) {
        return call(function, a, b, 0, 0, 0, 0, 0, 0);
    }

    static long call(MemorySegment function, long a) {
        return call(function, a, 0, 0, 0, 0, 0, 0, 0);
    }
}
