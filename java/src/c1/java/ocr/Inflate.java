package ocr;

import java.nio.ByteBuffer;
import java.util.zip.DataFormatException;
import java.util.zip.Inflater;

/** zlib as the JDK links it: native code, so it does not care which compilers the JVM runs. */
final class Inflate {
    private final Inflater zlib = new Inflater();

    /** Decodes z into exactly the size of result; false when the data is bad. */
    boolean run(ByteBuffer z, ByteBuffer result) {
        zlib.reset();
        zlib.setInput(z);
        try {
            while (result.hasRemaining()) {
                if (zlib.inflate(result) == 0) {
                    return false;
                }
            }
            // The end mark and the checksum are still to come, and must be all there is.
            return zlib.finished() || zlib.inflate(new byte[1]) == 0 && zlib.finished();
        } catch (DataFormatException e) {
            return false;
        } finally {
            zlib.setInput(ByteBuffer.allocate(0));
        }
    }
}
