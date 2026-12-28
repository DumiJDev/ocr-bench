package ocr;

/** The body is not a PNG this service reads: HTTP 400. */
final class BadImage extends Exception {
    BadImage(String m) {
        super(m, null, false, false);
    }
}
