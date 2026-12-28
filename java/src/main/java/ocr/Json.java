package ocr;

import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/** The little JSON this service needs: a byte writer, and a parser for the model's metadata. */
final class Json {
    private final String s;
    private int at;

    private Json(String s) {
        this.s = s;
    }

    static final class Out {
        private byte[] buf = new byte[4096];
        private int n;

        private void room(int more) {
            if (n + more > buf.length) {
                buf = Arrays.copyOf(buf, Math.max(n + more, buf.length * 2));
            }
        }

        Out reset() {
            n = 0;
            return this;
        }

        byte[] bytes() {
            return Arrays.copyOf(buf, n);
        }

        Out raw(byte[] b) {
            room(b.length);
            System.arraycopy(b, 0, buf, n, b.length);
            n += b.length;
            return this;
        }

        @SuppressWarnings("deprecation")
        Out ascii(String t) {
            room(t.length());
            t.getBytes(0, t.length(), buf, n);
            n += t.length();
            return this;
        }

        Out integer(long v) {
            return digits(v, 1);
        }

        /** A non-negative number with a fixed count of decimals. */
        Out fixed(double v, int decimals) {
            long unit = 1;
            for (int i = 0; i < decimals; i++) {
                unit *= 10;
            }
            long r = Math.round(v * unit);
            digits(r / unit, 1);
            ascii(".");
            return digits(r % unit, decimals);
        }

        private Out digits(long v, int min) {
            int len = min;
            for (long t = v; len < 19 && t >= pow10(len); ) {
                len++;
            }
            room(len);
            for (int i = n + len - 1; i >= n; i--, v /= 10) {
                buf[i] = (byte) ('0' + v % 10);
            }
            n += len;
            return this;
        }

        private static long pow10(int e) {
            long p = 1;
            while (e-- > 0) {
                p *= 10;
            }
            return p;
        }
    }

    /** The UTF-8 bytes of t inside a JSON string. */
    static byte[] escape(String t) {
        StringBuilder b = new StringBuilder();
        for (int i = 0; i < t.length(); i++) {
            char c = t.charAt(i);
            if (c == '"' || c == '\\') {
                b.append('\\').append(c);
            } else if (c < 32) {
                b.append("\\u00").append(Character.forDigit(c >> 4, 16)).append(Character.forDigit(c & 15, 16));
            } else {
                b.append(c);
            }
        }
        return b.toString().getBytes(StandardCharsets.UTF_8);
    }

    static Object parse(byte[] utf8) {
        Json j = new Json(new String(utf8, StandardCharsets.UTF_8));
        Object v = j.value();
        if (j.peek() != 0) {
            throw j.bad();
        }
        return v;
    }

    private IllegalArgumentException bad() {
        return new IllegalArgumentException("bad JSON at " + at);
    }

    private char peek() {
        while (at < s.length() && s.charAt(at) <= ' ') {
            at++;
        }
        return at < s.length() ? s.charAt(at) : 0;
    }

    private void expect(char c) {
        if (peek() != c) {
            throw bad();
        }
        at++;
    }

    private Object value() {
        switch (peek()) {
            case '{' -> {
                Map<String, Object> m = new HashMap<>();
                at++;
                while (peek() != '}') {
                    if (!m.isEmpty()) {
                        expect(',');
                        peek();
                    }
                    String key = string();
                    expect(':');
                    m.put(key, value());
                }
                at++;
                return m;
            }
            case '[' -> {
                List<Object> l = new ArrayList<>();
                at++;
                while (peek() != ']') {
                    if (!l.isEmpty()) {
                        expect(',');
                    }
                    l.add(value());
                }
                at++;
                return l;
            }
            case '"' -> {
                return string();
            }
            default -> {
                int from = at;
                while (at < s.length() && ",]} \n\r\t".indexOf(s.charAt(at)) < 0) {
                    at++;
                }
                String t = s.substring(from, at);
                return switch (t) {
                    case "true" -> true;
                    case "false" -> false;
                    case "null" -> null;
                    default -> Double.valueOf(t);
                };
            }
        }
    }

    private String string() {
        expect('"');
        StringBuilder b = new StringBuilder();
        while (true) {
            char c = s.charAt(at++);
            if (c == '"') {
                return b.toString();
            }
            if (c != '\\') {
                b.append(c);
                continue;
            }
            c = s.charAt(at++);
            switch (c) {
                case 'n' -> b.append('\n');
                case 't' -> b.append('\t');
                case 'r' -> b.append('\r');
                case 'b' -> b.append('\b');
                case 'f' -> b.append('\f');
                case 'u' -> {
                    b.append((char) Integer.parseInt(s, at, at + 4, 16));
                    at += 4;
                }
                default -> b.append(c);
            }
        }
    }
}
