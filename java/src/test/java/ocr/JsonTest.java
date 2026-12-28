package ocr;

import static org.junit.jupiter.api.Assertions.*;

import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class JsonTest {
    static String text(Json.Out o) {
        return new String(o.bytes(), StandardCharsets.UTF_8);
    }

    @Test
    void escapesQuotesBackslashesAndControls() {
        assertEquals("a\\\"b\\\\c\\u000añ", new String(Json.escape("a\"b\\c\nñ"), StandardCharsets.UTF_8));
    }

    @Test
    void writesFixedDecimals() {
        var o = new Json.Out();
        o.fixed(12.3456, 3).ascii(" ").fixed(0.00004, 5).ascii(" ").fixed(7, 3).ascii(" ").fixed(0.9999999, 5).ascii(" ").integer(1234567890123L);
        assertEquals("12.346 0.00004 7.000 1.00000 1234567890123", text(o));
    }

    @Test
    void parsesNestedValues() {
        assertEquals(Map.of("a", List.of(1.0, -2.5e3, true), "b", "x\"\u00e9\ud83d\ude00"),
            Json.parse("{\"a\": [1, -2.5e3, true], \"b\":\"x\\\"\\u00e9\\ud83d\\ude00\"}".getBytes(StandardCharsets.UTF_8)));
    }
}
