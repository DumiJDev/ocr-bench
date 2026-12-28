package ocr;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

/** The recognizer's tokens, ready to write into JSON. Token id 0 is the CTC blank. */
final class Vocab {
    final int longSide;
    private final byte[][] tokens;
    /** A LaTeX command such as \alpha: a letter right after it needs a space between. */
    private final boolean[] command, letter;

    Vocab(int longSide, List<?> chars) {
        this.longSide = longSide;
        int n = chars.size();
        tokens = new byte[n][];
        command = new boolean[n];
        letter = new boolean[n];
        for (int i = 0; i < n; i++) {
            String t = (String) chars.get(i);
            tokens[i] = Json.escape(t);
            command[i] = t.length() > 2 && t.charAt(0) == '\\' && t.substring(1).codePoints().allMatch(Character::isLetter);
            letter[i] = !t.isEmpty() && Character.isLetter(t.codePointAt(0));
        }
    }

    static Vocab load(Path meta) throws IOException {
        var m = (Map<?, ?>) Json.parse(Files.readAllBytes(meta));
        var v = (Map<?, ?>) Json.parse(((String) m.get("vocab")).getBytes(StandardCharsets.UTF_8));
        return new Vocab(((Double) m.get("det_long_side")).intValue(), (List<?>) v.get("chars"));
    }

    int size() {
        return tokens.length;
    }

    void write(Json.Out out, int[] ids, int n) {
        write(out, ids, 0, n);
    }

    void write(Json.Out out, int[] ids, int from, int n) {
        for (int i = from; i < from + n; i++) {
            int t = ids[i] - 1;
            out.raw(tokens[t]);
            if (command[t] && i + 1 < from + n && letter[ids[i + 1] - 1]) {
                out.ascii(" ");
            }
        }
    }
}
