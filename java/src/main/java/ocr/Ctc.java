package ocr;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

/** Greedy CTC reading of one line. */
final class Ctc {
    private static final double MIN_CONF = 0.5;

    private Ctc() {}

    /**
     * Steps first..first+n of ids and logits. Leaves the ids that are neither blank nor a repeat in
     * k.kept (none when the line is too uncertain) and the mean probability of those steps in k.conf.
     */
    static void greedy(Worker k, MemorySegment ids, MemorySegment logits, long first, int n, int classes) {
        k.kept = Worker.fit(k.kept, n);
        k.logitRow = Worker.fit(k.logitRow, classes);
        k.idRow = Worker.fit(k.idRow, n);
        MemorySegment.copy(ids, ValueLayout.JAVA_LONG, first * 8, k.idRow, 0, n);
        int kept = 0;
        long before = 0;
        double sum = 0;
        for (int t = 0; t < n; t++) {
            long id = k.idRow[t];
            if (id != 0 && id != before) { // the ids are the best classes, so row[id] is the largest
                MemorySegment.copy(logits, ValueLayout.JAVA_FLOAT, (first + t) * classes * 4, k.logitRow, 0, classes);
                sum += 1 / Kernels.expSum(k.logitRow, classes, k.logitRow[(int) id]);
                k.kept[kept++] = (int) id;
            }
            before = id;
        }
        k.conf = kept > 0 ? sum / kept : 0;
        k.nKept = k.conf >= MIN_CONF ? kept : 0;
    }
}
