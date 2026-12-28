package ocr;

import java.lang.foreign.MemorySegment;

/** The two models. Outputs stay valid in the worker until release. */
interface Infer {
    /** k.tensor [1, 1, h, w] to k.det [3, k.detH, k.detW]. */
    void det(Worker k, int h, int w);

    /** k.tensor [b, 1, 96, w] and k.widths [b] to k.ids and k.logits [b, k.steps, k.classes] and k.lengths [b]. */
    void rec(Worker k, int b, int w);

    void release(Worker k);
}
