package ocr;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.Arrays;

/** The line detector's input and output. */
final class Detect {
    private static final ValueLayout.OfFloat F32 = ValueLayout.JAVA_FLOAT;
    private static final int STRIDE = 2, MULTIPLE = 32, MIN_AREA = 2;
    private static final double X_SHRINK = 0.15;

    private Detect() {}

    /** The page as an ink map in k.tensor (k.inH x k.inW), its long side at {@code longSide}. */
    static void input(Worker k, MemorySegment gray, int w, int h, int longSide) {
        k.scale = (double) longSide / Math.max(h, w);
        int nh = Math.max(1, (int) Math.rint(h * k.scale)), nw = Math.max(1, (int) Math.rint(w * k.scale));
        k.inH = (nh + MULTIPLE - 1) / MULTIPLE * MULTIPLE;
        k.inW = (nw + MULTIPLE - 1) / MULTIPLE * MULTIPLE;
        long bytes = 4L * k.inH * k.inW;
        MemorySegment t = k.tensor.ensure(bytes);
        Resize.run(k, gray, w, h, 0, 0, w, h, 0, nw, nh, k.scale < 1, 1f, -1 / 255f, t, 0, k.inW);
        blank(t, 0, nw, nh, k.inW);
        t.asSlice(4L * nh * k.inW, 4L * (k.inH - nh) * k.inW).fill((byte) 0);
    }

    /** Zero to the right of the nw x nh pixels at dst[off]: the tensor still holds the page before. */
    static void blank(MemorySegment dst, long off, int nw, int nh, int stride) {
        for (int y = 0; y < nh && nw < stride; y++) {
            dst.asSlice((off + (long) y * stride + nw) * 4, 4L * (stride - nw)).fill((byte) 0);
        }
    }

    /**
     * Boxes from out[3, h, w]: text logit, distance to the top, distance to the bottom. Components
     * are built from horizontal runs, so their order is that of their first pixel.
     */
    static void decode(Worker k, MemorySegment out, int h, int w) {
        long plane = (long) h * w;
        // Whole rows at a time: under native-image each single read of a segment is slow.
        float[] logit = k.logit = Worker.fit(k.logit, w), up = k.up = Worker.fit(k.up, w), down = k.down = Worker.fit(k.down, w);
        int runs = 0, above = 0, aboveEnd = 0;
        for (int y = 0; y < h; y++) {
            long at = (long) y * w;
            MemorySegment.copy(out, F32, at * 4, logit, 0, w);
            MemorySegment.copy(out, F32, (plane + at) * 4, up, 0, w);
            MemorySegment.copy(out, F32, (2 * plane + at) * 4, down, 0, w);
            int start = runs;
            float py = (y + 0.5f) * STRIDE;
            for (int x = 0; x < w; x++) {
                if (!(logit[x] > 0)) {
                    continue;
                }
                int x0 = x;
                double top = 0, bottom = 0, prob = 0;
                for (; x < w && logit[x] > 0; x++) {
                    top += py - up[x];
                    bottom += py + down[x];
                    prob += 1 / (1 + Math.exp(-logit[x]));
                }
                if (runs == k.from.length) {
                    growRuns(k, runs + 1);
                }
                k.from[runs] = k.left[runs] = x0;
                k.to[runs] = k.right[runs] = x;
                k.area[runs] = x - x0;
                k.top[runs] = top;
                k.bottom[runs] = bottom;
                k.prob[runs] = prob;
                k.parent[runs] = runs;
                while (above < aboveEnd && k.to[above] <= x0) {
                    above++;
                }
                for (int a = above; a < aboveEnd && k.from[a] < x; a++) {
                    join(k.parent, a, runs);
                }
                runs++;
            }
            above = start;
            aboveEnd = runs;
        }
        // A root has the lowest index of its component: it comes before the runs added to it.
        int n = 0;
        for (int r = 0; r < runs; r++) {
            int p = root(k.parent, r);
            if (p == r) {
                n++;
                continue;
            }
            k.area[p] += k.area[r];
            k.left[p] = Math.min(k.left[p], k.left[r]);
            k.right[p] = Math.max(k.right[p], k.right[r]);
            k.top[p] += k.top[r];
            k.bottom[p] += k.bottom[r];
            k.prob[p] += k.prob[r];
        }
        k.setBoxes(n);
        n = 0;
        for (int r = 0; r < runs; r++) {
            if (k.parent[r] != r || k.area[r] < MIN_AREA) {
                continue;
            }
            double y0 = k.top[r] / k.area[r], y1 = k.bottom[r] / k.area[r], ex = X_SHRINK * Math.max(1.0, y1 - y0);
            int b = 5 * n++;
            k.boxes[b] = (float) (k.left[r] * STRIDE - ex);
            k.boxes[b + 1] = (float) y0;
            k.boxes[b + 2] = (float) (k.right[r] * STRIDE + ex);
            k.boxes[b + 3] = (float) y1;
            k.boxes[b + 4] = (float) (k.prob[r] / k.area[r]);
        }
        k.n = n;
    }

    private static void growRuns(Worker k, int len) {
        len = Math.max(len, 1024);
        k.from = Worker.keep(k.from, len);
        k.to = Worker.keep(k.to, len);
        k.parent = Worker.keep(k.parent, len);
        k.area = Worker.keep(k.area, len);
        k.left = Worker.keep(k.left, len);
        k.right = Worker.keep(k.right, len);
        k.top = Worker.keep(k.top, len);
        k.bottom = Worker.keep(k.bottom, len);
        k.prob = Worker.keep(k.prob, len);
    }

    private static int root(int[] parent, int i) {
        while (parent[i] != i) {
            i = parent[i] = parent[parent[i]];
        }
        return i;
    }

    private static void join(int[] parent, int a, int b) {
        a = root(parent, a);
        b = root(parent, b);
        parent[Math.max(a, b)] = Math.min(a, b);
    }

    static double medianHeight(Worker k) {
        float[] v = k.heights = Worker.fit(k.heights, k.n);
        for (int i = 0; i < k.n; i++) {
            v[i] = k.boxes[i * 5 + 3] - k.boxes[i * 5 + 1];
        }
        Arrays.sort(v, 0, k.n);
        return k.n % 2 == 1 ? v[k.n / 2] : (v[k.n / 2 - 1] + v[k.n / 2]) / 2;
    }

    /** From detector pixels to page pixels, inside the page. */
    static void toPage(Worker k, int w, int h) {
        float s = (float) k.scale;
        for (int i = 0; i < k.n * 5; i += 5) {
            for (int j = 0; j < 4; j++) {
                k.boxes[i + j] = Math.clamp(k.boxes[i + j] / s, 0f, j % 2 == 0 ? w : h);
            }
        }
    }

    /** Sorts the boxes in reading order: rows from the top, each from the left. */
    static void order(Worker k) {
        int n = k.n;
        float[] b = k.boxes;
        int[] o = k.order = Worker.fit(k.order, n);
        for (int i = 0; i < n; i++) {
            int j = i;
            for (; j > 0 && byMiddle(b, i, o[j - 1]); j--) {
                o[j] = o[j - 1];
            }
            o[j] = i;
        }
        for (int s = 0, e; s < n; s = e) {
            int a = o[s] * 5;
            for (e = s + 1; e < n; e++) {
                int c = o[e] * 5;
                double both = Math.min((double) b[a + 3], b[c + 3]) - Math.max((double) b[a + 1], b[c + 1]);
                if (!(both > 0.5 * Math.min((double) b[a + 3] - b[a + 1], (double) b[c + 3] - b[c + 1]))) {
                    break;
                }
            }
            for (int i = s + 1; i < e; i++) {
                int v = o[i], j = i;
                for (; j > s && byLeft(b, v, o[j - 1]); j--) {
                    o[j] = o[j - 1];
                }
                o[j] = v;
            }
        }
        k.sorted = Worker.keep(k.sorted, n * 5);
        for (int i = 0; i < n; i++) {
            System.arraycopy(b, o[i] * 5, k.sorted, i * 5, 5);
        }
        k.boxes = k.sorted;
        k.sorted = b;
    }

    private static boolean byMiddle(float[] b, int i, int j) {
        double p = (double) b[i * 5 + 1] + b[i * 5 + 3], q = (double) b[j * 5 + 1] + b[j * 5 + 3];
        return p != q ? p < q : byLeft(b, i, j);
    }

    private static boolean byLeft(float[] b, int i, int j) {
        return b[i * 5] != b[j * 5] ? b[i * 5] < b[j * 5] : b[i * 5 + 1] < b[j * 5 + 1];
    }
}
