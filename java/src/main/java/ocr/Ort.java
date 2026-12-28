package ocr;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_LONG;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.nio.file.Path;

/** ONNX Runtime through its C API: no JNI layer, and no copy of the tensors. */
final class Ort implements Infer {
    /** Places in the OrtApi table; checked against the C header by OrtOffsetsTest. */
    enum Fn {
        GetErrorMessage(2), CreateEnv(3), CreateSession(7), Run(9), CreateSessionOptions(10), DisableCpuMemArena(19),
        SetSessionGraphOptimizationLevel(23), SetIntraOpNumThreads(24), SetInterOpNumThreads(25), CreateTensorWithDataAsOrtValue(49),
        GetTensorMutableData(51), GetDimensionsCount(61), GetDimensions(62), GetTensorTypeAndShape(65), CreateCpuMemoryInfo(69),
        ReleaseStatus(93), ReleaseValue(96), ReleaseTensorTypeAndShapeInfo(99), ReleaseSessionOptions(100);

        final int index;

        Fn(int index) {
            this.index = index;
        }
    }

    private static final int API_VERSION = 32, WARNING = 2, ENABLE_ALL = 99, FLOAT = 1, INT64 = 7;

    private final MemorySegment getErrorMessage, run, createTensor, tensorData, tensorShape, dimCount, dims, releaseStatus, releaseValue, releaseShape;
    // Addresses of what the runtime made, and of the lists of names. They live as long as the process.
    private final long memory, detIn, detOut, recIn, recOut;
    private long det, rec;

    // Layout of Worker.pointers: inputs [2], outputs [3], one result pointer, dimensions [4]
    private static final long OUTS = 16, RESULT = 40, DIMS = 48, POINTERS = 80;

    /** models may be null: the runtime is loaded and set up, without sessions. */
    Ort(Path library, Path models, int threads) {
        Arena arena = Arena.global();
        MemorySegment base = MemorySegment.ofAddress(Native.call(SymbolLookup.libraryLookup(library, arena).findOrThrow("OrtGetApiBase"), 0));
        MemorySegment getApi = base.reinterpret(16).get(ADDRESS, 0);
        MemorySegment api = MemorySegment.ofAddress(Native.call(getApi, API_VERSION));
        if (api.address() == 0) {
            throw new IllegalStateException("ONNX Runtime without API version " + API_VERSION);
        }
        MemorySegment table = api.reinterpret(8L * 128);
        getErrorMessage = at(table, Fn.GetErrorMessage);
        run = at(table, Fn.Run);
        createTensor = at(table, Fn.CreateTensorWithDataAsOrtValue);
        tensorData = at(table, Fn.GetTensorMutableData);
        tensorShape = at(table, Fn.GetTensorTypeAndShape);
        dimCount = at(table, Fn.GetDimensionsCount);
        dims = at(table, Fn.GetDimensions);
        releaseStatus = at(table, Fn.ReleaseStatus);
        releaseValue = at(table, Fn.ReleaseValue);
        releaseShape = at(table, Fn.ReleaseTensorTypeAndShapeInfo);
        MemorySegment out = arena.allocate(JAVA_LONG);
        check(Native.call(at(table, Fn.CreateEnv), WARNING, arena.allocateFrom("ocr").address(), out.address(), 0));
        long env = out.get(JAVA_LONG, 0);
        check(Native.call(at(table, Fn.CreateSessionOptions), out.address()));
        long options = out.get(JAVA_LONG, 0);
        check(Native.call(at(table, Fn.SetIntraOpNumThreads), options, threads));
        check(Native.call(at(table, Fn.SetInterOpNumThreads), options, 1));
        check(Native.call(at(table, Fn.SetSessionGraphOptimizationLevel), options, ENABLE_ALL));
        check(Native.call(at(table, Fn.DisableCpuMemArena), options));
        check(Native.call(at(table, Fn.CreateCpuMemoryInfo), 0, 0, out.address(), 0));
        memory = out.get(JAVA_LONG, 0);
        if (models != null) {
            // Both models at once: this is most of the start-up time.
            MemorySegment create = at(table, Fn.CreateSession);
            var second = new Model(create, env, options, models.resolve("rec.onnx"));
            second.start();
            var first = new Model(create, env, options, models.resolve("det.onnx"));
            first.run();
            try {
                second.join();
            } catch (InterruptedException e) {
                throw new IllegalStateException(e);
            }
            check(first.status);
            check(second.status);
            det = first.session;
            rec = second.session;
        }
        Native.call(at(table, Fn.ReleaseSessionOptions), options);
        detIn = names(arena, "x");
        detOut = names(arena, "out");
        recIn = names(arena, "x", "widths");
        recOut = names(arena, "ids", "lengths", "logits");
    }

    /** Opens one model. A class, not a lambda: the AOT cache only keeps the lambdas that ran in training. */
    private static final class Model extends Thread {
        private final MemorySegment create, path;
        private final long env, options;
        long session, status;

        Model(MemorySegment create, long env, long options, Path path) {
            super(null, null, "model", 0, false);
            this.create = create;
            this.env = env;
            this.options = options;
            this.path = Arena.global().allocateFrom(path.toString());
        }

        @Override
        public void run() {
            MemorySegment out = Arena.global().allocate(JAVA_LONG);
            status = Native.call(create, env, path.address(), options, out.address());
            session = out.get(JAVA_LONG, 0);
        }
    }

    private static MemorySegment at(MemorySegment table, Fn f) {
        return table.getAtIndex(ADDRESS, f.index);
    }

    private static long names(Arena a, String... names) {
        MemorySegment s = a.allocate(ADDRESS, names.length);
        for (int i = 0; i < names.length; i++) {
            s.setAtIndex(ADDRESS, i, a.allocateFrom(names[i]));
        }
        return s.address();
    }

    private void check(long status) {
        if (status != 0) {
            String text = MemorySegment.ofAddress(Native.call(getErrorMessage, status)).reinterpret(Long.MAX_VALUE).getString(0);
            Native.call(releaseStatus, status);
            throw new IllegalStateException("ONNX Runtime: " + text);
        }
    }

    private void input(MemorySegment p, long at, MemorySegment data, long bytes, int type, int rank) {
        check(Native.call(createTensor, memory, data.address(), bytes, p.address() + DIMS, rank, type, p.address() + at, 0));
    }

    private void run(Worker k, long session, long in, int nIn, long out, int nOut) {
        MemorySegment p = k.pointers.seg;
        p.asSlice(OUTS, 24).fill((byte) 0);
        try {
            check(Native.call(run, session, 0, in, p.address(), nIn, out, nOut, p.address() + OUTS));
        } finally {
            for (int i = 0; i < nIn; i++) {
                Native.call(releaseValue, p.getAtIndex(JAVA_LONG, i));
            }
        }
    }

    /** Output i's data; its dimensions go to DIMS. */
    private MemorySegment output(MemorySegment p, int i, int elementBytes) {
        long value = p.get(JAVA_LONG, OUTS + 8L * i), result = p.address() + RESULT;
        check(Native.call(tensorShape, value, result));
        long info = p.get(JAVA_LONG, RESULT);
        check(Native.call(dimCount, info, result));
        long rank = p.get(JAVA_LONG, RESULT), n = elementBytes;
        check(Native.call(dims, info, p.address() + DIMS, rank, 0));
        Native.call(releaseShape, info);
        for (int d = 0; d < rank; d++) {
            n *= p.get(JAVA_LONG, DIMS + 8L * d);
        }
        check(Native.call(tensorData, value, result));
        return MemorySegment.ofAddress(p.get(JAVA_LONG, RESULT)).reinterpret(n);
    }

    private static void shape(MemorySegment p, long a, long b, long c, long d) {
        p.set(JAVA_LONG, DIMS, a);
        p.set(JAVA_LONG, DIMS + 8, b);
        p.set(JAVA_LONG, DIMS + 16, c);
        p.set(JAVA_LONG, DIMS + 24, d);
    }

    @Override
    public void det(Worker k, int h, int w) {
        MemorySegment p = k.pointers.ensure(POINTERS);
        shape(p, 1, 1, h, w);
        input(p, 0, k.tensor.seg, 4L * h * w, FLOAT, 4);
        run(k, det, detIn, 1, detOut, 1);
        k.det = output(p, 0, 4);
        k.detH = (int) p.get(JAVA_LONG, DIMS + 16);
        k.detW = (int) p.get(JAVA_LONG, DIMS + 24);
    }

    @Override
    public void rec(Worker k, int b, int w) {
        MemorySegment p = k.pointers.ensure(POINTERS);
        shape(p, b, 1, Crop.HEIGHT, w);
        input(p, 0, k.tensor.seg, 4L * b * Crop.HEIGHT * w, FLOAT, 4);
        input(p, 8, k.widths.seg, 8L * b, INT64, 1);
        run(k, rec, recIn, 2, recOut, 3);
        k.ids = output(p, 0, 8);
        k.lengths = output(p, 1, 8);
        k.logits = output(p, 2, 4);
        k.steps = (int) p.get(JAVA_LONG, DIMS + 8);
        k.classes = (int) p.get(JAVA_LONG, DIMS + 16);
    }

    @Override
    public void release(Worker k) {
        MemorySegment p = k.pointers.seg;
        k.det = k.ids = k.lengths = k.logits = MemorySegment.NULL;
        for (long at = OUTS; at < RESULT && p.byteSize() > 0; at += 8) {
            long value = p.get(JAVA_LONG, at);
            if (value != 0) {
                Native.call(releaseValue, value);
                p.set(JAVA_LONG, at, 0);
            }
        }
    }

    /** Creates a tensor over the worker's memory and reads it back: every call but Run, without models. */
    void selfTest(Worker k) {
        MemorySegment p = k.pointers.ensure(POINTERS);
        k.tensor.ensure(64);
        shape(p, 1, 1, 4, 4);
        input(p, OUTS, k.tensor.seg, 64, FLOAT, 4);
        p.asSlice(OUTS + 8, 16).fill((byte) 0);
        output(p, 0, 4);
        release(k);
    }
}
