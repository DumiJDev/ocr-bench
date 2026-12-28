package ocr;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import java.io.IOException;
import java.io.InputStream;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executors;
import java.util.concurrent.FutureTask;
import java.util.concurrent.Semaphore;

/** POST /ocr and GET /health. Virtual threads do the I/O; a fixed set of workers does the pages. */
final class Server {
    private static final long MAX_BODY = 64L << 20;

    private static final class Job {
        final Buf body = new Buf();
        long len;
        int status = 200;
        byte[] reply;
        final CountDownLatch done = new CountDownLatch(1);
    }

    private final Pipeline pipeline;
    private final BlockingQueue<Job> jobs;
    /** One per page in the service, running or waiting. */
    private final Semaphore places;
    private final HttpServer http;

    Server(Pipeline pipeline, String host, int port, int workers, int queue) throws IOException {
        this.pipeline = pipeline;
        jobs = new ArrayBlockingQueue<>(workers + queue);
        places = new Semaphore(workers + queue);
        for (int i = 0; i < workers; i++) {
            Thread.ofPlatform().daemon().name("ocr-" + i).start(this::work);
        }
        http = HttpServer.create(new InetSocketAddress(host, port), 1024);
        http.createContext("/ocr", this::ocr);
        http.createContext("/health", x -> send(x, 200, "ok"));
        http.setExecutor(Executors.newVirtualThreadPerTaskExecutor());
        http.start();
    }

    int port() {
        return http.getAddress().getPort();
    }

    void stop() {
        http.stop(0);
    }

    private void work() {
        Worker k = new Worker();
        while (true) {
            Job j;
            try {
                j = jobs.take();
            } catch (InterruptedException e) {
                return;
            }
            try {
                j.reply = pipeline.run(k, j.body.seg, j.len);
            } catch (BadImage e) {
                j.status = 400;
                j.reply = error(e.getMessage());
            } catch (Throwable t) {
                t.printStackTrace();
                j.status = 500;
                j.reply = error("internal error");
            }
            j.done.countDown();
        }
    }

    private static byte[] error(String m) {
        return ("{\"error\":\"" + m + "\"}").getBytes(StandardCharsets.UTF_8);
    }

    private void ocr(HttpExchange x) throws IOException {
        if (!x.getRequestMethod().equals("POST")) {
            send(x, 405, "POST only");
            return;
        }
        if (!places.tryAcquire()) {
            byte[] sink = new byte[16384];
            InputStream in = x.getRequestBody();
            while (in.read(sink) >= 0) { }
            send(x, 503, "queue full");
            return;
        }
        Job j = new Job();
        try {
            if (read(x, j)) {
                jobs.add(j);
                j.done.await();
                send(x, j.status, j.reply);
            } else {
                send(x, 400, "body too large");
            }
        } catch (InterruptedException e) {
            throw new IOException(e);
        } finally {
            j.body.free();
            places.release();
        }
    }

    private static boolean read(HttpExchange x, Job j) throws IOException {
        String length = x.getRequestHeaders().getFirst("Content-Length");
        long expected = length == null ? 0 : Long.parseLong(length);
        if (expected > MAX_BODY) {
            return false;
        }
        j.body.ensure(Math.max(64, expected));
        byte[] part = new byte[16384];
        InputStream in = x.getRequestBody();
        for (int n; (n = in.read(part)) >= 0; j.len += n) {
            while (j.len + n > j.body.size()) {
                if (j.body.size() >= MAX_BODY) {
                    return false;
                }
                j.body.grow(j.len);
            }
            MemorySegment.copy(part, 0, j.body.seg, ValueLayout.JAVA_BYTE, j.len, n);
        }
        return true;
    }

    private static void send(HttpExchange x, int status, String text) throws IOException {
        send(x, status, status == 200 ? text.getBytes(StandardCharsets.UTF_8) : error(text));
    }

    private static void send(HttpExchange x, int status, byte[] body) throws IOException {
        x.getResponseHeaders().set("Content-Type", "application/json");
        x.sendResponseHeaders(status, body.length);
        try (var out = x.getResponseBody()) {
            out.write(body);
        }
    }

    private static int env(String name, int otherwise) {
        String v = System.getenv(name);
        return v == null ? otherwise : Integer.parseInt(v);
    }

    static Path library() {
        return Path.of(System.getenv().getOrDefault("ORT_LIB", "/opt/ort/libonnxruntime.so"));
    }

    /** Reads the metadata on a thread of its own. */
    static FutureTask<Vocab> vocab(Path models) {
        var task = new FutureTask<>(() -> Vocab.load(models.resolve("meta.json")));
        Thread.ofPlatform().daemon().start(task);
        return task;
    }

    public static void main(String[] args) throws Exception {
        Path models = Path.of(System.getenv().getOrDefault("MODEL_DIR", "/models"));
        // The runtime spends its time in native code, so the metadata is read beside it.
        var vocab = vocab(models);
        Ort ort = new Ort(library(), models, env("INTRA_THREADS", 1));
        Pipeline p = new Pipeline(vocab.get(), ort);
        new Server(p, System.getenv().getOrDefault("HOST", "0.0.0.0"), env("PORT", 8080), env("WORKERS", 4), env("QUEUE", 64));
    }
}
