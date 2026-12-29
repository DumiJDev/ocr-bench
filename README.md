# ocr-bench

The same OCR service in Java (JVM 27 without the C2 compiler, JVM 27 with C2, and native with GraalVM), Rust and Go, measured side by side. The question:
with well-tuned Java, how far ahead are Rust and Go in latency, throughput and memory?

The service takes a PNG page on `POST /ocr` and returns the lines of text, with position and confidence, as JSON.

## Results

Measured on 28 and 29 December 2026 on a shared VPS (AMD EPYC, service on 4 CPUs). Median of 5 rounds, 75 measurements, 0 errors.
Full report, with the ranges: [results/20261228-232516/report.md](results/20261228-232516/report.md) (in Portuguese).

| variant | pages/s, 1 / 4 / 8 clients | p50 / p95 with 4 clients, ms | own code with 4 clients, ms | memory idle / peak with 4 clients, MB |
|---|---|---|---|---|
| Rust | 1.27 / 3.95 / 4.24 | 623 / 3204 | 32.9 | 20 / 594 |
| Go | 1.25 / 4.03 / 4.47 | 660 / 2988 | 43.9 | 21 / 640 |
| Java 27 with C2 | 1.20 / 3.75 / 4.31 | 652 / 2854 | 47.4 | 45 / 674 |
| Java native | 1.13 / 3.40 / 4.21 | 743 / 3620 | 58.3 | 24 / 552 |
| Java 27 without C2 | 1.13 / 3.48 / 3.93 | 696 / 3476 | 115.2 | 42 / 568 |

- **On the whole page it is a tie:** in pages/s, p50 and p95, the ranges of the five variants overlap. The model takes almost all the time and is the same for all of them.
- **In its own code, Rust is the fastest.** With 4 clients, Go takes about 1.3 times as long as Rust, Java with C2 1.4, Java native 1.8 and Java without C2 3.5.
- **Removing C2 does not pay off:** the own code takes more than twice as long, and idle memory is almost the same.
- **When idle, the JVM uses about 25 MB more** than Rust and Go. Java native is on a par with them.
- The hypervisor took about 1 of the 6 CPUs during the run, so small differences mean nothing.

### Start-up

Measured separately on the same server, with 14 interleaved starts of each variant, until the port accepts connections:

| | Rust | Java native | Go | Java 27 without C2 | Java 27 with C2 |
|---|---|---|---|---|---|
| median, ms | 692 | 721 | 722 | 1012 | 1524 |
| middle half, ms | 443–789 | 574–869 | 459–961 | 864–1256 | 1134–1600 |

Opening the two models is the largest part in every variant. Both JVMs use the Java 27 AOT cache, but the one with C2 benefits only in part: the JVM turns
the rest off when an incubator module is present, and the Vector API is one.

## What this says about Java benchmarks, and what it does not

This project began with a suspicion: that many benchmarks make Java look worse than it is. No one else's benchmarks were analysed here, so
this does not prove that they are biased. What it did show is how easy it is to be misled, in either direction:

- **A hidden defect changes the conclusion.** C2 in Java 27 was leaving object allocations inside a Vector API loop. The answers were correct and nothing gave a warning,
  but reading the text took 42 ms instead of 6. Before we found it, Java looked faster without C2.
- **Configuration matters as much as the language.** Without C2, the same service spends more than twice as long in its own code.
- **Tuning only one side misleads too.** After Java had been tuned, a second round halved the time Go spends on cropping. A benchmark that
  stopped before that would have favoured Java.
- **The machine lies.** On this VPS the hypervisor takes about 1 of the 6 CPUs without declaring it. Without repeating the runs and showing the spread, any
  finishing order looked like a result.
- **What you measure decides who wins.** Here almost all the time goes to ONNX Runtime, which is the same for everyone. The tie on the whole page holds for services
  like this one, and there are many, but not for code where the language does all the work. For that, look at the own code column.

If you find a way to improve any of the variants, open an issue or a pull request. [docs/tuning.md](docs/tuning.md) (in Portuguese) lists what has already been tried.

## What is compared

The model is [Indra OCR](https://huggingface.co/datalab-to/indra-ocr). It is not an LLM: it is two small ONNX models, one that
finds the lines and one that reads them. All five variants call the **same** library, ONNX Runtime 1.32.0, with the same
options. That part takes most of the time and is the same for everyone, so the report separates two things:

- **the whole page**, which is what a user experiences;
- **own code only** (PNG, resizing, cropping, CTC decoding, JSON), which is where the languages differ. HTTP is not included
  here, only in the whole page.

| Java variant | JVM | Compilers | Hot loops |
|---|---|---|---|
| `java-jvm` | Corretto 27 | C1 only | `java/src/c1`: integers, 8 pixels per `long`, no Vector API |
| `java-jvm-c2` | Corretto 27 | C1 and C2 | `java/src/vector`: Vector API |
| `java-native` | Oracle GraalVM 25 (there is no version 27) | everything compiled ahead of time, with PGO | `java/src/vector` |

The rest of the Java code is the same in all three.

| | Java | Rust | Go |
|---|---|---|---|
| HTTP | the JDK's `HttpServer`, virtual threads | axum, single-threaded tokio | `net/http` |
| Calls to ONNX Runtime | FFM (`java.lang.foreign`), a single signature | FFI | cgo |
| Vector instructions | Vector API (incubator module), except in `java-jvm` | autovectorisation and `std::arch` | `simd/archsimd` (`GOEXPERIMENT=simd`) |
| PNG decompression | own; the JDK's zlib in `java-jvm` | `fdeflate` crate | own (the same algorithm) |
| Memory for pages and tensors | off-heap | off-heap | off-heap |
| PGO with the corpus | native variant only | yes | yes |

No Spring Boot or Javalin: there is very little HTTP work, and a framework would only add start-up time and memory to Java.

## Fairness rules

- The same algorithm everywhere, and an idea that helped one variant was carried over to the others ([docs/tuning.md](docs/tuning.md)). The exception is
  `java-jvm`: without C2 there are no vectors, so its loops arrive at the same pixels with integer arithmetic.
- Answers are checked before measuring: 32 pages, 898 lines, against the reference implementation in Python. A
  variant that gives a different answer is not measured.
- Same CPUs, same memory, 4 workers, 1 ONNX Runtime thread per page, target CPU x86-64-v3.
- Whole passes over the corpus are measured, so every variant is timed on the same pages.
- One variant at a time, in an order that rotates every round. Differences smaller than the spread count as a tie.

## Limitations

- The benchmark runs on a shared virtual machine with 6 CPUs and other applications running. The report shows how much CPU was used by other
  processes and how much the hypervisor gave to other tenants.
- The corpus is synthetic (`tools/make_corpus.py`): it does not measure OCR quality on real documents.
- The pipeline is one part of Indra OCR: it detects and reads lines. It does not do rotation, tables or column reading order.
- The PGO profile comes from the same corpus that is measured, in every variant that uses it.
- Java's Vector API and Go's `simd` are experimental and may change.

## Running it

You need Linux x86-64 with AVX2 and cgroups v2, Docker, Python 3, curl and [uv](https://docs.astral.sh/uv/). The test pages use the
DejaVu fonts (`fonts-dejavu-core` and `fonts-dejavu-extra`). The Java tests also need Maven and gcc; JDK 27 comes from the Corretto image.

```sh
tools/fetch_ort.sh; tools/fetch_crates.sh; tools/fetch_graalvm.sh   # dependencies, with checksums
uvx hf download datalab-to/indra-ocr --revision a04fa100e778192aa54d040a983983c6d3ee4ce5   # models; prints the folder at the end
uv run tools/make_corpus.py                                         # test pages
uv run tools/golden.py --models <folder with det.onnx, rec.onnx and meta.json>
tools/test.sh                                                       # unit tests for the three languages
for v in java-jvm java-native rust go loadgen; do docker build -f docker/$v.Dockerfile -t ocr-bench/$v .; done
                                                                    # java-jvm-c2: see the top of docker/java-jvm.Dockerfile
tools/check.sh java-jvm java-native rust go                         # answers match the reference
python3 bench/run.py                                                # about an hour, on an idle machine; --loadgen-cpus if you have fewer than 16 CPUs
python3 bench/report.py results/<date>
```

On a machine without Docker: `tools/export.sh` extracts the services from the images and `bench/run.py --bare dist` measures them.

`tools/pgo.sh` records new profiles and `tools/own.sh` measures only the own code, without the models. The models folder is looked up in the
Hugging Face cache (revision `a04fa100e778192aa54d040a983983c6d3ee4ce5`); `MODELS=<folder>` points to another one.

## Licences and telemetry

- The code in this repository is under the [MIT](LICENSE) licence. It does not cover what the code downloads: the models, ONNX Runtime, the JDK and GraalVM have their own.
- The Indra OCR weights have a modified OpenRAIL-M licence: free for research and personal use, **with restrictions on commercial
  use**. Read it before using this in a product. The weights are never copied into the images or into this repository.
- Oracle GraalVM uses the GFTC licence.
- The official build of ONNX Runtime 1.32.0 sends telemetry by default. Here it is turned off (`ORT_DISABLE_TELEMETRY=1`), and the
  measurements run on a network with no way out.
