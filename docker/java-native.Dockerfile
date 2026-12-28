# The Rust image is here for its C toolchain, already on the machine: native-image links with gcc.
FROM rust:1-bookworm AS classes
ADD vendor/graalvm.tar.gz /opt/
RUN ln -s /opt/graalvm-jdk-25* /opt/graalvm
ENV PATH=/opt/graalvm/bin:$PATH
WORKDIR /src
COPY java/src java
COPY java/src/main/resources classes
RUN javac --add-modules jdk.incubator.vector -Xlint:all,-restricted,-serial,-incubating -Werror -d classes java/main/java/ocr/*.java java/vector/java/ocr/*.java

# By default the profile in java/pgo is used when there is one. tools/pgo.sh passes the flags that record it.
FROM classes AS build
ARG PGO=
COPY java/pgo* /pgo/
RUN if [ -z "$PGO" ] && [ -f /pgo/ocr.iprof ]; then PGO=--pgo=/pgo/ocr.iprof; fi && native-image -J-Xmx4g -O3 -march=x86-64-v3 --gc=serial --no-fallback --enable-native-access=ALL-UNNAMED -R:MaxHeapSize=64m \
  --add-modules jdk.incubator.vector -H:+UnlockExperimentalVMOptions -H:+VectorAPISupport -H:-UnlockExperimentalVMOptions \
  $PGO -cp classes ocr.Server /ocr

FROM debian:bookworm-slim
COPY --from=build /ocr /app/ocr
COPY vendor/ort/lib/libonnxruntime.so /opt/ort/libonnxruntime.so
ENV MALLOC_ARENA_MAX=2 ORT_DISABLE_TELEMETRY=1
USER 65532
EXPOSE 8080
ENTRYPOINT ["/app/ocr", "-Dsun.net.httpserver.nodelay=true"]
