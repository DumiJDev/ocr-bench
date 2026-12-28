# Java 27. By default a JVM that never starts C2, with the loops written for C1 and without the Vector API.
#   docker build -f docker/java-jvm.Dockerfile -t ocr-bench/java-jvm .
#   docker build -f docker/java-jvm.Dockerfile -t ocr-bench/java-jvm-c2 --build-arg KERNELS=vector \
#     --build-arg MODULES=,jdk.incubator.vector --build-arg JIT="--add-modules=jdk.incubator.vector -XX:ReservedCodeCacheSize=32m" .
# The Rust image is here for its binutils, already on the machine: jlink strips with objcopy.
FROM rust:1-bookworm AS build
COPY --from=amazoncorretto:27 /usr/lib/jvm/java-27-amazon-corretto /opt/jdk
ENV PATH=/opt/jdk/bin:$PATH
ARG KERNELS=c1 MODULES=
WORKDIR /src
COPY java/src java
RUN javac $([ -z "$MODULES" ] || echo --add-modules "${MODULES#,}") -g:none -Xlint:all,-restricted,-serial,-incubating -Werror -d classes java/main/java/ocr/*.java java/$KERNELS/java/ocr/*.java \
 && jar --create --file ocr.jar -C classes . \
 && jlink --add-modules java.base,jdk.httpserver$MODULES --strip-debug --no-header-files --no-man-pages --output /jre

FROM debian:bookworm-slim
ARG JIT="-XX:TieredStopAtLevel=1 -XX:CICompilerCount=1 -XX:ReservedCodeCacheSize=16m"
COPY --from=build /jre /opt/jre
COPY --from=build /src/ocr.jar /app/ocr.jar
COPY vendor/ort/lib/libonnxruntime.so /opt/ort/libonnxruntime.so
ENV MALLOC_ARENA_MAX=2 ORT_DISABLE_TELEMETRY=1
# One place for the flags: the AOT cache is only valid with the ones it was made with.
# Relocating that cache at every start would copy 6 MB of it into private memory.
ENV JDK_JAVA_OPTIONS="$JIT -XX:+UseSerialGC -Xms8m -Xmx64m -Xss512k -XX:-UsePerfData -XX:+UnlockDiagnosticVMOptions -XX:ArchiveRelocationMode=0 --enable-native-access=ALL-UNNAMED -Dsun.net.httpserver.nodelay=true"
RUN /opt/jre/bin/java -XX:AOTCacheOutput=/app/ocr.aot -cp /app/ocr.jar ocr.Train
USER 65532
EXPOSE 8080
ENTRYPOINT ["/opt/jre/bin/java", "-XX:AOTCache=/app/ocr.aot", "-cp", "/app/ocr.jar", "ocr.Server"]
