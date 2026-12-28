FROM rust:1-bookworm AS build
WORKDIR /src/rust
COPY vendor/ort /src/vendor/ort
COPY vendor/cargo /src/vendor/cargo
RUN printf '[source.crates-io]\nreplace-with = "vendored"\n[source.vendored]\ndirectory = "/src/vendor/cargo"\n' > $CARGO_HOME/config.toml
COPY rust/Cargo.toml rust/Cargo.lock rust/build.rs ./
COPY rust/src src
# By default the profile in rust/pgo is used when there is one. tools/pgo.sh passes the flags that record it.
ARG PGO=
COPY rust/pgo* /pgo/
RUN if [ -z "$PGO" ] && [ -f /pgo/ocr.profdata ]; then PGO=-Cprofile-use=/pgo/ocr.profdata; fi \
 && RUSTFLAGS="-Ctarget-cpu=x86-64-v3 $PGO" cargo build --release --locked --offline -q && cp target/release/ocr /ocr

FROM debian:bookworm-slim
COPY --from=build /ocr /app/ocr
COPY vendor/ort/lib/libonnxruntime.so /opt/ort/libonnxruntime.so.1
ENV MALLOC_ARENA_MAX=2 ORT_DISABLE_TELEMETRY=1
USER 65532
EXPOSE 8080
ENTRYPOINT ["/app/ocr"]
