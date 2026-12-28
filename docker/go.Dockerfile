FROM golang:1-bookworm AS build
WORKDIR /src/go
COPY vendor/ort /src/vendor/ort
COPY go ./
ENV GOEXPERIMENT=simd GOAMD64=v3 CGO_CFLAGS="-O3 -march=x86-64-v3"
# go/default.pgo, when there is one, is used without asking. tools/pgo.sh passes the tag that records it.
ARG TAGS=
RUN go build -pgo=$([ -z "$TAGS" ] && echo auto || echo off) -tags "$TAGS" -trimpath -ldflags="-s -w" -o /ocr .

FROM debian:bookworm-slim
COPY --from=build /ocr /app/ocr
COPY vendor/ort/lib/libonnxruntime.so /opt/ort/libonnxruntime.so.1
ENV MALLOC_ARENA_MAX=2 ORT_DISABLE_TELEMETRY=1
USER 65532
EXPOSE 8080
ENTRYPOINT ["/app/ocr"]
