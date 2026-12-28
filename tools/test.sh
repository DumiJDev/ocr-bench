#!/usr/bin/env bash
# Unit tests of the given languages (default: all), side by side. usage: tools/test.sh [java] [rust] [go] [loadgen]
set -uo pipefail
cd "$(dirname "$0")/.."
: "${MODELS:=$(ls -d ~/.cache/huggingface/hub/models--datalab-to--indra-ocr/snapshots/a04fa100e778192aa54d040a983983c6d3ee4ce5)}"
dock() { # image, workdir, command
  docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -e ORT_DISABLE_TELEMETRY=1 -e MODEL_DIR=/models -v "$PWD:/p" -w "/p/$2" \
    -v "$HOME/.cache/ocr-bench:/cache" -e CARGO_HOME=/cache/cargo -e CARGO_TARGET_DIR=/cache/target -e GOPATH=/cache/go -e GOCACHE=/cache/gobuild \
    -v "$(realpath "$MODELS/meta.json"):/models/meta.json:ro" "$1" sh -c "mkdir -p /tmp/ort && ln -s /p/vendor/ort/lib/libonnxruntime.so /tmp/ort/libonnxruntime.so.1 && export LD_LIBRARY_PATH=/tmp/ort && $3"
}
# on the JDK the service runs on, taken from its image
JDK=~/.cache/ocr-bench/jdk27
java_() { [ -x $JDK/bin/java ] || { mkdir -p ~/.cache/ocr-bench; id=$(docker create amazoncorretto:27); docker cp -qL "$id:/usr/lib/jvm/java-27-amazon-corretto" $JDK; docker rm "$id" >/dev/null; }
  export JAVA_HOME=$JDK
  (cd java && for k in c1 vector; do MODEL_DIR=$MODELS mvn -q test -Dkernels=$k 2>&1 | grep -vE '^\s+at |^$' | head -40; [ "${PIPESTATUS[0]}" = 0 ] || exit 1; echo "$k ok"; done); }
rust_() { dock rust:1-bookworm rust "export RUSTFLAGS=-Ctarget-cpu=x86-64-v3 RUSTDOCFLAGS=-Ctarget-cpu=x86-64-v3; cargo test --release --offline -q" ; }
go_() { dock golang:1-bookworm go "GOEXPERIMENT=simd GOAMD64=v3 go vet . && GOEXPERIMENT=simd GOAMD64=v3 go test -count=1 ." ; }
loadgen_() { dock golang:1-bookworm bench/loadgen "go vet . && go test -count=1 ." ; }
mkdir -p ~/.cache/ocr-bench
[ $# -gt 0 ] || set -- java rust go loadgen
pids=(); for t in "$@"; do ("${t}_" 2>&1 | sed "s/^/[$t] /"; exit "${PIPESTATUS[0]}") & pids+=($!); done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done; exit $rc
