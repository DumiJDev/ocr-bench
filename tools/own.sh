#!/usr/bin/env bash
# Each language's own work without the models, one after the other on one CPU. usage: tools/own.sh [java] [rust] [go]
set -uo pipefail
cd "$(dirname "$0")/.."
CPU=${CPU:-6}
box() { docker run --rm --cpuset-cpus "$CPU" -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/p" -w "/p/$2" -v "$HOME/.cache/ocr-bench:/cache" \
  -e CARGO_HOME=/cache/cargo -e CARGO_TARGET_DIR=/cache/target -e GOPATH=/cache/go -e GOCACHE=/cache/gobuild "$1" sh -c \
  "mkdir -p /tmp/ort && ln -s /p/vendor/ort/lib/libonnxruntime.so /tmp/ort/libonnxruntime.so.1 && export LD_LIBRARY_PATH=/tmp/ort && $3"; }
# KERNELS=vector JAVA_X="--add-modules jdk.incubator.vector" for the C2 version
java_() { (cd java && taskset -c "$CPU" java -XX:+UseSerialGC -Xmx64m --enable-native-access=ALL-UNNAMED ${JAVA_X:--XX:TieredStopAtLevel=1} \
  -cp target/${KERNELS:-c1}/classes:target/${KERNELS:-c1}/test-classes ocr.OwnBench); }
go_() { box golang:1-bookworm go "GOEXPERIMENT=simd GOAMD64=v3 ${GO_X:-} OWN=1 ./own.test -test.run TestOwn -test.v" | grep decode; }
rust_() { box rust:1-bookworm rust "RUSTFLAGS=-Ctarget-cpu=x86-64-v3 cargo test --release --offline -q --test own -- --ignored --nocapture" | grep decode; }
# compile first, on all CPUs
for l in "${@:-java rust go}"; do for t in $l; do case $t in
  java) (cd java && mvn -q test-compile -Dkernels=${KERNELS:-c1} 2>&1 | tail -5) ;;
  go) CPU=0-15 box golang:1-bookworm go "GOEXPERIMENT=simd GOAMD64=v3 ${GO_X:-} go test -c -o own.test ." ;;
  rust) CPU=0-15 box rust:1-bookworm rust "RUSTFLAGS=-Ctarget-cpu=x86-64-v3 cargo test --release --offline -q --no-run" ;;
esac; done; done
for l in "${@:-java rust go}"; do for t in $l; do "${t}_" | sed "s/^/$t\t/"; done; done
rm -f go/own.test
