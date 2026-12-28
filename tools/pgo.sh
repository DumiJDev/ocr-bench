#!/usr/bin/env bash
# Records a profile of each compiled variant under the benchmark's own load, for the normal image builds to use.
# usage: tools/pgo.sh [java] [rust] [go]
set -uo pipefail
cd "$(dirname "$0")/.."
: "${MODELS:=$(ls -d ~/.cache/huggingface/hub/models--datalab-to--indra-ocr/snapshots/a04fa100e778192aa54d040a983983c6d3ee4ce5)}"
NET=ocr-bench-check
docker network inspect $NET >/dev/null 2>&1 || docker network create --internal $NET >/dev/null
MOUNTS=$(for f in det.onnx rec.onnx meta.json; do printf -- '-v %s:/models/%s:ro ' "$(realpath "$MODELS/$f")" "$f"; done)
OUT=$(mktemp -d); trap 'rm -rf "$OUT"' EXIT

load() { # variant: runs its profiling image under load until it has written the profile
  local id ip
  mkdir -p "$OUT/$1"
  id=$(docker run -d --init --network $NET --memory 2g --cpus 4 -u "$(id -u):$(id -g)" -v "$OUT/$1:/out" -w /out -e PROFILE_SECONDS=60 $MOUNTS "ocr-bench/$1-profiling" ${2:-}) || return 1
  ip=$(docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' "$id")
  for _ in $(seq 100); do curl -fs -m 1 "http://$ip:8080/health" >/dev/null && break; sleep 0.1; done
  docker run --rm --network $NET -v "$PWD/corpus:/corpus:ro" ocr-bench/loadgen -url "http://$ip:8080" -c 4 -warmup 45s -passes 1 | cut -c1-120
  # Java writes its profile when asked to stop, the others by themselves.
  if [ "$1" = java-native ]; then docker stop -t 30 "$id" >/dev/null; else timeout 60 docker wait "$id" >/dev/null; fi
  docker logs "$id" 2>&1 | tail -5; docker rm -f "$id" >/dev/null; ls -la "$OUT/$1"
}
build() { local v=$1; shift; timeout 600 docker build -q -f "docker/$v.Dockerfile" -t "ocr-bench/$v-profiling" "$@" . ; }
java_() {
  build java-native --build-arg "PGO=--pgo-instrument --install-exit-handlers" && load java-native -XX:ProfilesDumpFile=/out/ocr.iprof \
    && cp "$OUT/java-native/ocr.iprof" java/pgo/
}
rust_() {
  # The tool that merges profiles is a large download: fetched once, and before the profile is recorded.
  local tool=~/.cache/ocr-bench/llvm-profdata
  [ -x $tool ] || { mkdir -p ~/.cache/ocr-bench; docker run --rm -v ~/.cache/ocr-bench:/cache rust:1-bookworm sh -c 'rustup component add llvm-tools \
    && install -m 755 $(rustc --print sysroot)/lib/rustlib/x86_64-unknown-linux-gnu/bin/llvm-profdata /cache/' || return 1; }
  build rust --build-arg "PGO=-Cprofile-generate=/out --cfg profiling" && load rust \
    && docker run --rm -v "$OUT/rust:/out" -v $tool:/llvm-profdata:ro rust:1-bookworm sh -c 'export LD_LIBRARY_PATH=$(rustc --print sysroot)/lib
         /llvm-profdata merge -o /out/ocr.profdata /out/*.profraw && chmod a+r /out/ocr.profdata' \
    && cp "$OUT/rust/ocr.profdata" rust/pgo/
}
go_() { build go --build-arg TAGS=profiling && load go && cp "$OUT/go/go.pgo" go/default.pgo; }
[ $# -gt 0 ] || set -- java rust go
pids=(); for t in "$@"; do ("${t}_" 2>&1 | sed "s/^/[$t] /"; exit "${PIPESTATUS[0]}") & pids+=($!); done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done; exit $rc
