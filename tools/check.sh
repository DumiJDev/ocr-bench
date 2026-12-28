#!/usr/bin/env bash
# Runs tools/verify.py --strict-errors against the given variants, side by side, each in its own
# container without outbound network. A functional check: never a source of timings.
# usage: tools/check.sh java-jvm rust ...
set -uo pipefail
cd "$(dirname "$0")/.."
: "${MODELS:=$(ls -d ~/.cache/huggingface/hub/models--datalab-to--indra-ocr/snapshots/a04fa100e778192aa54d040a983983c6d3ee4ce5)}"
NET=ocr-bench-check
docker network inspect $NET >/dev/null 2>&1 || docker network create --internal $NET >/dev/null
# The Hugging Face cache holds links, so each model is mounted by its real path.
MOUNTS=$(for f in det.onnx rec.onnx meta.json; do printf -- '-v %s:/models/%s:ro ' "$(realpath "$MODELS/$f")" "$f"; done)
one() {
  local id ip rc=1
  id=$(docker run -d --init --network $NET --memory 2g --cpus 4 $MOUNTS "ocr-bench/$1") || return 1
  ip=$(docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' "$id")
  for _ in $(seq 100); do curl -fs -m 1 "http://$ip:8080/health" >/dev/null && break; sleep 0.1; done
  python3 tools/verify.py --url "http://$ip:8080" --strict-errors && rc=0
  docker logs "$id" 2>&1 | grep -v 'NOTE: Picked up' | tail -15
  docker rm -f "$id" >/dev/null
  return $rc
}
pids=(); for v in "$@"; do (one "$v" 2>&1 | sed "s/^/[$v] /"; exit "${PIPESTATUS[0]}") & pids+=($!); done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done; exit $rc
