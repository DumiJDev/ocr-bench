#!/usr/bin/env bash
# Official ONNX Runtime 1.32.0 into vendor/ort (header and library), shared by the four builds.
set -euo pipefail
cd "$(dirname "$0")/.."
V=1.32.0
[ -f "vendor/ort/lib/libonnxruntime.so" ] && exit 0
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
curl -fsSL -o "$T/ort.tgz" "https://github.com/microsoft/onnxruntime/releases/download/v$V/onnxruntime-linux-x64-$V.tgz"
if [ -f tools/ort.sha256 ]; then (cd "$T" && sha256sum -c "$OLDPWD/tools/ort.sha256"); fi
tar -xzf "$T/ort.tgz" -C "$T"
mkdir -p vendor/ort/include vendor/ort/lib
cp "$T"/onnxruntime-linux-x64-$V/include/*.h vendor/ort/include/
cp -L "$T"/onnxruntime-linux-x64-$V/lib/libonnxruntime.so vendor/ort/lib/libonnxruntime.so
cp "$T"/onnxruntime-linux-x64-$V/LICENSE vendor/ort/
[ -f tools/ort.sha256 ] || (cd "$T" && sha256sum ort.tgz) > tools/ort.sha256
