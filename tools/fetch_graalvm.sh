#!/usr/bin/env bash
# Oracle GraalVM 25.0.4 (free under the GFTC licence) into vendor/graalvm.tar.gz; continues a broken download.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p vendor
SUM=76007c309f821aaf435bce63162ea0395587fc77350801c81643fe7feea37276
F=vendor/graalvm.tar.gz
echo "$SUM  $F" | sha256sum -c --status 2>/dev/null && exit 0
until curl -fsSL -C - --speed-limit 1000 --speed-time 20 -o $F https://download.oracle.com/graalvm/25/archive/graalvm-jdk-25.0.4_linux-x64_bin.tar.gz; do sleep 2; done
echo "$SUM  $F" | sha256sum -c || { rm -f "$F"; exit 1; }
