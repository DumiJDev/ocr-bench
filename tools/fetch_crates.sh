#!/usr/bin/env bash
# Puts the crates of rust/Cargo.lock in vendor/cargo, so that image builds need no network.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p ~/.cache/ocr-bench vendor
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/p" -w /p/rust -v "$HOME/.cache/ocr-bench:/cache" -e CARGO_HOME=/cache/cargo \
  rust:1-bookworm cargo vendor --locked -q ../vendor/cargo >/dev/null
