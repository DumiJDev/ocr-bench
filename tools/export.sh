#!/usr/bin/env bash
# Takes the services out of their images, for a machine without Docker: dist/<variant>/run starts one.
# usage: tools/export.sh java-jvm rust ...   then copy dist/ over and run dist/prepare.sh there
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p dist/ort
cp vendor/ort/lib/libonnxruntime.so dist/ort/libonnxruntime.so
ln -sf libonnxruntime.so dist/ort/libonnxruntime.so.1
for v in "$@"; do
  rm -rf "dist/$v"; mkdir -p "dist/$v"
  id=$(docker create "ocr-bench/$v")
  docker cp -q "$id:/app/." "dist/$v/"
  case $v in java-jvm*)
    docker cp -q "$id:/opt/jre" "dist/$v/jre"
    rm -f "dist/$v/ocr.aot" # only valid where it was made
    docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$id" | sed -n 's/^JDK_JAVA_OPTIONS=//p' > "dist/$v/options" ;;
  esac
  docker rm "$id" >/dev/null
  case $v in
    java-jvm*) printf '%s\n' '#!/bin/sh' 'd=$(dirname "$(readlink -f "$0")")' 'export ORT_LIB=$d/../ort/libonnxruntime.so JDK_JAVA_OPTIONS="$(cat "$d/options")"' \
      'exec "$d/jre/bin/java" "${AOT:--XX:AOTCache=$d/ocr.aot}" -cp "$d/ocr.jar" "${MAIN:-ocr.Server}"' ;;
    java-native) printf '%s\n' '#!/bin/sh' 'd=$(dirname "$(readlink -f "$0")")' 'ORT_LIB=$d/../ort/libonnxruntime.so exec "$d/ocr" -Dsun.net.httpserver.nodelay=true' ;;
    *) printf '%s\n' '#!/bin/sh' 'd=$(dirname "$(readlink -f "$0")")' 'LD_LIBRARY_PATH=$d/../ort exec "$d/ocr"' ;;
  esac > "dist/$v/run"
  chmod +x "dist/$v/run"
done
id=$(docker create ocr-bench/loadgen); docker cp -q "$id:/loadgen" dist/loadgen; docker rm "$id" >/dev/null
cat > dist/prepare.sh <<'E'
#!/bin/sh
# Makes the JVM's AOT caches where they will be used.
cd "$(dirname "$0")" || exit 1
for v in java-jvm*; do
  rm -f "$v/ocr.aot"
  ORT_DISABLE_TELEMETRY=1 MALLOC_ARENA_MAX=2 AOT="-XX:AOTCacheOutput=$PWD/$v/ocr.aot" MAIN=ocr.Train "$v/run" 2>&1 | grep -v NOTE
  ls -l "$v/ocr.aot"
done
E
chmod +x dist/prepare.sh
