#!/usr/bin/env bash
# Usage : scripts/build.sh [cpu|cuda|auto] [Release|Debug]      (défaut : auto Release)
set -euo pipefail
MODE="${1:-auto}"; TYPE="${2:-Release}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case "$MODE" in
  cpu)  CUDA_OPT=OFF ;;
  cuda) CUDA_OPT=ON ;;
  auto) CUDA_OPT=AUTO ;;
  *) echo "mode inconnu : $MODE (cpu|cuda|auto)"; exit 2 ;;
esac
BUILD_DIR="$ROOT/build/$MODE-$TYPE"
cmake -S "$ROOT" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE="$TYPE" -DATTN_ENABLE_CUDA="$CUDA_OPT" ${CMAKE_EXTRA_ARGS:-}
cmake --build "$BUILD_DIR" -j "$(nproc 2>/dev/null || echo 4)"
echo "OK -> $BUILD_DIR"
echo "$BUILD_DIR" > "$ROOT/build/.last"
