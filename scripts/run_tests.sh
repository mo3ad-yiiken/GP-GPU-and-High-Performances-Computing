#!/usr/bin/env bash
# Usage : scripts/run_tests.sh [build_dir]     Lance CTest (affiche PASS / FAIL / Skipped).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${1:-$(cat "$ROOT/build/.last" 2>/dev/null || echo "$ROOT/build")}"
cd "$BUILD_DIR"
ctest --output-on-failure "${@:2}"
echo
echo "Légende : 'Skipped' = TODO pas encore implémenté (ou GPU absent) ; ce n'est PAS un succès."
echo "Détail : $BUILD_DIR/test_cpu_attention (ou test_cuda_attention) affiche chaque cas."
