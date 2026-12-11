#!/bin/bash
# Balayage de tailles / tuiles / threads pour toutes les implémentations prêtes, dans UN CSV
# prêt pour plot.py (protocole : docs/05_benchmark_protocol.md).
#
#   srun --gres=shard:1 --cpus-per-task=4 --mem=8GB \
#        scripts/bench.sh -o results/team42.csv
#
# Options : -k kernels  (défaut : "all")
#           -s sizes    (défaut : "128 256 512 1024 2048 4096")
#           -b blocks   (défaut : "8 16 32")
#           -t threads  (défaut : "64 128 256 512")
#           -d dim      (défaut : 64)
#           -o output   (défaut : results/bench-<date>.csv)
# Les implémentations encore à l'état de squelette sont ignorées (message sur stderr).

KERNELS="all"
SIZES="128 256 512 1024 2048 4096"
BLOCKS="8 16 32"
THREADS="64 128 256 512"
DIM=64
OUT=results/bench-$(date +%Y%m%d-%H%M%S).csv

while getopts "k:s:b:t:d:o:" opt; do
  case $opt in
    k) KERNELS=$OPTARG ;;
    s) SIZES=$OPTARG ;;
    b) BLOCKS=$OPTARG ;;
    t) THREADS=$OPTARG ;;
    d) DIM=$OPTARG ;;
    o) OUT=$OPTARG ;;
    *) sed -n '2,14p' "$0"; exit 1 ;;
  esac
done

BENCH=./build/bench_attention
[ -x "$BENCH" ] || BENCH="$(cat build/.last 2>/dev/null)/bench_attention"
[ -x "$BENCH" ] || { echo "Build first: bench_attention introuvable" >&2; exit 1; }

csvlist() { echo "$*" | tr -s ' ' ','; }

mkdir -p "$(dirname "$OUT")"
"$BENCH" --header > "$OUT"
for n in $SIZES; do
  echo "N = $n ..." >&2
  # Une ligne CSV par configuration. Une mesure FAILED garde sa ligne : la colonne `check` le dit.
  "$BENCH" -k "$(csvlist $KERNELS)" -n "$n" -d "$DIM" -b "$(csvlist $BLOCKS)" -t "$(csvlist $THREADS)" --csv >> "$OUT"
done
echo "Résultats dans $OUT" >&2
echo "Environnement : $("$BENCH" --list | head -1)" >&2
