#!/usr/bin/env bash
# Profilage Nsight (nécessite un GPU + nsight-compute / nsight-systems).
# Usage : scripts/profile_nsight.sh <build_dir> <impl> [N] [tile]
set -euo pipefail
BUILD="$1"; IMPL="$2"; N="${3:-1024}"; TILE="${4:-16}"
BENCH="$BUILD/bench_attention"
ARGS=(--impl "$IMPL" --seq "$N" --dim 64 --tile "$TILE" --warmup 1 --reps 1 --no-verify)

echo ">>> Nsight Systems : chronologie (kernels, copies)"
nsys profile -o "profile_${IMPL}_N${N}_sys" --force-overwrite true "$BENCH" "${ARGS[@]}"

echo ">>> Nsight Compute : métriques mémoire (coalescence, bank conflicts, occupation)"
ncu --set full -o "profile_${IMPL}_N${N}_ncu" --force-overwrite \
    --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,\
smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct,\
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,\
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,\
sm__warps_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread \
    "$BENCH" "${ARGS[@]}"
echo "Fichiers : profile_${IMPL}_N${N}_sys.nsys-rep / _ncu.ncu-rep (ouvrir avec nsys-ui / ncu-ui)"
