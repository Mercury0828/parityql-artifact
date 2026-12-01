#!/bin/bash
# M2 H-a / H-c block (prereg/M2.md §3; frozen method v16, prereg/FREEZE.md re-freeze F4). Hold a machine-wide lock with notes
# and run tools/hostload.ps1 first. ITEMS = the in-scope cells of derisk/results/M2/classify_<tag>.json (grouped by
# dataset), TAG = the result tag. No PQL_* override: the frozen module defaults are the method.
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$R"
[ -f ~/.pqlenv ] && source ~/.pqlenv
unset PQL_MP_RHO PQL_MOMRET PQL_COCOUNT PQL_QG PQL_MS_LOOKUP_NS PQL_KMAXW PQL_R19 PQL_R20 PQL_R21 PQL_R22 PQL_R23 M1_B2_ORDER M1_V19_ARM
PIN_CPUS=${PIN_CPUS:-0,2,4,6,8,10,12,14}
TAG=${TAG:?TAG}
ITEMS=${ITEMS:?ITEMS}
mkdir -p derisk/results/M2
LOG=derisk/results/M2/timed_windows.log
echo "START m2_ha $TAG $(date -u +%FT%T.%NZ) commit $(git rev-parse --short HEAD) no_new_after=${M1_NO_NEW_AFTER:-none}" >> $LOG
export PYTHONPATH=. OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_PROC_BIND=close OMP_PLACES=threads
# v19 confirmation (prereg/M2.md F7-F10; run only after the method is adopted): F7 alias rule + settle rule and F8 repetitions (M2_F8=1); HOSTLOAD_CSV = the
# sampler file as a WSL path (settle rule)
export M2_F12_T=${M2_F12_T:-12} M2_F12_RMAX=${M2_F12_RMAX:-20000}  # F12 (prereg/M2.md): the registered repetition rule
export M2_CELLS=1 M1_SYM=1 M1_DROP_V3=1 M1_V4_NAME=${V4NAME:?V4NAME (the frozen method label) is required} M2_F8=${M2_F8:-1} M1_NO_NEW_AFTER=${M1_NO_NEW_AFTER:-24:00}
[ -n "$HOSTLOAD_CSV" ] || echo "WARNING: HOSTLOAD_CSV unset - settle rule inactive" >> $LOG
export HOSTLOAD_CSV
taskset -c $PIN_CPUS python -m pql.m1_timed $TAG 8 8 $ITEMS > derisk/results/M2/timed_$TAG.log 2>&1
echo "END m2_ha $TAG $(date -u +%FT%T.%NZ) rc=$?" >> $LOG
if [ -n "$W4P" ]; then
  echo "START m2_w4p $TAG $(date -u +%FT%T.%NZ)" >> $LOG
  M1_V4_NAME=${V4NAME:?V4NAME (the frozen method label) is required} PQL_KMAXW=16 taskset -c $PIN_CPUS python -m pql.m1_w4p_timed m2_$TAG 8 > derisk/results/M2/w4p_timed_$TAG.log 2>&1
  echo "END m2_w4p $TAG $(date -u +%FT%T.%NZ) rc=$?" >> $LOG
fi
