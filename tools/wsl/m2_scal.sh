#!/bin/bash
# Exploratory thread scaling (prereg/M2.md "Scaling note"; NOT a hypothesis, decides nothing): the frozen v20 and B2 on
# 6 fixed-76 cells at 1, 4 and 2 threads (pinned to one logical CPU per core), F12 protocol and lifecycle exactly as
# the fixed 76 (8-thread rows = the fixed-76 rows). Runs after the reserve, inside the same a machine-wide lock block; no new item
# after 08:45 UTC; hard end 09:30 UTC. HOSTLOAD_CSV must be set.
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$R"; [ -f ~/.pqlenv ] && source ~/.pqlenv
unset PQL_MP_RHO PQL_MOMRET PQL_COCOUNT PQL_QG PQL_MS_LOOKUP_NS PQL_KMAXW PQL_R19 PQL_R20 PQL_R21 PQL_R22 PQL_R23 M1_B2_ORDER M1_V19_ARM
O=derisk/results/M2; LOG=$O/timed_windows.log
ITEMS="R2-Z64:W1 S1:W1 S1:W2 S4:W4 S2:W3 S3:W1"
HARD=$(date -u -d "2026-12-01T09:30:00Z" +%s)
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_PROC_BIND=close OMP_PLACES=threads
export M2_F12_T=12 M2_F12_RMAX=20000 M2_CELLS=1 M1_SYM=1 M1_DROP_V3=1 M1_V4_NAME=v20 M2_F8=1 M1_NO_NEW_AFTER=08:45 HOSTLOAD_CSV
[ -n "$HOSTLOAD_CSV" ] || { echo "HOSTLOAD_CSV unset"; exit 1; }
for th in 1 4 2; do
  T=scal_t$th; [ -e $O/timed_$T.json ] && { echo "$T exists; skipped"; continue; }
  L=$(( HARD - $(date -u +%s) )); [ $L -gt 600 ] || { echo "no time for $T"; break; }
  case $th in 1) P=0;; 2) P=0,2;; 4) P=0,2,4,6;; esac
  echo "START m2_scal $T $(date -u +%FT%T.%NZ) commit $(git rev-parse --short HEAD)" >> $LOG
  OMP_NUM_THREADS=$th timeout -k 15 $L taskset -c $P python -m pql.m1_timed $T $th 8 $ITEMS > $O/timed_$T.log 2>&1
  echo "END m2_scal $T $(date -u +%FT%T.%NZ) rc=$?" >> $LOG
done
echo "SCAL END $(date -u +%FT%TZ)"
