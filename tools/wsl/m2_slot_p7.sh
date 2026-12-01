#!/bin/bash
# Repair-23 pilot P7 (prereg/M2.md F11 + F12: the P6 design under the F12 repetition rule, T = 12 s): stage 1 (matched development comparisons: S4 W1 with B2 fixed to nloc, S1-p002 W4
# with same-block v16 / v19 arms), then stage 2 = all 26 tuning cells with v20 and same-block v16 against the full B2.
# Hold a machine-wide lock with notes and run tools/hostload.ps1 first; HOSTLOAD_CSV = the sampler file (WSL path).
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$R"
[ -f ~/.pqlenv ] && source ~/.pqlenv
unset PQL_MP_RHO PQL_MOMRET PQL_COCOUNT PQL_QG PQL_MS_LOOKUP_NS PQL_KMAXW PQL_R19 PQL_R20 PQL_R21 PQL_R22 PQL_R23 M1_B2_ORDER M1_V19_ARM W4P
PIN_CPUS=${PIN_CPUS:-0,2,4,6,8,10,12,14}
TAG=${TAG:-p7}
LOG=derisk/results/M2/timed_windows.log
export PYTHONPATH=. OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_PROC_BIND=close OMP_PLACES=threads
export M2_F12_T=12 M2_F12_RMAX=20000 M2_CELLS=1 M1_SYM=1 M1_DROP_V3=1 M1_V4_NAME=v20 M2_F8=1 M1_V16_ARM=1 M1_NO_NEW_AFTER=${M1_NO_NEW_AFTER:-24:00} HOSTLOAD_CSV
[ -n "$HOSTLOAD_CSV" ] || echo "WARNING: HOSTLOAD_CSV unset - settle rule inactive" >> $LOG
HLW="${HOSTLOAD_CSV}"
# stage 1 (matched development comparisons); every python exit status checked; only VOID items are re-run, once
s1a() { M1_B2_ORDER=nloc M1_V19_ARM=1 taskset -c $PIN_CPUS python -m pql.m1_timed ${TAG}s1a$1 8 8 S4:W1 > derisk/results/M2/timed_${TAG}s1a$1.log 2>&1; }
s1b() { M1_V19_ARM=1 taskset -c $PIN_CPUS python -m pql.m1_timed ${TAG}s1b$1 8 8 S1-p002:W4 > derisk/results/M2/timed_${TAG}s1b$1.log 2>&1; }
if true; then  # P7: stage 1 always runs (no bypass; review)
  echo "START p7 stage1 ${TAG}s1 $(date -u +%FT%T.%NZ) commit $(git rev-parse --short HEAD)" >> $LOG
  A=${TAG}s1a; B=${TAG}s1b
  s1a "" && s1b ""; rc=$?
  if [ $rc -eq 0 ]; then python tools/m2_p6_stage1.py $A $B "$HLW" derisk/results/M2/${TAG}_stage1_void.txt > derisk/results/M2/${TAG}_stage1.txt 2>&1; rc=$?; else rc=2; fi
  if [ $rc -eq 3 ]; then
    echo "p7 stage1 VOID items $(paste -sd' ' derisk/results/M2/${TAG}_stage1_void.txt): re-run once $(date -u +%FT%T.%NZ)" >> $LOG
    rr=0
    grep -qx a derisk/results/M2/${TAG}_stage1_void.txt && { s1a r || rr=2; A=${TAG}s1ar; }
    grep -qx b derisk/results/M2/${TAG}_stage1_void.txt && { s1b r || rr=2; B=${TAG}s1br; }
    if [ $rr -eq 0 ]; then python tools/m2_p6_stage1.py $A $B "$HLW" derisk/results/M2/${TAG}_stage1_void.txt > derisk/results/M2/${TAG}_stage1r.txt 2>&1; rc=$?; else rc=2; fi
  fi
  echo "END p7 stage1 ${TAG}s1 $(date -u +%FT%T.%NZ) rc=$rc" >> $LOG
  [ $rc -eq 0 ] || { echo "P7 STOP after stage 1 (rc=$rc)"; exit $rc; }
fi
ITEMS=${ITEMS:-"R1-d7Z-r13:W1 R1-d7Z-r13:W2 R1-d7Z-r13:W3 R1-d7Z-r13:W4 R1-d7Z-pool7:W1 R1-d7Z-pool7:W2 R1-d7Z-pool7:W3 R1-d7Z-pool7:W4 R2-Z64:W1 R2-Z64:W3 S1:W1 S1:W2 S1:W3 S1:W4 S4:W1 S4:W2 S4:W3 S4:W4 R1-d5Z-r13:W1 R1-d5Z-r13:W2 R1-d5Z-r13:W3 R1-d5Z-r13:W4 S1-p002:W1 S1-p002:W2 S1-p002:W3 S1-p002:W4"}
echo "START p7 stage2 ${TAG}s2 $(date -u +%FT%T.%NZ) commit $(git rev-parse --short HEAD)" >> $LOG
taskset -c $PIN_CPUS python -m pql.m1_timed ${TAG}s2 8 8 $ITEMS > derisk/results/M2/timed_${TAG}s2.log 2>&1
rc=$?
echo "END p7 stage2 ${TAG}s2 $(date -u +%FT%T.%NZ) rc=$rc" >> $LOG
exit $rc
