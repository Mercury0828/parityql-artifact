#!/bin/bash
# prereg M1-A7 / M1-A9 / M1-A11: the timed W4p cell (d5pool5), run from the main repo under a machine-wide lock with QUIET-MACHINE
# notes, after the M1-A1 batch (same lock slot if it fits). Writes derisk/results/M1/w4p_timed_<W4P_TAG>.json + log.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
[ -f ~/.pqlenv ] && source ~/.pqlenv
export PYTHONPATH=. OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PQL_KMAXW=16
if [ -n "$PIN_CPUS" ]; then export OMP_PROC_BIND=close OMP_PLACES=threads; PIN="taskset -c $PIN_CPUS"; else PIN=""; fi
T=${W4P_TAG:-t8}
LOG=derisk/results/M1/timed_windows.log
echo "START m1_w4p_timed $T $(date -u +%FT%T.%NZ)" >> $LOG
$PIN python -m pql.m1_w4p_timed $T 8 > derisk/results/M1/w4p_timed_$T.log 2>&1
rc=$?
echo "END m1_w4p_timed $T $(date -u +%FT%T.%NZ) rc=$rc" >> $LOG
