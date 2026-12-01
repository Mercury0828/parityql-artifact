#!/bin/bash
# Untimed-for-the-hypotheses 8-thread H-b diagnostic on the TUNING cells only (after the freeze, before any sealed
# classification or timing): fixed routes (with the lean scalar layer, F1), B2 + scalar cache, v14 and B2, configured
# from M1 run 10's rows. Pinned; hold a machine-wide lock with notes.
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$R"
[ -f ~/.pqlenv ] && source ~/.pqlenv
unset PQL_MP_RHO PQL_MOMRET PQL_COCOUNT PQL_QG PQL_MS_LOOKUP_NS PQL_KMAXW
PIN_CPUS=${PIN_CPUS:-0,2,4,6,8,10,12,14}
TAG=${TAG:-t8diag}
ITEMS=${ITEMS:-"R1-d7Z-r13:W1 R1-d7Z-r13:W2 R1-d7Z-r13:W4 R2-Z64:W1 S4:W1 S4:W2 S4:W4 S1:W1 S1:W2 S1:W4 R1-d7Z-pool7:W1 R1-d7Z-pool7:W2 R1-d7Z-pool7:W4"}
export PYTHONPATH=. OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_PROC_BIND=close OMP_PLACES=threads
echo "START m2_hbdiag $TAG $(date -u +%FT%T.%NZ) commit $(git rev-parse --short HEAD)" >> derisk/results/M2/timed_windows.log
taskset -c $PIN_CPUS python -m pql.m2_hb $TAG 8 M1/t8r10 $ITEMS > derisk/results/M2/hb_$TAG.log 2>&1
echo "END m2_hbdiag $TAG $(date -u +%FT%T.%NZ) rc=$?" >> derisk/results/M2/timed_windows.log
