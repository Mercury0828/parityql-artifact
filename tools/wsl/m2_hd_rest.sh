#!/bin/bash
# H-d remainder (prereg/M2.md "H-d remainder note"): the campaign's H-d driver stopped on its 5th item
# (bk25:d5pool5) because the campaign unset PQL_KMAXW while the bk25 loader needs the 16-wide AND kernel
# (pql/m1_w4p_explore.py asserts andexec.MAXW == 16). The 4 finished rows of hd_hd20.json are valid and are NOT re-run.
# The 21 items never started run here, same driver, threads, pinning and HD_REPS as the campaign:
# (1) the 20 arms:R2 items (tag hd20b, campaign environment), (2) bk25:d5pool5 (tag hd20c, PQL_KMAXW=16, as every
# W4p timing). Inside the parityql a machine-wide lock block, after the reserve, before the exploratory scaling; hard end 09:30 UTC.
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$R"; [ -f ~/.pqlenv ] && source ~/.pqlenv
export PYTHONPATH=. OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=threads OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PQL_MP_RHO PQL_MOMRET PQL_COCOUNT PQL_QG PQL_MS_LOOKUP_NS PQL_KMAXW PQL_R19 PQL_R20 PQL_R21 PQL_R22 PQL_R23 M1_B2_ORDER M1_V19_ARM
P=0,2,4,6,8,10,12,14; O=derisk/results/M2; LOG=$O/timed_windows.log
HARD=$(date -u -d "2026-12-01T09:30:00Z" +%s)
for t in hd20b hd20c; do [ -e $O/hd_$t.json ] && { echo "hd_$t.json exists; refusing"; exit 1; }; done
R2S="R2/X/sample_30 R2/X/sample_80 R2/Z/sample_64 R2/Z/sample_72 R2/X/sample_03 R2/X/sample_09 R2/X/sample_23 R2/X/sample_49 R2/X/sample_50 R2/X/sample_70 R2/X/sample_85 R2/X/sample_96 R2/Z/sample_11 R2/Z/sample_20 R2/Z/sample_22 R2/Z/sample_63 R2/Z/sample_73 R2/Z/sample_75 R2/Z/sample_85 R2/Z/sample_98"
HD=$(for s in $R2S; do printf 'arms:%s ' $s; done)
L=$(( HARD - $(date -u +%s) )); [ $L -gt 600 ] || { echo "no time for hd20b"; exit 1; }
echo "STEP hd20b START $(date -u +%FT%TZ)"; echo "START hdrest hd20b $(date -u +%FT%T.%NZ) commit $(git rev-parse --short HEAD)" >> $LOG
timeout -k 15 $L taskset -c $P python -m pql.m2_hd hd20b 8 $HD > $O/hd_hd20b.log 2>&1; rc=$?
echo "STEP hd20b END rc=$rc $(date -u +%FT%TZ)"; echo "END hdrest hd20b $(date -u +%FT%T.%NZ) rc=$rc" >> $LOG
L=$(( HARD - $(date -u +%s) )); [ $L -gt 600 ] || { echo "no time for hd20c"; exit 1; }
echo "STEP hd20c START $(date -u +%FT%TZ)"; echo "START hdrest hd20c $(date -u +%FT%T.%NZ) commit $(git rev-parse --short HEAD)" >> $LOG
PQL_KMAXW=16 timeout -k 15 $L taskset -c $P python -m pql.m2_hd hd20c 8 bk25:d5pool5 > $O/hd_hd20c.log 2>&1; rc=$?
echo "STEP hd20c END rc=$rc $(date -u +%FT%TZ)"; echo "END hdrest hd20c $(date -u +%FT%T.%NZ) rc=$rc" >> $LOG
echo "HDREST END $(date -u +%FT%TZ)"
