#!/bin/bash
# Measurement campaign: after the v20 fixed-76 blocks, in paper-impact order, one process at a time:
# (1) VOID re-runs of the fixed 76 (F12), (2) H-b (ii) per-call oracle, (3) H-b (i) fixed routes (cells in ascending
# expected cost), (4) H-d native suites, (5) B6 DuckDB reference. Hold a machine-wide lock with notes; HOSTLOAD_CSV set.
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$R"; [ -f ~/.pqlenv ] && source ~/.pqlenv
export PYTHONPATH=. OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=threads OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PQL_MP_RHO PQL_MOMRET PQL_COCOUNT PQL_QG PQL_MS_LOOKUP_NS PQL_KMAXW PQL_R19 PQL_R20 PQL_R21 PQL_R22 PQL_R23 M1_B2_ORDER M1_V19_ARM
P=0,2,4,6,8,10,12,14; O=derisk/results/M2; LOG=$O/timed_windows.log
step() { echo "STEP $1 START $(date -u +%FT%TZ)"; echo "START dd36 $1 $(date -u +%FT%T.%NZ) commit $(git rev-parse --short HEAD)" >> $LOG; }
done_() { echo "STEP $1 END rc=$2 $(date -u +%FT%TZ)"; echo "END dd36 $1 $(date -u +%FT%T.%NZ) rc=$2" >> $LOG; }
step void; V=$(python tools/m2_void_items.py "$HOSTLOAD_CSV" hav20a hav20b 2>$O/void_hav20.txt); echo "VOID items: $V"
if [ -n "$V" ]; then TAG=hav20r ITEMS="$V" V4NAME=v20 M2_F12_T=12 M1_NO_NEW_AFTER=24:00 bash tools/wsl/m2_slot_ha.sh; fi; done_ void $?
step oracle; taskset -c $P python -m pql.m2_oracle hb20o 8 R1-d7Z-r13:W1 R1-d7Z-r13:W2 R1-d7Z-r13:W4 S4:W1 S4:W2 > $O/oracle_hb20o.log 2>&1; done_ oracle $?
HT=hav20a,hav20b; [ -f $O/timed_hav20r.json ] && HT=$HT,hav20r
step hb; HB_PQL=v20 taskset -c $P python -m pql.m2_hb hb20 8 $HT $(cat $O/hb20_items.txt) > $O/hb_hb20.log 2>&1; done_ hb $?
R2S="R2/X/sample_30 R2/X/sample_80 R2/Z/sample_64 R2/Z/sample_72 R2/X/sample_03 R2/X/sample_09 R2/X/sample_23 R2/X/sample_49 R2/X/sample_50 R2/X/sample_70 R2/X/sample_85 R2/X/sample_96 R2/Z/sample_11 R2/Z/sample_20 R2/Z/sample_22 R2/Z/sample_63 R2/Z/sample_73 R2/Z/sample_75 R2/Z/sample_85 R2/Z/sample_98"
HD="arms:R1-d7Z-r13 arms:S1 takou:R1-d7Z-r13 takou:S1 bk25:d5pool5 $(for s in $R2S; do printf 'arms:%s ' $s; done)"
step hd; taskset -c $P python -m pql.m2_hd hd20 8 $HD > $O/hd_hd20.log 2>&1; done_ hd $?
mkdir -p $O/d4_keep; cp -n derisk/results/D4_duckdb_*.json $O/d4_keep/ 2>/dev/null  # review: keep the Phase-0 D4 files
step duckdb; for spec in "inst:google_105Q_surface_code_d3_d5_d7/d7_at_q6_7/Z/r13" "stim:S1_p0.001"; do taskset -c $P python -m pql.d4_duckdb "$spec" 8; done > $O/duckdb_dd36.log 2>&1; rc=$?; for f in derisk/results/D4_duckdb_*.json; do mv "$f" "$O/dd36_$(basename $f)"; done; cp $O/d4_keep/D4_duckdb_*.json derisk/results/; done_ duckdb $rc
echo "CAMPAIGN END $(date -u +%FT%TZ)"
