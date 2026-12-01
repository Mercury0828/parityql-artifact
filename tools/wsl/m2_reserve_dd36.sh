#!/bin/bash
# Reserve + supplementary cell on the frozen v20 (prereg/M2.md F7 confirmation order; schedule: after the
# campaign, inside the same a machine-wide lock block, hard end 12-01 09:30 UTC). Steps, one process at a time:
# (1) fetch the two reserve R2 samples (range requests, CRC-checked; no whole-archive download), (2) generate Stim
# d = 17 seed 1701 and the supplementary d = 21 seed 2102 (SI1000 p = 0.001, K = 10^6, r = d; as S2 / S3), (3) classify
# the 9 candidate items (inclusion + high-order rules) and wait until the classification is COMMITTED (prereg/M2.md
# §1: classification committed first; the commit is made on the Windows side, marker resv_classify.committed),
# (4) time the in-scope items under F12 (tag resv20, H-a family, F8 lifecycle + settle, T = 12 s, R_MAX = 20,000),
# (5) host-load VOID items re-run once (tag resv20r), never a third time. HOSTLOAD_CSV must be set.
# Every step runs in its own process group; at the hard end the group gets TERM, then KILL after 15 s.
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$R"; [ -f ~/.pqlenv ] && source ~/.pqlenv
export PYTHONPATH=.
O=derisk/results/M2; LOG=$O/timed_windows.log
HARD=$(date -u -d "2026-12-01T09:30:00Z" +%s)
left() { echo $(( HARD - $(date -u +%s) )); }
step() { echo "STEP $1 START $(date -u +%FT%TZ)"; echo "START resv $1 $(date -u +%FT%T.%NZ) commit $(git rev-parse --short HEAD)" >> $LOG; }
done_() { echo "STEP $1 END rc=$2 $(date -u +%FT%TZ)"; echo "END resv $1 $(date -u +%FT%T.%NZ) rc=$2" >> $LOG; }
stop() { echo "RESERVE STOP: $1 $(date -u +%FT%TZ)"; echo "STOP resv $1 $(date -u +%FT%T.%NZ)" >> $LOG; exit 1; }
ACTIVE=
cleanup() { [ -n "$ACTIVE" ] && { kill -TERM -- -$ACTIVE 2>/dev/null; sleep 15; kill -KILL -- -$ACTIVE 2>/dev/null; }; }
trap 'cleanup' EXIT
trap 'echo "RESERVE CANCELLED $(date -u +%FT%TZ)"; cleanup; ACTIVE=; exit 143' TERM
trap 'echo "RESERVE CANCELLED $(date -u +%FT%TZ)"; cleanup; ACTIVE=; exit 130' INT
run() {  # run "$@" in its own process group, bounded by the hard end (TERM, then KILL after 15 s, always completed)
  local L=$(left); [ "$L" -gt 60 ] || return 124
  rm -f $O/.resv_deadline
  setsid "$@" & local P=$!; ACTIVE=$P
  ( sleep "$L"; touch $O/.resv_deadline; kill -TERM -- -$P 2>/dev/null; sleep 15; kill -KILL -- -$P 2>/dev/null ) & local K=$!
  wait $P; local rc=$?
  if [ -f $O/.resv_deadline ]; then wait $K; else kill $K 2>/dev/null; wait $K 2>/dev/null; fi
  ACTIVE=; return $rc
}
[ -n "$HOSTLOAD_CSV" ] || stop "HOSTLOAD_CSV unset"
for f in timed_resv20.json timed_resv20r.json classify_resv.json; do  # one-attempt outputs: never overwritten or resumed
  [ -e $O/$f ] && stop "$f exists"
done
rm -f $O/resv_classify.done $O/resv_classify.committed
step fetch; run nice -n 19 python -m pql.fetch_reserve fetch > $O/resv_fetch.log 2>&1; rc=$?; done_ fetch $rc
[ $rc -eq 0 ] || stop "fetch failed rc=$rc"
S=~/data/sealed/stim
gen() {  # <dir> <d> <seed>; an existing directory is reused only if metadata, sizes and circuit hash match
  if [ -f "$S/$1/metadata.json" ]; then python tools/check_stimdir.py "$S/$1" "$2" "$3" || return 3; return 0; fi
  run nice -n 19 python pql/stimgen.py "$S/$1" surface "$2" "$2" 0.001 1000000 "$3" || return $?
  python tools/check_stimdir.py "$S/$1" "$2" "$3"
}
step gen; { gen reserve_d17 17 1701 && gen S3_d21_s2102 21 2102; } > $O/resv_gen.log 2>&1; rc=$?; done_ gen $rc
[ $rc -eq 0 ] || stop "generation failed rc=$rc"
CAND="R2-Z25:W1 R2-Z25:W3 R2-X95:W1 R2-X95:W3 S5:W1 S5:W2 S5:W3 S5:W4 S3s:W1"
step classify; run env OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 python -m pql.m2_classify resv 8 $CAND > $O/classify_resv.log 2>&1; rc=$?; done_ classify $rc
[ $rc -eq 0 ] || stop "classification failed rc=$rc"
python -c "import json; r=json.load(open('$O/classify_resv.json'))['rows']; assert len(r)==9, len(r)" || stop "classification incomplete"
H0=$(sha256sum $O/classify_resv.json | cut -c1-64); echo "$H0" > $O/resv_classify.done
while [ ! -f $O/resv_classify.committed ] && [ $(left) -gt 120 ]; do sleep 10; done
[ -f $O/resv_classify.committed ] || stop "classification not committed before the hard end"
read CH CC < $O/resv_classify.committed
[ -n "$CH" ] && [ -n "$CC" ] || stop "malformed commit marker"
[ "$CH" = "$H0" ] || stop "committed hash $CH != classification $H0"
[ "$(git cat-file -t "$CC" 2>/dev/null)" = "commit" ] || stop "marker names no commit: $CC"
[ "$(git show "$CC:$O/classify_resv.json" | sha256sum | cut -c1-64)" = "$H0" ] || stop "commit $CC does not hold this classification"
echo "classification committed in $CC"
ITEMS=$(python - <<'EOF'
import json
rows = json.load(open("derisk/results/M2/classify_resv.json"))["rows"]
ins = {(r["name"], r["workload"]) for r in rows if r["status"] == "in_scope"}
order = ["R2-Z25", "R2-X95", "S5", "S3s"]
print(" ".join(f"{n}:{w}" for n in order for w in ("W1", "W2", "W3", "W4") if (n, w) in ins))
EOF
)
[ -n "$ITEMS" ] || stop "no in-scope item"
echo "RESERVE ITEMS: $ITEMS"
# M1_NO_NEW_AFTER compares HH:MM within one UTC day: 24:00 before the hard-end date, 09:30 on it
if [ "$(date -u +%F)" = "2026-12-01" ]; then H=09:30; else H=24:00; fi
F12ENV="M2_F8=1 M2_F12_T=12 M2_F12_RMAX=20000 V4NAME=v20 M1_NO_NEW_AFTER=$H"
check() {  # <tag> <items>: every item has a row; prints the VOID items of the tag (rc 2 if rows are missing)
  python - "$1" "$2" <<'EOF'
import json, sys
t, items = sys.argv[1], sys.argv[2].split()
rows = {f"{r['cell']}:{r['wl']}" for r in json.load(open(f"derisk/results/M2/timed_{t}.json"))["rows"]}
miss = [i for i in items if i not in rows]
if miss:
    print("MISSING " + " ".join(miss), file=sys.stderr); sys.exit(2)
EOF
}
step time; run env $F12ENV TAG=resv20 ITEMS="$ITEMS" bash tools/wsl/m2_slot_ha.sh; rc=$?; done_ time $rc
check resv20 "$ITEMS" 2>>$O/void_resv20.txt || echo "RESERVE WARNING: resv20 rows missing (see void_resv20.txt)"
V=$(python tools/m2_void_items.py "$HOSTLOAD_CSV" resv20 2>>$O/void_resv20.txt) || stop "VOID check failed"
echo "VOID items: $V"
if [ -n "$V" ]; then
  if [ $(left) -gt 900 ]; then
    step rerun; run env $F12ENV TAG=resv20r ITEMS="$V" bash tools/wsl/m2_slot_ha.sh; rc=$?; done_ rerun $rc
    check resv20r "$V" 2>>$O/void_resv20.txt || echo "RESERVE WARNING: resv20r rows missing"
    V2=$(python tools/m2_void_items.py "$HOSTLOAD_CSV" resv20r 2>>$O/void_resv20.txt) || stop "VOID check of re-run failed"
    echo "STILL VOID after the one re-run (reported, never re-run again): $V2" | tee -a $O/void_resv20.txt
  else
    echo "VOID items NOT re-run (less than 15 min before the hard end): $V" | tee -a $O/void_resv20.txt
  fi
fi
echo "RESERVE END $(date -u +%FT%TZ)"
