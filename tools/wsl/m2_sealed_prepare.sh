#!/bin/bash
# M2 sealed data, step 5 of the freeze checklist (prereg/M2.md §6). Runs ONLY after prereg/FREEZE.md exists (the split
# guard refuses otherwise). Fetches R1 d7 X + the 16 sealed R2 samples by range requests (CRC-checked), then generates
# S2 / S3 with the SPLIT.md seeds under ~/data/sealed/stim. Network + single-thread generation; untimed.
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH=.
[ -f prereg/FREEZE.md ] || { echo "REFUSED: prereg/FREEZE.md missing"; exit 1; }
python -m pql.fetch_sealed plan
FETCH_WORKERS=${FETCH_WORKERS:-4} nice -n 19 python -m pql.fetch_sealed fetch
S=~/data/sealed/stim
gen() {  # <dir name> <d> <shots> <seed>
  if [ -f "$S/$1/metadata.json" ]; then echo "exists $1"; return; fi
  nice -n 19 python pql/stimgen.py "$S/$1" surface "$2" "$2" 0.001 "$3" "$4"
}
gen S2_d15 15 1000000 1501
gen S3_d21 21 1000000 2101
gen S2_d15_K1e7 15 10000000 1502
du -sh ~/data/sealed/* 2>/dev/null
echo SEALED_PREPARE_DONE
