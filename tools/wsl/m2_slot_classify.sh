#!/bin/bash
# M2 freeze checklist step 5: classification of every M2 (dataset, workload) pair (inclusion rule + high-order rule)
# from the request streams (pql/m2_classify.py). Untimed; under a machine-wide lock because the pooled cells exceed 4 GB.
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$R"
[ -f ~/.pqlenv ] && source ~/.pqlenv
TAG=${TAG:-m2}
export PYTHONPATH=. OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "START m2_classify $TAG $(date -u +%FT%T.%NZ) commit $(git rev-parse --short HEAD)" >> derisk/results/M2/timed_windows.log
python -m pql.m2_classify $TAG 8 $(cat derisk/results/M2/classify_items.txt) > derisk/results/M2/classify_$TAG.log 2>&1
echo "END m2_classify $TAG $(date -u +%FT%T.%NZ) rc=$?" >> derisk/results/M2/timed_windows.log
