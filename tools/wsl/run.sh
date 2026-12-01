#!/bin/bash
# Run a Python module of this repo inside the parityql distribution: tools/wsl/run.sh -m pql.d1 args...
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH=. OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec nice -n ${NICE:-10} python "$@"
