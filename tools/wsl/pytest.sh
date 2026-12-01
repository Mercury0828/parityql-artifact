#!/bin/bash
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
bash engine/build.sh >/dev/null && PYTHONPATH=. python -m pytest -q -x tests "$@" 2>&1 | tail -15
