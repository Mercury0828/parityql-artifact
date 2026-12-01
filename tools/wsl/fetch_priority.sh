#!/bin/bash
# Stop the bulk tuning fetch, fetch the members the D1 cells need first, then resume the bulk fetch (resumable).
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
pkill -f fetch_tuning.sh; sleep 0.5; pkill -f "pql/fetch.py"; sleep 2
find ~/data/tuning -name "*.part" -delete
cd ~
FETCH_WORKERS=3 nice -n 10 python -I "$R/pql/fetch.py" "$R/data/zip_index/sel105_priority.json" google_105Q_surface_code_d3_d5_d7.zip ~/data/tuning > ~/data/fetch_pri.log 2>&1
tail -n 1 ~/data/fetch_pri.log
