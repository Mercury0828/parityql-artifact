#!/bin/bash
# Fetch the pre-registered Phase-0 tuning members into ~/data/tuning (run inside the parityql distribution).
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
mkdir -p ~/data/tuning
cd ~
nice -n 10 python -I "$R/pql/fetch.py" "$R/data/zip_index/sel29_tuning.json" google_72Q_repetition_code_d29.zip ~/data/tuning > ~/data/fetch29.log 2>&1
FETCH_WORKERS=3 nice -n 10 python -I "$R/pql/fetch.py" "$R/data/zip_index/sel105_tuning.json" google_105Q_surface_code_d3_d5_d7.zip ~/data/tuning > ~/data/fetch105.log 2>&1
tail -n 2 ~/data/fetch29.log ~/data/fetch105.log
