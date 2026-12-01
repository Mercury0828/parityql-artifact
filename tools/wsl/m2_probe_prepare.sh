#!/bin/bash
# Repair-20 tuning stress probe S3T (prereg/M2.md F7): rotated surface code d = 21, r = 21, SI1000 p = 0.001, K = 1e6,
# seed 2190 (tuning; never S3's 2101, the reserve's 1701 or the supplementary 2102). Single thread, nice 19.
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$R"
[ -f ~/.pqlenv ] && source ~/.pqlenv
D=$HOME/data/tuning/stim
mkdir -p $D
[ -e $D/S3T_p0.001/metadata.json ] || nice -n 19 python pql/stimgen.py $D/S3T_p0.001 surface 21 21 0.001 1000000 2190
du -sh $D/S3T_p0.001
