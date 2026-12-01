#!/bin/bash
# Generate the Phase-0 Stim tuning datasets (prereg/SPLIT.md): S1-p1, S1-p2, S4. One light process, nice 10.
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$R"
D=~/data/tuning/stim
nice -n 10 python pql/stimgen.py $D/S1_p0.001 surface 11 11 0.001 1000000 1101
nice -n 10 python pql/stimgen.py $D/S1_p0.002 surface 11 11 0.002 1000000 1102
nice -n 10 python pql/stimgen.py $D/S4_p0.001 repetition 43 43 0.001 1000000 4301
du -sh $D/*
