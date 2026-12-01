#!/bin/bash
# Repair-20/22 pilot P5 (prereg/M2.md F7, F9, F10): the 18 M1 tuning items at the method under test (V4NAME, default v19 = PQL_R20 = R21 = R22 = 1, module defaults) with v16 as a same-block arm under the
# amended protocol (M2_F8 = 1: duration-scaled repetitions F8 + one series per physical path F7). Pinned; hold
# a machine-wide lock with notes and run tools/hostload.ps1 first.
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$R"
unset PQL_MP_RHO PQL_MOMRET PQL_COCOUNT PQL_QG PQL_MS_LOOKUP_NS PQL_KMAXW PQL_R19 PQL_R20 PQL_R21 PQL_R22 PQL_R23
echo "P5 ${V4NAME:-v19} commit $(git rev-parse --short HEAD) M2_F8=1" >> derisk/results/M1/timed_windows.log
PIN_CPUS=${PIN_CPUS:-0,2,4,6,8,10,12,14} TAG=${TAG:-t8p5d} M1_SYM=1 M1_DROP_V3=1 M1_V4_NAME=${V4NAME:-v19} M2_F8=1 M1_V16_ARM=1 HOSTLOAD_CSV=$HOSTLOAD_CSV \
  M1_NO_NEW_AFTER=${M1_NO_NEW_AFTER:-23:59} bash "$R/tools/wsl/m1_timed_batch.sh"
