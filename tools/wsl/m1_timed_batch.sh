#!/bin/bash
# M1 timed batch (PREREG M1-A1 ... M1-A10). Hold a machine-wide lock with notes and run tools/hostload.ps1 first.
# TAG / ITEMS are overridable: a run split over two lock slots runs part a with M1_NO_NEW_AFTER=HH:MM (no new item
# starts after it; skipped items are listed as not_reached) and part b with ITEMS = part a's not_reached.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
LOG=derisk/results/M1/timed_windows.log
mkdir -p derisk/results/M1
TAG=${TAG:-t8r2}
ITEMS=${ITEMS:-"R1-d7Z-r13:W1 R1-d7Z-r13:W2 R1-d7Z-r13:W3 R1-d7Z-r13:W4 R2-Z64:W1 R2-Z64:W3 S4:W1 S4:W2 S4:W3 S4:W4 S1:W1 S1:W2 S1:W3 S1:W4 R1-d7Z-pool7:W1 R1-d7Z-pool7:W2 R1-d7Z-pool7:W3 R1-d7Z-pool7:W4"}
echo "START m1_timed $TAG $(date -u +%FT%T.%NZ) no_new_after=${M1_NO_NEW_AFTER:-none}" >> $LOG
bash tools/wsl/m1_timed.sh $TAG 8 8 $ITEMS > derisk/results/M1/timed_$TAG.log 2>&1
echo "END m1_timed $TAG $(date -u +%FT%T.%NZ) rc=$?" >> $LOG
