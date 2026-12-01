#!/bin/bash
# Build the executor shared libraries inside the parityql WSL distribution. Flags pinned here (recorded in ENVIRONMENT.md).
set -e
cd "$(dirname "$0")"
mkdir -p build
FLAGS="-std=c++20 -O3 -march=native -mavx2 -mbmi2 -mpopcnt -fopenmp -fPIC -shared"
for name in pqlexec pqland; do
  g++ $FLAGS -o build/lib$name.so.tmp $name.cpp && mv -f build/lib$name.so.tmp build/lib$name.so  # atomic: running processes keep the old inode
  echo built build/lib$name.so
done
# max mask weight 16 (W4p sessions on large K; selected with PQL_KMAXW=16)
g++ $FLAGS -DPQL_KMAXW=16 -o build/libpqland16.so.tmp pqland.cpp && mv -f build/libpqland16.so.tmp build/libpqland16.so
echo built build/libpqland16.so
