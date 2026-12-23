# Search spaces and measured operating ranges

This note lists the configuration space of baseline B2 (paper, §5.1 "Baseline B2") and the probes behind the limits of
the grouped layout (paper, §4 "The decision procedure"). Everything below is read from the code and the committed
result files; line references are to this artifact.

## B2: configuration search per cell

B2 computes every request from raw columns, with no sharing. Its configuration is picked per cell (data set and
workload) by an uncharged pre-pass, `b2_prepass2` in `pql/m1_timed.py`.

**Request orders** (`andexec.request_order`, `pql/andexec.py`):

| Order | Meaning | Where |
|---|---|---|
| `lex` | the given order (weight-major, lexicographic) | all workloads |
| `loc` | first-detector-major (locality order) | all workloads |
| `walk` | last-detector-major (the order of the prefix walk) | all workloads |
| `hyp` | hyperedge-major (needs the cell's support) | W1, W3 (single-batch path) |
| `nlex`, `nloc` | the native raw-mask pass (`pql_direct`, the same no-sharing pass ParityQL uses) in `lex` / `loc` order | unweighted workloads |
| `grp` | the grouped no-sharing pass (the grouped layout; a parity call runs at block b if b ≥ 256 and at 1024 otherwise, so labels 0 and 64 run at 1024; moments use the native `loc` pass) | unweighted workloads |

The single-batch path (W1, W3) searches `lex, loc, walk, hyp` and, for unweighted cells, adds `nlex, nloc, grp`
(`pql/m1_timed.py`, `b2_orders`). The multi-batch path (W2, W4, through `backends.B2Session`) searches
`lex, loc, walk, nlex, nloc, grp`.

**Popcount kernels** (`andexec.set_popcount`): `hs0` nibble lookup, `hs1` Harley–Seal. Both are searched for
unweighted cells; weighted cells (W3) use `hs0`.

**Block sizes** (64-bit words per block): 64, 256, 1024, and `0`, the mask-parallel variant (`M1_B2_MP=1`, the default)
of the ordinary unweighted passes. Two exceptions: on W3 label 0 runs the weighted pass at block 64, and in the `grp`
order the parity calls of labels 0 and 64 run at block 1024 (its moments use the native pass) (`f.sig` in `pql/m1_timed.py`).

**Search.** One warm-up run of the first order at block 256 sets the number of runs per configuration: three (median)
if the warm-up took under 0.5 s, otherwise one. Then:

1. every (order, kernel) pair is timed at block 256;
2. the winning order and kernel are timed at blocks 64, 1024 and 0;
3. every block of the winning order and kernel whose time is within 2× the best of them is kept (the other orders and
   kernels are not carried forward).

Configurations are judged by fully charged time (the time the timed comparison charges B2, including its per-batch
request ordering or grouping). Every kept block is then timed in the measured comparison, except that a kept label
whose physical execution equals that of an earlier label (same order, effective block and pass; `aliases_of` in
`pql/m1_timed.py`) is measured once under the earlier label. B2 is charged its best median. The chosen order, kernel, kept blocks and the pre-pass time of every configuration (the median when three runs were
made) are stored per row in the H-a result files
(`derisk/results/M2/timed_hav20a.json`, `timed_hav20b.json`: fields `b2_order`, `b2_hs`, `b2_blocks`,
`b2_prepass`).

**W3 (weighted).** B2 XORs the raw columns of each request word by word in registers and, at every set bit, adds the
shot's multiplicity row with the 16-bit-lane accumulators of ParityQL's weighted route, one set of counters per
thread. The bit-sliced alternative (paper, §5.5) is `wbase` in `pql/m2_tpc.py`: it ANDs the XOR column of each request
with the bit planes of the multiplicities (`planes_from_wsm`; as many planes as the bit length of the largest multiplicity, at most four since a multiplicity is
at most 15, and four on all 28 measured cells) and is
timed at blocks 256 and 1024. Its results are in `derisk/results/M2/tpc_wbase_t04.json`.

## Grouped layout: limits and their probes

ParityQL's grouped paths (`pql/backends.py`) run at block max(session block, 256). Their use is limited by constants
measured with the development probes in
`derisk/results/M2/pilot20_p4a.json` and `pilot20_p4b.json` (driver `pql/m2_pilot20.py`, mode `p4`; 8 threads, 15 and
7 repetitions; tuning data only). Each probe is one parity batch; the files store every repetition and the median of
each of eleven alternatives: the native mask-parallel pass (`direct_mp|0`), the native block-parallel pass
(`direct_bp|256`, `direct_bp|1024`), the prefix walk (`trie|256`, `trie|1024`), the group-parallel walk (`gtrie|64`,
`gtrie|256`, `gtrie|1024`) and the grouped no-sharing pass (`gdirect|64`, `gdirect|256`, `gdirect|1024`).

| Probe | Words W | Requests M | Mean weight (reads / M) | Grouped no-sharing pass vs. native pass |
|---|---:|---:|---:|---|
| S1 | 15,625 | 50,345 | 2.98 | at least as fast at every session block |
| S4 | 15,625 | 7,221 | 1.74 | slower below block 1024 (8.02 ms at block 256 vs. 7.01 ms mask-parallel) |
| S1x4 | 15,625 | 201,380 | 2.98 | at least as fast at every session block |
| S1x8 | 15,625 | 402,760 | 2.98 | at least as fast at every session block |
| S4x8 | 15,625 | 57,768 | 1.74 | at least as fast at every session block |
| S3T | 15,625 | 424,895 | 3.02 | at least as fast at every session block |
| S1k4 | 62,500 | 50,345 | 2.98 | slower (wide columns) |
| S1k12 | 187,500 | 50,345 | 2.98 | slower (wide columns) |
| R1-d7Z-pool7 | 183,594 | 11,103 | 2.95 | slower (wide columns) |

Each probe is the W1 batch of a tuning cell (`pql/m2_probe.py`, `load_dev`). `S1x4`, `S1x8` and `S4x8` place 4 or 8
materialised copies of the S1 or S4 detectors side by side, so the batch has 4 or 8 times as many requests; `S3T` is
a tuning circuit of the S3 shape (d = 21, 21 rounds, SI1000 p = 0.001, 10⁶ shots, seed 2190), separate from the S3 data
of the measured cells; `S1k4` and `S1k12` tile the S1 shot axis 4 and 12 times (4·10⁶ and 12·10⁶ shots, the same
requests over wider columns). The size and mean-weight limits are the extremes of the probes on which the grouped
pass won; the width limit lies between the widths that won and lost, and the request threshold of the group-parallel
walk is a set threshold:

| Constant (`pql/backends.py`) | Value | From |
|---|---:|---|
| `GROUP_MAX_WORDS` | 31,250 | a threshold between W = 15,625 (won, except S4 below block 1024) and W ≥ 62,500 (lost); applies to both grouped paths |
| `GDIRECT_MIN_M`, `GDIRECT_MAX_M` | 50,345, 424,895 | smallest (S1) and largest (S3T) winning M; limits of the grouped no-sharing fallback (`_gdirect_ok`) |
| `GDIRECT_MW` | (1.744, 3.018) | smallest (S4x8) and largest (S3T) winning mean weight, rounded; same fallback |
| `GROUP_MIN_BLOCK` | 256 | ParityQL's grouped passes run at block max(session block, 256); grouped block 64 lost on every probe |
| `GROUP_TRIE_MIN_M` | 100,000 | set threshold: on the automatic route, the group-parallel walk only on calls of at least this many requests (below: the grouped no-sharing pass); a forced `trie` route ignores it |

To calibrate the decision procedure on another machine, re-run the same probes (`python -m pql.m2_pilot20 p4 ...` on
the tuning data) and the operation-cost measurements, and set these constants from the new medians.

B2's `grp` order is searched on every unweighted cell without these shape limits; the limits restrict only
ParityQL's own choice of the grouped paths.
