"""M2 cell classification (prereg/M2.md §1, freeze checklist step 5): for every (dataset, workload) pair, run the native
request generator once with an exact native no-sharing counter, and record from the request stream alone
  - the inclusion rule: B2's predicted time for one replay = CR x sum over the native calls of (column reads x W) /
    8 threads, column reads of a call = sum of its request weights (W3: its one weighted call; the x100 resample view is
    recorded as information). A pair whose cumulative prediction exceeds 60 s is "out of scope at this size" (the
    generator is stopped there; the prediction is a lower bound);
  - the high-order rule (H-a2): mean weight of the complete native request set, defined exactly as for the tuning
    cells (pql/d1.py mean_weight_all: over the new requests of every level of the generator's request log, M1-A12);
    the mean weight over every native request incl. moment requests is recorded as information only.
No timing is used for either rule; counts are only what the adaptive generators need. Output (atomic, resumable per
item): derisk/results/M2/classify_<tag>.json. Usage: python -m pql.m2_classify <tag> <threads> <name>:<W> ...
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

import numpy as np

from pql import andexec, backends
from pql.d1 import ROOT, atomic_json, commit, load
from pql.m2_cells import SPECS, cell_name
from pql.requests import gen

LIMIT_S = 60.0
THREADS_PRED = 8


class OutOfScope(Exception):
    pass


class Counter:
    def __init__(self, cell, threads):
        self.cell, self.threads = cell, threads
        self.W = cell.cols.shape[1]
        self.pred_s = 0.0
        self.reads = 0
        self.n_req = 0
        self.wsum = 0
        self.calls = []
        self.h = hashlib.sha256()

    def _run(self, masks, op):
        masks = list(masks)
        if not masks:
            return np.zeros(0, np.int64)
        r = int(sum(len(y) for y in masks))
        self.reads += r
        self.n_req += len(masks)
        self.wsum += r
        self.pred_s += andexec.CR * r * self.W / THREADS_PRED * 1e-9
        self.calls.append(("c" if op == 0 else "m", len(masks), r))
        if self.pred_s > LIMIT_S:
            raise OutOfScope()
        arr = andexec.mask_array(masks)[:len(masks)]
        c, _ = andexec.direct(self.cell.cols, self.cell.k, arr, 1024, self.threads, op=op)
        c = np.asarray(c, np.int64)
        self.h.update(arr.tobytes())
        self.h.update(c.tobytes())
        return c

    def counter(self, masks):
        return self._run(masks, 0)

    def moments(self, masks):
        return self._run(masks, 1)

    def pair_moments(self):  # W2's Gram pair moments: identical code for every arm, reported separately (not a call)
        return backends.gram_pair_moments(self.cell)


def classify(cell, wl, threads):
    ct = Counter(cell, threads)
    t0 = time.perf_counter()
    status, log = "in_scope", None
    try:
        if wl == "W1":
            log, _, _ = gen.w1(cell.support, ct.counter, cell.k, cell.name)
        elif wl == "W3":
            log, _ = gen.w3(cell.support, ct.counter, cell.k, cell.name)
        elif wl == "W2":
            log, _, _ = gen.w2(cell.n, cell.k, ct.counter, ct.moments, ct.pair_moments, kmax=4, cell=cell.name)
        elif wl == "W4":
            log, _ = gen.w4(cell.n, cell.k, ct.counter, ct.moments, wmax=4, cell=cell.name)
        else:
            raise ValueError(wl)
    except OutOfScope:
        status = "out_of_scope"
    row = dict(cell=cell.name, workload=wl, k=cell.k, n=cell.n, W=ct.W, status=status,
               b2_pred_s=ct.pred_s, column_reads=ct.reads, n_native_requests=ct.n_req, n_calls=len(ct.calls),
               calls=ct.calls, wall_s=time.perf_counter() - t0, stream_digest=ct.h.hexdigest()[:16])
    if wl == "W3" and log is not None:
        row["b2_pred_s_x100_info"] = ct.pred_s * 100
    if log is not None:
        n = sum(len(L.new) for L in log.levels)
        row["mean_weight_all"] = sum(len(y) for L in log.levels for y in L.new) / max(1, n)
        row["n_new"] = n
        row["high_order"] = bool(status == "in_scope" and row["mean_weight_all"] >= 3.0)
        row["mean_weight_incl_moments_info"] = ct.wsum / max(1, ct.n_req)
    else:
        row["high_order"] = False
    return row


def main(tag, threads, items):
    path = os.path.join(ROOT, "derisk", "results", "M2", f"classify_{tag}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out = json.load(open(path)) if os.path.exists(path) else dict(
        note="M2 cell classification (prereg/M2.md §1): inclusion rule + high-order rule from request streams only",
        limit_s=LIMIT_S, cr_ns=andexec.CR, threads_pred=THREADS_PRED, rows=[])
    done = {(r["name"], r["workload"]) for r in out["rows"]}
    cells = {}
    for it in items:
        name, wl = it.split(":")
        if (name, wl) in done:
            print("skip", it, flush=True)
            continue
        if name not in cells:
            cells.clear()  # one cell in memory at a time
            cells[name] = load(SPECS[name])
            cells[name].name = cell_name(name, cells[name].name)
        row = classify(cells[name], wl, threads)
        row.update(name=name, spec=SPECS[name], commit=commit(), utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        print(json.dumps({k: v for k, v in row.items() if k != "calls"}), flush=True)
        out["rows"].append(row)
        atomic_json(path, out)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3:])
