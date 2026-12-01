"""D1 runner (derisk/PREREG.md): native request sets per cell and level, weights, nesting, modeled saving of the
single-parent greedy at beta_mid and beta = inf, and B2 wall times of the native pieces (untimed protocol: single
run, for the K5 screen; the timed prototype comparison is pql/d1_timing.py under a machine-wide lock).

Checkpoint-and-resume (guide §P6.4): one item = (cell, workload); each finished item is written atomically to
derisk/results/D1/<cell>__<workload>.json; a manifest derisk/results/D1/MANIFEST.json lists pending / done / failed
with the code commit; finished items are skipped on restart (--fresh overrides).

Usage: python -m pql.d1 <cell-spec> [<cell-spec> ...] [--threads T] [--fresh] [--only W1,W3]
cell-spec: inst:<path under ~/data/tuning> | pool:<d>:<basis>:<r> | r2:<Z/sample_64> | stim:<S1_p0.001>
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import subprocess
import sys
import time

import numpy as np

from pql import cells, engine
from pql.plan import greedy
from pql.requests import gen

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get("D1_OUT", os.path.join(ROOT, "derisk", "results", "D1"))
REQ = os.environ.get("D1_REQ", os.path.join(ROOT, "requests"))
BLOCK = 1024
BETA = {"min": 128, "mid": 1024, "max": 8192}


def commit():
    try:
        return subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        return "unknown"


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def mhash(masks):
    h = hashlib.sha256()
    for y in masks:
        h.update((",".join(map(str, y)) + ";").encode())
    return h.hexdigest()[:16]


def level_stats(new):
    if not new:
        return dict(n=0)
    ws = np.array([len(y) for y in new])
    s = set(new)
    nest = []
    for y in new:
        if len(y) >= 3:
            nest.append(sum(1 for r in range(2, len(y)) for z in itertools.combinations(y, r) if z in s))
    det = set(d for y in new for d in y)
    w_b2 = greedy.modeled_work(engine.no_sharing_plan(new))
    out = dict(n=len(new), mean_weight=float(ws.mean()),
               weight_hist={int(a): int(b) for a, b in zip(*np.unique(ws, return_counts=True))},
               nest_mean=float(np.mean(nest)) if nest else 0.0, nest_n_ge3=len(nest),
               distinct_detectors=len(det), work_b2=w_b2, hash=mhash(new))
    ch = greedy.children_index(new)
    for tag, beta in (("mid", BETA["mid"]), ("inf", 10 ** 9)):
        t0 = time.perf_counter()
        kept = greedy.greedy(new, beta, ch)
        pl = greedy.build_plan(new, kept)
        out[f"plan_secs_{tag}"] = time.perf_counter() - t0
        out[f"kept_{tag}"] = len(kept)
        out[f"work_pql_{tag}"] = greedy.modeled_work(pl)
        out[f"f_{tag}"] = int(sum(len(y) - len(pl.raw[i]) - 1 for i, y in enumerate(new) if pl.p1[i] >= 0))
    return out


class Timed:
    def __init__(self, cell, threads):
        self.cell, self.threads = cell, threads
        self.parity_secs = self.moment_secs = 0.0
        self.n_parity = self.n_moment = 0

    def counter(self, masks):
        t0 = time.perf_counter()
        c, _, _ = engine.run(self.cell.cols, self.cell.k, engine.no_sharing_plan(masks), BLOCK, self.threads)
        self.parity_secs += time.perf_counter() - t0
        self.n_parity += len(masks)
        return c.astype(np.int64)

    def moments(self, masks):
        t0 = time.perf_counter()
        c, _, _ = engine.run(self.cell.cols, self.cell.k, engine.no_sharing_plan(masks), BLOCK, self.threads, op=1)
        self.moment_secs += time.perf_counter() - t0
        self.n_moment += len(masks)
        return c.astype(np.int64)

    def pair_moments(self):
        """All single and pair AND moments (Eqs. 44-45 inputs) by a blocked Gram product of the 0/1 matrix."""
        t0 = time.perf_counter()
        n, k = self.cell.n, self.cell.k
        cij = np.zeros((n, n), dtype=np.int64)
        raw = self.cell.raw
        step = 1 << 16
        for s in range(0, k, step):
            x = np.unpackbits(raw[s:s + step], axis=1, bitorder="little")[:, :n].astype(np.float32)
            cij += np.rint(x.T @ x).astype(np.int64)
        self.moment_secs += time.perf_counter() - t0
        self.n_moment += n * (n + 1) // 2
        return np.diag(cij).copy(), cij


def load(spec):
    kind, _, arg = spec.partition(":")
    if kind == "inst":
        sealed = "/d7_" in "/" + arg.split("/", 1)[1] and "/X/" in arg  # R1 d = 7 X: sealed root (guarded)
        base = cells.SEALED if sealed else os.path.join(cells.HOME, "tuning")
        return cells.instance(os.path.join(base, arg), name="R1-" + arg.split("/", 1)[1].replace("/", "-"))
    if kind == "pool":
        d, b, r = arg.split(":")
        return cells.pooled(int(d), b, int(r))
    if kind == "r2":
        return cells.r2_sample(arg)
    if kind == "stim":
        return cells.stim_cell(arg)
    raise ValueError(spec)


def run_item(cell, wl, threads):
    tm = Timed(cell, threads)
    t0 = time.perf_counter()
    extra = {}
    if wl == "W1":
        log, psi, cache = gen.w1(cell.support, tm.counter, cell.k, cell.name)
    elif wl == "W3":
        log, cache = gen.w3(cell.support, tm.counter, cell.k, cell.name)
    elif wl == "W2":
        log, psi, cache = gen.w2(cell.n, cell.k, tm.counter, tm.moments, tm.pair_moments, kmax=4, cell=cell.name)
    elif wl == "W4":
        log, cache = gen.w4(cell.n, cell.k, tm.counter, tm.moments, wmax=4, cell=cell.name)
    else:
        raise ValueError(wl)
    total = time.perf_counter() - t0
    lv = []
    for L in log.levels:
        assert not L.rewritten, "R_rw must be empty"
        st = level_stats(L.new)
        st.update(level=L.name, n_requested=len(L.requested), n_moments=len(L.moments))
        lv.append(st)
        os.makedirs(os.path.join(REQ, cell.name), exist_ok=True)
        with open(os.path.join(REQ, cell.name, f"{wl}_{L.name}.txt"), "w") as f:
            for y in L.new:
                f.write(" ".join(map(str, y)) + "\n")
    wb2 = sum(x.get("work_b2", 0) for x in lv)
    res = dict(cell=cell.name, workload=wl, k=cell.k, n=cell.n, support_size=len(cell.support),
               support_weight_hist={int(a): int(b) for a, b in zip(*np.unique([len(s) for s in cell.support],
                                                                               return_counts=True))},
               levels=lv, extra=log.extra, threads=threads, block_words=BLOCK,
               b2_parity_secs=tm.parity_secs, b2_moment_secs=tm.moment_secs, n_parity=tm.n_parity,
               n_moment=tm.n_moment, total_secs=total,
               modeled_saving_mid=wb2 / max(1, sum(x.get("work_pql_mid", 0) for x in lv)),
               modeled_saving_inf=wb2 / max(1, sum(x.get("work_pql_inf", 0) for x in lv)),
               mean_weight_all=(sum(x.get("mean_weight", 0) * x.get("n", 0) for x in lv) /
                                max(1, sum(x.get("n", 0) for x in lv))),
               counts_digest=hashlib.sha256(json.dumps(sorted(cache.c.items())).encode()).hexdigest()[:16],
               commit=commit(), cell_meta=cell.meta)
    return res


def main(argv):
    threads = 1
    fresh = "--fresh" in argv
    only = None
    specs = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--threads":
            threads = int(argv[i + 1]); i += 2; continue
        if a == "--only":
            only = argv[i + 1].split(","); i += 2; continue
        if a != "--fresh":
            specs.append(a)
        i += 1
    os.makedirs(OUT, exist_ok=True)
    man_p = os.path.join(OUT, "MANIFEST.json")
    man = json.load(open(man_p)) if os.path.exists(man_p) and not fresh else {}
    for spec in specs:
        wls = only or ["W1", "W3", "W2", "W4"]
        cell = None
        for wl in wls:
            key = f"{spec}|{wl}"
            if man.get(key, {}).get("status") == "done" and not fresh:
                print("skip done", key, flush=True)
                continue
            if cell is None:
                t0 = time.perf_counter()
                cell = load(spec)
                print(f"loaded {cell.name} K={cell.k} N={cell.n} support={len(cell.support)} "
                      f"in {time.perf_counter() - t0:.1f}s", flush=True)
            man[key] = dict(status="running", commit=commit(), started=time.time())
            atomic_json(man_p, man)
            try:
                res = run_item(cell, wl, threads)
                atomic_json(os.path.join(OUT, f"{cell.name}__{wl}.json"), res)
                man[key] = dict(status="done", commit=res["commit"], file=f"{cell.name}__{wl}.json",
                                digest=res["counts_digest"])
                print(f"done {key}: saving mid {res['modeled_saving_mid']:.3f} inf {res['modeled_saving_inf']:.3f} "
                      f"meanw {res['mean_weight_all']:.2f} b2 {res['b2_parity_secs']:.2f}s", flush=True)
            except Exception as e:
                man[key] = dict(status="failed", error=f"{type(e).__name__}: {e}"[:400])
                print("FAILED", key, man[key]["error"], flush=True)
            atomic_json(man_p, man)


if __name__ == "__main__":
    main(sys.argv[1:])
