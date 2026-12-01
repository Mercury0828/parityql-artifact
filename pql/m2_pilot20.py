"""Repair-attempt-20 pilots (prereg/M2.md F7; development data only, under a machine-wide lock, 8 threads pinned).

P1 (mode "p1"): the matched diagnostic on a W1 call — B2 (b0 = mask-parallel, native loc order, its popcount),
   PQL forced direct (PQLSession route "direct": the native pass, no sharing screens), PQL normal dispatch (route
   "v4"); complete charged time (count + plan), 1 warm-up + REPS interleaved (seeded), ratios with bootstrap CIs.
P4 (mode "p4"): the W1 call's physical alternatives at the native level, each charged its own planning:
   direct mask-parallel / block-parallel (b256, b1024; loc order as the frozen rule), old trie (b256, b1024),
   group trie and grouped no-sharing (b64, b256, b1024). Every answer equals the direct pass's. Plus the trie plan's
   and the grouping's statistics (for the 20 c cost model).
Usage: python -m pql.m2_pilot20 <mode> <tag> <threads> <dev cell> ...   (output derisk/results/M2/pilot20_<tag>.json)
"""
import json, os, random, sys, time

import numpy as np

from pql import andexec, backends
from pql.d1 import ROOT, atomic_json, commit
from pql.m2_probe import load_dev
from pql.timed import w1_masks, boot_ratio_ci

REPS = int(os.environ.get("P20_REPS", "15"))
SEED = 20261229


def interleave(mk, reps, rng, run):
    seq = [k for k in mk for _ in range(reps + 1)]
    rng.shuffle(seq)
    seen = {k: 0 for k in mk}
    times = {k: [] for k in mk}
    for k in seq:
        t = run(k)
        seen[k] += 1
        if seen[k] > 1:
            times[k].append(t)
    return times


def p1(cell, th, rng, hs):
    masks = w1_masks(cell)
    want = None
    andexec.set_popcount(hs)

    def run(k):
        nonlocal want
        s = {"B2": lambda: backends.B2Session(cell, th, 0, order="nloc", sym=True),
             "PQL_direct": lambda: backends.PQLSession(cell, th, 256, 8 << 20, route="direct"),
             "PQL_v4": lambda: backends.PQLSession(cell, th, 256, 8 << 20, route="v4")}[k]()
        c = np.asarray(s.counter(masks), np.int64)
        if want is None:
            want = c
        assert np.array_equal(c, want), k
        return s.count_secs + s.plan_secs

    times = interleave(["B2", "PQL_direct", "PQL_v4"], REPS, rng, run)
    r = dict(times=times, median={k: float(np.median(v)) for k, v in times.items()})
    for k in ("PQL_direct", "PQL_v4"):
        g, lo, hi = boot_ratio_ci(times["B2"], times[k])
        r[f"gain_{k}"], r[f"ci_{k}"] = g, [lo, hi]
    return r


def p4(cell, th, rng, hs):
    masks = w1_masks(cell)
    arr = np.ascontiguousarray(andexec.mask_array(masks)[:len(masks)], np.int32)
    andexec.set_popcount(hs)
    want, _ = andexec.direct(cell.cols, cell.k, arr, 256, th, par_mode=1)
    info = {}

    def arm(k):
        kind, b = k.split("|")
        b = int(b)
        if kind in ("direct_mp", "direct_bp"):
            t0 = time.perf_counter()
            c, _ = andexec.direct(cell.cols, cell.k, arr, max(b, 64), th, par_mode=1 if kind == "direct_mp" else 0)
            return c, time.perf_counter() - t0
        t0 = time.perf_counter()
        tp = andexec.TriePlan(arr, cell.n, threads=th)
        if kind == "trie":
            c, _ = tp.run(cell.cols, cell.k, b, th)
        else:
            c, _, inf = tp.run_grouped(cell.cols, cell.k, b, th, share=1 if kind == "gtrie" else 0)
            info[k] = inf
        t = time.perf_counter() - t0
        info.setdefault("plan", dict(xors=tp.xors, reads=tp.reads, loads=tp.loads, distinct=tp.distinct, M=len(masks),
                                     plan_secs=tp.plan_secs))
        del tp
        return c, t

    keys = ["direct_mp|0", "direct_bp|256", "direct_bp|1024", "trie|256", "trie|1024"] + \
           [f"{a}|{b}" for a in ("gtrie", "gdirect") for b in (64, 256, 1024)]

    def run(k):
        c, t = arm(k)
        assert np.array_equal(np.asarray(c, np.int64), np.asarray(want, np.int64)), k
        return t

    times = interleave(keys, REPS, rng, run)
    med = {k: float(np.median(v)) for k, v in times.items()}
    best_ns = min((k for k in med if k.startswith(("direct", "gdirect"))), key=med.get)
    r = dict(times=times, median=med, info=info, best_no_sharing=best_ns,
             W=int(cell.cols.shape[1]), N=int(cell.n), K=int(cell.k))
    for k in med:
        if k.startswith(("trie", "gtrie")):
            g, lo, hi = boot_ratio_ci(times[best_ns], times[k])
            r[f"gain_{k}"], r[f"ci_{k}"] = g, [lo, hi]
    return r


def main(mode, tag, th, names):
    path = os.path.join(ROOT, "derisk", "results", "M2", f"pilot20_{tag}.json")
    out = json.load(open(path)) if os.path.exists(path) else dict(note="repair-20 pilots (F7)", threads=th, reps=REPS,
                                                                  rows=[])
    rng = random.Random(SEED)
    hs = int(os.environ.get("P20_HS", "1"))
    for name in names:
        t0 = time.perf_counter()
        cell = load_dev(name)
        r = (p1 if mode == "p1" else p4)(cell, th, rng, hs)
        r.update(mode=mode, cell=name, hs=hs, wall=time.perf_counter() - t0, commit=commit(),
                 utc_end=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), affinity=sorted(os.sched_getaffinity(0)))
        print(json.dumps({k: v for k, v in r.items() if k != "times"}), flush=True)
        out["rows"].append(r)
        atomic_json(path, out)
        del cell


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:])
