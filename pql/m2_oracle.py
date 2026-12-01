"""M2 H-b (ii): per-call route oracle on small instances. For a recorded native request sequence, every fixed-route
session (direct, pairs, trie, projected, AND with kept parents, AND without) and the PQL session (route v4) replay it;
each call's charged time (deployment accounting) is recorded per session; the oracle's time for a call is the fastest
fixed route's. Reported per item: median over calls (and the total) of T_oracle / T_PQL, the routes PQL chose, and the
oracle's routes. Fixed-route sessions carry their own store state (the oracle is defined over fixed-route sessions).
Usage (under a machine-wide lock for timed numbers): python -m pql.m2_oracle <tag> <threads> <cell:W>..."""
import json, os, sys, time
import numpy as np
from pql import andexec, backends
from pql.d1 import ROOT, load, atomic_json
from pql.m1_explore import SPECS
from pql.m1_proj_probe import record

MiB = 1 << 20
ROUTES = {
    "direct": dict(route="direct"),
    "pairs": dict(route="pairs"),
    "trie": dict(route="trie"),
    "proj": dict(route="proj"),
    "and_keep": dict(route="andf", reuse=1),    # forced: no small-call / first-call gate (m2tools R1)
    "and_nokeep": dict(route="andf", reuse=0),
}


def per_call_times(cell, calls, th, bw, kw, reps=3):
    """Median over reps of each call's charged time for one session configuration."""
    runs = []
    for _ in range(reps + 1):  # first = warm-up
        s = backends.PQLSession(cell, th, bw, 8 * MiB, **kw)
        ts = []
        for op, m, r in calls:
            if op == "g" or not m:
                continue
            before = s.count_secs + s.plan_secs
            got = s.counter(m) if op == "c" else s.moments(m)
            assert np.array_equal(np.asarray(got, np.int64), np.asarray(r, np.int64)), "oracle replay mismatch"
            ts.append(s.count_secs + s.plan_secs - before)
        runs.append((ts, [c[0] for c in s.calls]))
    arr = np.array([r[0] for r in runs[1:]])
    return np.median(arr, axis=0), runs[-1][1]


def main(tag, th, items):
    path = os.path.join(ROOT, "derisk", "results", "M2", f"oracle_{tag}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out = {}
    andexec.set_popcount(1)
    cells = {}
    for it in items:
        cname, wl = it.split(":")
        if wl not in ("W1", "W2", "W4"):  # H-b (ii) covers the unweighted route choice only (prereg/M2.md)
            raise ValueError(f"oracle: {wl} is not an unweighted native sequence")
        if cname not in cells:
            cells[cname] = load(SPECS[cname])
            if cname in ("S1", "S4"):
                cells[cname].name = {"S1": "S1_p0.001", "S4": "S4_p0.001"}[cname]
        cell = cells[cname]
        calls = record(cell, wl)
        bw = 256
        res = {}
        for name, kw in list(ROUTES.items()) + [("pql", dict(route="v4"))]:
            t, routes = per_call_times(cell, calls, th, bw, kw)
            res[name] = dict(per_call=t.tolist(), total=float(t.sum()), routes=routes)
        fixed = np.array([res[k]["per_call"] for k in ROUTES])
        oracle = fixed.min(axis=0)
        pql = np.array(res["pql"]["per_call"])
        ratio = oracle / np.maximum(pql, 1e-12)
        r = dict(calls=len(pql), median_oracle_over_pql=float(np.median(ratio)),
                 total_oracle_over_pql=float(oracle.sum() / max(pql.sum(), 1e-12)),
                 oracle_routes=[list(ROUTES)[i] for i in fixed.argmin(axis=0)], sessions=res,
                 utc_end=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        out[it] = r
        print(it, json.dumps({k: v for k, v in r.items() if k != "sessions"}), flush=True)
        atomic_json(path, out)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3:])
