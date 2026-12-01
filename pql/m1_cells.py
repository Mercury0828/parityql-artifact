"""M1 whole-cell runs of the native generators W2 / W4 (all levels) with the B2, PQL and conversion-only backends.
Exploratory unless run by the timed M1 driver under the CPU lock. Exactness: every backend's request cache must equal
B2's. Counting time = executor + planning (gram pair moments reported separately; identical code for all).
Usage: python -m pql.m1_cells <tag> <threads> <block> <beta_MiB> <cell:W>..."""
import json, os, sys, time
import numpy as np
from pql import backends
from pql.d1 import ROOT, load, atomic_json
from pql.requests import gen
from pql.m1_explore import SPECS

MiB = 1 << 20


def run_one(cell, wl, sess):
    t0 = time.perf_counter()
    if wl == "W4":
        log, cache = gen.w4(cell.n, cell.k, sess.counter, sess.moments, cell=cell.name)
    else:
        log, kept, cache = gen.w2(cell.n, cell.k, sess.counter, sess.moments, sess.pair_moments, cell=cell.name)
    wall = time.perf_counter() - t0
    return cache, dict(count_secs=sess.count_secs, plan_secs=sess.plan_secs, total=sess.total_secs,
                       gram_secs=sess.gram_secs, wall=wall, calls=len(sess.calls),
                       gated=getattr(sess, "gated", None))


def main(tag, th, block, beta_mib, items):
    out = {"note": "M1 whole-cell W2 / W4 runs", "threads": th, "block": block, "beta_MiB": beta_mib, "rows": []}
    cells = {}
    for it in items:
        cname, wl = it.split(":")
        if cname not in cells:
            cells[cname] = load(SPECS[cname])
            if cname == "S1":
                cells[cname].name = "S1_p0.001"
        cell = cells[cname]
        row = dict(cell=cname, wl=wl)
        cb, row["B2"] = run_one(cell, wl, backends.B2Session(cell, th, block))
        cp, row["PQL"] = run_one(cell, wl, backends.PQLSession(cell, th, block, beta_mib * MiB))
        assert cp.c == cb.c, "PQL counts differ from B2"
        c0, row["conv_only"] = run_one(cell, wl, backends.PQLSession(cell, th, block, beta_mib * MiB, reuse=0))
        assert c0.c == cb.c, "conversion-only counts differ from B2"
        row["gain_PQL"] = row["B2"]["total"] / row["PQL"]["total"]
        row["gain_conv_only"] = row["B2"]["total"] / row["conv_only"]["total"]
        print(json.dumps(row), flush=True)
        out["rows"].append(row)
    os.makedirs(os.path.join(ROOT, "derisk", "results", "M1"), exist_ok=True)
    atomic_json(os.path.join(ROOT, "derisk", "results", "M1", f"cells_{tag}.json"), out)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5:])
