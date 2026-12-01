"""W4p request shape on d5 two-round frames (n = 48, pyGSTi's all-pairs limit): one r13 slice (K 5e4) and a pooled
d5 X 2-round cell over the first instances. Exploratory, untimed, single thread; packed-column counter (any weight)."""
import json, os, sys, time
import numpy as np
from pql import cells
from pql.d1 import ROOT, atomic_json
from pql.m1_tableV import slice_cell
from pql.requests import gen


def colcounter(cols, k, cap):
    st = {"n": 0}

    def f(masks):
        st["n"] += len(masks)
        if st["n"] > cap:
            raise RuntimeError("cap")
        out = np.empty(len(masks), np.int64)
        for i, y in enumerate(masks):
            out[i] = int(np.bitwise_count(np.bitwise_xor.reduce(cols[list(y)], axis=0)).sum())
        return out
    return f, st


def shape(cell, cap=int(os.environ.get("W4P_CAP", "400000"))):
    f, st = colcounter(cell.cols, cell.k, cap)
    t0 = time.perf_counter()
    try:
        log, ev, cache = gen.w4p(cell.n, cell.k, f, max_weight=cell.n, cell=cell.name)
    except RuntimeError:
        return dict(n=cell.n, k=cell.k, capped_at=st["n"], secs=time.perf_counter() - t0)
    byw = lambda S: {w: sum(1 for a in S if len(a) == w) for w in range(1, 49) if any(len(a) == w for a in S)}
    return dict(n=cell.n, k=cell.k, events=byw(set(ev)), requests_by_weight=byw(set(cache.c)), alive=log.extra["alive"],
                secs=time.perf_counter() - t0)


def main(max_inst):
    res = {}
    di = os.path.join(cells.R1, "d5_at_q6_9", "X", "r13")
    c1 = slice_cell(di, {5, 6})
    res["d5X_r13_slice56"] = shape(c1)
    print("slice", json.dumps(res["d5X_r13_slice56"]), flush=True)
    c2 = cells.pooled(5, "X", 2, patch="q6_9", max_instances=int(max_inst))
    res["d5X_pool2_first%s" % max_inst] = shape(c2)
    print("pool", json.dumps(res["d5X_pool2_first%s" % max_inst]), flush=True)
    atomic_json(os.path.join(ROOT, "derisk", "results", "M1", "w4p_d5_probe.json"), res)


if __name__ == "__main__":
    main(*sys.argv[1:])
