"""W4p (pyGSTi-native) request shape on a cell: levels, candidates, alive, requests per weight (exploratory, untimed;
single thread, nice 10). Usage: python -m pql.m1_w4p_shape <cell>... (cells from m1_explore.SPECS)."""
import json, os, sys, time
import numpy as np
from pql import backends
from pql.d1 import ROOT, load, atomic_json
from pql.m1_explore import SPECS
from pql.requests import gen


class Cap(Exception):
    pass


def packed_counter(cols, cap=None, b2=None):
    state = {"n": 0}

    def f(masks):
        state["n"] += len(masks)
        ws = np.bincount([len(y) for y in masks])
        print("    call: %d masks, weights %s, total %d" % (len(masks), ws.tolist(), state["n"]), flush=True)
        if cap and state["n"] > cap:
            raise Cap(state["n"])
        if b2 is not None and max(len(y) for y in masks) <= 4:
            return b2.counter(masks)
        if max(len(y) for y in masks) > 4:
            raise Cap(state["n"])
        out = np.empty(len(masks), np.int64)
        for i, y in enumerate(masks):
            out[i] = int(np.bitwise_count(np.bitwise_xor.reduce(cols[list(y)], axis=0)).sum())
        return out
    return f, state


def main(names):
    res = {}
    for nm in names:
        cell = load(SPECS[nm])
        cnt, st = packed_counter(cell.cols, cap=60_000_000, b2=backends.B2Session(cell, 1, 1024))
        t0 = time.perf_counter()
        try:
            log, ev, _ = gen.w4p(cell.n, cell.k, cnt, cell=nm)
            r = dict(n=cell.n, k=cell.k, alive=log.extra["alive"], levels=log.summary(), events=len(ev),
                     requests=st["n"], secs=time.perf_counter() - t0)
        except (Cap, MemoryError) as e:
            r = dict(n=cell.n, k=cell.k, capped_at_requests=int(str(e)), secs=time.perf_counter() - t0)
        res[nm] = r
        print(nm, json.dumps({k: v for k, v in r.items() if k != "levels"}), flush=True)
        for lv in r.get("levels", []):
            print("   ", lv, flush=True)
    atomic_json(os.path.join(ROOT, "derisk", "results", "M1", "w4p_shape.json"), res)


if __name__ == "__main__":
    main(sys.argv[1:])
