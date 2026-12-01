"""Exploratory (untimed, single thread, nice 10): how much column work the prefix-trie XOR route saves on the parity
calls of the M1-A1 cells (column XORs of the trie walk vs B2's column reads), and single-thread times of B2 vs trie
on those parity calls. Usage: python -m pql.m1_trie_probe <cell:wl>... (cells from m1_explore.SPECS; W1 / W2 / W4)."""
import json, os, sys, time
import numpy as np
from pql import andexec, backends
from pql.d1 import ROOT, load, atomic_json
from pql.m1_explore import SPECS
from pql.m1_timed import Recorder, w1_masks
from pql.requests import gen


def parity_calls(cell, wl):
    if wl == "W1":
        return [w1_masks(cell)]
    rec = Recorder(backends.B2Session(cell, 1, 256))
    if wl == "W4":
        gen.w4(cell.n, cell.k, rec.counter, rec.moments, cell=cell.name)
    else:
        gen.w2(cell.n, cell.k, rec.counter, rec.moments, rec.pair_moments, cell=cell.name)
    return [m for op, m, _ in rec.calls if op == "c" and m]


def main(items):
    path = os.path.join(ROOT, "derisk", "results", "M1", "trie_probe_t1.json")
    out = {}
    cells = {}
    for it in items:
        cname, wl = it.split(":")
        if cname not in cells:
            cells[cname] = load(SPECS[cname])
            if cname in ("S1", "S4"):
                cells[cname].name = {"S1": "S1_p0.001", "S4": "S4_p0.001"}[cname]
        cell = cells[cname]
        calls = parity_calls(cell, wl)
        rows = []
        for masks in calls:
            arr = andexec.mask_array(masks)
            tp = andexec.TriePlan(arr, cell.n)
            r = dict(m=len(masks), xors=tp.xors, loads=tp.loads, reads=tp.reads, ratio=tp.loads / max(tp.reads, 1),
                     plan=tp.plan_secs)
            if tp.reads * cell.cols.shape[1] > 2e8:  # time only calls with real work (>= ~0.02 s of B2)
                plb = andexec.AndPlan(masks, cell.n, closure=False, arr=arr)
                best = {}
                for bw in (64, 256, 1024):
                    _, sb = andexec.run_b2_fused(cell.cols, cell.k, plb, bw, 1)
                    c, st = tp.run(cell.cols, cell.k, bw, 1)
                    best["B2"] = min(best.get("B2", 1e9), sb)
                    best["trie"] = min(best.get("trie", 1e9), st)
                r.update(b2_s=best["B2"], trie_s=best["trie"])
            rows.append(r)
        tot = dict(m=sum(r["m"] for r in rows), xors=sum(r["xors"] for r in rows), loads=sum(r["loads"] for r in rows),
                   reads=sum(r["reads"] for r in rows),
                   b2_s=sum(r.get("b2_s", 0) for r in rows), trie_s=sum(r.get("trie_s", 0) for r in rows),
                   plan_s=sum(r["plan"] for r in rows))
        tot["ratio"] = tot["loads"] / max(tot["reads"], 1)
        out[it] = dict(total=tot, calls=rows)
        print(it, json.dumps(tot), flush=True)
        atomic_json(path, out)


if __name__ == "__main__":
    main(sys.argv[1:])
