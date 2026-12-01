"""M1 exploratory (untimed, single thread, nice 10, shared host — NOT a frozen result): AND-moment route (R2-AND,
engine/pqland.cpp) vs B2 (best D3 variant) on the Phase-0 cells. Checks bit-exactness on every run. Output JSON to
derisk/results/M1/explore_<tag>.json."""
import json, os, sys, time
import numpy as np
from pql import engine, andexec
from pql.d1 import ROOT, load, atomic_json
from pql.plan import greedy
from pql.timed import w1_masks, level_masks, order_for

D3 = {"S1": ("loc", 256, 1, 0), "R1-d7Z-pool7": ("loc", 256, 1, 0), "R2-Z64": ("loc", 1024, 1, 1),
      "R1-d7Z-r13": ("loc", 256, 1, 0)}
SPECS = {"S1": "stim:S1_p0.001", "R1-d7Z-r13": "inst:google_105Q_surface_code_d3_d5_d7/d7_at_q6_7/Z/r13",
         "R1-d7Z-pool7": "pool:7:Z:7", "R2-Z64": "r2:Z/sample_64", "S4": "stim:S4_p0.001"}


def med(f, n):
    ts = [f() for _ in range(n)]
    return float(np.median(ts[1:] if n > 1 else ts))


def main(tag, items):
    out = {"note": "exploratory, untimed (single thread, nice 10, shared host); not a frozen result", "rows": []}
    cells = {}
    for cname, wl, lev in items:
        if cname not in cells:
            cells[cname] = load(SPECS[cname])
            if cname == "S1":
                cells[cname].name = "S1_p0.001"
        cell = cells[cname]
        masks = w1_masks(cell) if wl == "W1" else level_masks(cell.name, wl, lev)
        o, bw, kk, md = D3[cname]
        b2 = engine.no_sharing_plan(masks, order_for(o, cell, masks) if wl == "W1" else greedy.locality_order(masks))
        ref = {}
        def runb2():
            c, _, s = engine.run(cell.cols, cell.k, b2, bw, 1, kernel=kk, mode=md)
            ref["c"] = c
            return s
        tb2 = med(runb2, 4)
        if wl in ("W2", "W4"):  # the Phase-0 executor's moment pass (op = 1) for the same masks
            tb2 += med(lambda: engine.run(cell.cols, cell.k, b2, bw, 1, kernel=kk, mode=md, op=1)[2], 4)
        t0 = time.perf_counter(); pl = andexec.AndPlan(masks, cell.n); tplan = time.perf_counter() - t0
        b2v = {"d3best": tb2}
        for blk in (64, 256, 1024):
            def runf():
                c, s = andexec.run_b2_fused(cell.cols, cell.k, pl, blk, 1)
                assert np.array_equal(c, ref["c"].astype(np.int64)), "B2-fused mismatch"
                return s
            b2v[f"fused|b{blk}"] = med(runf, 4)
            if wl in ("W2", "W4"):  # native: the level's moments are requested too -> B2 = parity pass + moment pass
                def runm():
                    _, s = andexec.run_b2_fused(cell.cols, cell.k, pl, blk, 1, op=1)
                    return s
                b2v[f"fused|b{blk}"] += med(runm, 4)
        bestk = min(b2v, key=b2v.get)
        tb2 = b2v[bestk]
        row = dict(cell=cname, wl=wl, level=lev, masks=len(masks), b2_variants=b2v, b2_best=bestk, b2_s=tb2,
                   plan_s=tplan, plan_info=pl.info, and_route={})
        for reuse, blocks in ((1, (64, 256, 1024)), (0, (256,))):
            for blk in blocks:
                st = {}
                def runand():
                    c, s, _ = andexec.run(cell.cols, cell.k, pl, blk, 1, reuse=reuse)
                    assert np.array_equal(c, ref["c"].astype(np.int64)), "AND route mismatch"
                    st.update(s)
                    return s["exec_secs"] + s["convert_secs"]
                t = med(runand, 4)
                row["and_route"][f"reuse{reuse}|b{blk}"] = dict(secs=t, gain_vs_b2_exec_only=tb2 / t,
                                                               gain_incl_plan=tb2 / (t + tplan), **st)
        print(json.dumps(row), flush=True)
        out["rows"].append(row)
    os.makedirs(os.path.join(ROOT, "derisk", "results", "M1"), exist_ok=True)
    atomic_json(os.path.join(ROOT, "derisk", "results", "M1", f"explore_{tag}.json"), out)


if __name__ == "__main__":
    tag = sys.argv[1]
    items = [tuple(None if v == "-" else v for v in it.split(":")) for it in sys.argv[2:]]
    main(tag, items)
