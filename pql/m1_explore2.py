"""M1 exploratory run 2 (untimed, shared host; NOT a frozen result): budgeted AND route vs the best B2 variant.

For each item (cell, workload, level): B2 = best of {Phase-0 D3 best, register-fused at blocks 256 / 1024} (+ the
native moment pass for W2 / W4 levels; weighted: sparse fused, 100 resamples). PQL = AND route with the kept parents
chosen under beta in {1, 8, 64} MiB per worker (planning = closure + sample + selection, charged), plus the
`reuse_all` (no budget) and `reuse = 0` (conversion only) ablations. Exactness asserted for every run.
Usage: python -m pql.m1_explore2 <tag> <threads> <cell:W:level>...   (W3 = W1 masks with 100 bootstrap resamples)
"""
import json, os, sys, time
import numpy as np
from pql import engine, andexec
from pql.d1 import ROOT, load, atomic_json
from pql.plan import greedy
from pql.timed import w1_masks, level_masks, order_for
from pql.m1_explore import SPECS, D3

MiB = 1 << 20


def med(f, n):
    ts = [f() for _ in range(n)]
    return float(np.median(ts[1:] if n > 1 else ts))


def weights_shot_major(K, R=100, seed=20261201):
    rng = np.random.default_rng(seed)
    rp = (R + 31) // 32 * 32
    wsm = np.zeros((K, rp), np.uint8)
    pv = np.full(K, 1.0 / K)
    for r in range(R):
        w = rng.multinomial(K, pv)
        assert w.max() <= 15
        wsm[:, r] = w
    return wsm


def main(tag, th, items):
    out = {"note": "exploratory, untimed (shared host); not a frozen result", "threads": th, "rows": []}
    cells = {}
    for cname, wl, lev in items:
        if cname not in cells:
            cells[cname] = load(SPECS[cname])
            if cname == "S1":
                cells[cname].name = "S1_p0.001"
        cell = cells[cname]
        K = cell.k
        weighted = wl == "W3"
        masks = w1_masks(cell) if wl in ("W1", "W3") else level_masks(cell.name, wl, lev)
        t0 = time.perf_counter()
        pl = andexec.AndPlan(masks, cell.n)
        closure_s = time.perf_counter() - t0
        row = dict(cell=cname, wl=wl, level=lev, masks=len(masks), closure_s=closure_s, info=pl.info, b2={}, pql={})
        ref = {}
        if weighted:
            wsm = weights_shot_major(K)
            for blk in (256, 1024):
                def f():
                    c, s = andexec.run_b2_fused_weighted(cell.cols, K, pl, wsm, 100, blk, th)
                    ref["c"] = c
                    return s
                row["b2"][f"sparse|b{blk}"] = med(f, 2)
        else:
            o, bw, kk, md = D3[cname]
            b2 = engine.no_sharing_plan(masks, order_for(o, cell, masks) if wl == "W1" else greedy.locality_order(masks))
            def f0():
                c, _, s = engine.run(cell.cols, K, b2, bw, th, kernel=kk, mode=md)
                ref["c"] = c.astype(np.int64)
                if wl in ("W2", "W4"):
                    s += engine.run(cell.cols, K, b2, bw, th, kernel=kk, mode=md, op=1)[2]
                return s
            row["b2"]["d3best"] = med(f0, 3)
            for blk in (256, 1024):
                def f():
                    c, s = andexec.run_b2_fused(cell.cols, K, pl, blk, th)
                    assert np.array_equal(c, ref["c"])
                    if wl in ("W2", "W4"):
                        s += andexec.run_b2_fused(cell.cols, K, pl, blk, th, op=1)[1]
                    return s
                row["b2"][f"fused|b{blk}"] = med(f, 3)
        b2best = min(row["b2"].values())
        row["b2_best"] = min(row["b2"], key=row["b2"].get)
        configs = [("reuse0", 0, None, 256), ("all", 1, None, 1024)]
        configs += [(f"beta{b}MiB|b{blk}", 1, b * MiB, blk) for b in (1, 8, 64) for blk in (256, 1024)]
        for name, reuse, beta, blk in configs:
            sel = andexec.select(cell.cols, K, pl, blk, beta or 0.0, reuse_all=(beta is None))
            plan_s = closure_s + sel["sample_secs"] + sel["select_secs"]
            st = {}
            def f():
                if weighted:
                    c, s = andexec.run_weighted(cell.cols, K, pl, wsm, 100, blk, th, reuse=reuse)
                else:
                    c, s, _ = andexec.run(cell.cols, K, pl, blk, th, reuse=reuse)
                assert np.array_equal(c, ref["c"]), name
                st.update(s)
                return s["exec_secs"] + s["convert_secs"]
            t = med(f, 2 if weighted else 3)
            row["pql"][name] = dict(secs=t, plan_s=plan_s, gain_incl_plan=b2best / (t + plan_s), gain_exec=b2best / t,
                                    kept=sel["kept"], peak_arena_MB=st["peak_arena_bytes"] / 1e6)
        print(json.dumps(row), flush=True)
        out["rows"].append(row)
    os.makedirs(os.path.join(ROOT, "derisk", "results", "M1"), exist_ok=True)
    atomic_json(os.path.join(ROOT, "derisk", "results", "M1", f"explore2_{tag}.json"), out)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), [tuple(None if v == "-" else v for v in it.split(":")) for it in sys.argv[3:]])
