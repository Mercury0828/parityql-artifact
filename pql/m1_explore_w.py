"""M1 exploratory (untimed, shared host; NOT a frozen result): W3 bootstrap (100 resamples, seed 20261201 as in
pql/timed.py k5) — B2 dense bit-planes (pqlexec), B2 sparse fused (no sharing), AND route reuse 1 / 0. Exactness is
asserted between every method. Usage: python -m pql.m1_explore_w <tag> <threads> <cell>... [--planes]"""
import json, os, sys, time
import numpy as np
from pql import engine, andexec
from pql.d1 import ROOT, load, atomic_json
from pql.timed import w1_masks
from pql.m1_explore import SPECS


def planes_from(wts, W):
    R = wts.shape[0]
    P = int(wts.max()).bit_length()
    planes = np.zeros((R, P, W), np.uint64)
    K = wts.shape[1]
    pad = np.zeros(W * 64, np.int64)
    for r in range(R):
        pad[:K] = wts[r]
        for p in range(P):
            bits = ((pad >> p) & 1).astype(np.uint8).reshape(W, 64)
            planes[r, p] = np.packbits(bits, axis=1, bitorder="little").view("<u8")[:, 0]
    return planes


def main(tag, th, cells, do_planes):
    out = {"note": "exploratory, untimed (shared host); not a frozen result", "threads": th, "rows": []}
    for cname in cells:
        cell = load(SPECS[cname])
        masks = w1_masks(cell)
        K, W = cell.k, cell.cols.shape[1]
        wts = np.random.default_rng(20261201).multinomial(K, np.full(K, 1.0 / K), size=100)
        wsm = andexec.shot_major_weights(wts)
        pl = andexec.AndPlan(masks, cell.n)
        row = dict(cell=cname, k=K, masks=len(masks), plan_s=pl.plan_secs, info=pl.info, t={})
        ref = None
        if do_planes:
            planes = planes_from(wts, W)
            b2 = engine.no_sharing_plan(masks)
            _, wc, s = engine.run(cell.cols, K, b2, 256, th, kernel=1, planes=planes)
            ref = wc.astype(np.int64).reshape(len(masks), -1)
            row["t"]["B2_planes|b256"] = s
        for blk in (256, 1024):
            got, s = andexec.run_b2_fused_weighted(cell.cols, K, pl, wsm, 100, blk, th)
            ref = got if ref is None else ref
            assert np.array_equal(got, ref), "B2 sparse mismatch"
            row["t"][f"B2_sparse|b{blk}"] = s
        for reuse in (1, 0):
            for blk in (256, 1024):
                got, st = andexec.run_weighted(cell.cols, K, pl, wsm, 100, blk, th, reuse=reuse)
                assert np.array_equal(got, ref), "AND route mismatch"
                row["t"][f"AND_reuse{reuse}|b{blk}"] = st["exec_secs"] + st["convert_secs"]
                row[f"AND_reuse{reuse}|b{blk}_stats"] = st
        b2best = min(v for k_, v in row["t"].items() if k_.startswith("B2"))
        andbest = min(v for k_, v in row["t"].items() if k_.startswith("AND_reuse1"))
        row["gain_exec_only"] = b2best / andbest
        row["gain_incl_plan"] = b2best / (andbest + pl.plan_secs)
        print(json.dumps({k_: v for k_, v in row.items() if not k_.endswith("_stats")}), flush=True)
        out["rows"].append(row)
    os.makedirs(os.path.join(ROOT, "derisk", "results", "M1"), exist_ok=True)
    atomic_json(os.path.join(ROOT, "derisk", "results", "M1", f"explore_w_{tag}.json"), out)


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if x != "--planes"]
    main(a[0], int(a[1]), a[2:], "--planes" in sys.argv)
