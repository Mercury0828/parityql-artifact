"""M1 repair comparison panel: per (cell, workload) the counting-phase time of B2 (best no-sharing variant), PQL
(AND route, kept parents selected under beta) and the conversion-only ablation (reuse = 0), with exactness asserted
against B2 on every request. W1: one level (all subsets of the support, <= 4). W3: W1's masks under the 100-resample
bootstrap (seed 20261201), weighted. W2 / W4: the native generators, level by level (pql/backends.py); the W2 Gram pair
moments are identical code for every backend and reported separately.
Exploratory when run outside the CPU lock; the timed M1 run uses the same driver under the lock.
Usage: python -m pql.m1_panel <tag> <threads> <beta_MiB> <reps> <cell:W>..."""
import json, os, sys, time
import numpy as np
from pql import andexec, backends
from pql.d1 import ROOT, load, atomic_json
from pql.requests import gen
from pql.timed import w1_masks
from pql.m1_explore import SPECS
from pql.m1_explore2 import weights_shot_major

MiB = 1 << 20


def single_level(cell, masks, th, beta, reps, weighted, wsm=None):
    K = cell.k
    arr = andexec.mask_array(masks)
    res = {"B2": {}, "PQL": {}, "conv_only": {}}
    plb = andexec.AndPlan(masks, cell.n, closure=False, arr=arr)
    ref = None
    for blk in (256, 1024):
        ts = []
        for _ in range(reps):
            if weighted:
                c, s = andexec.run_b2_fused_weighted(cell.cols, K, plb, wsm, 100, blk, th)
            else:
                c, s = andexec.run_b2_fused(cell.cols, K, plb, blk, th)
            ref = c if ref is None else ref
            assert np.array_equal(c, ref)
            ts.append(s)
        res["B2"][f"b{blk}"] = float(np.median(ts[1:] if reps > 1 else ts))
    # the PQL gate (same rule as backends.PQLSession): unweighted requests whose predicted B2 time is below
    # plan_ratio x predicted planning run on the B2 kernel; the gate's own cost is charged
    W = cell.cols.shape[1]
    b2_pred = andexec.CR * int((arr >= 0).sum()) * W
    small = (not weighted) and b2_pred < max(2e6, 3.0 * 300.0 * len(masks))
    t0 = time.perf_counter()
    worth = True if (weighted or small) else andexec.single_level_worth(cell.cols, masks)[0]
    gate_s = time.perf_counter() - t0
    gated = small or not worth
    for name, reuse in (("PQL", 1), ("conv_only", 0)):
        if gated:
            res[name] = {k: v + gate_s for k, v in res["B2"].items()}
            res[name]["gated"] = True
            continue
        for blk in (256, 1024):
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter()
                pl = andexec.AndPlan(masks, cell.n, arr=arr)
                sel = andexec.select(cell.cols, K, pl, blk, beta, cc=(0.0 if weighted else None)) if reuse else None
                plan = time.perf_counter() - t0
                if weighted:
                    c, st = andexec.run_weighted(cell.cols, K, pl, wsm, 100, blk, th, reuse=reuse)
                else:
                    c, st, _ = andexec.run(cell.cols, K, pl, blk, th, reuse=reuse)
                assert np.array_equal(c, ref), name
                ts.append(plan + st["exec_secs"] + st["convert_secs"])
            res[name][f"b{blk}"] = float(np.median(ts[1:] if reps > 1 else ts))
    out = {k: dict(v, best=min(x for x in v.values() if not isinstance(x, bool))) for k, v in res.items()}
    return out


def multi_level(cell, wl, th, beta):
    out, caches = {}, {}
    for name, mk in (("B2", lambda b: backends.B2Session(cell, th, b)),
                     ("PQL", lambda b: backends.PQLSession(cell, th, b, beta)),
                     ("conv_only", lambda b: backends.PQLSession(cell, th, b, beta, reuse=0))):
        out[name] = {}
        for blk in (256, 1024):
            sess = mk(blk)
            if wl == "W4":
                _, cache = gen.w4(cell.n, cell.k, sess.counter, sess.moments, cell=cell.name)
            else:
                _, _, cache = gen.w2(cell.n, cell.k, sess.counter, sess.moments, sess.pair_moments, cell=cell.name)
            caches.setdefault("ref", cache.c)
            assert cache.c == caches["ref"], name
            out[name][f"b{blk}"] = sess.total_secs
            out[name][f"b{blk}_gram"] = sess.gram_secs
            out[name][f"b{blk}_gated_calls"] = getattr(sess, "gated", None)
        out[name]["best"] = min(out[name]["b256"], out[name]["b1024"])
    return out


def main(tag, th, beta_mib, reps, items):
    beta = beta_mib * MiB
    rows = []
    cells = {}
    for it in items:
        cname, wl = it.split(":")
        if cname not in cells:
            cells[cname] = load(SPECS[cname])
            if cname in ("S1", "S4"):
                cells[cname].name = {"S1": "S1_p0.001", "S4": "S4_p0.001"}[cname]
        cell = cells[cname]
        t0 = time.perf_counter()
        if wl in ("W1", "W3"):
            masks = w1_masks(cell)
            wsm = weights_shot_major(cell.k) if wl == "W3" else None
            r = single_level(cell, masks, th, beta, reps, wl == "W3", wsm)
        else:
            r = multi_level(cell, wl, th, beta)
        row = dict(cell=cname, wl=wl, threads=th, beta_MiB=beta_mib, res=r,
                   gain_PQL=r["B2"]["best"] / r["PQL"]["best"], gain_conv_only=r["B2"]["best"] / r["conv_only"]["best"],
                   wall=time.perf_counter() - t0)
        print(json.dumps(row), flush=True)
        rows.append(row)
    os.makedirs(os.path.join(ROOT, "derisk", "results", "M1"), exist_ok=True)
    atomic_json(os.path.join(ROOT, "derisk", "results", "M1", f"panel_{tag}.json"),
                dict(note="M1 repair comparison panel", threads=th, beta_MiB=beta_mib, reps=reps, rows=rows))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), sys.argv[5:])
