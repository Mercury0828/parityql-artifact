"""Timed Phase-0 batch (run only while holding a machine-wide lock with notes): D0 timing stability, D3 B2
variants, D1 prototype gain, K5 bootstrap / jackknife timing. Pre-registered in derisk/PREREG.md (+ amendment A3).
Each stage writes derisk/results/timed/<stage>.json atomically; finished stages are skipped on restart.

Usage: python -m pql.timed [--fresh] [--stages d0,d3,d1,k5]
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time

import numpy as np

from pql import engine
from pql.d1 import ROOT, atomic_json, commit, load
from pql.plan import greedy
from pql.requests import gen

OUT = os.path.join(ROOT, "derisk", "results", "timed")


def w1_masks(cell):
    reqs = set()
    for s in cell.support:
        reqs.update(gen.subsets(s))
    return sorted(reqs, key=lambda y: (len(y), y))


def level_masks(cell_name, wl, level):
    p = os.path.join(ROOT, "requests", cell_name, f"{wl}_{level}.txt")
    return [tuple(int(v) for v in line.split()) for line in open(p) if line.strip()]


def cv(x):
    x = np.asarray(x)
    return float(x.std(ddof=1) / x.mean()) if len(x) > 1 else float("nan")


def boot_ratio_ci(a, b, seed=20261203, n=10000):
    """CI of median(a)/median(b) by resampling repetitions within each method."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)

    def meds(x):  # F12 (review): drawn in row chunks (same random stream, same values) to bound memory at large R
        ch = max(1, int(2e7 // max(1, len(x))))
        return np.concatenate([np.median(rng.choice(x, (min(ch, n - i), len(x))), axis=1) for i in range(0, n, ch)])
    ra = meds(a)
    rb = meds(b)
    r = ra / rb
    return float(np.median(a) / np.median(b)), float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))


def stage_d0(cells):
    cell = cells["R2-Z64"]
    masks = w1_masks(cell)
    pl = engine.no_sharing_plan(masks, greedy.locality_order(masks))
    out = dict(cell=cell.name, masks=len(masks), block_words=1024, kernel=1, settings={})
    for th in (1, 8, 16, 32):
        ts = [engine.run(cell.cols, cell.k, pl, 1024, th, kernel=1)[2] for _ in range(11)]
        out["settings"][th] = dict(warmup=ts[0], times=ts[1:], median=float(np.median(ts[1:])), cv=cv(ts[1:]))
        print("d0", th, out["settings"][th]["median"], out["settings"][th]["cv"], flush=True)
    ok = {th: v for th, v in out["settings"].items() if v["cv"] <= 0.05}
    out["H0_some_cv_le_5pct"] = bool(ok)
    out["thread_setting"] = min(ok, key=lambda t: ok[t]["median"]) if ok else None
    return out


VARIANTS = [(o, bw, k) for o in ("lex", "loc", "hyp") for bw in (256, 4096) for k in (0, 1)]


def order_for(o, cell, masks):
    if o == "lex":
        return None
    if o == "loc":
        return greedy.locality_order(masks)
    return greedy.hyperedge_order(cell.support, masks)


def stage_d3(cells, th):
    out = dict(thread_setting=th, cells={})
    for cname in ("S1", "R1-d7Z-pool7", "R2-Z64"):
        cell = cells[cname]
        masks = w1_masks(cell)
        res = {}
        ref = None
        for o, bw, k in VARIANTS + [("mask-major", 1024, 1)]:
            if o == "mask-major":
                pl = engine.no_sharing_plan(masks, greedy.locality_order(masks))
                ts = [engine.run(cell.cols, cell.k, pl, bw, th, mode=1, kernel=k) for _ in range(6)]
            else:
                pl = engine.no_sharing_plan(masks, order_for(o, cell, masks))
                ts = [engine.run(cell.cols, cell.k, pl, bw, th, kernel=k) for _ in range(6)]
            c = ts[-1][0]
            ref = c if ref is None else ref
            assert np.array_equal(c, ref), "B2 variant mismatch"
            key = f"{o}|b{bw}|k{k}"
            res[key] = dict(times=[t[2] for t in ts[1:]], median=float(np.median([t[2] for t in ts[1:]])))
            print("d3", cname, key, res[key]["median"], flush=True)
        best = min(res, key=lambda q: res[q]["median"])
        srt = sorted(res.values(), key=lambda v: v["median"])
        out["cells"][cname] = dict(variants=res, best=best, margin_to_second=srt[1]["median"] / srt[0]["median"])
    return out


def stage_d1(cells, th_list, b2best):
    """Prototype gain T_B2 / T_PQL (greedy beta_mid, planning included) on three cells, interleaved."""
    rng = random.Random(20261204)
    out = dict(cells={})
    items = [("W1", "R1-d7Z-pool7", None), ("W2", "R1-d7Z-pool7", "L3"), ("W4", "R1-d7Z-pool7", "L3")]
    for wl, cname, lev in items:
        cell = cells[cname]
        masks = w1_masks(cell) if wl == "W1" else level_masks(cell.name, wl, lev)
        o, bw, k, md = b2best[cname]
        b2 = engine.no_sharing_plan(masks, order_for(o, cell, masks) if wl == "W1" else greedy.locality_order(masks))
        for th in th_list:
            runs = {"B2": [], "PQL": []}
            plans_s = []
            seq = ["B2", "PQL"] * 6
            rng.shuffle(seq)
            seen = {"B2": 0, "PQL": 0}
            ref = None
            for meth in seq:
                if meth == "B2":
                    c, _, s = engine.run(cell.cols, cell.k, b2, bw, th, kernel=k, mode=md)
                    tot = s
                else:
                    t0 = time.perf_counter()
                    kept = greedy.greedy(masks, 1024)
                    pl = greedy.build_plan(masks, kept)
                    if wl == "W1":
                        pl.order = greedy.hyperedge_order(cell.support, masks)
                    ps = time.perf_counter() - t0
                    c, _, s = engine.run(cell.cols, cell.k, pl, bw, th, kernel=k)
                    tot = s + ps
                    plans_s.append(ps)
                ref = c if ref is None else ref
                assert np.array_equal(c, ref)
                seen[meth] += 1
                if seen[meth] > 1:  # first run of each method = warm-up
                    runs[meth].append(tot)
            r, lo, hi = boot_ratio_ci(runs["B2"], runs["PQL"])
            out["cells"][f"{wl}|{cname}|{lev}|t{th}"] = dict(masks=len(masks), b2=runs["B2"], pql=runs["PQL"],
                                                             plan_secs=plans_s, ratio=r, ci=[lo, hi],
                                                             b2_variant=[o, bw, k, md])
            print("d1", wl, cname, lev, th, r, lo, hi, flush=True)
    return out


def stage_k5(cells, th, b2best):
    """B2 time of the native suite with multipliers at Phase-0 scale (amendment A3):
    W1 counts + Alg. 3 post-processing; W3 with 100 bootstrap resamples (weighted requests, seed 20261201) + the 101 x
    post-processing (Eq. (B8) costs as Alg. 3; one shared code path); W5 jackknife R = 10^3 (seed 20261202): each
    replicate's counts = full counts - the omitted shot's parity bits, then Alg. 3 post-processing with K - 1, timed on
    20 replicates and extrapolated x50; W2 / W4: single-thread untimed D1 totals (upper bounds of the multi-thread time).
    Cells with K > 2e6: the bootstrap is extrapolated from the S1 per-(mask x word x resample) cost (stated)."""
    out = dict(thread_setting=th, cells={})
    per_unit = None
    for cname in ["S1"] + [c for c in cells if c != "S1"]:
        cell = cells[cname]
        masks = w1_masks(cell)
        o, bw, k, md = b2best.get(cname, ("loc", 256, 1, 0))
        pl = engine.no_sharing_plan(masks, order_for(o, cell, masks))
        counts, _, w1_exec = engine.run(cell.cols, cell.k, pl, bw, th, kernel=k, mode=md)
        cache = gen.Cache(lambda ms: None)
        cache.c = {y: int(v) for y, v in zip(masks, counts)}
        t1 = time.perf_counter()
        gen.alg3_post(cell.support, cache, cell.k)
        post1 = time.perf_counter() - t1
        K = cell.k
        W = (K + 63) // 64
        R = 100
        boot_note = "measured"
        if K <= 2_000_000:
            rng = np.random.default_rng(20261201)
            wts = rng.multinomial(K, np.full(K, 1.0 / K), size=R)
            P = int(wts.max()).bit_length()
            planes = np.zeros((R, P, W), np.uint64)
            pad = np.zeros(W * 64, np.int64)
            for r in range(R):
                pad[:K] = wts[r]
                for p in range(P):
                    bits = ((pad >> p) & 1).astype(np.uint8).reshape(W, 64)
                    planes[r, p] = np.packbits(bits, axis=1, bitorder="little").view("<u8")[:, 0]
            _, wc, s3 = engine.run(cell.cols, cell.k, pl, bw, th, kernel=k, planes=planes, mode=md)
            if cname == "S1":
                per_unit = s3 / (len(masks) * W * R * P)
        else:
            P = 4
            s3 = per_unit * len(masks) * W * R * P if per_unit else float("nan")
            boot_note = "extrapolated from S1 per mask-word-resample-plane cost"
        # W5 jackknife: 20 replicates timed in full (count adjustment + post-processing), x50
        jr = np.random.default_rng(20261202).integers(0, K, size=1000)
        midx = [np.array(y, dtype=np.int64) for y in masks]
        t2 = time.perf_counter()
        for i in jr[:20]:
            w, b = divmod(int(i), 64)
            bitcol = ((cell.cols[:, w] >> np.uint64(b)) & np.uint64(1)).astype(np.int64)
            rep = gen.Cache(lambda ms: None)
            rep.c = {y: c - int(bitcol[ix].sum() & 1) if len(y) else 0
                     for y, c, ix in zip(masks, cache.c.values(), midx)}
            gen.alg3_post(cell.support, rep, K - 1)
        w5_20 = time.perf_counter() - t2
        d1 = {}
        for wl in ("W2", "W4"):
            f = os.path.join(ROOT, "derisk", "results", "D1", f"{cell.name}__{wl}.json")
            if os.path.exists(f):
                d1[wl] = json.load(open(f))["total_secs"]
        suite = w1_exec + post1 + s3 + 101 * post1 + w5_20 * 50 + sum(d1.values())
        out["cells"][cname] = dict(k=K, masks=len(masks), w1_exec=w1_exec, w1_post=post1, w3_boot_exec=s3,
                                   boot_note=boot_note, boot_planes=P, w5_20_replicates=w5_20,
                                   w5_extrapolated_1000=w5_20 * 50, w2_w4_untimed_single_thread=d1,
                                   suite_b2_secs=suite, k5_fires_at_phase0_scale=bool(suite < 60))
        print("k5", cname, json.dumps(out["cells"][cname]), flush=True)
    return out


def stage_micro(cells, th):
    """Per-word cost micro-benchmark for the cost model (single thread): random masks of weight 1..6 over (a) 16 detectors
    (columns L1/L2-resident) and (b) all detectors of S1, blocks 64 / 256 / 1024 words, AVX2 popcount; plus the same masks
    derived from a kept parent of weight w-1 (one slot read + one raw read). ns per mask-word = median / (masks * words)."""
    rnd = random.Random(11)
    cell = cells["S1"]
    words = cell.cols.shape[1]
    out = dict(cell=cell.name, words=words, rows=[])
    for pool_n in (16, cell.n):
        for bw in (64, 256, 1024):
            for w in (1, 2, 3, 4, 6):
                masks = [tuple(sorted(rnd.sample(range(pool_n), w))) for _ in range(4000)]
                pl = engine.no_sharing_plan(masks)
                ts = [engine.run(cell.cols, cell.k, pl, bw, 1, kernel=1)[2] for _ in range(6)][1:]
                row = dict(pool=pool_n, block=bw, weight=w, raw_ns=float(np.median(ts)) / (len(masks) * words) * 1e9)
                if w >= 2:
                    par = [y[:-1] for y in masks]
                    allm = sorted(set(par) | set(masks), key=lambda y: (len(y), y))
                    kept = sorted(set(par))
                    pq = greedy.build_plan(allm, kept)
                    t2 = [engine.run(cell.cols, cell.k, pq, bw, 1, kernel=1)[2] for _ in range(6)][1:]
                    b2a = engine.no_sharing_plan(allm)
                    t3 = [engine.run(cell.cols, cell.k, b2a, bw, 1, kernel=1)[2] for _ in range(6)][1:]
                    row.update(pair_masks=len(allm), parent_plan_s=float(np.median(t2)), b2_same_masks_s=float(np.median(t3)))
                out["rows"].append(row)
                print("micro", json.dumps(row), flush=True)
    return out


def main(argv):
    fresh = "--fresh" in argv
    stages = ["d0", "d3", "d1", "k5", "micro"]
    if "--stages" in argv:
        stages = argv[argv.index("--stages") + 1].split(",")
    os.makedirs(OUT, exist_ok=True)
    specs = {"R2-Z64": "r2:Z/sample_64", "S1": "stim:S1_p0.001", "R1-d7Z-pool7": "pool:7:Z:7",
             "R1-d7Z-r13": "inst:google_105Q_surface_code_d3_d5_d7/d7_at_q6_7/Z/r13", "S4": "stim:S4_p0.001"}
    cells = {}
    for k, v in specs.items():
        t0 = time.perf_counter()
        cells[k] = load(v)
        cells[k].name = {"S1": "S1_p0.001", "S4": "S4_p0.001"}.get(k, cells[k].name)
        print("loaded", k, cells[k].k, cells[k].n, f"{time.perf_counter() - t0:.1f}s", flush=True)

    def run(stage, fn, *a):
        p = os.path.join(OUT, f"{stage}.json")
        if os.path.exists(p) and not fresh:
            return json.load(open(p))
        res = fn(*a)
        res.update(commit=commit(), finished=time.time())
        atomic_json(p, res)
        return res

    d0 = run("d0", stage_d0, cells) if "d0" in stages else json.load(open(os.path.join(OUT, "d0.json")))
    th = d0["thread_setting"] or 8
    if "d3" in stages:
        d3 = run("d3", stage_d3, cells, th)
    elif {"d1", "k5"} & set(stages):
        d3 = json.load(open(os.path.join(OUT, "d3.json")))
    else:
        d3 = {"cells": {}}
    b2best = {}
    for cname, v in d3["cells"].items():
        o, b, kk = v["best"].split("|")
        b2best[cname] = (o if o != "mask-major" else "loc", int(b[1:]), int(kk[1:]), 1 if o == "mask-major" else 0)
    if "d1" in stages:
        run("d1", stage_d1, cells, sorted({1, th}), b2best)
    if "k5" in stages:
        run("k5", stage_k5, cells, th, b2best)
    if "micro" in stages:
        run("micro", stage_micro, cells, th)


if __name__ == "__main__":
    main(sys.argv[1:])
