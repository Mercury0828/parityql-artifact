"""M2 H-d: what a user gains — end-to-end wall clock of the native suites with their native multipliers, for B0, B1, B2
and PARITYQL, with identical compiled post-processing (andexec.alg3_post_native, byte-identical to gen.alg3_post).
Per suite and cell: T = counting (deployment accounting: every arm charged its complete per-call work) + the shared
post-processing; both reported.

Arms 
- B0  the reference reimplementation over Stim's b8 bytes (ref.odd_counts_from_b8: per shot chunk, per mask parity of
      the unpacked bits — a scalar-per-mask path, the faithful baseline);
- B1  the practitioner NumPy path over packed per-detector words (backends.B1Session);
- B2  the strongest no-sharing executor at its best configuration for this suite and cell: a pre-pass (one warm-up,
      then one run each) over request order {lex, loc, nlex, nloc} x block {64, 256, 1024, mask-parallel} on the
      suite's counting, chosen by charged time;
- PQL route v4 (the frozen method).
B0 / B1 run in full where their predicted counting time is <= SLOW_MAX_S; otherwise their counting is timed on a seeded
2 % sample of the masks and extrapolated (labelled "extrapolated"); the post-processing is then run on PQL's counts.

Suites (prereg/M2.md §5):
- arms:  W1 counts on the DEM support + Alg. 3 + the W5 jackknife (R = 1000 replicates each omitting one shot, seed
         20261202: native count adjustment + Alg. 3 with K - 1) — per R2 sample (the per-sample series: the 4 tuning
         and the 16 sealed samples) and per R1 / S cell;
- takou: W3 — W1 masks of support size <= 4 under 100 bootstrap resamples (seed 20261201, weighted counts) + Alg. 3
         (Eq. (B8)) on the full sample and on each resample (101 evaluations);
- bk25:  W4p — gen.w4p end to end (its z-tests run in the generator, identical code for every arm).
Protocol one discarded warm-up then HD_REPS = 5 timed repetitions per arm, the arms
interleaved in a seeded order (seed 20261212); every run's count digest and estimator digest — warm-up included — must
equal the first warm-up's, else the run stops (H-c). BK25: the full-vs-sampled decision for B0 / B1 is made once per arm
from the whole sequence's predicted counting time (m2tools R3 #1).

Usage (timed numbers only under a machine-wide lock): python -m pql.m2_hd <tag> <threads> <suite:cell>...
cells: SPECS names, `R2/<basis>/sample_<nn>`, or (bk25) d5pool5 / d5slice."""
import hashlib, json, os, random, sys, time
import numpy as np
from pql import andexec, backends, cells as cellmod, ref
from pql.d1 import ROOT, load, atomic_json, commit
from pql.m1_explore import SPECS
from pql.m1_explore2 import weights_shot_major
from pql.requests import gen
from pql.timed import w1_masks, boot_ratio_ci

MiB = 1 << 20
SLOW_MAX_S = 30.0
REPS = int(os.environ.get("HD_REPS", "5"))
B2_ORDERS = ("lex", "loc", "nlex", "nloc")
B2_BLOCKS = (64, 256, 1024, 0)


# design review: provenance of each arm's result. A sampled arm's counts are verified on the sample only; its
# estimator digest then validates the shared post-processing on the reference counts, not the arm's unsampled counts.
PROV_FULL = dict(timing="full", count_coverage="all masks computed by the arm and checked",
                 estimator_inputs="the arm's own counts")
PROV_SAMPLED = dict(timing="extrapolated from a seeded 2 % mask sample", count_coverage="sampled masks only, checked "
                    "against the reference rows", estimator_inputs="reference (PQL) counts for every mask")


def _digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


class _Counter:
    """One arm's counting for a suite: counter(masks) -> counts, weighted(masks) -> (M, 100), charged seconds."""

    def __init__(self, arm, cell, th, b2cfg=None):
        self.arm, self.cell, self.th, self.b2cfg = arm, cell, th, b2cfg

    def session(self):
        c, th = self.cell, self.th
        if self.arm == "B1":
            return backends.B1Session(c, 1, 0)
        if self.arm == "B2":
            o, bw = self.b2cfg
            return backends.B2Session(c, th, bw, order=o, sym=True)
        if self.arm == "PQL":
            return backends.PQLSession(c, th, 256, 8 * MiB, route="v4")
        raise ValueError(self.arm)


def _b0_counts(cell, masks, weights=None):
    return ref.odd_counts_from_b8(cell.raw, cell.n, masks, weights=weights)


def _sample_time(arm, cell, masks, exact, exact_w=None, wts=None):
    """Extrapolated counting time of a slow arm (B0 / B1) for `masks`, from a seeded 2 % mask sample; the sampled
    results are validated against the exact rows (FATAL on mismatch). B0's whole-matrix unpacking is a one-off cost:
    it is measured with a single mask and charged once; only the per-mask work is extrapolated."""
    size = min(len(masks), max(2, len(masks) // 50))
    pick = np.random.default_rng(20261211).choice(len(masks), size=size, replace=False)
    sm = [masks[i] for i in pick]
    if arm == "B0":
        t0 = time.perf_counter()
        _b0_counts(cell, sm[:1], weights=wts)
        prep = time.perf_counter() - t0
        t0 = time.perf_counter()
        c, cw = _b0_counts(cell, sm, weights=wts)
        tot = time.perf_counter() - t0
        per = max(0.0, tot - prep) / max(1, len(sm) - 1)
        t = prep + per * (len(masks) - 1)  # prep already holds one mask's counting work (m2tools R3 #3)
    else:
        t0 = time.perf_counter()
        c = backends.B1Session(cell, 1, 0).counter(sm)
        cw = None
        if wts is not None:
            cw = np.zeros((len(sm), wts.shape[0]), np.int64)
            for i, y in enumerate(sm):
                z = np.unpackbits(np.bitwise_xor.reduce(cell.cols[list(y)], axis=0).view(np.uint8),
                                  bitorder="little")[:cell.k].astype(np.int64)
                cw[i] = wts @ z
        t = (time.perf_counter() - t0) * len(masks) / len(sm)
    if not np.array_equal(np.asarray(c, np.int64), np.asarray(exact, np.int64)[pick]):
        raise SystemExit(f"H-c FATAL: {arm} sampled counts differ from the reference rows")
    if wts is not None and not np.array_equal(np.asarray(cw, np.int64), np.asarray(exact_w, np.int64)[pick]):
        raise SystemExit(f"H-c FATAL: {arm} sampled weighted counts differ from the reference rows")
    return t


def _predicted_slow(arm, cell, masks, weighted=False, R=100):
    """Predicted single-thread counting seconds of B0 / B1 (decides full vs sampled only; samples are validated).
    Constants calibrated on the tuning cell R1 d7 Z r13 (untimed 1-thread smoke, 2026-11-26: B0 W1 14.1 s, B1 W1
    0.073 s, B0 / B1 W3 ~ 13 ms per mask = the K x R weight product per mask)."""
    w = sum(len(y) for y in masks)
    if arm == "B1":
        t = 1.5e-9 * cell.cols.shape[1] * w
    else:  # B0: unpacked int64 per shot and mask
        t = 4.6e-9 * cell.k * w
    if weighted:  # per mask: the parity row (K bits) times the R resample weights
        t += 2.6e-9 * cell.k * R * len(masks)
    return t


def _b2_prepass(cell, th, run):
    """run(session) -> seconds; returns (order, block) with the smallest charged time (one warm-up first)."""
    run(backends.B2Session(cell, th, 256, order="lex", sym=True))
    best = None
    for o in B2_ORDERS:
        for bw in B2_BLOCKS:
            t = run(backends.B2Session(cell, th, bw, order=o, sym=True))
            if best is None or t < best[0]:
                best = (t, o, bw)
    return best[1], best[2]


def suite_arms(cell, th):
    masks = w1_masks(cell)
    order = sorted(cell.support, key=lambda y: (-len(y), y))
    idx = np.random.default_rng(20261202).integers(0, cell.k, size=1000)
    arr = andexec.mask_array(masks)[:len(masks)]

    def count_run(s):
        s.counter(masks)
        return s.total_secs
    b2cfg = _b2_prepass(cell, th, count_run)
    pql_counts = backends.PQLSession(cell, th, 256, 8 * MiB, route="v4").counter(masks)

    def one(arm):
        t0 = time.perf_counter()
        note = None
        if arm in ("B0", "B1") and _predicted_slow(arm, cell, masks) > SLOW_MAX_S:
            tc = _sample_time(arm, cell, masks, pql_counts)
            c = pql_counts
            note = PROV_SAMPLED
        elif arm == "B0":
            c, _ = _b0_counts(cell, masks)
            tc = time.perf_counter() - t0
        else:
            s = _Counter(arm, cell, th, b2cfg).session()
            c = s.counter(masks)
            tc = s.total_secs
        t1 = time.perf_counter()
        psi = andexec.alg3_post_native(order, masks, c, [cell.k], th)
        jk = andexec.jackknife_counts(cell.cols, arr, c, idx, th)
        psij = andexec.alg3_post_native(order, masks, jk, [cell.k - 1] * len(idx), th)
        tp = time.perf_counter() - t1
        return tc, tp, _digest(np.asarray(c, np.int64)), _digest(psi, psij), note
    return one, dict(b2_config=b2cfg)


def suite_takou(cell, th):
    masks = w1_masks(cell)
    order = sorted([s for s in cell.support if len(s) <= 4], key=lambda y: (-len(y), y))
    sub = sorted({b for s in order for b in gen.subsets(s)}, key=lambda y: (len(y), y))
    pos = {y: i for i, y in enumerate(masks)}
    rows = np.array([pos[y] for y in sub])
    wsm = weights_shot_major(cell.k)  # the 100 bootstrap resamples (seed 20261201, as M1's W3)
    wts = wsm[:cell.k, :100].T.astype(np.int64)
    arr = andexec.mask_array(masks)[:len(masks)]

    def b2w(o, bw):
        t0 = time.perf_counter()
        pl = andexec.AndPlan(masks, cell.n, closure=False, arr=arr)
        od = andexec.order_from_arr(arr, o if o in ("lex", "loc") else "lex")
        cw, _ = andexec.run_b2_fused_weighted(cell.cols, cell.k, pl, wsm, 100, max(bw, 64), th, order=od)
        s = backends.B2Session(cell, th, bw, order=o, sym=True)
        c0 = s.counter(masks)
        return time.perf_counter() - t0, np.asarray(c0, np.int64), cw

    b2w("lex", 256)
    best = None
    for o in B2_ORDERS:
        for bw in B2_BLOCKS:
            t = b2w(o, bw)[0]
            if best is None or t < best[0]:
                best = (t, o, bw)
    b2cfg = (best[1], best[2])

    def pql_w():
        t0 = time.perf_counter()
        pl = andexec.AndPlan(masks, cell.n, closure=True, arr=arr, threads=th)
        andexec.select(cell.cols, cell.k, pl, 64, 8 * MiB, cc=0.0)
        cw, _ = andexec.run_weighted(cell.cols, cell.k, pl, wsm, 100, 64, th, reuse=1)
        del pl
        c0 = backends.PQLSession(cell, th, 256, 8 * MiB, route="v4").counter(masks)
        return time.perf_counter() - t0, np.asarray(c0, np.int64), cw
    ref_pql = pql_w()

    def one(arm):
        note = None
        t0 = time.perf_counter()
        if arm in ("B0", "B1"):
            if _predicted_slow(arm, cell, masks, weighted=True) > SLOW_MAX_S:
                tc = _sample_time(arm, cell, masks, ref_pql[1], ref_pql[2], wts)
                c0, cw = ref_pql[1], ref_pql[2]
                note = PROV_SAMPLED
            else:
                if arm == "B0":
                    c0, cw = _b0_counts(cell, masks, weights=wts)
                else:
                    c0 = backends.B1Session(cell, 1, 0).counter(masks)
                    cw = np.zeros((len(masks), 100), np.int64)
                    for i, y in enumerate(masks):
                        z = np.unpackbits(np.bitwise_xor.reduce(cell.cols[list(y)], axis=0).view(np.uint8),
                                          bitorder="little")[:cell.k].astype(np.int64)
                        cw[i] = wts @ z
                tc = time.perf_counter() - t0
        elif arm == "B2":
            tc, c0, cw = b2w(*b2cfg)
        else:
            tc, c0, cw = pql_w()
        t1 = time.perf_counter()
        cnt = np.concatenate([np.asarray(c0, np.int64)[rows, None], np.asarray(cw, np.int64)[rows]], axis=1)
        psi = andexec.alg3_post_native(order, sub, cnt, [cell.k] * cnt.shape[1], th)
        tp = time.perf_counter() - t1
        return tc, tp, _digest(np.asarray(c0, np.int64), np.asarray(cw, np.int64)), _digest(psi), note
    return one, dict(b2_config=b2cfg)


def suite_bk25(cell, th):
    def gen_run(s):
        log, ev, cache = gen.w4p(cell.n, cell.k, s.counter, max_weight=16, cell=getattr(cell, "name", ""))
        return s.total_secs
    b2cfg = _b2_prepass(cell, th, gen_run)

    exact = backends.PQLSession(cell, th, 256, 8 * MiB, route="v4")
    # m2tools R3 #1: the full-vs-sampled decision is made once per arm for the whole adaptive sequence. The sequence is
    # fixed by the exact counts, so one recorded pass of the exact session gives every call's masks; the arm is sampled
    # on every call iff the sum of its per-call predictions exceeds SLOW_MAX_S (the same rule as the other suites).
    calls = []

    def rec(masks):
        masks = list(masks)
        calls.append(masks)
        return exact.counter(masks)
    gen.w4p(cell.n, cell.k, rec, max_weight=16, cell=getattr(cell, "name", ""))
    seq_pred = {a: float(sum(_predicted_slow(a, cell, m) for m in calls)) for a in ("B0", "B1")}
    seq_sampled = {a: seq_pred[a] > SLOW_MAX_S for a in ("B0", "B1")}

    class _Slow:
        """B0 / B1 driver for the adaptive W4p sequence: each call's counts come from the exact session (so the
        generator follows the same path); the arm's counting is measured in full on every call when the whole
        sequence's predicted counting time is <= SLOW_MAX_S, else on a validated 2 % sample of every call's masks and
        extrapolated (one decision per arm, m2tools R3 #1)."""

        def __init__(self, arm):
            self.arm, self.total_secs, self.exact_secs = arm, 0.0, 0.0
            self.sampled = seq_sampled[arm]
            self.wall_counting = 0.0  # wall time spent on this arm's counting (full or sampled) inside the generator

        def counter(self, masks):
            masks = list(masks)
            te = time.perf_counter()
            c = exact.counter(masks)
            self.exact_secs += time.perf_counter() - te
            t0 = time.perf_counter()
            if self.sampled:
                self.total_secs += _sample_time(self.arm, cell, masks, c)
                self.wall_counting += time.perf_counter() - t0
            else:
                got = (_b0_counts(cell, masks)[0] if self.arm == "B0"
                       else backends.B1Session(cell, 1, 0).counter(masks))
                dt = time.perf_counter() - t0
                self.total_secs += dt
                self.wall_counting += dt
                if not np.array_equal(np.asarray(got, np.int64), np.asarray(c, np.int64)):
                    raise SystemExit(f"H-c FATAL: {self.arm} counts differ (bk25)")
            return c

    def one(arm):
        s = _Slow(arm) if arm in ("B0", "B1") else _Counter(arm, cell, th, b2cfg).session()
        t0 = time.perf_counter()
        log, ev, cache = gen.w4p(cell.n, cell.k, s.counter, max_weight=16, cell=getattr(cell, "name", ""))
        tot = time.perf_counter() - t0
        own = s.total_secs
        if arm in ("B0", "B1"):  # the exact session's work inside the wrapper is not this arm's
            post = tot - s.wall_counting - s.exact_secs  # the generator's own work (identical for every arm)
        else:
            post = tot - own
        note = (dict(PROV_SAMPLED, rule=f"whole-sequence prediction {seq_pred[arm]:.1f} s > {SLOW_MAX_S:.0f} s, "
                     "every call sampled") if getattr(s, "sampled", False) else None)
        keys = sorted(cache.c)
        return own, max(0.0, post), _digest(np.array([cache.c[y] for y in keys], np.int64)), \
            hashlib.sha256(repr(ev).encode()).hexdigest(), note
    return one, dict(b2_config=b2cfg, calls=len(calls), seq_pred_s=seq_pred, seq_sampled=seq_sampled)


def _load(suite, cname):
    if suite == "bk25":
        from pql.m1_w4p_explore import make
        return make(cname)
    if cname.startswith("R2/"):
        return cellmod.r2_sample(cname[3:])
    return load(SPECS[cname])


def main(tag, th, items):
    path = os.path.join(ROOT, "derisk", "results", "M2", f"hd_{tag}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out = dict(threads=th, reps=REPS, rows={}, commit=commit())
    andexec.set_popcount(1)
    rng = random.Random(20261212)
    for it in items:
        suite, cname = it.split(":", 1)
        cell = _load(suite, cname)
        one, meta = {"arms": suite_arms, "takou": suite_takou, "bk25": suite_bk25}[suite](cell, th)
        arms = ["B0", "B1", "B2", "PQL"]
        ref_d = None
        for a in arms:  # warm-up: timings discarded, digests establish and check the reference (m2tools R3 #2)
            _, _, dc, de, _ = one(a)
            if ref_d is None:
                ref_d = (dc, de)
            if (dc, de) != ref_d:
                raise SystemExit(f"H-c FATAL: {it} arm {a} (warm-up): count / estimator digest differs")
        seq = [a for a in arms for _ in range(REPS)]
        rng.shuffle(seq)
        runs = {a: [] for a in arms}
        for a in seq:
            tc, tp, dc, de, note = one(a)
            if (dc, de) != ref_d:
                raise SystemExit(f"H-c FATAL: {it} arm {a}: count / estimator digest differs")
            runs[a].append((tc, tp, note))
        row = dict(meta, digests=ref_d)
        for a in arms:
            row[a] = dict(count_s=float(np.median([r[0] for r in runs[a]])),
                          post_s=float(np.median([r[1] for r in runs[a]])),
                          total_s=float(np.median([r[0] + r[1] for r in runs[a]])),
                          provenance=runs[a][0][2] or PROV_FULL)
        for a in ("B0", "B1", "B2"):
            tot_a = [r[0] + r[1] for r in runs[a]]
            tot_p = [r[0] + r[1] for r in runs["PQL"]]
            g, lo, hi = boot_ratio_ci(tot_a, tot_p)
            row[f"total_{a}_over_PQL"] = dict(ratio=g, ci=[lo, hi])
        row["utc_end"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        out["rows"][it] = row
        print(it, json.dumps(row), flush=True)
        atomic_json(path, out)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3:])
