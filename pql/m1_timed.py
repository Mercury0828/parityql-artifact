"""M1 timed repair comparison (run only under a machine-wide lock with notes; the protocol of PREREG A3 and
prereg/M2.md: 1 warm-up + 5 timed repetitions, interleaved seeded order, median + bootstrap 95 % CI of the ratio).

Per (cell, workload): B2 (best of blocks 64 / 256 / 1024 of the strongest no-sharing kernels, in the request order
picked per item by a pre-pass over lex / loc / walk (/ hyp for W1, W3); M1-A8), PQL (AND route, kept parents
under beta, gate) and the conversion-only ablation. W1 / W3: one request set (W3 = W1 masks x 100 bootstrap resamples,
seed 20261201). W2 / W4: the native generator runs once with B2 to record its request sequence (counter / moments /
pair_moments calls with their masks); every timed repetition replays that sequence to a fresh session (the estimator's
own Python post-processing is not part of the counting phase; guide §P6.3 phases timed separately). Exactness: every
replayed answer equals the recorded B2 answer. The Gram pair moments (W2) are identical code for all backends and are
reported separately (not in the ratio).
Usage: python -m pql.m1_timed <tag> <threads> <beta_MiB> <cell:W>..."""
import hashlib, json, os, random, sys, time
import numpy as np
from pql import andexec, backends
from pql.d1 import ROOT, load, atomic_json, commit
from pql.requests import gen
from pql.timed import w1_masks, boot_ratio_ci
from pql.m1_explore import SPECS
from pql.m1_explore2 import weights_shot_major

MiB = 1 << 20
REPS = 6  # 1 warm-up + 5
BLOCKS = (64, 256, 1024)  # M1-A5: every arm (B2, PQL, conversion-only) at its best block of the same set
V3 = os.environ.get("PQL_V3", "0") == "1"
B2_MP = os.environ.get("M1_B2_MP", "1") == "1"
PREPASS_KERNEL = os.environ.get("M1_PREPASS_KERNEL", "0") == "1"  # M2: B2 chooses by its charged (deployment) time
DROP_V3 = os.environ.get("M1_DROP_V3", "0") == "1"  # run 4 (M1-A13): v3 superseded, not timed
V6_ARM = os.environ.get("M1_V6_ARM", "0") == "1"
NODFS_ARM = os.environ.get("M1_NODFS_ARM", "0") == "1"  # run 7 diagnostic: the method without the D2a executor
PREDS = []  # H-b (iii): per-call (block, route, predicted ns, charged secs) of the headline PQL arm, per item  # close-out: also time the v6 small-call threshold
V4_NAME = os.environ.get("M1_V4_NAME", "v4")         # run 4: the route-v4 code at the M1-A13 commit is reported as v5  # repair attempt 5: B2 also gets the mask-parallel kernel variant
SYM = os.environ.get("M1_SYM", "1") == "1"  # M1-A11: symmetric accounting (B2 charged its request parse + order)  # M1-A7 follow-up: add PQL with route auto ("auto|b*") as a separate arm


class Recorder:
    def __init__(self, sess):
        self.s, self.calls = sess, []

    def counter(self, m):
        m = list(m); r = self.s.counter(m); self.calls.append(("c", m, r)); return r

    def moments(self, m):
        m = list(m); r = self.s.moments(m); self.calls.append(("m", m, r)); return r

    def pair_moments(self):
        r = self.s.pair_moments(); self.calls.append(("g", None, None)); return r


def replay(calls, sess):
    for op, m, r in calls:
        if op == "g":
            continue  # M1-A5: the Gram pair moments (identical code for every arm, not in the ratio) are timed once
        elif op == "c":
            got = sess.counter(m)
            assert np.array_equal(np.asarray(got, np.int64), np.asarray(r, np.int64)), "replay parity mismatch"
        else:
            got = sess.moments(m)
            assert np.array_equal(np.asarray(got, np.int64), np.asarray(r, np.int64)), "replay moment mismatch"
    return sess.total_secs, sess.gram_secs


def run_single(cell, wl, th, beta, rng):
    K = cell.k
    masks = w1_masks(cell)
    weighted = wl == "W3"
    wsm = weights_shot_major(K) if weighted else None
    arr = andexec.mask_array(masks)
    plb = andexec.AndPlan(masks, cell.n, closure=False, arr=arr)
    ref = {}
    W = cell.cols.shape[1]

    orders = {o: andexec.request_order(masks, o, cell.support) for o in andexec.B2_ORDERS}  # kernel-only variant

    def b2(blk, o="lex"):
        """M1-A11: returns (symmetric time, kernel-only time). Symmetric = wall time of B2's own request parse (plan
        with closure off) + its order computation + the kernel, from the mask array on (as PQL is charged)."""
        def f():
            t0 = time.perf_counter()
            if o == "grp":  # repair 20 (F7): the grouped no-sharing pass in B2's space (sort + grouping charged)
                tp = andexec.TriePlan(arr, cell.n, threads=th)
                c, s, inf = tp.run_grouped(cell.cols, K, blk if blk >= 256 else 1024, th, share=0)
                s -= inf["group_secs"]  # kernel-only sensitivity: execution without the grouping (charged in t)
                del tp
                t = time.perf_counter() - t0
                if "c" not in ref:
                    ref["c"] = c
                assert np.array_equal(c, ref["c"])
                return (t if SYM else s), s
            if o in ("nlex", "nloc"):  # native raw-mask pass for B2 (m2tools R1)
                c, s = andexec.direct(cell.cols, K, arr, max(blk, 64), th, op=0, order_mode=1 if o == "nloc" else 0,
                                      par_mode=1 if blk == 0 else 0, kernel_only=True)
                t = time.perf_counter() - t0
                if "c" not in ref:
                    ref["c"] = c
                assert np.array_equal(c, ref["c"])
                return (t if SYM else s), s
            if SYM:
                pb = andexec.AndPlan(masks, cell.n, closure=False, arr=arr)
                od = (np.asarray(andexec.request_order(masks, o, cell.support), np.int32) if o == "hyp"
                      else andexec.order_from_arr(arr, o))
            else:
                pb, od = plb, orders[o]
            if weighted:
                c, s = andexec.run_b2_fused_weighted(cell.cols, K, pb, wsm, 100, max(blk, 64), th, order=od)
            elif blk == 0:  # mask-parallel variant (repair attempt 5)
                c, s = andexec.run_b2_fused_mp(cell.cols, K, pb, th, order=od)
            else:
                c, s = andexec.run_b2_fused(cell.cols, K, pb, blk, th, order=od)
            if SYM:
                del pb
            t = time.perf_counter() - t0
            if "c" not in ref:
                ref["c"] = c
            assert np.array_equal(c, ref["c"])
            return (t if SYM else s), s
        eff = (blk if blk >= 256 else 1024) if o == "grp" else (max(blk, 64) if weighted else blk)
        f.sig = ("B2", o, eff, None)  # F7 (structural; weighted b0 runs the weighted pass at block 64)
        return f

    def pql(blk, reuse):  # wall time of the complete computation (setup, plans, cleanup)
        def f():
            t0 = time.perf_counter()
            if not weighted:
                b2_pred = andexec.CR * int((arr >= 0).sum()) * W / max(1, th)
                small = b2_pred < max(2e6 / max(1, th), 3.0 * 300.0 * len(masks) / max(1, th))  # M1-A5: parallel plan
                if small or not andexec.single_level_worth(cell.cols, masks)[0]:
                    pg = andexec.AndPlan(masks, cell.n, closure=False, arr=arr)  # PQL builds its own fallback plan
                    c, _ = andexec.run_b2_fused(cell.cols, K, pg, blk, th)
                    del pg
                    t = time.perf_counter() - t0
                    assert np.array_equal(c, ref["c"])
                    return t
            pl = andexec.AndPlan(masks, cell.n, arr=arr, threads=th)
            if reuse:
                andexec.select(cell.cols, K, pl, blk, beta, cc=(0.0 if weighted else None))
            if weighted:
                c, st = andexec.run_weighted(cell.cols, K, pl, wsm, 100, blk, th, reuse=reuse)
            else:
                c, st, _ = andexec.run(cell.cols, K, pl, blk, th, reuse=reuse)
            del pl
            t = time.perf_counter() - t0
            assert np.array_equal(c, ref["c"])
            return t
        return f

    def auto(blk):  # PQL with route auto (prereg M1-A7): trie walk when raw loads <= 0.5 x B2 reads, else the AND route
        def f():
            if weighted:
                return pql(blk, 1)()
            t0 = time.perf_counter()
            if not andexec.trie_worth_planning(arr, len(masks), W, th):
                return (time.perf_counter() - t0) + pql(blk, 1)()
            tp = andexec.TriePlan(arr, cell.n, threads=th)
            if tp.loads <= 0.5 * tp.reads:
                c, _ = tp.run(cell.cols, K, blk, th)
                del tp
                t = time.perf_counter() - t0
                assert np.array_equal(c, ref["c"])
                return t
            del tp
            return (time.perf_counter() - t0) + pql(blk, 1)()
        return f

    def v3(blk):  # M1-A10: PQL v3 = PQLSession route pauto (projected -> trie -> AND route); W3: the weighted AND route
        def f():
            if weighted:
                return pql(blk, 1)()
            t0 = time.perf_counter()  # wall time of the session call (incl. session setup / teardown), mask array given
            s = backends.PQLSession(cell, th, blk, beta, route="pauto")
            c = s._compute(masks, arr, 0)
            del s
            t = time.perf_counter() - t0
            assert np.array_equal(np.asarray(c, np.int64), ref["c"])
            return t
        return f

    def v4(blk, small_ns=None, and_dfs=None, r20=None, r23=None):  # M1-A11: PQL v4 = PQLSession route v4; W3: weighted AND
        def f():
            if weighted:
                f.sig = ("PQLw", blk)  # the weighted AND route at block blk (block-sensitive)
                return pql(blk, 1)()
            t0 = time.perf_counter()
            s = backends.PQLSession(cell, th, blk, beta, route="v4", small_ns=small_ns, and_dfs=and_dfs, r20=r20,
                                    r23=r23)
            s._pred = None
            c = s._compute(masks, arr, 0)
            pr, instr = s._pred, s._instr_pending  # prediction-record instrumentation is not charged (m2tools R5)
            if not hasattr(f, "sig"):
                f.sig = backends.phys_signature(s)  # F7: from the warm-up (uncharged bookkeeping)
                f.prej = list(getattr(s, "pair_rejects", ()))  # F11 (c): pair-route rejections (warm-up)
            del s
            t = time.perf_counter() - t0 - instr
            if pr is not None and small_ns is None and and_dfs is None and r20 is None and r23 is None:  # H-b (iii)
                PREDS.append((V4_NAME, f"b{blk}", pr[0], pr[1], t))
            assert np.array_equal(np.asarray(c, np.int64), ref["c"])
            return t
        return f

    andexec.set_popcount(0)
    b2(256)()  # establishes ref
    b2_orders = andexec.B2_ORDERS if weighted else andexec.B2_ORDERS + ("nlex", "nloc") + B2_GRP  # + native raw-mask pass
    if B2_FORCE and not weighted:  # F11 pilot P6 stage 1 (development, matched layouts): B2's order fixed
        b2_orders = (B2_FORCE,)
    bo, hs, keep, pre = b2_prepass2(lambda o, bw: b2(bw, o), b2_orders, (0,) if weighted else (0, 1))
    fns = {}
    for bw in keep:
        if bw not in BLOCKS:
            fns[f"B2|b{bw}"] = b2(bw, bo)  # the mask-parallel variant
    for bw in BLOCKS:
        if bw in keep:
            fns[f"B2|b{bw}"] = b2(bw, bo)
        fns[f"PQL|b{bw}"] = pql(bw, 1)
        fns[f"conv|b{bw}"] = pql(bw, 0)
        if not DROP_V3:
            fns[f"v3|b{bw}"] = v3(bw)
        fns[f"{V4_NAME}|b{bw}"] = v4(bw)
        if V16_ARM:
            fns[f"v16|b{bw}"] = v4(bw, r20=False)
        if V19_ARM:  # F11 pilot P6 stage 1: v19 (r23 off) in the same block
            fns[f"v19|b{bw}"] = v4(bw, r23=False)
        if V6_ARM:  # close-out (M1-A16): the v6 small-call threshold (no 5 ms floor) next to v7
            fns[f"v6|b{bw}"] = v4(bw, small_ns=0.0)
        if NODFS_ARM:
            fns[f"nodfs|b{bw}"] = v4(bw, and_dfs=False)
        if V3:
            fns[f"auto|b{bw}"] = auto(bw)
    out = timed(fns, rng)
    andexec.set_popcount(0)
    out.update(b2_order=bo, b2_hs=hs, b2_blocks=keep, b2_prepass=pre,
               count_digest=hashlib.sha256(np.ascontiguousarray(ref["c"], np.int64).tobytes()).hexdigest())
    return out


def run_multi(cell, wl, th, beta, rng):
    rec = Recorder(backends.B2Session(cell, th, 1024))
    if wl == "W4":
        gen.w4(cell.n, cell.k, rec.counter, rec.moments, cell=cell.name)
    else:
        gen.w2(cell.n, cell.k, rec.counter, rec.moments, rec.pair_moments, cell=cell.name)
    calls = rec.calls
    grams = []
    if any(op == "g" for op, _, _ in calls):
        for _ in range(3):
            t0 = time.perf_counter()
            backends.gram_pair_moments(cell)
            grams.append(time.perf_counter() - t0)

    def mk(factory):
        def f():
            sess = factory()
            t, _ = replay(calls, sess)
            if not hasattr(f, "sig"):
                f.sig = backends.phys_signature(sess)  # F7: from the warm-up (uncharged bookkeeping)
                f.prej = list(getattr(sess, "pair_rejects", ()))  # F11 (c): pair-route rejections (warm-up)
            if isinstance(sess, backends.B2Session):
                return t, sess.count_secs  # (symmetric if sess.sym, kernel-only)
            if (isinstance(sess, backends.PQLSession) and sess.route == "v4" and sess.small_ns == backends.SMALL_NS
                    and sess.and_dfs is None and sess.r20 == backends.R20 and sess.r23 == (backends.R23 and sess.r22)):
                PREDS.extend((V4_NAME, f"b{sess.block}") + tuple(p) for p in sess.preds)  # H-b (iii), headline
            return t
        return f
    andexec.set_popcount(0)
    bo, hs, keep, pre = b2_prepass2(lambda o, bw: mk(lambda: backends.B2Session(cell, th, bw, order=o, sym=SYM)),
                                    (B2_FORCE,) if B2_FORCE else ("lex", "loc", "walk", "nlex", "nloc") + B2_GRP, (0, 1))
    fns = {}
    for bw in keep:
        if bw not in BLOCKS:
            fns[f"B2|b{bw}"] = mk(lambda bw=bw: backends.B2Session(cell, th, bw, order=bo, sym=SYM))
    for bw in BLOCKS:
        if bw in keep:
            fns[f"B2|b{bw}"] = mk(lambda bw=bw: backends.B2Session(cell, th, bw, order=bo, sym=SYM))
        if not DROP_V3:
            fns[f"v3|b{bw}"] = mk(lambda bw=bw: backends.PQLSession(cell, th, bw, beta, route="pauto"))
        fns[f"{V4_NAME}|b{bw}"] = mk(lambda bw=bw: backends.PQLSession(cell, th, bw, beta, route="v4"))
        if V16_ARM:
            fns[f"v16|b{bw}"] = mk(lambda bw=bw: backends.PQLSession(cell, th, bw, beta, route="v4", r20=False))
        if V19_ARM:  # F11 pilot P6 stage 1: v19 (r23 off) in the same block
            fns[f"v19|b{bw}"] = mk(lambda bw=bw: backends.PQLSession(cell, th, bw, beta, route="v4", r23=False))
        if V6_ARM:
            fns[f"v6|b{bw}"] = mk(lambda bw=bw: backends.PQLSession(cell, th, bw, beta, route="v4", small_ns=0.0))
        if NODFS_ARM:
            fns[f"nodfs|b{bw}"] = mk(lambda bw=bw: backends.PQLSession(cell, th, bw, beta, route="v4", and_dfs=False))
        if os.environ.get("M2_CELLS", "0") != "1":  # M2 H-a block (prereg/M2.md §3): B2 and PQL only on W2 / W4
            fns[f"PQL|b{bw}"] = mk(lambda bw=bw: backends.PQLSession(cell, th, bw, beta))
            fns[f"conv|b{bw}"] = mk(lambda bw=bw: backends.PQLSession(cell, th, bw, beta, reuse=0))
        if V3:
            fns[f"auto|b{bw}"] = mk(lambda bw=bw: backends.PQLSession(cell, th, bw, beta, route="auto"))
    out = timed(fns, rng)
    andexec.set_popcount(0)
    h = hashlib.sha256()
    for op, m, r in calls:  # H-c: digest of every answer of the recorded sequence (every arm's replay asserted equal)
        if op != "g" and m:
            h.update(op.encode()); h.update(np.ascontiguousarray(r, np.int64).tobytes())
    out.update(b2_order=bo, b2_hs=hs, b2_blocks=keep, b2_prepass=pre, count_digest=h.hexdigest())
    out["gram_median_s"] = float(np.median(grams)) if grams else 0.0
    out["n_calls"] = len(calls)
    return out


V16_ARM = os.environ.get("M1_V16_ARM", "0") == "1"  # F9 P5': v16 (r20 off) timed in the same block
V19_ARM = os.environ.get("M1_V19_ARM", "0") == "1"  # F11 P6 stage 1: v19 (r23 off) timed in the same block
B2_FORCE = os.environ.get("M1_B2_ORDER")  # F11 P6 stage 1 only (development): B2's order fixed (e.g. "nloc")
F8 = os.environ.get("M2_F8", "0") == "1"  # prereg/M2.md F7 / F8: duration-scaled repetitions + one series per physical path
F12_T = float(os.environ.get("M2_F12_T", "0") or 0)  # F12: duration target T (s); 0 = F8's rule (needs M2_F8 = 1)
F12_RMAX = int(os.environ.get("M2_F12_RMAX", "20000"))
LAST_TW = [None]
SETTLE = {}  # the cell's first B2 warm-up replay (b2_prepass2), for F8's R
B2_GRP = ("grp",) if os.environ.get("PQL_R20", "1") == "1" else ()  # repair 20 (F7): grouped no-sharing in B2's space


def b2_prepass2(make, orders, hs_opts):
    """M1-A10: B2's request order and popcount kernel per item by coordinate search — every (order, kernel) at block 256,
    then the winner at blocks 64 and 1024 — one run each after one warm-up. Returns (order, hs, blocks to time (pre-pass
    time <= 2 x the best), pre-pass times)."""
    reps = [1]

    def run(o, bw, hs):  # B2's configuration is chosen by the deciding accounting (the design notes: deployment,
        andexec.set_popcount(hs)  # i.e. its charged time; PREPASS_KERNEL=1 restores the kernel-time choice of M1-A12)
        ts = []
        for _ in range(reps[0]):  # M1-A17 (after run 6): median of 3 runs where one run is short (< 0.5 s), so that
            r = make(o, bw)()     # timing noise does not hand B2 a slower configuration (run 6: R2-Z64 W1 took "walk")
            ts.append((r[1] if PREPASS_KERNEL else r[0]) if isinstance(r, tuple) else r)
        return float(np.median(ts))
    t_w = run(orders[0], 256, hs_opts[0])  # warm-up
    LAST_TW[0] = t_w
    if t_w < 0.5:
        reps[0] = 3
    pre = {}
    for o in orders:
        for hs in hs_opts:
            pre[f"{o}|b256|hs{hs}"] = run(o, 256, hs)
    o, _, h = min(pre, key=pre.get).split("|")
    hs = int(h[2:])
    cand = BLOCKS + ((0,) if B2_MP else ())  # 0 = mask-parallel variant (repair attempt 5)
    for bw in cand:
        if bw != 256:
            pre[f"{o}|b{bw}|hs{hs}"] = run(o, bw, hs)
    mine = {bw: pre[f"{o}|b{bw}|hs{hs}"] for bw in cand}
    best = min(mine.values())
    keep = [bw for bw in cand if mine[bw] <= 2.0 * best]
    andexec.set_popcount(hs)
    return o, hs, keep, pre


def b2_prepass(fns):
    """M1-A8: B2's request order per item — one untimed-for-the-ratio run of every (order, block) after one warm-up
    of the first; the order of the fastest run is used for B2 at every block in the timed comparison."""
    first = next(iter(fns.values()))
    t0 = time.perf_counter()
    r0 = first()
    LAST_TW[0] = (r0[0] if isinstance(r0, tuple) else r0) if r0 is not None else time.perf_counter() - t0  # F8 t_w

    def one(f):
        r = f()
        return (r[1] if PREPASS_KERNEL else r[0]) if isinstance(r, tuple) else r
    pre = {f"{o}|b{bw}": one(f) for (o, bw), f in fns.items()}
    best = min(pre, key=pre.get)
    return best.split("|")[0], pre


BLOCK_ORDER = {256: 0, 64: 1, 1024: 2, 0: 3}  # F7: canonical representative = the first label in this order


def settle():
    """F7 settle rule (with F8): after a dataset load, wait until the median total host CPU of the sampler's last 5
    samples (~10 s) is <= 35 % (at most 180 s). The sampler file is HOSTLOAD_CSV (tools/hostload.ps1). Returns the
    wait in seconds (None if not applicable, -1 if the sampler file is missing or the limit was reached)."""
    path = os.environ.get("HOSTLOAD_CSV")
    if not F8:
        return None
    if not path or not os.path.exists(path):  # R2: no confirmation stage without live telemetry
        raise RuntimeError("F7 settle rule: HOSTLOAD_CSV missing (start tools/hostload.ps1 and pass its file)")
    import datetime as _dt
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 180.0:
        try:
            with open(path, encoding="utf-8-sig") as fh:
                tail = [x for x in fh.readlines()[-6:] if x.count(",") >= 3 and not x.startswith("utc")][-5:]
            ts = [_dt.datetime.fromisoformat(x.split(",")[0][:19]).replace(tzinfo=_dt.timezone.utc) for x in tail]
            v = [float(x.split(",")[1]) for x in tail]
            fresh = len(ts) == 5 and -5.0 <= (_dt.datetime.now(_dt.timezone.utc) - ts[-1]).total_seconds() <= 15.0
        except (OSError, ValueError, IndexError):
            v, fresh = [], False
        if fresh and float(np.median(v)) <= 35.0:
            return time.perf_counter() - t0
        time.sleep(2.0)
    return -1.0  # R2: the dataset's first stage is VOID (prereg/M2.md F9 note 2) and is re-run under the rule


def f8_reps():
    """F8: R = min(61, max(5, ceil(4 s / t_w))) timed repetitions (+ 1 warm-up); REPS - 1 = 5 outside F8.
    F12 (prereg/M2.md F12-cal / F12; set M2_F12_T = T seconds): R = min(F12_RMAX, max(5, ceil(T / t_w)))."""
    if not F8 or not LAST_TW[0]:
        return REPS - 1
    if F12_T:
        return int(min(F12_RMAX, max(5, np.ceil(F12_T / max(LAST_TW[0], 1e-9)))))
    return int(min(61, max(5, np.ceil(4.0 / max(LAST_TW[0], 1e-9)))))


def label_order(x):
    """F7 canonical order of an arm family's labels: popcount kernel hs0 before hs1 (W4p labels), then BLOCK_ORDER."""
    import re
    mb = re.search(r"\|b(\d+)", x)
    mh = re.search(r"\|hs(\d)", x)
    return (int(mh.group(1)) if mh else 0, BLOCK_ORDER.get(int(mb.group(1)), 9) if mb else 9, x)


def aliases_of(fns):
    """F7: label -> canonical label for labels of one arm family (prefix before '|') whose physical signature
    (fn.sig, set on the warm-up run) equals that of an earlier label in BLOCK_ORDER."""
    out, fam = {}, {}
    for k in fns:
        fam.setdefault(k.split("|")[0], []).append(k)
    for ks in fam.values():
        kept = []
        for k in sorted(ks, key=label_order):
            sg = getattr(fns[k], "sig", None)
            hit = next((c for c in kept if sg is not None and getattr(fns[c], "sig", None) == sg), None)
            if hit:
                out[k] = hit
            else:
                kept.append(k)
    return out


def timed(fns, rng):
    R = f8_reps() + 1
    if F8:  # F7: every label's warm-up first (seeded order), aliases resolved, then timed series of canonical labels only
        wu = list(fns)
        rng.shuffle(wu)
        for k in wu:
            fns[k]()
        al0 = aliases_of(fns)
        seq = [k for k in fns if k not in al0 for _ in range(R - 1)]
        seen = {k: 1 for k in fns}
    else:
        seq = [k for k in fns for _ in range(R)]
        seen = {k: 0 for k in fns}
    rng.shuffle(seq)
    times = {k: [] for k in fns}
    ktimes = {}
    for k in seq:
        t = fns[k]()
        if isinstance(t, tuple):  # (charged time, kernel-only time) of a B2 arm (M1-A11)
            t, tk = t
        else:
            tk = None
        seen[k] += 1
        if seen[k] > 1:  # first run of each = warm-up
            times[k].append(t)
            if tk is not None:
                ktimes.setdefault(k, []).append(tk)
    med = {k: float(np.median(v)) for k, v in times.items() if v}
    series_n = {k: len(v) for k, v in times.items()}  # F12: realised R and accumulated charged duration per series
    series_s = {k: float(np.sum(v)) for k, v in times.items()}
    al = al0 if F8 else {}
    med_all = med
    med = {k: v for k, v in med_all.items() if k not in al}  # F7: aliases never decide (no fastest-alias selection)
    b2k = min((k for k in med if k.startswith("B2")), key=med.get)
    pk = min((k for k in med if k.startswith("PQL")), key=med.get, default=None)
    ck = min((k for k in med if k.startswith("conv")), key=med.get, default=None)
    out = dict(times=times, median=med_all, b2=b2k, pql=pk, conv=ck, reps=R - 1, aliases=al,
               sigs={k: repr(getattr(f, "sig", None)) for k, f in fns.items()} if F8 else {},
               pair_rejects={k: f.prej for k, f in fns.items() if getattr(f, "prej", None)},
               series_n=series_n, series_s=series_s, f12_t=F12_T or None, f12_rmax=F12_RMAX if F12_T else None,
               t_w=LAST_TW[0])  # F12: the warm-up that set R (the cell's first B2 warm-up replay)
    if pk:  # the M1-A5 AND-route arms (W1 / W3 always; W2 / W4 only outside M2)
        r, lo, hi = boot_ratio_ci(times[b2k], times[pk])
        rc, loc, hic = boot_ratio_ci(times[b2k], times[ck])
        out.update(gain=r, ci=[lo, hi], gain_conv=rc, ci_conv=[loc, hic])
    kmed = {k: float(np.median(v)) for k, v in ktimes.items() if k not in al}
    b2kk = min(kmed, key=kmed.get) if kmed else None
    out.update(ktimes=ktimes, kmedian=kmed, b2_kernel=b2kk)
    if b2kk:  # the sensitivity for the M1-A5 PQL and conversion-only arms as well
        for nm, key in (("pql", pk), ("conv", ck)) if pk else ():
            rk, lok, hik = boot_ratio_ci(ktimes[b2kk], times[key])
            out.update({f"gain_{nm}_b2kernel": rk, f"ci_{nm}_b2kernel": [lok, hik]})
    for pre in ("auto", "pauto", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "nodfs"):  # optional arms (auto = trie, M1-A7; pauto, M1-A9; v3, M1-A10; v4, M1-A11)
        ak = [k for k in med if k.split("|")[0] == pre]
        if ak:
            ak = min(ak, key=med.get)
            ra, loa, hia = boot_ratio_ci(times[b2k], times[ak])
            out.update({pre: ak, f"gain_{pre}": ra, f"ci_{pre}": [loa, hia]})
            if b2kk:  # sensitivity: B2 charged its kernel only
                rk, lok, hik = boot_ratio_ci(ktimes[b2kk], times[ak])
                out.update({f"gain_{pre}_b2kernel": rk, f"ci_{pre}_b2kernel": [lok, hik]})
    return out


def main(tag, th, beta_mib, items):
    rng = random.Random(20261204)
    out = dict(note="M1 timed repair comparison", threads=th, beta_MiB=beta_mib, reps=REPS, rows=[])
    cells = {}
    m2 = os.environ.get("M2_CELLS", "0") == "1"  # M2 H-a / H-c block: the M2 dataset names (pql/m2_cells.py)
    if m2:
        from pql import m2_cells
        specs = m2_cells.SPECS
    else:
        specs = SPECS
    path = os.path.join(ROOT, "derisk", "results", "M2" if m2 else "M1", f"timed_{tag}.json")
    stop = os.environ.get("M1_NO_NEW_AFTER")  # "HH:MM" UTC: no new item starts after it (lock-slot hard stop)
    for it in items:
        if stop and time.strftime("%H:%M", time.gmtime()) >= stop:
            out.setdefault("not_reached", []).append(it)
            atomic_json(path, out)
            print(json.dumps({"not_reached": it}), flush=True)
            continue
        cname, wl = it.split(":")
        if cname not in cells:
            if m2 or F8:
                cell = None  # F7: drop every reference to the previous dataset before the next load and settle
                cells.clear()  # M2: one dataset in memory at a time (items are grouped by dataset)
                import gc
                gc.collect()
            cells[cname] = load(specs[cname])
            if cname in ("S1", "S4"):
                cells[cname].name = {"S1": "S1_p0.001", "S4": "S4_p0.001"}[cname]
            SETTLE[cname] = settle()
        cell = cells[cname]
        t0 = time.perf_counter()
        PREDS.clear()
        r = run_single(cell, wl, th, beta_mib * MiB, rng) if wl in ("W1", "W3") else \
            run_multi(cell, wl, th, beta_mib * MiB, rng)
        r["preds"] = list(PREDS)
        r["settle_s"] = SETTLE.pop(cname, None)  # F7: logged once per dataset load (first item of the dataset)
        r.update(cell=cname, wl=wl, wall=time.perf_counter() - t0, utc_end=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 affinity=sorted(os.sched_getaffinity(0)),
                 omp={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OMP_PROC_BIND", "OMP_PLACES")})
        print(json.dumps({k: v for k, v in r.items() if k != "times"}), flush=True)
        out["rows"].append(r)
        out["commit"] = commit()
        atomic_json(path, out)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4:])
