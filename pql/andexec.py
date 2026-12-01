"""ctypes wrapper around engine/build/libpqland.so — the AND-moment executor (M1 repair R2-AND; engine/pqland.cpp).

plan(masks, n)  -> AndPlan (subset closure, kept parents, exact inclusion–exclusion conversion); reusable across runs
run(cols, k, plan, block_words, threads, reuse=1) -> (parity counts int64[M], stats dict)
"""
from __future__ import annotations

import ctypes as C
import os
import time

import numpy as np

MAXW = int(os.environ.get("PQL_KMAXW", "8"))  # engine/pqland.cpp kMaxW: 8 (libpqland.so) or 16 (libpqland16.so)
assert MAXW in (8, 16), MAXW

_LIB = None


def lib():
    global _LIB
    if _LIB is None:
        p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "engine", "build",
                         "libpqland.so" if MAXW == 8 else f"libpqland{MAXW}.so")
        L = C.CDLL(p)
        P = C.c_void_p
        L.pqland_plan.argtypes = [P, C.c_int64, C.c_int32, C.c_int64, P, C.c_int32]
        L.pqland_plan.restype = C.c_void_p
        L.pqland_free.argtypes = [P]
        L.pqland_info.argtypes = [P, P]
        L.pqland_exec.argtypes = [P, P, C.c_int64, C.c_int64, C.c_int64, C.c_int32, C.c_int32, P, P, P, P, P]
        L.pqland_targets.argtypes = [P, P]
        L.pqland_exec.restype = C.c_int
        L.pqlb2_fused.argtypes = [P, P, C.c_int64, C.c_int64, C.c_int64, C.c_int32, P, C.c_int32, P, P]
        L.pqlb2_fused.restype = C.c_int
        L.pqland_exec_w.argtypes = [P, P, C.c_int64, C.c_int64, C.c_int64, C.c_int32, C.c_int32, P, C.c_int32,
                                    C.c_int32, P, P]
        L.pqland_exec_w.restype = C.c_int
        L.pqlb2_fused_w.argtypes = [P, P, C.c_int64, C.c_int64, C.c_int64, C.c_int32, P, P, C.c_int32, C.c_int32,
                                    P, P]
        L.pqlb2_fused_w.restype = C.c_int
        L.pqland_select.argtypes = [P, P, C.c_int64, C.c_int64, C.c_int64, C.c_double, C.c_int32, C.c_double,
                                    C.c_double, C.c_int32, P, P, P, C.c_double]
        L.pqland_set_threads.argtypes = [C.c_int32]
        L.pqland_set_popcount.argtypes = [C.c_int32]
        L.pqland_known_new.restype = C.c_void_p
        L.pqland_known_free.argtypes = [P]
        L.pqland_known_size.argtypes = [P]
        L.pqland_known_size.restype = C.c_int64
        L.pqland_known_fill.argtypes = [P, P, P, P]
        L.pqland_known_fill.restype = C.c_int64
        L.pqland_known_update.argtypes = [P, P, P]
        L.pqland_known_get.argtypes = [P, P, C.c_int64, C.c_int32, P, P]
        L.pqland_known_get.restype = C.c_int64
        L.pqland_known_put.argtypes = [P, P, C.c_int64, C.c_int32, P]
        L.pqland_select.restype = C.c_int
        L.pqltrie_xor.argtypes = [P, C.c_int64, C.c_int32, P, C.c_int64, C.c_int64, C.c_int64, C.c_int64, C.c_int32,
                                  P, P]
        L.pqltrie_xor.restype = C.c_int
        L.pqltrie_plan.argtypes = [P, C.c_int64, C.c_int32, C.c_int64, C.c_int32, P, P]
        L.pqltrie_plan.restype = C.c_void_p
        L.pqltrie_free.argtypes = [P]
        L.pqltrie_exec.argtypes = [P, P, C.c_int64, C.c_int64, C.c_int64, C.c_int32, P, P]
        L.pqltrie_exec.restype = C.c_int
        L.pqltrie_exec_grouped.argtypes = [P, P, C.c_int64, C.c_int64, C.c_int64, C.c_int32, C.c_double, C.c_int32,
                                           P, P]
        L.pqltrie_exec_grouped.restype = C.c_int
        L.pqltrie_set_gchunk.argtypes = [C.c_int64]
        L.pqlproj_plan.argtypes = [P, C.c_int64, C.c_int32, C.c_int64, P, P, C.c_int32, C.c_double, C.c_int32, P, P]
        L.pqlproj_plan.restype = C.c_void_p
        L.pqlproj_free.argtypes = [P]
        L.pqlproj_exec.argtypes = [P, P, C.c_int64, C.c_int64, C.c_int64, C.c_int32, P, P, P]
        L.pqlproj_exec.restype = C.c_int
        L.pqlpair_and.argtypes = [P, C.c_int64, C.c_int64, C.c_int64, P, C.c_int64, C.c_int32, C.c_int32, P, P]
        L.pqlpair_and.restype = C.c_int
        L.pqlpair_and_tiled.argtypes = [P, C.c_int64, C.c_int64, C.c_int64, P, C.c_int64, C.c_int32, C.c_int32,
                                        C.c_int32, P, P, P]
        L.pqlpair_and_tiled.restype = C.c_int
        L.pqlorder_loc.argtypes = [P, C.c_int64, C.c_int32, C.c_int32, P]
        L.pqlorder_loc.restype = C.c_int
        L.pql_direct.argtypes = [P, C.c_int64, C.c_int32, P, C.c_int64, C.c_int64, C.c_int64, C.c_int32, C.c_int32,
                                 C.c_int32, C.c_int32, P, P]
        L.pql_direct.restype = C.c_int
        L.pql_small.argtypes = [P, C.c_int64, C.c_int32, P, C.c_int64, C.c_int64, C.c_int64, C.c_int32, C.c_int32,
                                C.c_double, C.c_double, C.c_int64, C.c_int64, P, P]
        L.pql_small.restype = C.c_int
        L.pql_set_mp_rho.argtypes = [C.c_double]
        L.pql_set_mp_rho.restype = None
        L.pql_set_mp_rho(DIRECT_MP_RHO)
        L.pql_mfp_check.argtypes = [P, P, C.c_int64, C.c_int32, P, P, P, C.c_int32]
        L.pql_mfp_check.restype = C.c_int
        L.pql_mfp_apply.argtypes = [P, C.c_int64, C.c_int32, P, P, P, C.c_int32]
        L.pql_mfp_apply.restype = None
        L.pql_mom_from_pstore.argtypes = [P, P, C.c_int64, C.c_int32, C.c_int64, C.c_int32, P, P, C.c_int32]
        L.pql_mom_from_pstore.restype = C.c_int64
        L.pql_alg3_post.argtypes = [P, C.c_int64, P, C.c_int64, C.c_int32, P, C.c_int32, P, C.c_int32, P]
        L.pql_alg3_post.restype = C.c_int
        L.pql_jackknife_counts.argtypes = [P, C.c_int64, C.c_int32, P, C.c_int64, P, P, C.c_int32, C.c_int32, P]
        L.pql_jackknife_counts.restype = C.c_int
        L.pqlb2_fused_mp.argtypes = [P, P, C.c_int64, C.c_int64, C.c_int32, P, C.c_int32, P, P]
        L.pqlb2_fused_mp.restype = C.c_int
        # repair attempt 14: exact result retention (moment reuse, moments from retained parities, co-counting)
        L.pql_ms_new.restype = C.c_void_p
        L.pql_ms_free.argtypes = [P]
        L.pql_ms_size.argtypes = [P]
        L.pql_ms_size.restype = C.c_int64
        L.pql_ms_add.argtypes = [P, P, C.c_int64, C.c_int32, P, P]
        L.pql_ms_add.restype = None
        L.pql_ms_get.argtypes = [P, P, C.c_int64, C.c_int32, P, P, P, C.c_int32]
        L.pql_ms_get.restype = C.c_int64
        L.pql_mom_from_par.argtypes = [P, P, C.c_int64, C.c_int32, C.c_int64, P, C.c_int32, P, P, C.c_int32]
        L.pql_mom_from_par.restype = C.c_int64
        L.pql_ms_match.argtypes = [P, C.c_int64, P, C.c_int64, C.c_int32, P, P]
        L.pql_ms_match.restype = C.c_int
        L.pql_small_co.argtypes = [P, C.c_int64, C.c_int32, P, C.c_int64, C.c_int64, C.c_int64, C.c_int32,
                                   C.c_double, C.c_double, C.c_int64, C.c_int64, P, P, P]
        L.pql_small_co.restype = C.c_int
        L.pql_set_co_hs.argtypes = [C.c_int32]
        L.pql_set_co_hs.restype = None
        L.pql_set_co_hs(int(os.environ.get("PQL_CO_HS", "-1")))  # -1: the co-count kernel uses the session popcount
        L.pql_pop_singles.argtypes = [P, C.c_int64, C.c_int32, P, P]
        L.pql_pop_singles.restype = None
        L.pql_call_stats.argtypes = [P, C.c_int64, C.c_int32, C.c_int64, C.c_int32, P]
        L.pql_call_stats.restype = C.c_int
        L.pql_qg_triples.argtypes = [P, C.c_int64, C.c_int32, P, P, C.c_int64, P, C.c_int64, P, P, P, P, C.c_int32]
        L.pql_qg_triples.restype = C.c_int64
        L.pql_qg_quads.argtypes = [P, C.c_int64, C.c_int32, P, P, C.c_int64, P, C.c_int64, P, P, P, C.c_int32]
        L.pql_qg_quads.restype = C.c_int64
        L.pql_set_co_two.argtypes = [C.c_int32]
        L.pql_set_co_two.restype = None
        L.pql_set_co_two(int(os.environ.get("PQL_CO_TWO", "1")))
        _LIB = L
    return _LIB




def set_popcount(hs):
    """1: Harley-Seal (carry-save) AVX2 popcount in every kernel (B2 fused and the PQL routes alike); 0: per-vector
    nibble lookup (the M1-A1 build)."""
    lib().pqland_set_popcount(int(hs))


def mask_array(masks):
    arr = np.full((max(len(masks), 1), MAXW), -1, dtype=np.int32)
    for i, y in enumerate(masks):
        if len(y) > MAXW:
            raise ValueError(f"mask weight > {MAXW} not supported")
        arr[i, :len(y)] = y
    return arr


class MomStore:
    """Repair attempt 14: exact counts already produced in a session, as native packets that reference a call's mask
    rows and counts (kept alive here, never modified), found by galloping row comparisons. Singletons live in the
    session's dense pop array instead."""

    def __init__(self):
        self.h = lib().pql_ms_new()
        self.keep = []

    def add(self, arr, vals, pop):
        arr = np.ascontiguousarray(arr, np.int32)
        vals = np.ascontiguousarray(vals, np.int64)
        self.keep.append((arr, vals))
        lib().pql_ms_add(self.h, arr.ctypes.data, len(vals), arr.shape[1], vals.ctypes.data,
                         pop.ctypes.data if pop is not None else None)

    def __del__(self):
        if getattr(self, "h", None):
            lib().pql_ms_free(self.h)
            self.h = None

    def __len__(self):
        return int(lib().pql_ms_size(self.h))


class KnownStore:
    """Result-level sharing: AND counts of every target computed in a session (C++ hash map)."""

    def __init__(self):
        self.h = lib().pqland_known_new()

    def __del__(self):
        if getattr(self, "h", None):
            lib().pqland_known_free(self.h)
            self.h = None

    def __len__(self):
        return int(lib().pqland_known_size(self.h))

    def fill(self, plan):
        t = plan.info["targets"]
        flags = np.zeros(t, np.uint8)
        km = np.zeros(t, np.uint64)
        n = lib().pqland_known_fill(plan.h, self.h, flags.ctypes.data, km.ctypes.data)
        return flags, km, int(n)

    def update(self, plan, mout):
        v = np.ascontiguousarray(mout, np.uint64)  # keep a reference while C reads it
        lib().pqland_known_update(plan.h, self.h, v.ctypes.data)

    def get(self, arr):
        out = np.zeros(arr.shape[0], np.uint64)
        found = np.zeros(arr.shape[0], np.uint8)
        lib().pqland_known_get(self.h, arr.ctypes.data, arr.shape[0], arr.shape[1], out.ctypes.data, found.ctypes.data)
        return out, found

    def put(self, arr, vals):
        v = np.ascontiguousarray(vals, np.uint64)  # keep a reference while C reads it
        arr = np.ascontiguousarray(arr, np.int32)
        lib().pqland_known_put(self.h, arr.ctypes.data, arr.shape[0], arr.shape[1], v.ctypes.data)


MOM_FROM_PARITY_MAXW = 12  # 2^w subset lookups per mask


def mom_from_pstore(pstore, arr, m, k, threads):
    """Repair attempt 9: AND moments of the first m rows of arr from the parity store (all subsets' parities known);
    returns (counts int64[m], found uint8[m])."""
    a = np.ascontiguousarray(arr, np.int32)
    out = np.zeros(max(m, 1), np.int64)
    found = np.zeros(max(m, 1), np.uint8)
    lib().pql_mom_from_pstore(pstore.h, a.ctypes.data, m, a.shape[1], int(k), MOM_FROM_PARITY_MAXW,
                              out.ctypes.data, found.ctypes.data, int(threads))
    return out[:m], found[:m]


class AndPlan:
    def __init__(self, masks, n, closure=True, arr=None, threads=1):
        L = lib()
        L.pqland_set_threads(int(threads))  # planner threads (and the known-store lookups that follow)
        self.m = len(masks)
        if arr is None:
            arr = mask_array(masks)
        err = np.zeros(1, np.int32)
        t0 = time.perf_counter()
        arr = np.ascontiguousarray(arr, np.int32)
        self._arr = arr  # keep a reference while C reads it
        self.h = L.pqland_plan(arr.ctypes.data, self.m, arr.shape[1], n, err.ctypes.data, int(closure))
        self.plan_secs = time.perf_counter() - t0
        if not self.h:
            raise ValueError(f"pqland_plan error {err[0]}")
        info = np.zeros(3 + MAXW, np.int64)
        L.pqland_info(self.h, info.ctypes.data)
        self.info = dict(targets=int(info[0]), kept=int(info[1]), conv_terms=int(info[2 + MAXW]),
                         **{f"w{w}": int(info[1 + w]) for w in range(1, MAXW + 1)})

    def __del__(self):
        if getattr(self, "h", None):
            lib().pqland_free(self.h)
            self.h = None


def target_weights(plan: AndPlan):
    """Weights of the plan's AND targets (same order as targets(plan) and the known flags)."""
    a = np.zeros((plan.info["targets"], MAXW), np.int32)
    lib().pqland_targets(plan.h, a.ctypes.data)
    return (a >= 0).sum(axis=1)


def targets(plan: AndPlan):
    """The plan's AND targets (subset closure), weight-major lexicographic, as tuples."""
    a = np.zeros((plan.info["targets"], MAXW), np.int32)
    lib().pqland_targets(plan.h, a.ctypes.data)
    return [tuple(int(v) for v in row if v >= 0) for row in a]


def run(cols, k, plan: AndPlan, block_words=256, threads=1, reuse=1, want_moments=False, known=None, known_m=None):
    """known / known_m (optional, length = targets): AND counts supplied as scalar results of earlier requests."""
    cols = np.ascontiguousarray(cols, dtype=np.uint64)
    if known is not None:
        known = np.ascontiguousarray(known, dtype=np.uint8)
        known_m = np.ascontiguousarray(known_m, dtype=np.uint64)
    n, w = cols.shape
    out = np.zeros(max(plan.m, 1), np.int64)
    mout = np.zeros(plan.info["targets"], np.uint64) if want_moments else None
    st = np.zeros(4, np.float64)
    rc = lib().pqland_exec(plan.h, cols.ctypes.data, w, k, block_words, threads, reuse, out.ctypes.data,
                           mout.ctypes.data if want_moments else None, st.ctypes.data,
                           None if known is None else known.ctypes.data,
                           None if known is None else known_m.ctypes.data)
    if rc != 0:
        raise RuntimeError(f"pqland_exec error {rc}")
    stats = dict(exec_secs=float(st[0]), convert_secs=float(st[1]), peak_arena_bytes=float(st[2]),
                 touched_parent_words=float(st[3]))
    return out[:plan.m], stats, mout


B2_ORDERS = ("lex", "loc", "walk", "hyp")  # hyp needs the cell's support (W1 / W3 only)


def request_order(masks, name, support=None):
    """Execution order of a no-sharing pass over `masks` (None = the given order). lex: the given (weight-major
    lexicographic) order; loc: first-detector-major (Phase-0 D3 "locality"); walk: last-detector-major (sorted by the
    reversed detector sequence, the trie walk's order); hyp: hyperedge-major (Phase-0 D3; needs the support)."""
    if name == "lex":
        return None
    if name == "loc":
        from pql.plan import greedy
        return greedy.locality_order(masks)
    if name == "walk":  # vectorized: rows of the mask array reversed (-1 padding sorts first: prefix before extension)
        arr = mask_array(masks)[:len(masks)]
        arr = np.sort(arr, axis=1)  # -1 first, then ascending detectors
        rev = arr[:, ::-1]           # descending detectors, then -1 padding
        return np.lexsort(rev.T[::-1]).astype(np.int32)
    if name == "hyp":
        from pql.plan import greedy
        return np.asarray(greedy.hyperedge_order(support, masks), np.int32)
    raise ValueError(name)


def run_b2_fused(cols, k, plan: AndPlan, block_words=256, threads=1, order=None, op=0):
    """B2 variant (no sharing): register-fused XOR (op 0) or AND (op 1) of each request's raw columns + popcount."""
    cols = np.ascontiguousarray(cols, dtype=np.uint64)
    n, w = cols.shape
    out = np.zeros(max(plan.m, 1), np.int64)
    secs = np.zeros(1, np.float64)
    o = None if order is None else np.ascontiguousarray(order, dtype=np.int32)
    rc = lib().pqlb2_fused(plan.h, cols.ctypes.data, w, k, block_words, threads, None if o is None else o.ctypes.data,
                           op, out.ctypes.data, secs.ctypes.data)
    if rc != 0:
        raise RuntimeError(f"pqlb2_fused error {rc}")
    return out[:plan.m], float(secs[0])


def shot_major_weights(wts):
    """(R, K) multinomial resample counts -> (K, RP) uint8 shot-major, RP = R rounded up to 32 (zero lanes)."""
    wts = np.asarray(wts)
    r, k = wts.shape
    assert wts.max() <= 15, "weights > 15 not supported by the uint16 accumulators"
    rp = (r + 31) // 32 * 32
    out = np.zeros((k, rp), np.uint8)
    out[:, :r] = wts.T
    return np.ascontiguousarray(out)


def run_weighted(cols, k, plan: AndPlan, wsm, r, block_words=256, threads=1, reuse=1):
    """AND route, weighted requests: returns (M x R int64 weighted parity counts, stats)."""
    cols = np.ascontiguousarray(cols, dtype=np.uint64)
    n, w = cols.shape
    assert wsm.shape[0] >= k and wsm.dtype == np.uint8
    out = np.zeros((max(plan.m, 1), r), np.int64)
    st = np.zeros(5, np.float64)
    rc = lib().pqland_exec_w(plan.h, cols.ctypes.data, w, k, block_words, threads, reuse, wsm.ctypes.data,
                             wsm.shape[1], r, out.ctypes.data, st.ctypes.data)
    if rc != 0:
        raise RuntimeError(f"pqland_exec_w error {rc}")
    return out[:plan.m], dict(exec_secs=float(st[0]), convert_secs=float(st[1]), peak_arena_bytes=float(st[2]),
                              touched_parent_words=float(st[3]), bits_visited=float(st[4]))


def run_b2_fused_weighted(cols, k, plan: AndPlan, wsm, r, block_words=256, threads=1, order=None):
    """B2 weighted sparse variant (no sharing): (M x R int64, secs)."""
    cols = np.ascontiguousarray(cols, dtype=np.uint64)
    n, w = cols.shape
    out = np.zeros((max(plan.m, 1), r), np.int64)
    secs = np.zeros(1, np.float64)
    o = None if order is None else np.ascontiguousarray(order, dtype=np.int32)
    rc = lib().pqlb2_fused_w(plan.h, cols.ctypes.data, w, k, block_words, threads,
                             None if o is None else o.ctypes.data, wsm.ctypes.data, wsm.shape[1], r,
                             out.ctypes.data, secs.ctypes.data)
    if rc != 0:
        raise RuntimeError(f"pqlb2_fused_w error {rc}")
    return out[:plan.m], float(secs[0])


# Cost constants (single thread, ns): CR per word-read of the fused dense AND; CS per entry of a sparse derivation
# from a kept parent (gather + AND + popcount + compaction); CC extra per block word for compacting a kept pair.
# Fitted 2026-11-23 from the exploratory pooled-d7 runs (W1 and W2 L4, keep-all vs conversion-only, block 256) and
# checked on S1 W1 (predicted 0.199 s vs measured 0.218 s); re-fit under the CPU lock before any frozen run.
CR, CS, CC = 0.10, 1.26, 0.54


def select(cols, k, plan: AndPlan, block_words, beta_bytes, n_sample=2, cr=None, cs=None, reuse_all=False,
           known=None, known_m=None, cc=None, mode=None):
    """mode (M2 H-b iv, weighted route): None / "greedy" = the cost-based greedy; "B3" = keep every candidate;
    "B4" = frequency heuristic; "B8" = closed-form standalone rule (both budget-limited)."""
    if mode is not None:
        reuse_all = {"greedy": 0, "B3": 1, "B4": 2, "B8": 3}[mode]
    """cc: compaction cost per block word of a kept pair (CC unweighted; 0 for weighted runs, where every set bit of
    the pair is visited anyway and compaction is a small extra)."""
    """Choose the kept parents under a per-worker byte budget (planning cost returned in the stats)."""
    cols = np.ascontiguousarray(cols, dtype=np.uint64)
    n, w = cols.shape
    st = np.zeros(6, np.float64)
    rc = lib().pqland_select(plan.h, cols.ctypes.data, w, k, block_words, float(beta_bytes), n_sample,
                             CR if cr is None else cr, CS if cs is None else cs, int(reuse_all), st.ctypes.data,
                             None if known is None else known.ctypes.data,
                             None if known is None else known_m.ctypes.data, CC if cc is None else cc)
    if rc != 0:
        raise RuntimeError(f"pqland_select error {rc}")
    return dict(sample_secs=float(st[0]), select_secs=float(st[1]), kept=int(st[2]), est_bytes=float(st[3]),
                est_dense_ns=float(st[4]), est_plan_ns=float(st[5]))


def single_level_worth(cols, masks, n_sample_pairs=256, words=64, seed=0):
    """Pre-closure decision for an unweighted request set with no known AND counts (W1): the AND route can only gain
    through sparse kept pairs (conversion alone needs the same dense reads as B2). Estimate the pairs' nonzero-word
    fraction f2 on `words` sample words and return (worth, f2): worth iff
    (3 n3 / n2) * max(0, 3 CR - CS f2) > CC  (per block word, per kept pair)."""
    n2 = [y for y in masks if len(y) == 2]
    n3 = sum(1 for y in masks if len(y) == 3)
    if not n2 or n3 == 0:
        return False, None
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(n2), size=min(n_sample_pairs, len(n2)), replace=False)
    w = min(words, cols.shape[1])
    a = np.array([n2[i][0] for i in pick]); b = np.array([n2[i][1] for i in pick])
    f2 = float(((cols[a, :w] & cols[b, :w]) != 0).mean())
    per_pair = (3.0 * n3 / len(n2)) * max(0.0, 3 * CR - CS * f2)
    return per_pair > CC, f2


def run_trie(cols, k, arr, block_words=256, threads=1):
    """Prefix-trie XOR route (column-level sharing for parity requests): (counts int64[M], stats). arr: M x maxw int32
    detector rows (-1 padded). Stats: plan_secs, exec_secs, xors (column XORs per block incl. built ancestors), reads
    (B2's column reads per block, sum of weights), distinct."""
    cols = np.ascontiguousarray(cols, dtype=np.uint64)
    arr = np.ascontiguousarray(arr, dtype=np.int32)
    n, w = cols.shape
    m = arr.shape[0]
    out = np.zeros(max(m, 1), np.int64)
    st = np.zeros(6, np.float64)
    rc = lib().pqltrie_xor(arr.ctypes.data, m, arr.shape[1], cols.ctypes.data, n, w, k, block_words, threads,
                           out.ctypes.data, st.ctypes.data)
    if rc != 0:
        raise RuntimeError(f"pqltrie_xor error {rc}")
    return out[:m], dict(plan_secs=float(st[0]), exec_secs=float(st[1]), xors=float(st[2]), reads=float(st[3]),
                         distinct=float(st[4]), loads=float(st[5]))


GROUP_L2_BYTES = 1.5 * (1 << 20)  # repair attempt 20 d: group footprint budget (P-core L2 = 2 MiB, headroom)


class TriePlan:
    """Prefix-trie XOR walk program for one request set (plan once, execute on any block size / thread count).
    Attributes: plan_secs, xors, reads, distinct (see run_trie)."""

    def __init__(self, arr, n, threads=1):
        self._arr = np.ascontiguousarray(arr, dtype=np.int32)  # keep a reference while C reads it
        self.m = self._arr.shape[0]
        st = np.zeros(6, np.float64)
        err = np.zeros(1, np.int32)
        self.h = lib().pqltrie_plan(self._arr.ctypes.data, self.m, self._arr.shape[1], n, threads, st.ctypes.data,
                                    err.ctypes.data)
        if not self.h:
            raise ValueError(f"pqltrie_plan error {err[0]}")
        self.plan_secs, self.xors, self.reads, self.distinct = float(st[0]), float(st[2]), float(st[3]), float(st[4])
        self.loads = float(st[5])  # raw column loads per block (the route decision compares these with B2's reads)

    def __del__(self):
        if getattr(self, "h", None):
            lib().pqltrie_free(self.h)
            self.h = None

    def run(self, cols, k, block_words=256, threads=1):
        """(counts int64[M], exec_secs)."""
        cols = np.ascontiguousarray(cols, dtype=np.uint64)
        out = np.zeros(max(self.m, 1), np.int64)
        st = np.zeros(6, np.float64)
        rc = lib().pqltrie_exec(self.h, cols.ctypes.data, cols.shape[1], k, block_words, threads, out.ctypes.data,
                                st.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"pqltrie_exec error {rc}")
        return out[:self.m], float(st[1])

    def run_grouped(self, cols, k, block_words=256, threads=1, gbytes=GROUP_L2_BYTES, share=1):
        """Group-parallel walk (repair attempt 20 d; share = 0: grouped no-sharing evaluator). (counts int64[M],
        exec_secs incl. the native grouping, info dict: group_secs, groups, gmax_share, over_share, cols_overlap)."""
        cols = np.ascontiguousarray(cols, dtype=np.uint64)
        out = np.zeros(max(self.m, 1), np.int64)
        st = np.zeros(6, np.float64)
        rc = lib().pqltrie_exec_grouped(self.h, cols.ctypes.data, cols.shape[1], k, block_words, threads,
                                        float(gbytes), int(share), out.ctypes.data, st.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"pqltrie_exec_grouped error {rc}")
        info = dict(group_secs=float(st[0]), groups=int(st[2]), gmax_share=float(st[3]), over_share=float(st[4]),
                    cols_overlap=float(st[5]))
        return out[:self.m], float(st[0] + st[1]), info


TRIE_PLAN_NS = 100.0  # trie planning, ns per request (single thread; measured 70-110 on the M1 cells and W4p)


def call_stats(arr, n, threads):
    """Repair attempt 22 (F10): (reads, rows of weight 2, distinct detectors) of a -1-padded request array in one
    native pass (the same numbers the numpy screens compute)."""
    if arr.dtype != np.int32 or arr.ndim != 2:  # session arrays (mask_array) only
        raise TypeError((arr.dtype, arr.ndim))
    a = np.ascontiguousarray(arr)
    st = np.zeros(4, np.float64)
    if lib().pql_call_stats(a.ctypes.data, a.shape[0], a.shape[1], int(n), int(threads), st.ctypes.data) < 0:
        raise ValueError("detector id out of range")
    return int(st[0]), int(st[1]), int(st[2])


def trie_worth_planning(arr, m, W, threads, cr=None, plan_ratio=3.0, stats=None):
    """Pre-check of the auto route (before any trie planning): plan a trie walk only when the requests reach weight 3
    on average (the walk saves loads only below depth 1) and B2's predicted time exceeds plan_ratio x the predicted
    trie planning time (the M1-A5 gate pattern). stats: call_stats of arr[:m] (repair attempt 22), else numpy."""
    reads = stats[0] if stats is not None else int((arr[:m] >= 0).sum())
    if m == 0 or reads < 2.5 * m:
        return False
    b2_pred = (CR if cr is None else cr) * reads * W / max(1, threads)
    return b2_pred >= plan_ratio * TRIE_PLAN_NS * m / max(1, threads)


def column_rates(cols, k):
    """Firing rate per detector (popcount / K) — the projected route conditions on the rarest detector."""
    return np.array([int(np.bitwise_count(c).sum()) for c in cols], np.float64) / max(k, 1)


class ProjPlan:
    """Projected (conditional) execution plan for one request set (engine pqlproj_*). op 0: parity counts (uses
    pstore, a KnownStore of parity counts, for the rests t = y minus d); op 1: AND counts. proj_cost: cost of one
    projected column word relative to one walk word (per-group projection decision)."""

    def __init__(self, arr, n, rate, op=0, pstore=None, proj_cost=2.0, threads=1):
        self._arr = np.ascontiguousarray(arr, dtype=np.int32)
        self._rate = np.ascontiguousarray(rate, dtype=np.float64)
        assert self._rate.shape[0] >= n
        self.m = self._arr.shape[0]
        st = np.zeros(9, np.float64)
        err = np.zeros(1, np.int32)
        self.h = lib().pqlproj_plan(self._arr.ctypes.data, self.m, self._arr.shape[1], n, self._rate.ctypes.data,
                                    pstore.h if pstore is not None else None, op, float(proj_cost), threads,
                                    st.ctypes.data, err.ctypes.data)
        if not self.h:
            raise ValueError(f"pqlproj_plan error {err[0]}")
        self.plan_secs = float(st[0])
        self.info = dict(proj_groups=int(st[2]), direct_groups=int(st[3]), aux=int(st[4]), walk_nodes=int(st[5]),
                         need_slots=int(st[6]), proj_words=float(st[7]), direct_words=float(st[8]))

    def __del__(self):
        if getattr(self, "h", None):
            lib().pqlproj_free(self.h)
            self.h = None

    def run(self, cols, k, block_words=256, threads=1, store=None):
        """(counts int64[M], exec_secs); store: KnownStore receiving the counts of every request (incl. auxiliaries)."""
        cols = np.ascontiguousarray(cols, dtype=np.uint64)
        out = np.zeros(max(self.m, 1), np.int64)
        st = np.zeros(9, np.float64)
        rc = lib().pqlproj_exec(self.h, cols.ctypes.data, cols.shape[1], k, block_words, threads, out.ctypes.data,
                                store.h if store is not None else None, st.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"pqlproj_exec error {rc}")
        return out[:self.m], float(st[1])


PROJ_MIN_PER_DET = 50  # route pauto: requests per distinct detector below which projection cannot pay
PROJ_PLAN_NS = 300.0  # projected planning, ns per request (single thread; measured 170-400 on the M1 cells and W4p)


def proj_worth_planning(arr, m, W, threads, cr=None, plan_ratio=3.0, stats=None):
    """Pre-check of route pauto (before projected planning): mean request weight >= 2.5, at least PROJ_MIN_PER_DET
    requests per distinct detector of the call (a projected column is shared by the requests of its group; projecting
    one column word costs ~20 walk words), and B2's predicted time >= plan_ratio x the predicted planning time.
    stats: call_stats of arr[:m] (repair attempt 22), else numpy."""
    reads = stats[0] if stats is not None else int((arr[:m] >= 0).sum())
    if m == 0 or reads < 2.5 * m:
        return False
    b2_pred = (CR if cr is None else cr) * reads * W / max(1, threads)
    if b2_pred < plan_ratio * PROJ_PLAN_NS * m / max(1, threads):  # cheap checks first
        return False
    if stats is not None:  # repair attempt 22 (F10): the same distinct-detector count, native
        return m >= PROJ_MIN_PER_DET * stats[2]
    a = arr[:m]
    return m >= PROJ_MIN_PER_DET * len(np.unique(a[a >= 0]))


def order_from_arr(arr, name):
    """Vectorized request orders from a mask array (rows ascending, -1 padded): lex (None), walk (last-detector-major)
    and loc (first-detector-major, then weight, then lexicographic) — the same orders as request_order."""
    if name == "lex":
        return None
    a = np.where(arr >= 0, arr, -1)
    if name == "walk":
        s = np.sort(a, axis=1)[:, ::-1]
        return np.lexsort(s.T[::-1]).astype(np.int32)
    if name == "loc":
        w = (a >= 0).sum(1)
        keys = [a[:, j] for j in range(a.shape[1] - 1, 0, -1)] + [w, a[:, 0]]
        return np.lexsort(keys).astype(np.int32)
    raise ValueError(name)


def sampled_order(cols, k, plan, arr, block_words, threads, op=0, cands=("lex", "walk", "loc"), frac=128, min_words=32):
    """Runtime choice of the no-sharing pass's request order (PQL's gated fallback, M1-A10): time each candidate order
    on a prefix of the shots (max(min_words, W / frac) words) and keep the fastest. Returns (order, secs spent)."""
    t0 = time.perf_counter()
    W = cols.shape[1]
    ws = max(min_words, W // frac)
    if ws * 4 >= W:  # too few shots to sample: keep the request set's own order
        return None, time.perf_counter() - t0
    sub = np.ascontiguousarray(cols[:, :ws])
    best, bo = None, None
    m = plan.m
    for c in cands:
        o = order_from_arr(arr[:m], c)
        _, s = run_b2_fused(sub, ws * 64, plan, min(block_words, ws), threads, order=o, op=op)
        if best is None or s < best:
            best, bo = s, o
    return bo, time.perf_counter() - t0


PAIR_MAX_ND = 4096  # horizontal pair counting: involved detectors (per-thread nd x nd uint32 counters)


def pair_and(cols, k, pairs, threads=1, max_nd=PAIR_MAX_ND, tile=None, detpop=None):
    """Horizontal (shot-major) AND counts of detector pairs (P x 2): (uint64[P], secs); None if too many detectors.
    tile: None = per-thread full counters (pqlpair_and); an int = the tiled variant with T x T counters.
    detpop (tiled only; uint64[N] or None): receives the exact column counts of the involved detectors."""
    cols = np.ascontiguousarray(cols, dtype=np.uint64)
    pr = np.ascontiguousarray(pairs, dtype=np.int32).reshape(-1, 2)
    out = np.zeros(max(len(pr), 1), np.uint64)
    st = np.zeros(1, np.float64)
    if tile:
        if detpop is not None:
            assert detpop.dtype == np.uint64 and detpop.shape[0] >= cols.shape[0] and detpop.flags.c_contiguous
        rc = lib().pqlpair_and_tiled(cols.ctypes.data, cols.shape[0], cols.shape[1], k, pr.ctypes.data, len(pr),
                                     threads, max_nd, int(tile), out.ctypes.data, st.ctypes.data,
                                     None if detpop is None else detpop.ctypes.data)
    else:
        rc = lib().pqlpair_and(cols.ctypes.data, cols.shape[0], cols.shape[1], k, pr.ctypes.data, len(pr), threads,
                               max_nd, out.ctypes.data, st.ctypes.data)
    if rc == -3:
        return None, float(st[0])
    if rc != 0:
        raise RuntimeError(f"pqlpair_and error {rc}")
    return out[:len(pr)], float(st[0])


def single_level_worth_arr(cols, arr, n_sample_pairs=256, words=64, seed=0):
    """single_level_worth on the mask array (vectorized; the same sample and decision as the list version)."""
    w = (arr >= 0).sum(1)
    i2 = np.nonzero(w == 2)[0]
    n3 = int((w == 3).sum())
    if len(i2) == 0 or n3 == 0:
        return False, None
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(i2), size=min(n_sample_pairs, len(i2)), replace=False)
    ww = min(words, cols.shape[1])
    rows = arr[i2[pick]]
    a, b = rows[:, 0], rows[:, 1]
    f2 = float(((cols[a, :ww] & cols[b, :ww]) != 0).mean())
    per_pair = (3.0 * n3 / len(i2)) * max(0.0, 3 * CR - CS * f2)
    return per_pair > CC, f2


PAIR_INC_NS = 1.8   # horizontal pair counting: ns per co-firing pair increment (single thread, S1 / S4, tile 512)
PAIR_TILE = 512


def pair_worth(arr2, rate, k, W, threads, cr=None, ratio=0.5, cols=None, sample_words=64, out=None, dets=None):
    """Route choice for the weight-2 part of a call: horizontal counting when its predicted time (co-firing pairs of
    the involved detectors per shot x PAIR_INC_NS, plus one scan of their columns) is at most ratio x B2's predicted
    time for the same pairs. With cols, the co-firing pairs per shot are the empirical mean of C(d_s, 2) over the
    first sample_words x 64 shots (design review: the shot-degree second moment; correlated firing raises it above the
    independence estimate used without cols)."""
    m = len(arr2)
    if m < 1000:
        return False
    d = np.unique(arr2[:, :2]) if dets is None else dets  # dets: the same set, computed once by the caller
    if len(d) > PAIR_MAX_ND:
        return False
    if cols is not None:
        ws = min(sample_words, cols.shape[1])
        bits = np.unpackbits(np.ascontiguousarray(cols[d, :ws]).view(np.uint8), axis=1, bitorder="little")
        ns = min(bits.shape[1], k)
        deg = bits[:, :ns].sum(0, dtype=np.int64)
        per_shot = float((deg * (deg - 1)).sum()) / 2.0 / max(ns, 1)
    else:
        p = rate[d]
        s1, s2 = float(p.sum()), float((p * p).sum())
        per_shot = max(0.0, s1 * s1 - s2) / 2.0
    hor = k * per_shot * PAIR_INC_NS + len(d) * W * 1.0
    if out is not None:
        out["hor_ns"] = hor
    b2 = (CR if cr is None else cr) * 2 * m * W
    return hor / max(1, threads) <= ratio * b2 / max(1, threads)


def loc_order_native(arr, threads=1):
    """First-detector-major order (same as order_from_arr(arr, "loc") for weights <= 8), computed natively."""
    a = np.ascontiguousarray(arr, dtype=np.int32)
    out = np.zeros(a.shape[0], np.int32)
    lib().pqlorder_loc(a.ctypes.data, a.shape[0], a.shape[1], threads, out.ctypes.data)
    return out


# Repair attempt 8 (a), after the M1 close-out (B2 with its native raw-mask pass): the native no-sharing pass uses the
# loc (first-detector-major) order iff the detector-column matrix exceeds the last-level cache — columns then come from
# DRAM and consecutive requests sharing detectors reuse them — and is always mask-parallel. On the tuning cells this is
# B2's pre-pass choice: R1-d7Z-r13 (3.9 MB) nlex / mask-parallel; R2-Z64 (351 MB), S4 (231 MB), S1 (165 MB) nloc /
# mask-parallel (S1: within 2 % of block 256). LLC_BYTES = the i9-13900K's 36 MiB L3 (frozen platform).
LLC_BYTES = 36 << 20
# mask-parallel iff W <= DIRECT_MP_WORDS (the repair-attempt-5 rule, restored after run 6: "always mask-parallel" cost
# 2.7x on S1 W4, where B2's own mask-parallel variant was > 2x its best block in run 5 and was not timed)
DIRECT_MP_WORDS = 4096
# Repair attempt 13 (after run 8, S4 W1): above DIRECT_MP_WORDS the mode follows the call's column reuse
# rho = sum(w) / distinct detectors: mask-parallel iff rho <= DIRECT_MP_RHO (native, charged). Single-thread per-call
# evidence on the tuning calls (scratch mb13): rho <= 7 (S4 W1 / W2) mask-parallel 0.69-0.93x of the best block;
# rho 18-114 (S1 W1 / W2 / W4 levels) within about +-15 %; rho >= 1319 (S1 W4 pair level) block-parallel 1.8x faster.
DIRECT_MP_RHO = float(os.environ.get("PQL_MP_RHO", "16"))  # 0 = the width-only rule (v9)


def direct_order_words(cols):
    """Word threshold for pql_small's loc-order test (W >= threshold): 0 = always order, 2^40 = never."""
    return 0 if cols.nbytes > LLC_BYTES else 1 << 40


LAST_PAR_MODE = -1


def direct(cols, k, arr, block_words, threads, op=0, order_mode=None, par_mode=None, kernel_only=False):
    """One native no-sharing pass over the mask array (PQL's bypass / fallback): (counts int64[M], secs). Defaults
    (repair attempt 8 a): loc order iff cols.nbytes > LLC_BYTES; mask-parallel iff W <= DIRECT_MP_WORDS, else by
    column reuse (repair attempt 13: mask-parallel iff rho <= DIRECT_MP_RHO)."""
    if order_mode is None:
        order_mode = 1 if cols.nbytes > LLC_BYTES else 0
    a = np.ascontiguousarray(arr, dtype=np.int32)
    out = np.zeros(max(a.shape[0], 1), np.int64)
    st = np.zeros(4, np.float64)
    if par_mode is None:  # repair attempt 13: above DIRECT_MP_WORDS by column reuse (native mode 2)
        par_mode = 1 if cols.shape[1] <= DIRECT_MP_WORDS else 2
    rc = lib().pql_direct(a.ctypes.data, a.shape[0], a.shape[1], cols.ctypes.data, cols.shape[1], k, block_words,
                          threads, op, order_mode, par_mode, out.ctypes.data, st.ctypes.data)
    if rc != 0:
        raise RuntimeError(f"pql_direct error {rc}")
    global LAST_PAR_MODE
    LAST_PAR_MODE = int(st[3])  # the layout actually used (F7 physical-path signatures)
    # st[0] = the whole native call, st[2] = its ordering part; kernel_only returns the counting time without ordering
    return out[:a.shape[0]], float(st[0] - st[2]) if kernel_only else float(st[0])


def run_b2_fused_mp(cols, k, plan: AndPlan, threads=1, order=None, op=0):
    """B2 variant (no sharing): mask-parallel register-fused pass (threads own disjoint requests, all words)."""
    cols = np.ascontiguousarray(cols, dtype=np.uint64)
    n, w = cols.shape
    out = np.zeros(max(plan.m, 1), np.int64)
    secs = np.zeros(1, np.float64)
    o = None if order is None else np.ascontiguousarray(order, dtype=np.int32)
    rc = lib().pqlb2_fused_mp(plan.h, cols.ctypes.data, w, k, threads, None if o is None else o.ctypes.data, op,
                              out.ctypes.data, secs.ctypes.data)
    if rc != 0:
        raise RuntimeError(f"pqlb2_fused_mp error {rc}")
    return out[:plan.m], float(secs[0])


def alg3_post_native(support_sorted, masks, counts, kvals, threads=1):
    """Compiled Arms Alg. 3 post-processing (byte-identical to gen.alg3_post, same order). support_sorted: supports in
    gen.alg3_post's processing order; masks / counts: every nonempty subset's count, counts shaped (M,) or (M, R);
    kvals: K per replicate. Returns psi (S, R) float64."""
    sup = mask_array(support_sorted)[:len(support_sorted)]
    arr = mask_array(masks)[:len(masks)]
    cnt = np.ascontiguousarray(np.asarray(counts, np.int64).reshape(len(masks), -1))
    R = cnt.shape[1]
    kv = np.ascontiguousarray(np.broadcast_to(np.asarray(kvals, np.float64), (R,)))
    psi = np.zeros((len(support_sorted), R), np.float64)
    rc = lib().pql_alg3_post(sup.ctypes.data, sup.shape[0], arr.ctypes.data, arr.shape[0], arr.shape[1], cnt.ctypes.data,
                             R, kv.ctypes.data, threads, psi.ctypes.data)
    if rc != 0:
        raise RuntimeError(f"pql_alg3_post error {rc}")
    return psi


def jackknife_counts(cols, masks_arr, counts, idx, threads=1):
    """W5: counts of R jackknife replicates (replicate r omits shot idx[r]): (M, R) int64."""
    a = np.ascontiguousarray(masks_arr, np.int32)
    cnt = np.ascontiguousarray(counts, np.int64)
    ix = np.ascontiguousarray(idx, np.int64)
    out = np.zeros((a.shape[0], len(ix)), np.int64)
    cols = np.ascontiguousarray(cols, np.uint64)
    rc = lib().pql_jackknife_counts(a.ctypes.data, a.shape[0], a.shape[1], cols.ctypes.data, cols.shape[1],
                                    cnt.ctypes.data, ix.ctypes.data, len(ix), threads, out.ctypes.data)
    if rc != 0:
        raise RuntimeError(f"pql_jackknife_counts error {rc}")
    return out
