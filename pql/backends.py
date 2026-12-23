"""Count backends for the native request generators (pql/requests/gen.py): counter(masks), moments(masks),
pair_moments(). Each backend accumulates the time of its counting phase (executor + planning), timed separately from
the estimator's own post-processing (guide §P6.3 "phases timed separately").

- B2Session: no sharing. Every parity request and every moment request is computed from raw columns with the best
  no-sharing kernel (register-fused XOR / AND + popcount, block-major). Identical requests are answered once (scalar
  cache of the generator); nothing is derived from other requests.
- PQLSession: AND route (engine/pqland.cpp). Result-level sharing: AND counts of every target computed in a run are
  kept as scalars and reused (moments requested later, conversion of later parity requests). Column-level sharing:
  kept compacted parents under a per-worker byte budget beta (pqland_select). reuse = 0 gives the conversion-only
  ablation. A gate sends tiny requests (predicted B2 time < gate_ns) to the B2 kernel (H-a3 fallback).
  route="trie": parity requests (counter calls) take the prefix-trie XOR route instead (column-level sharing along
  the trie of reversed detector sequences; andexec.TriePlan); moment requests keep the AND route. route="auto": a
  parity call is planned as a trie walk first (sort of the request keys, ~0.1 us per request) and takes the trie route
  when its raw column loads are at most trie_ratio x B2's column reads; otherwise the AND route as before (the trie
  planning time is charged either way). route="proj": projected (conditional) execution for parity and AND calls
  (andexec.ProjPlan): each request of weight >= 2 is counted over the shots where its rarest detector fires.
  route="pauto": a call is planned for the projected route when its mean request weight is >= 2.5 and B2's predicted
  time >= 3 x the predicted projection planning (300 ns per request / threads), and takes it when the plan's estimated
  words per shot word are <= proj_ratio x B2's column reads; otherwise the AND route (M1-A5).
"""
from __future__ import annotations

import os
import time

import numpy as np

from pql import andexec


def gram_pair_moments(cell):
    """All single and pair AND moments by a blocked Gram product of the 0/1 matrix (shared by both backends)."""
    n, k = cell.n, cell.k
    cij = np.zeros((n, n), dtype=np.int64)
    raw = cell.raw
    step = 1 << 16
    for s in range(0, k, step):
        x = np.unpackbits(raw[s:s + step], axis=1, bitorder="little")[:, :n].astype(np.float32)
        cij += np.rint(x.T @ x).astype(np.int64)
    return np.diag(cij).copy(), cij


class _Base:
    def __init__(self, cell, threads, block):
        self.cell, self.threads, self.block = cell, threads, block
        self.count_secs = 0.0   # executor time
        self.plan_secs = 0.0    # planning (PQL only)
        self.gram_secs = 0.0
        self.calls = []

    @property
    def total_secs(self):
        return self.count_secs + self.plan_secs

    def pair_moments(self):
        t0 = time.perf_counter()
        r = gram_pair_moments(self.cell)
        self.gram_secs += time.perf_counter() - t0
        return r


def phys_signature(sess):
    """F7 physical-path rule: the complete execution signature of a replayed session (route log labels plus every
    executed pass with the block it actually used). Two labels of one arm alias iff their signatures are equal."""
    if isinstance(sess, B2Session):
        eff_p = (sess.block if sess.block >= 256 else 1024) if sess.order == "grp" else sess.block
        has_m = any(c[0] == "moment" for c in sess.calls)  # "grp" moments run the native loc pass at sess.block
        return ("B2", sess.order, eff_p, sess.block if has_m else None)
    return ("PQL", tuple(c[0] for c in sess.calls), tuple(getattr(sess, "phys", ())))


class B2Session(_Base):
    name = "B2"

    def __init__(self, cell, threads, block, order="lex", sym=False):
        super().__init__(cell, threads, block)
        self.order = order  # M1-A8: request order of the no-sharing pass
        self.sym = sym      # M1-A11: charge B2's per-call request parsing and order computation (plan_secs) like PQL's

    def _kernel(self, masks, op):
        if not masks:
            return np.zeros(0, np.int64)
        arr = andexec.mask_array(masks)  # the caller-tuple conversion: uncharged for both methods
        return self._kernel_arr(masks, arr, op)

    def _kernel_arr(self, masks, arr, op):
        """B2's no-sharing pass over an already converted mask array (also the kernel of the B2 + scalar-cache
        ablation, PQLSession route "b2")."""
        t0 = time.perf_counter()
        if self.order == "grp" and op == 0:  # repair attempt 20 (F7): the grouped no-sharing pass joins B2's space
            tp = andexec.TriePlan(arr[:len(masks)], self.cell.n, threads=self.threads)
            c, s, inf = tp.run_grouped(self.cell.cols, self.cell.k, self.block if self.block >= 256 else 1024,
                                       self.threads, share=0)
            s -= inf["group_secs"]  # count = execution; the sort and the grouping are planning (charged under sym)
            del tp
            if self.sym:
                self.plan_secs += max(0.0, (time.perf_counter() - t0) - s)
            self.count_secs += s
            self.calls.append(("parity", len(masks), s))
            return c
        if self.order in ("nlex", "nloc", "grp"):  # native raw-mask pass (pql_direct), the same no-sharing tool PQL uses
            # ("grp" moments: the native loc pass)
            c, s = andexec.direct(self.cell.cols, self.cell.k, arr[:len(masks)], max(self.block, 64), self.threads,
                                  op=op, order_mode=1 if self.order in ("nloc", "grp") else 0,
                                  par_mode=1 if self.block == 0 else 0, kernel_only=True)
            if self.sym:
                self.plan_secs += max(0.0, (time.perf_counter() - t0) - s)
            self.count_secs += s
            self.calls.append(("parity" if op == 0 else "moment", len(masks), s))
            return c
        pl = andexec.AndPlan(masks, self.cell.n, closure=False, arr=arr)
        o = andexec.order_from_arr(arr[:len(masks)], self.order)
        if self.block == 0:  # mask-parallel kernel variant (repair attempt 5: given to B2 as well)
            c, s = andexec.run_b2_fused_mp(self.cell.cols, self.cell.k, pl, self.threads, order=o, op=op)
        else:
            c, s = andexec.run_b2_fused(self.cell.cols, self.cell.k, pl, self.block, self.threads, order=o, op=op)
        del pl
        if self.sym:
            self.plan_secs += max(0.0, (time.perf_counter() - t0) - s)
        self.count_secs += s
        self.calls.append(("parity" if op == 0 else "moment", len(masks), s))
        return c

    def counter(self, masks):
        return self._kernel(list(masks), 0)

    def moments(self, masks):
        return self._kernel(list(masks), 1)


AND_DFS = True  # repair attempt 10 (route v4, unweighted AND route): block-local prefix-DFS executor
MOM_FROM_PSTORE = True
# repair attempt 14 (design review, prereg M1-A21), route v4: exact result retention (MOM_RET): moment answers are kept and
# reused; once a moment call's rows are, in order, rows of the preceding parity call (the parity -> moment pattern of a
# level), parity answers are kept too and small moment calls are answered from the parities of all subsets (weights
# whose lookups MS_LOOKUP_NS x (2^w - 1 - w) cost less than counting, CR x w x W). CO_COUNT (off by default after the
# one-thread kernel check: the pass is popcount-bound, so co-counting costs a full AND pass) also produces the AND
# counts of a small parity call's top-weight rows from the same loads. Switchable per session for the pilot arms.
# repair attempt 15 (prereg M1-A22; after the repair-14 pilot): MOM_RET "lean" (the default) keeps only what paid at 8
# threads: moment reuse on calls that are not a new level's moments, the pair moments of a new level derived
# positionally from the preceding parity call (repair 8 (c) generalized to a suffix of that call), singletons from the
# parity calls' singleton segments; no parity retention, no subset reconstruction, no serial row match. "full" = repair
# attempt 14 (v11), "0" = off (v10).
MOM_RET = {"0": False, "1": "full", "full": "full", "lean": "lean"}[os.environ.get("PQL_MOMRET", "lean")]
CO_COUNT = os.environ.get("PQL_COCOUNT", "0") == "1"
MS_LOOKUP_NS = float(os.environ.get("PQL_MS_LOOKUP_NS", "30"))
# repair attempt 18 (design review modified G2, prereg M1-A25): new-level moments of triples / quadruples of a small call
# from exact scalar summaries (q of pairs, g of triples) of the session's earlier answers; switchable per session
QG = os.environ.get("PQL_QG", "0") == "1"
# freeze prep (prereg/M2.md amendment F1): the scalar-reuse layer of route v4 (lean moment reuse, positional moments
# from the preceding parity call, singletons from parity calls, moments from subset parities where gated) also runs in
# front of the fixed-route ablations of H-b (i) / (ii) and of route "b2" = the B2 + scalar-cache ablation (B2's own
# no-sharing pass and configuration for everything computed), so that route choice and scalar reuse are separated
SC_ROUTES = ("direct", "pairs", "trie", "proj", "andf", "b2")
# repair attempt 19 (after the 8-thread H-b diagnostic on the tuning cells, before any sealed contact): route v4's
# choices made by comparable cost estimates — (a) the pair route is taken when its predicted time is <= PAIR_RATIO_R19 x
# the no-sharing pass's (was 0.5: the relative estimate is accurate, 0.50 predicted vs 0.45 measured on S1 W4), and the
# pair route defers its parity retention like every other parity answer (no charged store insertion of 10^6 pairs);
# (b) the unweighted AND route is planned only when AND_READ_FACTOR x its structural lower bound of reads (2 per request
# of weight >= 2) is below the direct pass's reads (8 threads: an AND-route read costs ~3x a direct read on S1 W2);
# (c) moments from subset parities include the serial indexing of the pending parity answers in their cost
R19 = os.environ.get("PQL_R19", "1") == "1"  # default on from the re-freeze (prereg/M2.md F4)
PAIR_RATIO_R19 = 0.9
AND_READ_FACTOR = 3.0
FLUSH_NS_PER_ROW = 120.0  # KnownStore insertion, serial (1-thread measurement 2026-11-28: 95-148 ns per row)
# Repair attempt 20 (prereg/M2.md F7; method v17): group-parallel trie walk on the trie route, and the grouped
# no-sharing pass as the no-sharing fallback of large parity calls over wide columns (W > DIRECT_MP_WORDS); both at
# block max(session block, GROUP_MIN_BLOCK). PQL_R20 = 0 restores v16's execution of both.
R20 = os.environ.get("PQL_R20", "1") == "1"
GROUP_MIN_BLOCK = 256
# Repair attempt 21 (prereg/M2.md F9; method v18): the grouped paths only where the development probes show them
# winning: W <= GROUP_MAX_WORDS; the group trie only on calls of >= GROUP_TRIE_MIN_M requests (below: the grouped
# no-sharing pass). PQL_R21 = 0 gives v17.
R21 = os.environ.get("PQL_R21", "1") == "1"
GROUP_MAX_WORDS = 31250
GROUP_TRIE_MIN_M = 100000
# Repair attempt 22 (prereg/M2.md F10; method v19): v18 with decision-identical cheaper dispatch screens (only with
# r20, so the v16 arm stays v16). PQL_R22 = 0 gives v18.
R22 = os.environ.get("PQL_R22", "1") == "1"
# Repair attempt 23 (prereg/M2.md F11; method v20), only with r22: (a) in a session at block A1_BLOCK (the largest
# registered block) the native no-sharing passes over W > DIRECT_MP_WORDS run block-parallel at that block when
# ceil(W / block) >= threads (B2's nloc b1024 layout; elsewhere the frozen rule); (b) the grouped no-sharing fallback
# of rule 20 (b) only inside the shape region of its P4 evidence (M and mean weight below). PQL_R23 = 0 gives v19.
R23 = os.environ.get("PQL_R23", "1") == "1"
A1_BLOCK = 1024
GDIRECT_MAX_M = 424895
GDIRECT_MW = (1.744, 3.018)
# F11 note 1 (review): the smallest P4 probe where the grouped pass at the dispatched block
# max(b, 256) is at least as fast as the native pass at the session layout at every session block (S4, M = 7,221,
# loses at b < 1024: grouped b256 8.02 vs native mask-parallel 7.01 ms); S1 (M = 50,345) wins at every block
GDIRECT_MIN_M = 50345
RET_MAX_FRAC = 0.05  # repair attempt 17: retention may add at most 5 % to the call that produced the answers
RET_NS_PER_B_SMALL, RET_NS_PER_B_LARGE, RET_LARGE_B = 0.03, 0.1, 256 << 10  # copy model (M1-A23 measurements)
MFP_LOOKUP_NS = 80.0  # per subset-parity lookup (single-thread probes 2026-11-27: 64-109 ns on r13 / S1 stores)  # repair attempt 9 (route v4): AND moments from known subset parities
SMALL_NS = 5e6  # route v4 (repair attempt 7): calls predicted under 5 ms of B2 time go straight to the native pass
KEEP_UNWEIGHTED_V4 = False  # M1-A14: route v4 runs unweighted AND-route calls without kept parents
KEEP_MIN_RATIO = 0.75  # route v4: keep parents only if select's predicted cost <= 0.75 x the no-keep cost


class B1Session(_Base):
    """B1 (H-d): the practitioner NumPy path over the packed shot words (Stim's b8 / ptb64 layout transposed once to
    per-detector words, charged): one vectorized pass per mask — bitwise_xor.reduce (bitwise_and.reduce for AND
    counts) over the mask's columns, then bitwise_count — with the generator's scalar cache in front."""
    name = "B1"

    def _kernel(self, masks, op):
        if not masks:
            return np.zeros(0, np.int64)
        t0 = time.perf_counter()
        cols = self.cell.cols
        red = np.bitwise_xor.reduce if op == 0 else np.bitwise_and.reduce
        out = np.empty(len(masks), np.int64)
        for i, y in enumerate(masks):
            out[i] = int(np.bitwise_count(red(cols[list(y)], axis=0)).sum()) if y else 0
        self.count_secs += time.perf_counter() - t0
        self.calls.append(("B1", op, len(masks)))
        return out

    def counter(self, masks):
        return self._kernel(list(masks), 0)

    def moments(self, masks):
        return self._kernel(list(masks), 1)


class BhSession(_Base):
    """Comparator Bh (design review): a standalone horizontal pair operator for every call whose weight-2 part has
    >= 1,000 requests (shot-major pair counting, per call, nothing kept across calls, no derived results), the B2 kernel
    for everything else. Charged its complete per-call work from the mask array on (deployment accounting)."""
    name = "Bh"

    def __init__(self, cell, threads, block, order="lex"):
        super().__init__(cell, threads, block)
        self.order = order

    def _kernel(self, masks, op):
        if not masks:
            return np.zeros(0, np.int64)
        arr = andexec.mask_array(masks)[:len(masks)]
        t0 = time.perf_counter()
        w = (arr >= 0).sum(1)
        i2 = np.nonzero(w == 2)[0]
        out = np.zeros(len(masks), np.int64)
        rest = np.arange(len(masks))
        if len(i2) >= 1000:
            pr = arr[i2, :2]
            dp = np.zeros(self.cell.n, np.uint64)
            m2, _ = andexec.pair_and(self.cell.cols, self.cell.k, pr, self.threads, tile=andexec.PAIR_TILE, detpop=dp)
            if m2 is not None:
                m2 = m2.astype(np.int64)
                out[i2] = (dp[pr[:, 0]].astype(np.int64) + dp[pr[:, 1]].astype(np.int64) - 2 * m2) if op == 0 else m2
                rest = np.nonzero(w != 2)[0]
        if len(rest):
            sub = [masks[i] for i in rest]
            pl = andexec.AndPlan(sub, self.cell.n, closure=False, arr=np.ascontiguousarray(arr[rest]))
            o = andexec.order_from_arr(arr[rest], self.order)
            if self.block == 0:
                c, _ = andexec.run_b2_fused_mp(self.cell.cols, self.cell.k, pl, self.threads, order=o, op=op)
            else:
                c, _ = andexec.run_b2_fused(self.cell.cols, self.cell.k, pl, self.block, self.threads, order=o, op=op)
            out[rest] = c
        self.count_secs += time.perf_counter() - t0
        self.calls.append(("Bh", op, len(masks)))
        return out

    def counter(self, masks):
        return self._kernel(list(masks), 0)

    def moments(self, masks):
        return self._kernel(list(masks), 1)


class PQLSession(_Base):
    name = "PQL"

    def __init__(self, cell, threads, block, beta_bytes, reuse=1, gate_ns=2e6, cr=None, cs=None,
                 plan_ns_per_mask=300.0, plan_ratio=3.0, route="and", trie_ratio=0.5, proj_cost=10.0, proj_ratio=0.5, small_ns=None,
                 and_dfs=None, momret=None, cocount=None, qg=None, b2_order="nloc", r19=None, r20=None, r21=None, r22=None,
                 r23=None, derive=True):
        super().__init__(cell, threads, block)
        # T02 ablation (2026-12-23, after the v20 freeze; default True = the frozen behaviour): derive=False
        # answers moment (AND) calls from kept counts only on exact hits (the moment store, identical rows) and never
        # derives them from parity counts (no positional suffix derivation, no Eq. mobius from kept parities)
        self.derive = bool(derive)
        self.r19 = R19 if r19 is None else bool(r19)
        self.r20 = R20 if r20 is None else bool(r20)  # repair attempt 20 (v17)
        self.r21 = R21 if r21 is None else bool(r21)  # repair attempt 21 (v18)
        self.r22 = (R22 if r22 is None else bool(r22)) and self.r20  # repair attempt 22 (v19)
        self.r23 = (R23 if r23 is None else bool(r23)) and self.r22  # repair attempt 23 (v20)
        self.pair_rejects = []  # F11 (c): (weight-2 rows, predicted horizontal ns, predicted native ns), logging only
        self.phys = []  # F7 physical-path signature: per executed pass (route, block actually used or None)
        self.qg = QG if qg is None else qg
        self._lvl_pairs = None  # repair attempt 18: (rows, AND counts) of the last small all-pair moment call
        self._lvl_trig = None  # repair attempt 18: (rows, g = c + 4 m) of the last small all-triple moment call
        self.momret = MOM_RET if momret is None else ("full" if momret is True else momret)
        if not self.derive:  # code review: the ablation runs the lean layer only, without q/g summaries
            if self.momret != "lean" or self.qg:  # not an assert: must hold under python -O (code review)
                raise ValueError("derive=False needs momret='lean' and qg off")
        self.cocount = bool(CO_COUNT if cocount is None else cocount) and bool(self.momret)
        self._ms = None  # repair attempt 14: retained moment answers (andexec.MomStore, created on first use)
        self._ps = None  # repair attempt 14: retained parity answers (once the level pattern was observed)
        self._lvl = False  # repair attempt 14: a moment call matched, in order, rows of its preceding parity call
        self._co_on = False
        self._co_buf = None
        self._ret_bytes = 0  # repair attempt 16: bytes retained by the moment store (budget: beta)
        assert route in ("and", "andf", "trie", "auto", "proj", "pauto", "v4", "direct", "pairs", "b2"), route
        self.route, self.trie_ratio = route, trie_ratio
        # route v4, or a fixed route / b2 with the lean scalar layer (amendment F1): the v4 bookkeeping of counter() /
        # moments() / _moments() applies
        self._v4l = route == "v4" or (route in SC_ROUTES and self.momret == "lean")
        self._b2 = B2Session(cell, threads, block, order=b2_order, sym=True) if route == "b2" else None
        self.and_dfs = and_dfs  # None = the module default AND_DFS (diagnostic arms pass False)
        self.proj_cost, self.proj_ratio = proj_cost, proj_ratio
        self.small_ns = SMALL_NS if small_ns is None else small_ns
        self._pstore = None  # route proj: parity counts of every request answered (incl. auxiliaries); lazy
        self.rate = None
        self.srate = None  # route v4: firing rates from a 4096-shot sample (once per session, charged)
        self._last_parity = None
        self._ppend = []  # repair attempt 11: parity answers not yet indexed in the parity store (deferred retention)
        self.preds = []  # M2 H-b (iii): (route, predicted ns of the chosen route, charged secs of the call)
        self._pred = None  # H-b (iii): (route, predicted ns) of the current call
        self._instr_pending = 0.0  # seconds of prediction-record instrumentation in the current call (not charged)
        self._pop = None  # route v4: exact single-detector counts (dense, -1 = unknown; cached)
        self.beta, self.reuse, self.gate_ns = beta_bytes, reuse, gate_ns
        self.plan_ns_per_mask, self.plan_ratio = plan_ns_per_mask, plan_ratio
        self.cr = andexec.CR if cr is None else cr
        self.cs = andexec.CS if cs is None else cs
        self._store = None  # AND counts of every target computed (result-level sharing); created on first use
        self._order_words = andexec.direct_order_words(cell.cols)
        self.gated = 0
        self.n_calls = 0  # computed calls so far (the W1 pre-closure test applies to a session's first call only)

    def _a1(self, W):
        """F11 (a): True iff this session's native no-sharing passes over W words run block-parallel at the session
        block (matched to B2's nloc b1024 layout)."""
        return (self.r23 and self.block >= A1_BLOCK and W > andexec.DIRECT_MP_WORDS
                and -(-W // self.block) >= max(1, self.threads))

    def _gdirect_ok(self, m, entries):
        """F11 (b): the grouped no-sharing fallback only inside the shape region of rule 20 (b)'s P4 evidence
        (entries = the call's request entries, i.e. reads per word)."""
        if not self.r23:
            return True
        mw = entries / max(1, m)
        return GDIRECT_MIN_M <= m <= GDIRECT_MAX_M and GDIRECT_MW[0] <= mw <= GDIRECT_MW[1]

    @property
    def store(self):
        if self._store is None:
            self._store = andexec.KnownStore()
        return self._store

    @property
    def pstore(self):
        if self._pstore is None:
            self._pstore = andexec.KnownStore()
        if self._ppend:  # repair attempt 11: deferred parity answers are indexed before any reader of the store
            self._flush_ppend()
        return self._pstore

    def _compute(self, masks, arr, op):
        """op 0: parity counts of masks are wanted; op 1: AND counts. Returns the wanted counts. Route v4 (repair
        attempt 4): weight-1 requests from the column counts, the weight-2 part of a pair-heavy call by horizontal
        (shot-major) pair counting when its cost estimate wins, everything else as route pauto (v3)."""
        if self.route == "direct":  # fixed-route ablation: every call by the native no-sharing pass
            t0 = time.perf_counter()
            c, s = andexec.direct(self.cell.cols, self.cell.k, arr[:len(masks)], self.block, self.threads, op=op)
            self.count_secs += s
            self.plan_secs += max(0.0, (time.perf_counter() - t0) - s)
            self.calls.append(("direct", op, len(masks), s))
            self.phys.append(("direct", self.block if andexec.LAST_PAR_MODE == 0 else None))
            return c
        if self.route == "pairs":  # fixed-route ablation: weight-2 part by horizontal pair counting, rest direct
            return self._pairs_then(masks, arr[:len(masks)], op)
        if self.route == "b2":  # B2 + scalar cache (amendment F1): B2's no-sharing pass in B2's configuration
            b = self._b2
            c0, p0 = b.count_secs, b.plan_secs
            c = b._kernel_arr(masks, arr[:len(masks)], op)
            self.count_secs += b.count_secs - c0
            self.plan_secs += b.plan_secs - p0
            self.calls.append(("b2", op, len(masks), b.count_secs - c0))
            self.phys.append(("b2", b.order, (b.block if b.block >= 256 else 1024) if (b.order == "grp" and op == 0)
                              else b.block))
            return c
        if self.route != "v4":
            return self._compute_core(masks, arr, op)
        cell = self.cell
        W = cell.cols.shape[1]
        arr = arr[:len(masks)]
        t0 = time.perf_counter()
        # cheap metadata first (design review): the small-call gate — predicted B2 time below max(SMALL_NS, plan_ratio x
        # predicted planning) — is evaluated natively and, if small, the native no-sharing pass runs in the same
        # ctypes call (repair attempt 7: Python's per-call work was ~60 us at 8 threads on R1-d7Z-r13)
        th = max(1, self.threads)
        gate = max(self.small_ns, self.gate_ns, self.plan_ratio * self.plan_ns_per_mask * len(masks) / th)
        c = np.empty(len(masks), np.int64)
        st = np.zeros(4, np.float64)
        co = op == 0 and self._co_on
        if co:  # repair attempt 14: the AND of the top-weight rows from the same loads (retained by counter())
            cob = np.empty(len(masks), np.int64)
            rc = andexec.lib().pql_small_co(arr.ctypes.data, len(masks), arr.shape[1], cell.cols.ctypes.data, W,
                                            cell.k, self.block, self.threads, float(self.cr), float(gate),
                                            self._order_words, -1 if self._a1(W) else andexec.DIRECT_MP_WORDS,
                                            cob.ctypes.data,
                                            c.ctypes.data, st.ctypes.data)
            if rc == 0:
                self._co_buf = (arr, cob)
        else:
            rc = andexec.lib().pql_small(arr.ctypes.data, len(masks), arr.shape[1], cell.cols.ctypes.data, W, cell.k,
                                         self.block, self.threads, op, float(self.cr), float(gate),
                                         self._order_words, -1 if self._a1(W) else andexec.DIRECT_MP_WORDS,
                                         c.ctypes.data,
                                         st.ctypes.data)
        if rc < 0:
            raise RuntimeError(f"pql_small error {rc}")
        if rc == 0:
            self.gated += 1
            if op == 1 and W >= 2048:  # kept for later AND-route conversions (large data only)
                self.store.put(arr, c)
            self.count_secs += st[0]
            self.plan_secs += max(0.0, (time.perf_counter() - t0) - st[0])
            self.calls.append(("gated_co" if co else "gated", op, len(masks), st[0]))
            self.phys.append(("small", self.block if st[3] == 0 else None))
            # repair attempt 13: st[1] < 0 = small by the upper bound M x maxw (reads not counted); record the bound.
            # Repair attempt 14: a co-counted call is labelled direct_co (same structural reads: one set of loads)
            self._pred = ("direct_co" if co else "direct", self.cr * (st[1] if st[1] >= 0 else arr.size) * W / th)
            return c
        reads = int(st[1])
        cst = None
        if self.r22:  # repair attempt 22 (F10): the screens' statistics in one native pass (same numbers)
            cst = andexec.call_stats(arr, cell.n, self.threads)
            n2 = cst[1]
        else:
            w = (arr >= 0).sum(1)
            i2 = np.nonzero(w == 2)[0]
            n2 = len(i2)
        use_pairs = False
        if n2 >= max(1000, 0.5 * len(masks)):  # cheap test first; rates from a shot sample, once per session
            if self.r22:
                w = (arr >= 0).sum(1)
                i2 = np.nonzero(w == 2)[0]
            if self.srate is None:
                ws = min(W, 64)
                self.srate = np.bitwise_count(cell.cols[:, :ws]).sum(1).astype(np.float64) / (64.0 * ws)
            # the independence estimate is a cheap screen (correlated firing only raises the pair count); only if it
            # passes is the empirical shot-degree sample taken
            est = {}
            pr_ratio = PAIR_RATIO_R19 if self.r19 else 0.5
            if self.r19:  # repair 19 (a'): the pair rows and their detector set once, in O(M) (np.unique sorted
                #           3.4 M ids twice: ~140 ms of the 1.7 M-pair call on S4 W4); the decisions are identical
                a2 = arr[i2]
                dets = np.flatnonzero(np.bincount(a2[:, :2].ravel(), minlength=cell.n))
                ind = {} if self.r23 else None  # F11 (c): the independence screen's prediction (v20 only; logging)
                use_pairs = (andexec.pair_worth(a2, self.srate, cell.k, W, self.threads, self.cr, ratio=pr_ratio,
                                                dets=dets, out=ind)
                             and andexec.pair_worth(a2, self.srate, cell.k, W, self.threads, self.cr,
                                                    ratio=pr_ratio, cols=cell.cols, out=est, dets=dets))
                if not use_pairs and self.r23:
                    rej = ("emp" if "hor_ns" in est else "indep" if "hor_ns" in ind else "semantic",
                           est.get("hor_ns", ind.get("hor_ns")), len(dets))
            else:
                use_pairs = (andexec.pair_worth(arr[i2], self.srate, cell.k, W, self.threads, self.cr,
                                                ratio=pr_ratio)
                             and andexec.pair_worth(arr[i2], self.srate, cell.k, W, self.threads, self.cr,
                                                    ratio=pr_ratio, cols=cell.cols, out=est))
        self.plan_secs += time.perf_counter() - t0
        if not use_pairs:
            if self.r23 and n2 >= max(1000, 0.5 * len(masks)) and self.r19:  # F11 (c): logging only (v20; in the
                # call's wall time, a few microseconds; never in v16 / v19)
                # (call index, weight-2 rows, reason: semantic (< 1000 rows / > PAIR_MAX_ND detectors) | indep | emp
                #  cost screen, predicted horizontal ns, predicted native ns of the same rows, their detectors)
                self.pair_rejects.append((len(self.calls), int(n2), rej[0], rej[1], self.cr * 2 * int(n2) * W, rej[2]))
            return self._compute_core(masks, arr, op, stats=cst)
        out = np.zeros(len(masks), np.int64)
        t1 = time.perf_counter()
        pr = arr[i2, :2]
        dp = np.zeros(cell.n, np.uint64)
        m2, s2 = andexec.pair_and(cell.cols, cell.k, pr, self.threads, tile=andexec.PAIR_TILE, detpop=dp)
        if m2 is None:  # too many detectors after all: the v3 route
            self.plan_secs += time.perf_counter() - t1
            return self._compute_core(masks, arr, op)
        m2 = m2.astype(np.int64)
        if op == 0:
            out[i2] = dp[pr[:, 0]].astype(np.int64) + dp[pr[:, 1]].astype(np.int64) - 2 * m2
            if not (self.r19 and self._v4l and MOM_FROM_PSTORE and self._mfp_possible()):
                self.pstore.put(pr, out[i2].astype(np.uint64))  # r19: counter() defers it (repair 11 pattern)
        else:
            out[i2] = m2
            self.store.put(pr, m2.astype(np.uint64))
        i1 = np.nonzero(w == 1)[0]
        if len(i1):
            d1 = arr[i1, 0]
            for d in np.unique(d1[dp[d1] == 0]):  # weight-1 detectors outside the pairs (or never firing)
                dp[d] = int(np.bitwise_count(cell.cols[d]).sum())
            out[i1] = dp[d1].astype(np.int64)
        self.count_secs += time.perf_counter() - t1
        self.calls.append(("pairs", op, len(i2), time.perf_counter() - t1))
        self.phys.append(("pairs", None))
        self._pred = ("pairs", est.get("hor_ns", float("nan")) / th)
        rest = np.nonzero(w >= 3)[0]
        if len(rest):
            out[rest] = self._compute_core([masks[i] for i in rest], arr[rest], op)
        return out

    def _pairs_then(self, masks, arr, op):
        cell = self.cell
        t0 = time.perf_counter()
        w = (arr >= 0).sum(1)
        i2 = np.nonzero(w == 2)[0]
        out = np.zeros(len(masks), np.int64)
        rest = np.nonzero(w != 2)[0]
        if len(i2):
            pr = arr[i2, :2]
            dp = np.zeros(cell.n, np.uint64)
            m2, _ = andexec.pair_and(cell.cols, cell.k, pr, self.threads, tile=andexec.PAIR_TILE, detpop=dp)
            if m2 is None:
                rest = np.arange(len(masks))
            else:
                m2 = m2.astype(np.int64)
                out[i2] = (dp[pr[:, 0]].astype(np.int64) + dp[pr[:, 1]].astype(np.int64) - 2 * m2) if op == 0 else m2
        if len(rest):
            c, _ = andexec.direct(cell.cols, cell.k, np.ascontiguousarray(arr[rest]), self.block, self.threads, op=op)
            out[rest] = c
        self.count_secs += time.perf_counter() - t0
        self.calls.append(("pairs_fixed", op, len(masks)))
        self.phys.append(("pairs_fixed", self.block if len(rest) and andexec.LAST_PAR_MODE == 0 else None))
        return out

    def _compute_core(self, masks, arr, op, stats=None):
        """stats: andexec.call_stats of arr[:len(masks)] when the caller has them (repair attempt 22), else None."""
        cell = self.cell
        W = cell.cols.shape[1]
        if self.route == "proj" or (self.route in ("pauto", "v4") and andexec.proj_worth_planning(
                arr[:len(masks)], len(masks), W, self.threads, self.cr, self.plan_ratio, stats=stats)):
            t0 = time.perf_counter()
            if self.rate is None:  # once per session (charged as planning)
                self.rate = andexec.column_rates(cell.cols, cell.k)
            pp = andexec.ProjPlan(arr[:len(masks)], cell.n, self.rate, op=op, pstore=self.pstore if op == 0 else None,
                                  proj_cost=self.proj_cost, threads=self.threads)
            self.plan_secs += time.perf_counter() - t0
            est = (pp.info["proj_words"] + pp.info["direct_words"]) / max(1, int((arr[:len(masks)] >= 0).sum()))
            if self.route == "proj" or est <= self.proj_ratio:
                c, s = pp.run(cell.cols, cell.k, self.block, self.threads,
                              store=self.pstore if op == 0 else self.store)
                self.count_secs += s
                self.calls.append(("proj", op, len(masks), s, pp.plan_secs, pp.info))
                self.phys.append(("proj", self.block))
                self._pred = ("proj", self.cr * (pp.info["proj_words"] + pp.info["direct_words"]) * W
                              / max(1, self.threads))
                return c
        if op == 0 and self.route not in ("and", "andf") and (self.route == "trie" or andexec.trie_worth_planning(
                arr[:len(masks)], len(masks), W, self.threads, self.cr, self.plan_ratio, stats=stats)):
            tp = andexec.TriePlan(arr[:len(masks)], cell.n, threads=self.threads)
            self.plan_secs += tp.plan_secs
            if self.route == "trie" or tp.loads <= self.trie_ratio * tp.reads:
                grp = self.r20 and (not self.r21 or W <= GROUP_MAX_WORDS)
                share = 1 if (not self.r21 or self.route == "trie" or len(masks) >= GROUP_TRIE_MIN_M) else 0
                if grp:  # repair 20 (d) / 21: the group-parallel walk, or below GROUP_TRIE_MIN_M the grouped
                    # no-sharing pass (fixed trie route: always the walk); grouping charged inside s
                    c, s, _ = tp.run_grouped(cell.cols, cell.k, max(self.block, GROUP_MIN_BLOCK), self.threads,
                                             share=share)
                else:
                    c, s = tp.run(cell.cols, cell.k, self.block, self.threads)
                self.count_secs += s
                self.calls.append(("trie", op, len(masks), s, tp.plan_secs, tp.xors, tp.reads, tp.loads))
                self.phys.append(((("gtrie" if share else "gdirect_t"), max(self.block, GROUP_MIN_BLOCK)) if grp
                                  else ("trie", self.block)))
                self._pred = ("trie", self.cr * tp.loads * W / max(1, self.threads))
                return c
        reads = (stats[0] if stats is not None else int((arr >= 0).sum())) * W
        # gate (H-a3 fallback): run the B2 kernel when the predicted B2 time is below max(gate_ns, plan_ratio x the
        # predicted planning time); planning ~ plan_ns_per_mask per request (closure, store lookups, selection).
        b2_pred = self.cr * reads / max(1, self.threads)
        # M1-A5: planning is parallel (sort-based planner), so its prediction scales with threads like B2's
        small = b2_pred < max(self.gate_ns, self.plan_ratio * self.plan_ns_per_mask * len(masks) / max(1, self.threads))
        if self.route == "andf":  # fixed-route ablation: the AND route on every call, no gate (reuse picks keep / not)
            small = False
        worth = True
        if self.r19 and self.route == "v4" and not small:  # (b): the AND route cannot beat the direct pass
            wq = (arr[:len(masks)] >= 0).sum(1)
            if AND_READ_FACTOR * 2.0 * float((wq >= 2).sum()) >= float(wq.sum()):
                worth = False
        first = self.n_calls == 0
        self.n_calls += 1
        # W1 pre-closure test: only on the session's first call (a counter-only multi-level workload such as W4p keeps
        # an empty store while its calls are gated, which made every later level look like a first W1 level)
        if not small and worth and op == 0 and first and self.route != "andf":
            t0 = time.perf_counter()
            worth, _ = (andexec.single_level_worth_arr(cell.cols, arr) if self.route == "v4"
                        else andexec.single_level_worth(cell.cols, masks))
            self.plan_secs += time.perf_counter() - t0
        if small or not worth:
            self.gated += 1
            if self.route == "v4":  # repair attempt 5: one native no-sharing pass (loc order, parallel mode by size)
                if (self.r20 and op == 0 and not small and W > andexec.DIRECT_MP_WORDS
                        and (not self.r21 or W <= GROUP_MAX_WORDS)
                        and self._gdirect_ok(len(masks), reads // W)):  # F11 (b): reads = entries x W
                    # repair 20 (b): large parity call over wide columns -> the grouped no-sharing pass (P4: at
                    # W = 15,625 it matched or beat both native layouts on every W1 probe; the rho rule chose the
                    # slower block-parallel one); its sort and grouping are charged
                    tp = andexec.TriePlan(arr[:len(masks)], cell.n, threads=self.threads)
                    c, s, _ = tp.run_grouped(cell.cols, cell.k, max(self.block, GROUP_MIN_BLOCK), self.threads, share=0)
                    self.plan_secs += tp.plan_secs
                    del tp
                    self.phys.append(("gdirect", max(self.block, GROUP_MIN_BLOCK)))
                else:
                    c, s = andexec.direct(cell.cols, cell.k, arr[:len(masks)], self.block, self.threads, op=op,
                                          par_mode=0 if self._a1(W) else None)  # F11 (a)
                    self.phys.append(("fallback", self.block if andexec.LAST_PAR_MODE == 0 else None))
                self.count_secs += s
                if op == 1 and W >= 2048:  # kept for later AND-route conversions (large data only)
                    self.store.put(arr, c)
                self.calls.append(("gated", op, len(masks), s))
                self._pred = ("direct", b2_pred)
                return c
            pl = andexec.AndPlan(masks, cell.n, closure=False, arr=arr)
            o = None
            # v3 (M1-A10): runtime-sampled request order for the no-sharing pass, only where per-request work (~W) dwarfs
            # the cost of computing an order (W >= 2048 words) and the call is not tiny (predicted B2 time >= 1 ms)
            if self.route == "pauto" and W >= 2048 and b2_pred >= 1e6:
                o, ts = andexec.sampled_order(cell.cols, cell.k, pl, arr, self.block, self.threads, op=op)
                self.plan_secs += ts
            c, s = andexec.run_b2_fused(cell.cols, cell.k, pl, self.block, self.threads, order=o, op=op)
            self.count_secs += s
            if op == 1:
                self.store.put(arr, c)
            self.calls.append(("gated", op, len(masks), s))
            self.phys.append(("b2fused", self.block))
            return c
        pl = andexec.AndPlan(masks, cell.n, arr=arr, threads=self.threads)
        t0 = time.perf_counter()
        flags, km, nk = self.store.fill(pl)
        # M1-A14: route v4 keeps no parents on unweighted calls (run 4 at 8 threads: kept parents cost 36 % on S1 W2 and
        # 16 % on S1 W4 although the single-thread model predicted 44-73 % savings); no selection is run at all
        use_keep = self.reuse == 1 and not (self.route == "v4" and KEEP_UNWEIGHTED_V4 is False)
        sel = (andexec.select(cell.cols, cell.k, pl, self.block, self.beta, known=flags, known_m=km)
               if use_keep else None)
        reuse = self.reuse if use_keep else 0
        if sel is not None and self.route == "v4" and sel["est_plan_ns"] > KEEP_MIN_RATIO * sel["est_dense_ns"]:
            reuse = 0  # repair attempt 5: keep parents only when the model predicts >= 25 % saving (run 3: kept
            #            parents cost more than they saved at 8 threads on S1 W2 / S1 W4 / pooled W4)
        if self.reuse == 2 or (self.route == "v4" and (AND_DFS if self.and_dfs is None else self.and_dfs)):
            reuse = 2  # repair attempt 10 (D2a): block-local prefix-DFS AND executor with empty-subtree pruning
        plan = pl.plan_secs + (time.perf_counter() - t0)
        self.plan_secs += plan
        c, st, mom = andexec.run(cell.cols, cell.k, pl, self.block, self.threads, reuse=reuse, want_moments=True,
                                 known=flags, known_m=km)
        self.count_secs += st["exec_secs"] + st["convert_secs"]
        t1 = time.perf_counter()
        self.store.update(pl, mom)
        self.plan_secs += time.perf_counter() - t1
        self.calls.append(("and", op, len(masks), st["exec_secs"] + st["convert_secs"], plan,
                           sel["kept"] if sel else 0, st["peak_arena_bytes"], nk))
        self.phys.append(("and", self.block))
        # H-b (iii), CR x reads of the AND targets the executor computes (targets known
        # before execution are skipped) x W / threads; instrumentation, not charged
        ti = time.perf_counter()
        tw = andexec.target_weights(pl)
        tu = tw[np.asarray(flags) == 0]
        # D2a (reuse 2, design review risk D): the structural plan reads a raw column for a single, two for a pair and
        # one (gathered at the parent's nonzero words, <= W) for a weight >= 3 target; observed skips are not used
        and_reads = int((np.minimum(tu, 2) if reuse == 2 else tu).sum()) * W
        self._pred = ("and", self.cr * and_reads / max(1, self.threads))
        self._instr_pending += time.perf_counter() - ti
        if op == 0:
            return c
        v, _ = self.store.get(arr)
        return v.astype(np.int64)

    def _charge(self, t0, before):
        """every second PQL spends answering a call (route pre-checks and estimates, result-store
        lookups and insertions, Python glue) is charged; what _compute did not book goes to plan_secs. Only the
        conversion of the caller's mask tuples to an array is not charged (B2 does the same conversion untimed)."""
        extra = (time.perf_counter() - t0) - (self.count_secs + self.plan_secs - before) - self._instr_pending
        self._instr_pending = 0.0
        self.plan_secs += max(0.0, extra)

    def counter(self, masks):
        masks = list(masks)
        if not masks:
            return np.zeros(0, np.int64)
        arr = andexec.mask_array(masks)
        t0, before = time.perf_counter(), self.count_secs + self.plan_secs
        self._pred = None
        c = self._compute(masks, arr, 0)
        if self._v4l:
            self._last_parity = (arr, np.asarray(c, np.int64))
            if self.momret == "lean" and arr.shape[1] > 1 and arr[0, 1] < 0:  # a call with singletons first
                if self._pop is None:
                    self._pop = np.full(self.cell.n, -1, np.int64)
                lc = self._last_parity[1]
                andexec.lib().pql_pop_singles(arr.ctypes.data, len(masks), arr.shape[1], lc.ctypes.data,
                                              self._pop.ctypes.data)
            if self._lvl:  # repair attempt 14: keep the parity answers (a private copy of the counts) and co-counts
                self._ps.add(arr[:len(masks)], np.array(c, np.int64), self._pop)
                if self._co_buf is not None:
                    self._ms.add(*self._co_buf, None)
                    self._co_buf = None
            if self.derive and MOM_FROM_PSTORE and self._mfp_possible():
                # repair attempt 9: every parity answer feeds the moments-from-parities rule; repair attempt 11: the
                # answer is only referenced here and indexed (charged) when the first moment call that passes the
                # cost gate arrives, so a session that never uses it pays nothing for its retention
                self._ppend.append((arr[:len(masks)], np.asarray(c, np.int64)))
        self._charge(t0, before)
        if self._pred is not None:
            self.preds.append((self._pred[0], self._pred[1], self.count_secs + self.plan_secs - before))
        return c

    def _mfp_possible(self):
        """Repair attempt 11: the loosest case of the _mfp_worth gate (weight 1: one lookup against CR x W); where even
        that fails (R1-d7Z-r13, W = 782 words), no moment call can use the parities, so none are retained."""
        return MFP_LOOKUP_NS < self.cr * self.cell.cols.shape[1]

    def _flush_ppend(self):
        pend, self._ppend = self._ppend, []
        if self._pstore is None:
            self._pstore = andexec.KnownStore()
        for a, c in pend:
            self._pstore.put(a, c.astype(np.uint64))

    def _mfp_worth(self, arr):
        """Repair attempt 9 gate: moments from subset parities cost ~MFP_LOOKUP_NS per subset lookup (2^w - 1 per
        mask); the native AND pass ~CR x w x W per mask. Use the parities only where they are predicted cheaper (on
        R1-d7Z-r13, W = 782 words, a weight-4 moment is cheaper to count than to assemble from 15 lookups)."""
        w = (arr >= 0).sum(1)
        lhs = float(((1 << w) - 1).sum()) * MFP_LOOKUP_NS
        if self.r19:  # (c): the pending answers are indexed serially before the first lookup
            lhs += FLUSH_NS_PER_ROW * sum(len(c) for _, c in self._ppend) * max(1, self.threads)
        return lhs < self.cr * float(w.sum()) * self.cell.cols.shape[1]

    def _single_counts(self, dets):
        """Exact column counts of the given detectors (cached per session)."""
        if self._pop is None:
            self._pop = np.full(self.cell.n, -1, np.int64)
        u = np.unique(dets)
        need = u[self._pop[u] < 0]
        if len(need):  # native pass over single-detector rows (repair attempt 7)
            rows = np.full((len(need), 1), -1, np.int32)
            rows[:, 0] = need
            c, _ = andexec.direct(self.cell.cols, self.cell.k, rows, max(self.block, 64), self.threads, op=0)
            self._pop[need] = c
            self.phys.append(("singles", max(self.block, 64) if andexec.LAST_PAR_MODE == 0 else None))
        return self._pop[dets]

    def moments(self, masks):
        before = self.count_secs + self.plan_secs
        self._pred = None
        if self._v4l and self.momret == "lean":
            out = self._moments_r15(masks)
        elif self.route == "v4" and self.momret:
            out = self._moments_r14(masks)
        else:
            out = self._moments(masks)
        if self._pred is not None:
            self.preds.append((self._pred[0], self._pred[1], self.count_secs + self.plan_secs - before))
        return out

    def _moments_r15(self, masks):
        """Repair attempt 15 (M1-A22). A new level's moment call (its rows are the tail of the preceding parity call:
        first and last rows checked, then every row natively) is answered by the usual route, except that pair moments
        of a strict suffix are derived positionally from that call (repair 8 (c) on the suffix). Any other moment call is
        first looked up among the session's retained moment answers; misses go to the usual route. Every answer is
        retained (a private copy). All charged."""
        masks = list(masks)
        if not masks:
            return np.zeros(0, np.int64)
        arr = andexec.mask_array(masks)
        M = len(masks)
        L = andexec.lib()
        t0, before = time.perf_counter(), self.count_secs + self.plan_secs
        if self._pop is None:
            self._pop = np.full(self.cell.n, -1, np.int64)
        last = self._last_parity
        fresh = False
        out = None
        if last is not None and last[0].shape[1] == arr.shape[1] and len(last[1]) >= M:
            la, lc = last
            o = len(lc) - M
            if np.array_equal(arr[M - 1], la[o + M - 1]) and np.array_equal(arr[0], la[o]):
                fresh = True
                if self.derive and o > 0 and arr.shape[1] > 2 and arr[M - 1, 2] < 0:  # pairs (and singles) on a strict suffix
                    need = np.zeros(self.cell.n, np.uint8)
                    ls, cs = la[o:], np.ascontiguousarray(lc[o:], np.int64)
                    if L.pql_mfp_check(arr.ctypes.data, ls.ctypes.data, M, arr.shape[1], self._pop.ctypes.data,
                                       need.ctypes.data, cs.ctypes.data, self.threads):
                        nd = np.nonzero(need)[0]
                        if len(nd):
                            self._single_counts(nd)
                        out = np.zeros(max(M, 1), np.int64)
                        L.pql_mfp_apply(arr.ctypes.data, M, arr.shape[1], cs.ctypes.data, self._pop.ctypes.data,
                                        out.ctypes.data, self.threads)
                        out = out[:M]
                        self.calls.append(("mom_from_parity", 1, M))
                        self._pred = ("mom_from_parity", 0.0)
        if out is None and fresh and self.qg:
            out = self._moments_qg(masks, arr, M, last)
        if out is None and (fresh or self._ms is None or not self._ms.keep):
            out = np.ascontiguousarray(self._moments(masks, arr), np.int64)
        elif out is None:
            out = np.zeros(M, np.int64)
            found = np.zeros(M, np.uint8)
            nf = int(L.pql_ms_get(self._ms.h, arr.ctypes.data, M, arr.shape[1], self._pop.ctypes.data,
                                  out.ctypes.data, found.ctypes.data, self.threads))
            if nf == M:
                self.calls.append(("mom_store", 1, M))
                self._pred = ("store_hit", 0.0)
            elif nf == 0:
                out = np.ascontiguousarray(self._moments(masks, arr), np.int64)
            else:
                miss = np.nonzero(found == 0)[0]
                am = np.ascontiguousarray(arr[miss])
                out[miss] = np.asarray(self._moments([masks[i] for i in miss], am), np.int64)
                self.calls.append(("mom_store_part", 1, M, nf))
                if self._pred is not None:  # H-b (iii) record: the misses' route, marked as a partial store hit
                    self._pred = (self._pred[0] + "+store_part", self._pred[1])
        if self.qg and fresh:
            self._qg_keep(arr, out, M, last)
        self._retain(arr, out, M, t0)
        self._charge(t0, before)
        return out

    def _qg_small(self, arr):
        return self.cr * arr.size * self.cell.cols.shape[1] / max(1, self.threads) < max(self.small_ns, self.gate_ns)

    def _qg_keep(self, arr, out, M, last):
        """Repair attempt 18: keep the summaries a later level needs (references; small calls of one weight only)."""
        w0, w1 = int((arr[0] >= 0).sum()), int((arr[M - 1] >= 0).sum())
        if w0 != w1 or not self._qg_small(arr):
            return
        if w0 == 2:
            self._lvl_pairs = (arr, out)
        elif w0 == 3:
            o = len(last[1]) - M  # the call is the tail of its preceding parity call (fresh)
            self._lvl_trig = (arr, np.asarray(last[1][o:], np.int64) + 4 * out)

    def _moments_qg(self, masks, arr, M, last):
        """Repair attempt 18: a new level's moment call over the same rows as its preceding parity call, all of weight
        3 (or 4): AND counts from the pair summaries q (triple summaries g) and the positional parities. Misses (missing
        dependencies) go to the usual route. Returns None if not applicable."""
        la, lc = last
        if len(lc) != M or not self._qg_small(arr):
            return None
        w0, w1 = int((arr[0] >= 0).sum()), int((arr[M - 1] >= 0).sum())
        if w0 != w1 or w0 not in (3, 4):
            return None
        src = self._lvl_pairs if w0 == 3 else self._lvl_trig
        if src is None:
            return None
        L = andexec.lib()
        pr, pv = src
        tc = np.ascontiguousarray(lc, np.int64)
        out = np.empty(M, np.int64)
        found = np.zeros(M, np.uint8)
        if w0 == 3:
            g = np.empty(M, np.int64)
            nf = int(L.pql_qg_triples(pr.ctypes.data, len(pv), pr.shape[1], pv.ctypes.data, self._pop.ctypes.data,
                                      self.cell.n, arr.ctypes.data, M, tc.ctypes.data, out.ctypes.data, g.ctypes.data,
                                      found.ctypes.data, self.threads))
        else:
            nf = int(L.pql_qg_quads(pr.ctypes.data, len(pv), pr.shape[1], pv.ctypes.data, self._pop.ctypes.data,
                                    self.cell.n, arr.ctypes.data, M, tc.ctypes.data, out.ctypes.data, found.ctypes.data,
                                    self.threads))
        if nf <= 0:
            return None
        if nf < M:
            miss = np.nonzero(found == 0)[0]
            am = np.ascontiguousarray(arr[miss])
            out[miss] = np.asarray(self._moments([masks[i] for i in miss], am), np.int64)
            self.calls.append(("mom_qg_part", 1, M, nf))
        else:
            self.calls.append(("mom_qg", 1, M))
            self._pred = ("mom_from_parity", 0.0)
        return out

    def _retain(self, arr, out, M, t0):
        """Repair attempts 16 / 17 (design review G1): retain a moment call's answers, decided before anything is copied.
        A call of singletons only goes to the dense singleton array (no packet). Otherwise it is retained only (a) within
        the session's memory budget beta (8 B count copy + the kept mask row per request) and (b) if the copy is
        predicted to cost at most RET_MAX_FRAC of the call's own time so far (copy model: RET_NS_PER_B_SMALL per byte
        below RET_LARGE_B, RET_NS_PER_B_LARGE above, from the 1- / 8-thread measurements of M1-A23)."""
        if arr.shape[1] < 2 or (arr[0, 1] < 0 and arr[M - 1, 1] < 0):
            andexec.lib().pql_pop_singles(arr.ctypes.data, M, arr.shape[1], out.ctypes.data, self._pop.ctypes.data)
            return
        nb = M * (8 + 4 * arr.shape[1])
        cb = 8 * M
        copy_ns = cb * (RET_NS_PER_B_SMALL if cb < RET_LARGE_B else RET_NS_PER_B_LARGE)
        if self._ret_bytes + nb > self.beta or copy_ns > RET_MAX_FRAC * (time.perf_counter() - t0) * 1e9:
            self.calls.append(("ret_skip", 1, M))
            return
        self._ret_bytes += nb
        if self._ms is None:
            self._ms = andexec.MomStore()
        self._ms.add(arr, out.copy(), self._pop)

    def _moments_r14(self, masks):
        """Repair attempt 14 (design review). A moment call is answered, in this order, from the session's retained exact
        moments (earlier moment answers, co-counted packets, singleton parities), then, for a small call once the
        level pattern was observed, from the retained parities of all subsets of each request (weights where that is
        predicted cheaper than counting), and the rest by the usual route. Every answer is retained. All charged."""
        masks = list(masks)
        if not masks:
            return np.zeros(0, np.int64)
        arr = andexec.mask_array(masks)
        M = len(masks)
        L = andexec.lib()
        t0, before = time.perf_counter(), self.count_secs + self.plan_secs
        if self._ms is None:
            self._ms = andexec.MomStore()
            if self._pop is None:
                self._pop = np.full(self.cell.n, -1, np.int64)
        last = self._last_parity
        same = False
        if last is not None and last[0].shape[1] == arr.shape[1] and (not self._lvl or last[0].shape == arr.shape):
            # the history trigger: the call's rows are, in order, rows of the preceding parity call (also takes that
            # call's singleton counts as singleton moments); identical rows = the same mask array
            la, lc = last[0], np.ascontiguousarray(last[1], np.int64)
            m = bool(L.pql_ms_match(arr.ctypes.data, M, la.ctypes.data, len(lc), arr.shape[1], lc.ctypes.data,
                                    self._pop.ctypes.data))
            same = m and len(lc) == M
            if m and not self._lvl:
                self._lvl = True
                self._co_on = self.cocount
                self._ps = andexec.MomStore()
                self._ps.add(la, lc.copy(), self._pop)
        if same and int((arr[M - 1] >= 0).sum()) <= 2:  # repair 8 (c) derives these positionally (cheapest)
            out = np.ascontiguousarray(self._moments(masks, arr), np.int64)
            self._ms.add(arr, out.copy(), self._pop)
            self._charge(t0, before)
            return out
        out = np.zeros(M, np.int64)
        found = np.zeros(M, np.uint8)
        nf = 0
        if self._ms.keep or self._pop is not None:
            nf = int(L.pql_ms_get(self._ms.h, arr.ctypes.data, M, arr.shape[1], self._pop.ctypes.data,
                                  out.ctypes.data, found.ctypes.data, self.threads))
        src = "mom_store"
        W = self.cell.cols.shape[1]
        th = max(1, self.threads)
        if nf < M and self._lvl and self.cr * arr.size * W / th < max(self.small_ns, self.gate_ns):
            max_w = 1
            while max_w < andexec.MAXW and MS_LOOKUP_NS * ((1 << (max_w + 1)) - 2 - max_w) < self.cr * (max_w + 1) * W:
                max_w += 1
            if max_w >= 2:
                miss = np.nonzero(found == 0)[0]
                am = arr if nf == 0 else np.ascontiguousarray(arr[miss])
                o2 = np.zeros(len(miss), np.int64)
                f2 = np.zeros(len(miss), np.uint8)
                n2 = int(L.pql_mom_from_par(self._ps.h, am.ctypes.data, len(miss), am.shape[1], self.cell.k,
                                            self._pop.ctypes.data, max_w, o2.ctypes.data, f2.ctypes.data,
                                            self.threads))
                if n2:
                    out[miss] = o2
                    found[miss] = f2
                    nf += n2
                    src = "mom_from_par"
        if nf == M:
            self.calls.append((src, 1, M))
            self._pred = ("store_hit", 0.0) if src == "mom_store" else ("mom_from_parity", 0.0)
        else:
            miss = np.nonzero(found == 0)[0]
            if nf == 0:
                out = np.ascontiguousarray(self._moments(masks, arr), np.int64)
            else:
                am = np.ascontiguousarray(arr[miss])
                out[miss] = np.asarray(self._moments([masks[i] for i in miss], am), np.int64)
                self.calls.append(("mom_r14_part", 1, M, nf))
        self._ms.add(arr, out.copy(), self._pop)  # every answer of the call is retained (a private copy)
        self._charge(t0, before)
        return out

    def _moments(self, masks, arr=None):
        if arr is None:  # repair attempt 16: callers that pass arr pass a list already (no second, charged copy)
            masks = list(masks)
        if not masks:
            return np.zeros(0, np.int64)
        arr = andexec.mask_array(masks) if arr is None else arr
        t0, before = time.perf_counter(), self.count_secs + self.plan_secs
        if self._v4l and not self.derive and self._pop is not None:
            # T02 ablation (code review): the AND count of a single detector is its parity count, the same
            # number, so exact singleton hits stay; every row of weight >= 2 is computed
            M0 = len(masks)
            sg = (arr[:M0, 1] < 0) if arr.shape[1] > 1 else np.ones(M0, bool)
            idx = np.where(sg, arr[:M0, 0], 0)
            hit = sg & (self._pop[idx] >= 0)
            if hit.any():
                out = np.zeros(M0, np.int64)
                out[hit] = self._pop[idx[hit]]
                if not hit.all():
                    miss = np.nonzero(~hit)[0]
                    out[miss] = np.asarray(self._compute([masks[i] for i in miss], np.ascontiguousarray(arr[miss]), 1),
                                           np.int64)
                self.calls.append(("mom_singles", 1, M0, int(hit.sum())))
                self._charge(t0, before)
                return out
        if self._v4l:
            last = self._last_parity
            # repair attempt 8 (c): native, parallel comparison with the preceding parity call + derivation
            same = False
            if self.derive and last is not None and last[0].shape == arr.shape:
                if self._pop is None:
                    self._pop = np.full(self.cell.n, -1, np.int64)
                need = np.zeros(self.cell.n, np.uint8)
                L = andexec.lib()
                a = np.ascontiguousarray(arr, np.int32)
                c = np.ascontiguousarray(last[1], np.int64)
                same = bool(L.pql_mfp_check(a.ctypes.data, last[0].ctypes.data, a.shape[0], a.shape[1],
                                            self._pop.ctypes.data, need.ctypes.data, c.ctypes.data, self.threads))
            if same:
                nd = np.nonzero(need)[0]
                if len(nd):
                    self._single_counts(nd)
                out = np.zeros(max(len(masks), 1), np.int64)
                L.pql_mfp_apply(a.ctypes.data, len(masks), a.shape[1], c.ctypes.data, self._pop.ctypes.data,
                                out.ctypes.data, self.threads)
                out = out[:len(masks)]
                self.calls.append(("mom_from_parity", 1, len(masks)))
                self._pred = ("mom_from_parity", 0.0)
                self._charge(t0, before)
                return out
            if (self.derive and MOM_FROM_PSTORE and (self._ppend or (self._pstore is not None and len(self._pstore) > 0))
                    and self._mfp_worth(arr[:len(masks)])):
                # repair attempt 9: AND moments from the parities of all subsets (Walsh-Hadamard identity)
                out, found = andexec.mom_from_pstore(self.pstore, arr, len(masks), self.cell.k, self.threads)
                if found.all():
                    self.calls.append(("mom_from_parities", 1, len(masks)))
                    self._pred = ("mom_from_parity", 0.0)
                    self._charge(t0, before)
                    return out
                if found.any():
                    miss = np.nonzero(found == 0)[0]
                    sub = np.asarray(self._compute([masks[i] for i in miss], arr[miss], 1), np.int64)
                    out[miss] = sub
                    self.calls.append(("mom_from_parities_part", 1, len(masks), int(found.sum())))
                    self._charge(t0, before)
                    return out
            if self._store is None or len(self._store) == 0:  # nothing to look up: compute directly
                out = np.asarray(self._compute(masks, arr, 1), np.int64)
                self._charge(t0, before)
                return out
        if self.route in ("direct", "pairs", "b2"):  # fixed-route ablations (and B2 + scalar cache) keep no store
            out = np.asarray(self._compute(masks, arr, 1), np.int64)
            self._charge(t0, before)
            return out
        v, found = self.store.get(arr)
        if not found.all():
            miss = np.nonzero(found == 0)[0]
            self._compute([masks[i] for i in miss], arr[miss], 1)
            v, found = self.store.get(arr)
            assert found.all()
        elif self.route == "v4":
            self._pred = ("store_hit", 0.0)
        out = v.astype(np.int64)
        self._charge(t0, before)
        return out
