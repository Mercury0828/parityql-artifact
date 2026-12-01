"""Request generators W1-W4 and the faithful post-processing they need (B0 semantics for W1 / W2 / W3 / W4).

All parity work goes through `counter(masks) -> np.ndarray[int64]` (odd counts); all moment work goes through
`moments(masks) -> np.ndarray[int64]` (number of shots in which every detector of the mask fired). Each generator
returns a RequestLog: per level, the requested masks (with multiplicity removed), the new masks after the scalar
cache, the moment requests, and R_rw (always empty).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm


def subsets(s, proper=False, nonempty=True):
    s = tuple(s)
    n = len(s)
    for r in range(1 if nonempty else 0, n + (0 if proper else 1)):
        for c in itertools.combinations(s, r):
            yield c


@dataclass
class Level:
    name: str
    requested: list            # de-duplicated masks requested at this level (tuples, sorted)
    new: list                  # requested masks not yet in the scalar cache (executed at this level)
    moments: list = field(default_factory=list)
    rewritten: list = field(default_factory=list)  # R_rw, must stay empty


@dataclass
class RequestLog:
    workload: str
    cell: str
    levels: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    def summary(self):
        out = []
        for lv in self.levels:
            ws = np.array([len(y) for y in lv.new]) if lv.new else np.zeros(0, int)
            hist = {int(k): int(v) for k, v in zip(*np.unique(ws, return_counts=True))} if ws.size else {}
            out.append(dict(level=lv.name, n_requested=len(lv.requested), n_new=len(lv.new),
                            mean_weight=float(ws.mean()) if ws.size else 0.0, weight_hist=hist,
                            n_moments=len(lv.moments), n_rewritten=len(lv.rewritten)))
        return out


class Cache:
    """The native scalar cache: mask -> odd count."""

    def __init__(self, counter):
        self.counter = counter
        self.c = {}

    def request(self, masks):
        req = sorted(set(tuple(sorted(y)) for y in masks), key=lambda y: (len(y), y))
        if () in req:
            self.c[()] = 0  # B = empty set: parity 0 on every shot, logged as a weight-0 request, never executed
        new = [y for y in req if y not in self.c]
        if new:
            cnt = self.counter(new)
            for y, v in zip(new, cnt):
                self.c[y] = int(v)
        return req, new

    def omega(self, y, k):
        """Arms Alg. 3 depolarization with the beta(1,1) prior: -ln(1 - 2 (1 + c_y) / (K + 2)); y = () has c = 0."""
        c = self.c.get(tuple(y), 0) if len(y) == 0 else self.c[tuple(y)]
        return -math.log(1.0 - 2.0 * (1.0 + c) / (k + 2.0))


def dem_support(dem, max_weight=None):
    """Hyperedges (detector sets) of a stim.DetectorErrorModel: for each error instruction, the symmetric difference
    of its detector targets across '^' separators; observables dropped; duplicates merged; empty sets dropped."""
    out = set()
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        s = set()
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                s ^= {t.val}
        if s and (max_weight is None or len(s) <= max_weight):
            out.add(tuple(sorted(s)))
    return sorted(out, key=lambda y: (-len(y), y))


# ---------------------------------------------------------------- W1: Arms Alg. 3 on a fixed support (and B0 W1)
def w1(support, counter, k, cell="", cache=None):
    cache = cache or Cache(counter)
    reqs = set()
    for s in support:
        reqs.update(subsets(s, nonempty=False))
    req, new = cache.request(reqs)
    log = RequestLog("W1", cell, [Level("L1", req, new)])
    psi = alg3_post(support, cache, k)
    return log, psi, cache


def alg3_post(support, cache, k):
    """Arms Alg. 3 post-processing, exactly as the pseudocode orders it (hyperedges by decreasing cardinality)."""
    order = sorted(support, key=lambda y: (-len(y), y))
    sup_of = {}
    psi = {}
    for s in order:
        acc = 0.0
        for b in subsets(s, nonempty=False):
            if b != s:
                sup_of.setdefault(b, []).append(s)
            acc += (-1) ** len(b) * cache.omega(b, k)
        val = -2.0 * acc / 2 ** len(s)
        for a in sup_of.get(s, []):
            val -= psi[a]
        psi[s] = val
    return psi


def theta_from_psi(psi):
    return {s: (1.0 - math.exp(-v)) / 2.0 for s, v in psi.items()}


# ---------------------------------------------------------------- W3: Takou App. B (support of size <= 4) + bootstrap
def w3(support, counter, k, cell="", cache=None):
    sup = [s for s in support if len(s) <= 4]
    cache = cache or Cache(counter)
    reqs = set()
    for e in sup:
        reqs.update(subsets(e))
    req, new = cache.request(reqs)
    # native multiplier: every requested mask is also requested under 100 bootstrap resamples (seed 20261201) as
    # weighted requests; executed by pql/timed.py stage k5 (weighted bit planes), counted here
    return RequestLog("W3", cell, [Level("L1", req, new)],
                      extra=dict(support_le4=len(sup), bootstrap_resamples=100,
                                 weighted_requests=100 * len(new), bootstrap_seed=20261201)), cache


# ---------------------------------------------------------------- W2: Arms Alg. 4 (structure learning from parities)
def _mu_hat(cnt_and, k):
    return (1.0 + cnt_and) / (2.0 + k)


def pair_graph(xcols_bool_counts, n, k):
    """G of Eqs. (44)-(45). Input: (mu_i counts, mu_ij count matrix) of AND moments. Returns edges (i<j)."""
    ci, cij = xcols_bool_counts
    mi = _mu_hat(ci.astype(float), k)
    mij = _mu_hat(cij.astype(float), k)
    a = (1 - 2 * mi)[:, None] * (1 - 2 * mi)[None, :]
    den = 1 - 2 * (mi[:, None] + mi[None, :] - 2 * mij)
    with np.errstate(invalid="ignore", divide="ignore"):
        th = 0.5 - 0.5 * np.sqrt(a / den)
        var = th * (1 - th) + mi[:, None] * mi[None, :] * (1 - mi[:, None]) * (1 - mi[None, :]) / (
            (1 - 2 * mi[:, None]) ** 2 * (1 - 2 * mi[None, :]) ** 2)  # Arms Eq. (45)
        z = th / (np.sqrt(var) / math.sqrt(k))
    thr = norm.isf(1.0 / math.comb(n, 2))
    iu = np.triu_indices(n, 1)
    sel = np.nan_to_num(z[iu], nan=-np.inf) > thr
    return set(zip(iu[0][sel].tolist(), iu[1][sel].tolist()))


def w2(n, k, counter, moments, pair_moments, kmax=4, seeds=None, cell=""):
    """Arms Alg. 4. pair_moments() -> (ci[n], cij[n,n]) AND-moment counts (native moments branch)."""
    cache = Cache(counter)
    log = RequestLog("W2", cell)
    G = pair_graph(pair_moments(), n, k)
    adj = [set() for _ in range(n)]
    for i, j in G:
        adj[i].add(j); adj[j].add(i)
    F = [tuple([i]) for i in range(n)] if seeds is None else [tuple(sorted(s)) for s in seeds]
    D = set(F)
    kk = len(F[0])
    log.extra["G_edges"] = len(G)
    while kk < kmax:
        Fp = set()
        for s in F:
            cand = set.intersection(*[adj[j] for j in s]) - set(s)
            for i in cand:
                Fp.add(tuple(sorted(s + (i,))))
        Fp = sorted(Fp)
        if not Fp:
            break
        reqs = set()
        for s in Fp:
            reqs.update(subsets(s))
        req, new = cache.request(reqs)
        mom = moments(Fp)
        thr = norm.isf(1.0 / math.comb(n, kk + 1))
        keep = []
        for s, cm in zip(Fp, mom):
            psi = -2.0 / 2 ** len(s) * sum((-1) ** len(b) * cache.omega(b, k) for b in subsets(s, nonempty=False))
            mu = _mu_hat(float(cm), k)
            sig = math.sqrt(mu * (1 - mu) / k)
            if psi / (2 * sig) > thr:
                keep.append(s)
        log.levels.append(Level(f"L{kk + 1}", req, new, moments=list(Fp)))
        log.extra.setdefault("frontier", []).append(dict(level=kk + 1, candidates=len(Fp), kept=len(keep)))
        if not keep:
            break
        D |= set(keep)
        F = keep
        kk += 1
    # final rate estimation on D (Alg. 3) and pruning
    Dl = sorted(D, key=lambda y: (-len(y), y))
    reqs = set()
    for s in Dl:
        reqs.update(subsets(s))
    req, new = cache.request(reqs)
    log.levels.append(Level("final", req, new))
    psi = alg3_post(Dl, cache, k)
    th = theta_from_psi(psi)
    mom = moments(Dl)
    thr = norm.isf(1.0 / max(1, len(Dl)))
    kept = {}
    for s, cm in zip(Dl, mom):
        mu = _mu_hat(float(cm), k)
        sig = math.sqrt(mu * (1 - mu) / k)
        if th[s] / sig >= thr:
            kept[s] = psi[s]
    log.extra["D_size"] = len(Dl)
    log.extra["D_after_pruning"] = len(kept)
    return log, kept, cache


# ---------------------------------------------------------------- W4: BK25 §4.2 class-lattice climb
def w4(n, k, counter, moments, wmax=4, cell=""):
    cache = Cache(counter)
    log = RequestLog("W4", cell)

    def sig_test(cands, w):
        mom = moments(cands)
        thr = norm.isf(1.0 / max(1, math.comb(n, w)))
        out = []
        for s, cm in zip(cands, mom):
            a = -2.0 / 2 ** len(s) * sum((-1) ** len(b) * cache.omega(b, k) for b in subsets(s, nonempty=False))
            mu = _mu_hat(float(cm), k)
            sig = math.sqrt(mu * (1 - mu) / k)
            if a / (2 * sig) > thr:
                out.append(s)
        return out

    cands = [(i,) for i in range(n)]
    req, new = cache.request(cands)
    alive = sig_test(cands, 1)
    log.levels.append(Level("L1", req, new, moments=list(cands)))
    log.extra.setdefault("alive_sets", {})[1] = [list(a) for a in alive]  # logging only (M1-A3 comparison)
    prev = set(alive)
    bits = sorted({i for (i,) in alive})
    for w in range(2, wmax + 1):
        if w == 2:
            cands = list(itertools.combinations(bits, 2))
        else:
            # w-hypercliques of the (w-1)-level hypergraph: every (w-1)-subset must be alive
            base = sorted(prev)
            ext = set()
            by_prefix = {}
            for s in base:
                by_prefix.setdefault(s[:-1], []).append(s[-1])
            for pre, lasts in by_prefix.items():
                for a, b in itertools.combinations(sorted(lasts), 2):
                    c = pre + (a, b)
                    if all(t in prev for t in itertools.combinations(c, w - 1)):
                        ext.add(c)
            cands = sorted(ext)
        if not cands:
            break
        reqs = set()
        for s in cands:
            reqs.update(subsets(s))
        req, new = cache.request(reqs)
        alive = sig_test(cands, w)
        log.levels.append(Level(f"L{w}", req, new, moments=list(cands)))
        log.extra.setdefault("alive", []).append(dict(level=w, candidates=len(cands), alive=len(alive)))
        log.extra.setdefault("alive_sets", {})[w] = [list(a) for a in alive]  # logging only (M1-A3 comparison)
        if not alive:
            break
        prev = set(alive)
    return log, cache


# ---------------------------------------------------------------- W4p: the BK25 group's public code (pyGSTi sparsedem)
def _fwht(a):
    """Walsh-Hadamard transform (Sylvester order) along the last axis, as pyGSTi lattice._fwht_rows."""
    a = np.array(a, dtype=float)
    n = a.shape[-1]
    h = 1
    while h < n:
        a = a.reshape(a.shape[:-1] + (n // (2 * h), 2, h))
        top = a[..., 0, :] + a[..., 1, :]
        bot = a[..., 0, :] - a[..., 1, :]
        a = np.concatenate([top[..., None, :], bot[..., None, :]], axis=-2).reshape(a.shape[:-3] + (n,))
        h *= 2
    return a


def _pygsti_z(pol_cnt, k):
    """pyGSTi check_event_masks_batch statistic from parity counts. pol_cnt: (B, 2^w) odd counts of the subsets of
    each candidate, column a = subset {position i : bit i of a} (column 0 = empty set, count 0). Returns z (B,)."""
    size = pol_cnt.shape[1]
    pol = 1.0 - 2.0 * pol_cnt.astype(float) / k
    probs = _fwht(pol) / size                     # the marginal distribution pyGSTi bins (exact up to rounding)
    signs = 1.0 - 2.0 * (np.array([bin(a).count("1") for a in range(size)]) & 1).astype(float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        pol = _fwht(probs)
        dep = -np.log(pol)
        att_top = 2.0 * (dep @ signs) / size
        p_top = 0.5 - 0.5 * np.exp(att_top)
        jac = -(np.exp(att_top)[:, None] / size) * _fwht(signs / pol)
        j_p = np.einsum("bm,bm->b", jac, probs)
        var = (np.einsum("bm,bm,bm->b", jac, jac, probs) - j_p ** 2) / k
        return p_top / np.sqrt(var)


def w4p(n, k, counter, confidence=0.95, all_pairs_limit=48, max_weight=24, cell=""):
    """pyGSTi sparsedem `lattice_pruning_dem_estimation` (closure 'prefix', n_jobs 1) as a parity workload.

    Level w: candidates = every alive (w-1)-set extended by one detector below its smallest detector (pyGSTi's mask
    bit b is detector n-1-b and it extends by bits above the highest). Each candidate needs the parity counts of all
    its nonempty subsets (its full marginal). Final level: the parities of `fit_specified_dem`'s polarization masks."""
    cache = Cache(counter)
    log = RequestLog("W4p", cell)
    thr = norm.ppf(confidence)  # pyGSTi: norm.ppf(1 - alpha), alpha = 1 - confidence
    events = []
    cands = [(i,) for i in range(n)]
    w = 1
    while cands:
        if w > max_weight:
            raise ValueError("candidate weight above pyGSTi's MAX_BATCH_MASK_WEIGHT")
        reqs = set()
        for s in cands:
            reqs.update(subsets(s))
        req, new = cache.request(reqs)
        size = 1 << w
        pos = [[tuple(s[i] for i in range(w) if (a >> i) & 1) for a in range(size)] for s in cands]
        cnt = np.array([[0 if not y else cache.c[y] for y in row] for row in pos], dtype=np.int64)
        z = _pygsti_z(cnt, k)
        alive = [s for s, zz in zip(cands, z) if np.isfinite(zz) and zz > thr]
        log.levels.append(Level(f"L{w}", req, new))
        log.extra.setdefault("alive", []).append(dict(level=w, candidates=len(cands), alive=len(alive)))
        log.extra.setdefault("alive_sets", {})[w] = [list(a) for a in alive]
        events.extend(alive)
        cands = [(d,) + s for s in alive for d in range(s[0])]
        w += 1
    # fit_specified_dem's polarization masks
    pol = set(events)
    pol.update((i,) for i in range(n))
    if n <= all_pairs_limit:
        pol.update(itertools.combinations(range(n), 2))
    else:
        for e in events:
            pol.update(itertools.combinations(e, 2))
    req, new = cache.request(pol)
    log.levels.append(Level("fit", req, new))
    log.extra["events"] = len(events)
    return log, sorted(events, key=lambda y: (len(y), y)), cache
