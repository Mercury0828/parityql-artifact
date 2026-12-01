"""Phase-0 planner: single-parent greedy kept-column selection (the objective f of Proposition 1, DERIVED, not yet
proved) plus the modeled work used by D1.

Modeled work of a plan (pre-registered in derisk/PREREG.md), per shot-word: for each requested mask y with derivation
pi(y): reads r = |y \\ s| + 1 with a kept parent s (|y| without), XORs x = r - 1, one popcount. Kept columns are
written in place (the parity column is computed into its slot), so keeping adds no modeled work in this count.
W(plan) = sum_y (r + x + 1); modeled saving = W(B2) / W(plan).
"""
from __future__ import annotations

import heapq
import itertools

import numpy as np

from pql.engine import Plan


def children_index(masks):
    """For each requested mask s with |s| >= 2: the requested masks y with s a proper subset of y."""
    idx = {y: i for i, y in enumerate(masks)}
    ch = {}
    for y in masks:
        if len(y) < 3:
            continue
        for r in range(2, len(y)):
            for s in itertools.combinations(y, r):
                if s in idx:
                    ch.setdefault(s, []).append(y)
    return ch


def f_value(kept, masks):
    best = {}
    ks = set(kept)
    tot = 0
    for y in masks:
        b = 0
        for r in range(2, len(y)):
            for s in itertools.combinations(y, r):
                if s in ks:
                    b = max(b, r - 1)
        tot += b
    return tot


def greedy(masks, beta, ch=None):
    """Lazy greedy on f(S) = sum_y max(0, max_{s in S, s < y} (|s| - 1)) under |S| <= beta."""
    ch = children_index(masks) if ch is None else ch
    best = {}
    heap = [(-(len(s) - 1) * len(c), s) for s, c in ch.items()]
    heapq.heapify(heap)
    chosen = []
    while heap and len(chosen) < beta:
        neg, s = heapq.heappop(heap)
        gain = sum(max(0, (len(s) - 1) - best.get(y, 0)) for y in ch[s])
        if gain <= 0:
            continue
        if heap and gain < -heap[0][0]:
            heapq.heappush(heap, (-gain, s))
            continue
        chosen.append(s)
        for y in ch[s]:
            best[y] = max(best.get(y, 0), len(s) - 1)
    return chosen


def build_plan(masks, kept, name="PQL-greedy"):
    """Order by non-decreasing weight (then lexicographic); each mask uses its largest kept proper subset."""
    order = sorted(range(len(masks)), key=lambda i: (len(masks[i]), masks[i]))
    slot = {s: i for i, s in enumerate(kept)}
    m = len(masks)
    p1 = np.full(m, -1, np.int32)
    p2 = np.full(m, -1, np.int32)
    keep = np.full(m, -1, np.int32)
    raw = []
    idx = {y: i for i, y in enumerate(masks)}
    for s, k in slot.items():
        keep[idx[s]] = k
    for i, y in enumerate(masks):
        par = None
        for r in range(len(y) - 1, 1, -1):
            for s in itertools.combinations(y, r):
                if s in slot:
                    par = s
                    break
            if par:
                break
        if par:
            p1[i] = slot[par]
            raw.append([d for d in y if d not in par])
        else:
            raw.append(list(y))
    return Plan(list(masks), p1, p2, keep, raw, np.array(order, np.int32), len(kept), name)


def modeled_work(plan):
    tot = 0
    for i, y in enumerate(plan.masks):
        r = len(plan.raw[i]) + (1 if plan.p1[i] >= 0 else 0) + (1 if plan.p2[i] >= 0 else 0)
        tot += r + (r - 1) + 1
    return tot


def locality_order(masks):
    return np.array(sorted(range(len(masks)), key=lambda i: (masks[i][0], len(masks[i]), masks[i])), np.int32)


def hyperedge_order(support, masks):
    """Topological, locality-preserving order: walk the support hyperedges (sorted by smallest detector) and emit each
    hyperedge's not-yet-emitted requested subsets in non-decreasing weight, so a parent is computed just before its
    children (DIAGNOSTIC order, derisk/PREREG.md A2)."""
    idx = {y: i for i, y in enumerate(masks)}
    seen = set()
    out = []
    for s in sorted(support, key=lambda y: (y[0], y)):
        for r in range(1, len(s) + 1):
            for b in itertools.combinations(s, r):
                if b in idx and b not in seen:
                    seen.add(b)
                    out.append(idx[b])
    for i, y in enumerate(masks):
        if y not in seen:
            out.append(i)
    return np.array(out, np.int32)
