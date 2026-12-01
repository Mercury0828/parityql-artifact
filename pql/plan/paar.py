"""B5: generic XOR common-subexpression elimination (Paar's greedy, ISIT 1997, as summarized by Boyar-Matthews-Peralta
2013): treat one level's request set as a linear straight-line program over GF(2); repeatedly create a new signal
for the pair of signals that occurs together in the most targets, substitute it, until no pair occurs twice or beta
signals were created. Intermediates become kept columns that are computed but not counted; each target XORs its
remaining signals. Ties are broken by the smallest pair (deterministic)."""
from __future__ import annotations

import heapq
import itertools

import numpy as np

from pql.engine import Plan


def paar(masks, beta):
    rep = [set(("d", d) for d in y) for y in masks]
    pairs = {}
    for i, r in enumerate(rep):
        for a, b in itertools.combinations(sorted(r), 2):
            pairs.setdefault((a, b), set()).add(i)
    heap = [(-len(v), k) for k, v in pairs.items() if len(v) >= 2]
    heapq.heapify(heap)
    inter = []  # (a, b) signal pairs, index = intermediate id
    while heap and len(inter) < beta:
        neg, key = heapq.heappop(heap)
        cur = pairs.get(key, set())
        if len(cur) < 2:
            continue
        if len(cur) != -neg:
            heapq.heappush(heap, (-len(cur), key))
            continue
        a, b = key
        t = ("t", len(inter))
        inter.append((a, b))
        for i in list(cur):
            r = rep[i]
            others = r - {a, b}
            for o in others:
                for x in (a, b):
                    k = tuple(sorted((x, o)))
                    s = pairs.get(k)
                    if s is not None:
                        s.discard(i)
            pairs[key].discard(i)
            r.discard(a); r.discard(b)
            for o in others:
                k = tuple(sorted((t, o)))
                pairs.setdefault(k, set()).add(i)
                if len(pairs[k]) >= 2:
                    heapq.heappush(heap, (-len(pairs[k]), k))
            r.add(t)
    return inter, rep


def build_plan(masks, beta, order=None, name="B5-paar"):
    inter, rep = paar(masks, beta)
    ni, nm = len(inter), len(masks)
    items = ni + nm
    p1 = np.full(items, -1, np.int32)
    p2 = np.full(items, -1, np.int32)
    keep = np.full(items, -1, np.int32)
    raw, xs, allmasks = [], [], []
    content = []
    for j, (a, b) in enumerate(inter):
        sl = [s[1] for s in (a, b) if s[0] == "t"]
        rw = [s[1] for s in (a, b) if s[0] == "d"]
        if len(sl) >= 1:
            p1[j] = sl[0]
        if len(sl) == 2:
            p2[j] = sl[1]
        raw.append(rw)
        xs.append([])
        keep[j] = j
        c = set()
        for s in (a, b):
            c ^= content[s[1]] if s[0] == "t" else {s[1]}
        content.append(c)
        allmasks.append(tuple(sorted(c)))
    for i, y in enumerate(masks):
        r = rep[i]
        raw.append(sorted(s[1] for s in r if s[0] == "d"))
        xs.append(sorted(s[1] for s in r if s[0] == "t"))
        allmasks.append(y)
    o = list(range(ni)) + [ni + int(i) for i in (order if order is not None else range(nm))]
    dc = np.array([0] * ni + [1] * nm, np.uint8)
    return Plan(allmasks, p1, p2, keep, raw, np.array(o, np.int32), ni, name, meta=dict(n_inter=ni),
                xslots=xs, docount=dc)
