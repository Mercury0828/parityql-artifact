"""ctypes wrapper around engine/build/libpqlexec.so (see engine/pqlexec.cpp for the plan semantics)."""
from __future__ import annotations

import ctypes as C
import os
from dataclasses import dataclass, field

import numpy as np

_LIB = None


def lib():
    global _LIB
    if _LIB is None:
        p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "engine", "build", "libpqlexec.so")
        _LIB = C.CDLL(p)
        P = C.c_void_p
        _LIB.pql_run.argtypes = [P, C.c_int64, C.c_int64, C.c_int64, C.c_int64, P, P, P, P, P, C.c_int32, P, C.c_int64,
                                 C.c_int32, C.c_int32, C.c_int32, P, C.c_int32, C.c_int32, P, P, P, C.c_int32, P, P, P]
        _LIB.pql_run.restype = C.c_int
    return _LIB


@dataclass
class Plan:
    """A plan over a list of requested masks (tuple of sorted detector ids)."""
    masks: list
    p1: np.ndarray
    p2: np.ndarray
    keep: np.ndarray
    raw: list  # per mask: list of raw detector ids XORed after the parents
    order: np.ndarray
    n_slots: int
    name: str = "plan"
    xslots: list | None = None  # per mask: extra kept-slot parents (generic XOR-CSE plans)
    docount: np.ndarray | None = None  # per mask: 0 = intermediate (not a request)
    meta: dict = field(default_factory=dict)

    def raw_csr(self):
        rp = np.zeros(len(self.masks) + 1, dtype=np.int64)
        rp[1:] = np.cumsum([len(r) for r in self.raw])
        flat = np.fromiter((d for r in self.raw for d in r), dtype=np.int32, count=int(rp[-1]))
        return rp, flat


def no_sharing_plan(masks, order=None, name="B2"):
    m = len(masks)
    o = np.arange(m, dtype=np.int32) if order is None else np.asarray(order, dtype=np.int32)
    neg = np.full(m, -1, dtype=np.int32)
    return Plan(masks, neg.copy(), neg.copy(), neg.copy(), [list(y) for y in masks], o, 0, name)


def validate(plan: Plan):
    """Check that every derivation reproduces its mask exactly and every slot is written before it is read."""
    written = set()
    slot_mask = {}
    for oi in plan.order:
        m = int(oi)
        acc = set()
        extra = plan.xslots[m] if plan.xslots is not None else []
        for p in [plan.p1[m], plan.p2[m]] + list(extra):
            if p >= 0:
                if p not in written:
                    raise ValueError(f"slot {p} read before written (mask {m})")
                acc ^= set(slot_mask[p])
        acc ^= set(plan.raw[m])
        if acc != set(plan.masks[m]):
            raise ValueError(f"derivation of mask {m} gives {sorted(acc)} != {plan.masks[m]}")
        k = plan.keep[m]
        if k >= 0:
            if not (0 <= k < plan.n_slots):
                raise ValueError("slot id out of range")
            written.add(int(k))
            slot_mask[int(k)] = plan.masks[m]
    return True


def run(cols: np.ndarray, k: int, plan: Plan, block_words: int = 1024, threads: int = 1, mode: int = 0,
        kernel: int = 0, planes: np.ndarray | None = None, op: int = 0):
    """Execute a plan. Returns (counts[M] uint64, weighted counts[M, R] or None, execute seconds)."""
    n, w = cols.shape
    assert cols.dtype == np.uint64 and cols.flags["C_CONTIGUOUS"]
    m = len(plan.masks)
    rp, flat = plan.raw_csr()
    p1 = np.ascontiguousarray(plan.p1, dtype=np.int32)
    p2 = np.ascontiguousarray(plan.p2, dtype=np.int32)
    keep = np.ascontiguousarray(plan.keep, dtype=np.int32)
    order = np.ascontiguousarray(plan.order, dtype=np.int32)
    counts = np.zeros(m, dtype=np.uint64)
    secs = np.zeros(1, dtype=np.float64)
    if planes is not None:
        r, p, w2 = planes.shape
        assert w2 == w and planes.dtype == np.uint64
        planes = np.ascontiguousarray(planes)
        wc = np.zeros((m, r), dtype=np.uint64)
        pp, wp = planes.ctypes.data, wc.ctypes.data
    else:
        r = p = 0
        wc = None
        pp = wp = None
    if plan.xslots is not None:
        xp = np.zeros(m + 1, np.int64)
        xp[1:] = np.cumsum([len(x) for x in plan.xslots])
        xs = np.fromiter((v for x in plan.xslots for v in x), np.int32, count=int(xp[-1]))
        xpp, xsp = xp.ctypes.data, xs.ctypes.data
    else:
        xpp = xsp = None
    dc = None if plan.docount is None else np.ascontiguousarray(plan.docount, dtype=np.uint8)
    dcp = None if dc is None else dc.ctypes.data
    rc = lib().pql_run(cols.ctypes.data, n, w, k, m, rp.ctypes.data, flat.ctypes.data, p1.ctypes.data,
                       p2.ctypes.data, keep.ctypes.data, plan.n_slots, order.ctypes.data, block_words, threads, mode,
                       kernel, pp, r, p, counts.ctypes.data, wp, secs.ctypes.data, op, xpp, xsp, dcp)
    if rc != 0:
        raise RuntimeError(f"pql_run returned {rc}")
    return counts, wc, float(secs[0])
