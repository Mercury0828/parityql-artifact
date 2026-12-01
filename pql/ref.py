"""Slow per-mask reference, written independently of the executor and of the column layout: it reads the raw b8
shot-major bytes, unpacks every shot to booleans, and counts odd parities per mask with numpy integer sums.
No sharing, no bit tricks beyond unpackbits."""
from __future__ import annotations

import numpy as np


def odd_counts_from_b8(raw_u8: np.ndarray, num_detectors: int, masks, chunk: int = 1 << 15,
                       weights: np.ndarray | None = None):
    """raw_u8: (K, nb) uint8 shot-major. Returns counts[M] int64 (and weighted[M, R] if weights (R, K) given)."""
    k = raw_u8.shape[0]
    counts = np.zeros(len(masks), dtype=np.int64)
    wsum = None if weights is None else np.zeros((len(masks), weights.shape[0]), dtype=np.int64)
    for s in range(0, k, chunk):
        e = min(k, s + chunk)
        x = np.unpackbits(raw_u8[s:e], axis=1, bitorder="little")[:, :num_detectors].astype(np.int64)
        for i, y in enumerate(masks):
            par = x[:, list(y)].sum(axis=1) & 1
            counts[i] += int(par.sum())
            if weights is not None:
                wsum[i] += weights[:, s:e].astype(np.int64) @ par
    return counts, wsum
