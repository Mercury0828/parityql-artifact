"""Data layout: Stim/Google b8 detection events -> detector-major 64-shot word columns.

b8 (GIVEN G5 / Stim result_formats): each shot is ceil(N/8) bytes, bits packed little-endian within a byte
(bit j of the shot is bit (j % 8) of byte j // 8). Output: uint64 array C of shape (N, W), W = ceil(K/64);
bit (i % 64) of C[j, i // 64] is detector j of shot i. Padding shots (i >= K) are zero, and every consumer
masks the last word with `tail_mask(K)` anyway.

Also provides pooling into r-round frames as Arms et al. describe (Sec. IV A of arXiv 2512.10814v2): drop the first
and last detector rounds of each shot ("temporal bulk"), split the remaining rounds into non-overlapping r-round
frames, every frame becomes one pooled shot.
"""
from __future__ import annotations

import numpy as np

from pql import split_guard


def read_b8(path: str, num_detectors: int) -> np.ndarray:
    """Return the raw shot-major byte matrix, shape (K, ceil(N/8)), dtype uint8."""
    split_guard.check(path)
    nb = (num_detectors + 7) // 8
    raw = np.fromfile(path, dtype=np.uint8)
    if raw.size % nb:
        raise ValueError(f"{path}: size {raw.size} not a multiple of {nb} bytes/shot")
    return raw.reshape(-1, nb)


def bytes_to_bool(shots_u8: np.ndarray, num_detectors: int) -> np.ndarray:
    """(K, nb) uint8 -> (K, N) bool, little-endian bit order."""
    return np.unpackbits(shots_u8, axis=1, bitorder="little")[:, :num_detectors].astype(bool)


def bool_to_columns(x: np.ndarray) -> np.ndarray:
    """(K, N) bool -> (N, W) uint64 detector-major words, shot i at bit i%64 of word i//64."""
    k, n = x.shape
    w = (k + 63) // 64
    pad = np.zeros((w * 64, n), dtype=bool)
    pad[:k] = x
    # pack along shots: for each detector, 64 consecutive shots -> one little-endian uint64
    packed = np.packbits(pad.T, axis=1, bitorder="little")  # (N, W*8) uint8
    return np.ascontiguousarray(packed).view("<u8").astype(np.uint64, copy=False)


def b8_to_columns(path: str, num_detectors: int, chunk_shots: int = 1 << 18) -> tuple[np.ndarray, int]:
    """Stream a b8 file into (N, W) uint64 columns without materializing the full bool matrix."""
    raw = read_b8(path, num_detectors)
    k = raw.shape[0]
    w = (k + 63) // 64
    out = np.zeros((num_detectors, w), dtype=np.uint64)
    assert chunk_shots % 64 == 0
    for s in range(0, k, chunk_shots):
        e = min(k, s + chunk_shots)
        cols = bool_to_columns(bytes_to_bool(raw[s:e], num_detectors))
        out[:, s // 64: s // 64 + cols.shape[1]] = cols
    return out, k


def tail_mask(k: int) -> np.uint64:
    r = k % 64
    return np.uint64(0xFFFFFFFFFFFFFFFF) if r == 0 else np.uint64((1 << r) - 1)


def pool_frames(x: np.ndarray, dets_per_round: int, n_rounds_total: int, r: int) -> np.ndarray:
    """Arms-style pooling of one experiment. x: (K, N) bool with N = dets_per_round * n_rounds_total detectors laid out
    round-major (detector index = round * dets_per_round + spatial index). Drops the first and last detector rounds,
    cuts the bulk into floor(bulk / r) non-overlapping r-round frames; returns (K * frames, r * dets_per_round) bool.
    The caller must check that the circuit's detector ordering is round-major with a constant count per round."""
    k, n = x.shape
    if n != dets_per_round * n_rounds_total:
        raise ValueError("detector count is not dets_per_round * rounds; pooling layout unknown")
    bulk = x[:, dets_per_round:(n_rounds_total - 1) * dets_per_round]
    nb = n_rounds_total - 2
    f = nb // r
    if f == 0:
        return np.zeros((0, r * dets_per_round), dtype=bool)
    fr = bulk[:, : f * r * dets_per_round].reshape(k, f, r * dets_per_round)
    return fr.reshape(k * f, r * dets_per_round)
