"""Load Phase-0 tuning cells (prereg/SPLIT.md, derisk/PREREG.md): detector-major columns, shot count, detector count,
the reference support (hyperedges of the SI1000 circuit DEM, decompose_errors=False), and the raw b8 bytes for the
reference counter. Refuses sealed paths (split guard, minimal Phase-0 version)."""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import numpy as np
import stim

from pql import layout
from pql.requests.gen import dem_support

HOME = os.path.expanduser("~/data")
R1 = os.path.join(HOME, "tuning", "google_105Q_surface_code_d3_d5_d7")
R2 = os.path.join(HOME, "tuning", "google_72Q_repetition_code_d29")
ST = os.path.join(HOME, "tuning", "stim")
SEALED = os.path.join(HOME, "sealed")  # prereg/SPLIT.md rule 2: sealed members live here, read only through the guard


def guard(path):
    from pql import split_guard
    p = os.path.abspath(path)
    split_guard.check(p)
    return p


@dataclass
class Cell:
    name: str
    cols: np.ndarray
    k: int
    n: int
    support: list
    raw: np.ndarray | None
    meta: dict


def _support(circ_path, n):
    c = stim.Circuit.from_file(guard(circ_path))
    assert c.num_detectors == n, (c.num_detectors, n)
    return dem_support(c.detector_error_model(decompose_errors=False)), c


def instance(inst_dir, name=None):
    inst_dir = guard(inst_dir)
    c = stim.Circuit.from_file(os.path.join(inst_dir, "circuit_noisy_si1000.stim"))
    n = c.num_detectors
    raw = layout.read_b8(os.path.join(inst_dir, "detection_events.b8"), n)
    cols, k = layout.b8_to_columns(os.path.join(inst_dir, "detection_events.b8"), n)
    sup = dem_support(c.detector_error_model(decompose_errors=False))
    return Cell(name or inst_dir, cols, k, n, sup, raw, dict(dir=inst_dir))


def _rounds(circ):
    co = circ.get_detector_coordinates()
    n = circ.num_detectors
    # Google / Stim memory circuits: DETECTOR coordinates start with (x, y, t); further entries (if any) are the
    # coordinates of the compared measurement and are ignored here.
    t = np.array([co[i][2] for i in range(n)])
    xy = [tuple(co[i][:2]) for i in range(n)]
    return t, xy


def pooled(d, basis, r, patch="q6_7", name=None, max_instances=None):
    """Arms Sec. IV A pooling of one patch and ONE basis (SPLIT.md): drop the first and last detector rounds of each
    shot, cut the bulk into non-overlapping r-round frames; each frame is a pooled shot. Frame detectors are indexed by
    (round offset, spatial coordinate). Support: every bulk hyperedge of the instances' SI1000 DEMs, translated to every
    frame offset at which it fits entirely inside the frame (PREREG amendment A1)."""
    root = R1
    if d == 7 and basis == "X":  # sealed: only under ~/data/sealed, only after the freeze (guard)
        from pql import split_guard
        root = os.path.join(SEALED, "google_105Q_surface_code_d3_d5_d7")
        split_guard.check(os.path.join(root, f"d{d}_at_{patch}", basis))
    dirs = sorted(glob.glob(os.path.join(root, f"d{d}_at_{patch}", basis, "r*")), key=lambda s: int(s.rsplit("r", 1)[1]))
    frames, key_index, sup = [], None, set()
    for di in dirs[:max_instances]:
        c = stim.Circuit.from_file(guard(os.path.join(di, "circuit_noisy_si1000.stim")))
        n = c.num_detectors
        t, xy = _rounds(c)
        ts = sorted(set(t.tolist()))
        bulk = ts[1:-1]
        nf = len(bulk) // r
        if nf == 0:
            continue  # e.g. r01: no complete r-round frame in the temporal bulk
        x = layout.bytes_to_bool(layout.read_b8(os.path.join(di, "detection_events.b8"), n), n)
        if key_index is None:
            spat = sorted({xy[i] for i in range(n) if t[i] == bulk[0]}) if bulk else []
            key_index = {(o, s): o * len(spat) + j for o in range(r) for j, s in enumerate(spat)}
            nfd = len(key_index)
        for f in range(nf):
            sel = np.full(nfd, -1)
            for i in range(n):
                if bulk[f * r] <= t[i] <= bulk[f * r + r - 1]:
                    sel[key_index[(int(round(t[i] - bulk[f * r])), xy[i])]] = i
            assert (sel >= 0).all(), "frame layout differs from the reference spatial set"
            frames.append(x[:, sel])
        # support: bulk hyperedges translated to every fitting offset
        for e in dem_support(c.detector_error_model(decompose_errors=False)):
            if all(bulk[0] <= t[i] <= bulk[-1] for i in e) if bulk else False:
                tmin = min(t[i] for i in e)
                span = int(round(max(t[i] for i in e) - tmin))
                for off in range(0, r - span):
                    sup.add(tuple(sorted(key_index[(int(round(t[i] - tmin)) + off, xy[i])] for i in e)))
    xb = np.concatenate(frames, axis=0) if frames else np.zeros((0, 0), bool)
    cols = layout.bool_to_columns(xb)
    nb = (xb.shape[1] + 7) // 8
    raw = np.packbits(xb, axis=1, bitorder="little")[:, :nb]
    support = sorted(sup, key=lambda y: (-len(y), y))
    return Cell(name or f"R1-d{d}{basis}-pool{r}", cols, xb.shape[0], xb.shape[1], support, raw,
                dict(instances=len(dirs[:max_instances]), frames_per_shot_total=len(frames)))


def r2_sample(sample, name=None):
    from pql import split_guard
    root = R2
    if sample in split_guard.SEALED_R2 | split_guard.RESERVE_R2:
        root = os.path.join(SEALED, "google_72Q_repetition_code_d29")
        split_guard.check(os.path.join(root, sample))
    return instance(os.path.join(root, sample), name or f"R2-{sample.replace('/sample_', '')}")


def stim_cell(sub, name=None):
    from pql import split_guard
    root = ST
    if sub.startswith(split_guard.SEALED_STIM):  # S2 / S3 / reserve: generated under ~/data/sealed/stim after freeze
        root = os.path.join(SEALED, "stim")
        split_guard.check(os.path.join(root, sub))
    return instance(os.path.join(root, sub), name or sub)
