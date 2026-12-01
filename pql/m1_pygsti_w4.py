"""M1-A3: W4 (ours) vs pyGSTi sparsedem estimate_lattice_pruned on the two-round d3 X r13 slices (B0 for W4)."""
import glob, json, os, time
import numpy as np
from pql import backends
from pql.cells import R1
from pql.d1 import ROOT, atomic_json
from pql.m1_tableV import slice_cell
from pql.requests import gen
from pygsti.extras.sparsedem.core import SparseDEMEstimator


def counts_dict(cell):
    x = np.unpackbits(cell.raw, axis=1, bitorder="little")[:, :cell.n].astype(np.uint8)
    keys, cnt = np.unique(x, axis=0, return_counts=True)
    return {"".join("1" if b else "0" for b in row): int(c) for row, c in zip(keys, cnt)}


def dem_sets(dem):
    out = set()
    for inst in dem.flattened():
        if inst.type == "error":
            dets = tuple(sorted(t.val for t in inst.targets_copy() if t.is_relative_detector_id()))
            if dets:
                out.add(dets)
    return out


def main():
    rows = []
    for di in sorted(glob.glob(os.path.join(R1, "d3_at_*", "X", "r13"))):
        cell = slice_cell(di, {5, 6})
        s = backends.B2Session(cell, 1, 256)
        t0 = time.perf_counter()
        log, _ = gen.w4(cell.n, cell.k, s.counter, s.moments, cell=cell.name)
        t_ours = time.perf_counter() - t0
        ours = {tuple(a) for w, lst in log.extra["alive_sets"].items() for a in lst}
        t0 = time.perf_counter()
        dem = SparseDEMEstimator(counts_dict(cell)).estimate_lattice_pruned()
        t_py = time.perf_counter() - t0
        theirs = dem_sets(dem)
        byw = lambda S: {w: sum(1 for a in S if len(a) == w) for w in range(1, 7)}
        j = len(ours & theirs) / max(1, len(ours | theirs))
        rows.append(dict(patch=cell.name, ours=byw(ours), pygsti=byw(theirs), jaccard=j, both=len(ours & theirs),
                         only_ours=len(ours - theirs), only_pygsti=len(theirs - ours), t_ours=t_ours, t_pygsti=t_py))
        print(json.dumps(rows[-1]), flush=True)
    atomic_json(os.path.join(ROOT, "derisk", "results", "M1", "pygsti_W4.json"),
                dict(note="M1-A3", rows=rows, median_jaccard=float(np.median([r["jaccard"] for r in rows]))))


if __name__ == "__main__":
    main()
