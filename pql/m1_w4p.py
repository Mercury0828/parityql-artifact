"""M1-A4: W4-native (gen.w4p) against pyGSTi's own lattice search, mask for mask, on the 9 two-round d3 X r13 slices."""
import glob, json, os, time
import numpy as np
from pql.cells import R1
from pql.d1 import ROOT, atomic_json, commit
from pql.m1_tableV import slice_cell
from pql.m1_pygsti_w4 import counts_dict
from pql.requests import gen
from pygsti.extras.sparsedem import lattice as L
from pygsti.extras.sparsedem.utils import counts_to_arrays


def numpy_counter(x, masks):
    """Reference parity counter (any weight): odd counts of each mask over the bool shot matrix x (K x n)."""
    out = np.empty(len(masks), np.int64)
    for i, y in enumerate(masks):
        out[i] = int(np.bitwise_xor.reduce(x[:, list(y)], axis=1).sum())
    return out


def pygsti_masks(counts, confidence=0.95):
    keys, vals = counts_to_arrays(counts)
    vals = vals.astype(float)
    n = keys.shape[1]
    masks = L.bitmask_frontier_search(n, lambda m: L.check_event_masks_batch(m, keys, vals, alpha=1 - confidence)[0])
    return {tuple(sorted(n - 1 - b for b in range(n) if (m >> b) & 1)) for m in masks}


def main():
    rows = []
    for di in sorted(glob.glob(os.path.join(R1, "d3_at_*", "X", "r13"))):
        cell = slice_cell(di, {5, 6})
        x = np.unpackbits(cell.raw, axis=1, bitorder="little")[:, :cell.n].astype(bool)
        t0 = time.perf_counter()
        log, ev, _ = gen.w4p(cell.n, cell.k, lambda ms: numpy_counter(x, ms), cell=cell.name)
        t_ours = time.perf_counter() - t0
        t0 = time.perf_counter()
        theirs = pygsti_masks(counts_dict(cell))
        t_py = time.perf_counter() - t0
        ours = set(ev)
        byw = lambda S: {w: sum(1 for a in S if len(a) == w) for w in range(1, 9) if any(len(a) == w for a in S)}
        rows.append(dict(patch=cell.name, n=cell.n, k=cell.k, equal=ours == theirs, only_ours=sorted(ours - theirs),
                         only_pygsti=sorted(theirs - ours), events=byw(ours), levels=log.summary(),
                         alive=log.extra["alive"], t_w4p=t_ours, t_pygsti_search=t_py))
        print(json.dumps({k: v for k, v in rows[-1].items() if k != "levels"}), flush=True)
    out = dict(note="M1-A4 W4p vs pyGSTi bitmask_frontier_search", rows=rows, all_equal=all(r["equal"] for r in rows),
               commit=commit())
    atomic_json(os.path.join(ROOT, "derisk", "results", "M1", "w4p_validate.json"), out)
    print("ALL_EQUAL", out["all_equal"])


if __name__ == "__main__":
    main()
