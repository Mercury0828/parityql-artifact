"""M1-A2: W2 (Arms Alg. 4) on two-round slices of the d = 3 X-basis r13 instances vs Arms Table V (107 hyperedges)."""
import glob, json, os, sys
import numpy as np
import stim
from pql import layout, backends
from pql.cells import R1, guard, _rounds, Cell
from pql.d1 import ROOT, atomic_json
from pql.requests import gen


def slice_cell(di, tset):
    c = stim.Circuit.from_file(guard(os.path.join(di, "circuit_noisy_si1000.stim")))
    n = c.num_detectors
    t, _ = _rounds(c)
    sel = [i for i in range(n) if int(round(t[i])) in tset]
    x = layout.bytes_to_bool(layout.read_b8(os.path.join(di, "detection_events.b8"), n), n)[:, sel]
    cols = layout.bool_to_columns(x)
    raw = np.packbits(x, axis=1, bitorder="little")[:, :(x.shape[1] + 7) // 8]
    return Cell(os.path.basename(os.path.dirname(os.path.dirname(di))), cols, x.shape[0], x.shape[1], [], raw, {})


def main():
    out = {}
    for tset in ((5, 6), (4, 5)):
        rows = []
        for di in sorted(glob.glob(os.path.join(R1, "d3_at_*", "X", "r13"))):
            cell = slice_cell(di, set(tset))
            s = backends.B2Session(cell, 1, 256)
            log, kept, _ = gen.w2(cell.n, cell.k, s.counter, s.moments, s.pair_moments, cell=cell.name)
            rows.append(dict(patch=cell.name, n=cell.n, k=cell.k, D=log.extra["D_size"], D_after=len(kept),
                             frontier=log.extra.get("frontier")))
            print(tset, rows[-1]["patch"], cell.n, cell.k, len(kept), flush=True)
        out[str(tset)] = dict(rows=rows, median_D_after=float(np.median([r["D_after"] for r in rows])))
    out["target"] = 107
    out["pass_primary"] = 86 <= out["(5, 6)"]["median_D_after"] <= 128
    atomic_json(os.path.join(ROOT, "derisk", "results", "M1", "tableV_W2.json"), out)
    print(json.dumps({k: (v if not isinstance(v, dict) else v["median_D_after"]) for k, v in out.items()}))


if __name__ == "__main__":
    main()
