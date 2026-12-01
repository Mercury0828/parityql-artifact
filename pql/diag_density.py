"""DIAGNOSTIC (derisk/PREREG.md A5; locate rung): how sparse are the AND moments of the native masks? For each cell:
mean firing density of single detectors, and the mean density (count / K) of the AND of the detectors of each
requested W1 mask of weight 2, 3, 4. If higher-order ANDs are orders of magnitude sparser than single columns,
parity counts can be obtained exactly from AND moments (c_y = sum_{A subset y, A nonempty} (-2)^{|A|-1} m_A) whose
weight >= 3 terms are cheap when derived from a kept parent (Eclat-style). Diagnostic only; no repair is timed.
Usage: python -m pql.diag_density <cell-spec> ..."""
import json
import os
import sys

import numpy as np

from pql import engine
from pql.d1 import ROOT, load
from pql.requests import gen


def main(specs):
    out = {}
    for spec in specs:
        cell = load(spec)
        reqs = set()
        for s in cell.support:
            reqs.update(gen.subsets(s))
        masks = sorted(reqs, key=lambda y: (len(y), y))
        m, _, _ = engine.run(cell.cols, cell.k, engine.no_sharing_plan(masks), 1024, 1, op=1)
        c, _, _ = engine.run(cell.cols, cell.k, engine.no_sharing_plan(masks), 1024, 1, op=0)
        # exactness of the inclusion-exclusion identity on this cell (integer check)
        mm = {y: int(v) for y, v in zip(masks, m)}
        bad = 0
        for y, cy in zip(masks, c):
            s = 0
            for a in gen.subsets(y):
                s += (-2) ** (len(a) - 1) * mm[a]
            bad += int(s != int(cy))
        res = dict(k=cell.k, n=cell.n, identity_violations=bad, masks=len(masks))
        for w in (1, 2, 3, 4):
            sel = [i for i, y in enumerate(masks) if len(y) == w]
            if sel:
                res[f"and_density_w{w}"] = float(np.mean(m[sel]) / cell.k)
                res[f"parity_density_w{w}"] = float(np.mean(c[sel]) / cell.k)
                res[f"n_w{w}"] = len(sel)
        out[cell.name] = res
        print(cell.name, json.dumps(res), flush=True)
    json.dump(out, open(os.path.join(ROOT, "derisk", "results", "D1_diag_density.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
