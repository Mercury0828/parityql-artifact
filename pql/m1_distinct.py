"""Reviewer check: how much would deduplicating identical shots (outcome histogram) save on the M1 panel cells?
Distinct shot rows / K per cell (exploratory, single thread)."""
import json, os
import numpy as np
from pql.d1 import ROOT, load, atomic_json
from pql.m1_explore import SPECS


def main():
    out = {}
    for nm in ("R1-d7Z-r13", "R2-Z64", "S4", "S1", "R1-d7Z-pool7"):
        cell = load(SPECS[nm])
        raw = np.ascontiguousarray(cell.raw)
        v = raw.view(np.dtype((np.void, raw.shape[1])))
        d = int(np.unique(v).shape[0])
        z = int((~raw.any(axis=1)).sum())
        out[nm] = dict(n=cell.n, k=cell.k, distinct=d, distinct_frac=d / cell.k, all_zero_frac=z / cell.k)
        print(nm, json.dumps(out[nm]), flush=True)
    atomic_json(os.path.join(ROOT, "derisk", "results", "M1", "distinct_shots.json"), out)


if __name__ == "__main__":
    main()
