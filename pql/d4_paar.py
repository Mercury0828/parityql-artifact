"""D4 / B5: Paar's greedy builds a straight-line program for one level's request set (kept columns capped at beta)
and the executor runs it exactly. Usage: python -m pql.d4_paar <cell-spec> [beta]"""
import json
import os
import sys
import time

import numpy as np

from pql import engine
from pql.d1 import ROOT, load
from pql.plan import paar
from pql.requests import gen


def main(spec, beta=1024):
    beta = int(beta)
    cell = load(spec)
    reqs = set()
    for s in cell.support:
        reqs.update(gen.subsets(s))
    masks = sorted(reqs, key=lambda y: (len(y), y))
    want, _, t_b2 = engine.run(cell.cols, cell.k, engine.no_sharing_plan(masks), 1024, 1, kernel=1)
    t0 = time.perf_counter()
    pl = paar.build_plan(masks, beta)
    plan_s = time.perf_counter() - t0
    engine.validate(pl)
    got, _, t_ex = engine.run(cell.cols, cell.k, pl, 1024, 1, kernel=1)
    ni = pl.meta["n_inter"]
    out = dict(cell=cell.name, masks=len(masks), beta=beta, intermediates=ni, plan_secs=plan_s,
               exact=bool(np.array_equal(got[ni:], want)), exec_secs_untimed=t_ex, b2_secs_untimed=t_b2)
    json.dump(out, open(os.path.join(ROOT, "derisk", "results", f"D4_paar_{cell.name}.json"), "w"), indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main(*sys.argv[1:])
