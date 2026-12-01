"""EXPLORATORY (not a frozen D1 number): quick single-thread look at B2 vs greedy plans on one cell's W1 requests,
to size the D1 timing batch. Usage: python -m pql.explore_proto <cell-spec> [block_words] [reps]"""
import sys
import time

import numpy as np

from pql import engine
from pql.d1 import load
from pql.plan import greedy
from pql.requests import gen


def main(spec, bw=1024, reps=3, kern=0):
    bw, reps, kern = int(bw), int(reps), int(kern)
    cell = load(spec)
    reqs = set()
    for s in cell.support:
        reqs.update(gen.subsets(s))
    masks = sorted(reqs, key=lambda y: (len(y), y))
    plans = {"B2-lex": engine.no_sharing_plan(masks),
             "B2-loc": engine.no_sharing_plan(masks, greedy.locality_order(masks)),
             "B2-hyp": engine.no_sharing_plan(masks, greedy.hyperedge_order(cell.support, masks))}
    ch = greedy.children_index(masks)
    for tag, beta in (("mid", 1024), ("inf", 10 ** 9)):
        t0 = time.perf_counter()
        pl = greedy.build_plan(masks, greedy.greedy(masks, beta, ch))
        plans[f"PQL-{tag}"] = pl
        import copy
        pl2 = copy.copy(pl)
        pl2.order = greedy.hyperedge_order(cell.support, masks)
        engine.validate(pl2)
        plans[f"PQLh-{tag}"] = pl2
        print(f"plan {tag}: {time.perf_counter() - t0:.2f}s kept={pl.n_slots}", flush=True)
    ref = None
    for name, pl in plans.items():
        ts = []
        for _ in range(reps + 1):
            c, _, s = engine.run(cell.cols, cell.k, pl, bw, 1, kernel=kern)
            ts.append(s)
        if ref is None:
            ref = c
        assert np.array_equal(c, ref)
        print(f"{name:8s} median {np.median(ts[1:]):.3f}s  all {[round(x, 3) for x in ts]}  modeled "
              f"{greedy.modeled_work(pl)}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
