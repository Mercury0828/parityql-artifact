"""D4 / B6: DuckDB answers one level's parity requests exactly (time-boxed feasibility check, derisk/PREREG.md).
Wide layout: one row per 64-shot word, one BIGINT column per detector; each requested mask is one aggregate
sum(bit_count(xor(...))) expression; masks are sent in batches of 512 expressions per SELECT.
Usage: python -m pql.d4_duckdb <cell-spec> [threads]"""
import json
import os
import sys
import time

import duckdb
import numpy as np
import pandas as pd

from pql import engine
from pql.d1 import ROOT, load
from pql.requests import gen


def main(spec, threads=1):
    cell = load(spec)
    reqs = set()
    for s in cell.support:
        reqs.update(gen.subsets(s))
    masks = sorted(reqs, key=lambda y: (len(y), y))
    want = engine.run(cell.cols, cell.k, engine.no_sharing_plan(masks), 1024, 1)[0].astype(np.int64)
    con = duckdb.connect()
    con.execute(f"SET threads={int(threads)}")
    t0 = time.perf_counter()
    df = pd.DataFrame(cell.cols.T.view(np.int64), columns=[f"d{j}" for j in range(cell.n)])
    con.register("dfv", df)
    con.execute("CREATE TABLE words AS SELECT * FROM dfv")
    load_s = time.perf_counter() - t0
    got = []
    t0 = time.perf_counter()
    for s in range(0, len(masks), 512):
        exprs = []
        for y in masks[s:s + 512]:
            e = f"d{y[0]}"
            for d in y[1:]:
                e = f"xor({e}, d{d})"
            exprs.append(f"sum(bit_count({e}))")
        got.extend(con.execute("SELECT " + ", ".join(exprs) + " FROM words").fetchone())
    q_s = time.perf_counter() - t0
    got = np.array([int(v) for v in got], dtype=np.int64)
    out = dict(cell=cell.name, masks=len(masks), exact=bool(np.array_equal(got, want)), load_secs=load_s,
               query_secs=q_s, threads=int(threads), duckdb=duckdb.__version__,
               note="padding shots are zero in the column layout, so no tail mask is needed in SQL")
    json.dump(out, open(os.path.join(ROOT, "derisk", "results", f"D4_duckdb_{cell.name}.json"), "w"), indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main(*sys.argv[1:])
