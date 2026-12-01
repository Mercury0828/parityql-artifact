"""Comparator B5 (prereg/M2.md "Paar comparison note"): Paar's greedy XOR factorisation (pql/plan/paar.py, the Python
planner of Phase-0 D4) on single W1 batches, planning and execution timed separately, against B2 on the same batch.
Per cell: the W1 request set (one batch); B2 = no-sharing plan in locality order, block 1024, kernel 1 (the D4
setting); Paar = build_plan(masks, beta) (kept intermediates <= beta), executed by the same native executor. Each
execution: 1 warm-up + 5 timed runs, median; exactness: Paar's counts equal B2's counts. Planning is single-threaded
Python and is cut off after PLAN_LIMIT seconds (reported as not finished). Memory: kept intermediates x W x 8 bytes,
and the process peak RSS after planning.
Usage (timed numbers only under a machine-wide lock): python -m pql.m2_paar <tag> <threads> <beta> <m2 cell>..."""
import json, os, resource, signal, sys, time

import numpy as np

from pql import engine, m2_cells
from pql.d1 import ROOT, load
from pql.plan import greedy, paar
from pql.timed import w1_masks

PLAN_LIMIT = int(os.environ.get("PAAR_PLAN_LIMIT", "900"))


class Timeout(Exception):
    pass


def _alarm(*_):
    raise Timeout()


def med_runs(cols, k, plan, threads):
    ts, got = [], None
    for i in range(6):
        got, _, t = engine.run(cols, k, plan, 1024, threads, kernel=1)
        if i:
            ts.append(t)
    return float(np.median(ts)), ts, got


def main(tag, threads, beta, *names):
    threads, beta = int(threads), int(beta)
    out = {"tag": tag, "threads": threads, "beta": beta, "plan_limit_s": PLAN_LIMIT, "rows": []}
    path = os.path.join(ROOT, "derisk", "results", "M2", f"paar_{tag}.json")
    assert not os.path.exists(path), path
    for name in names:
        cell = load(m2_cells.SPECS[name])
        masks = w1_masks(cell)
        w = cell.cols.shape[1]
        b2_med, b2_ts, want = med_runs(cell.cols, cell.k, engine.no_sharing_plan(masks, greedy.locality_order(masks)),
                                       threads)
        row = dict(cell=name, wl="W1", masks=len(masks), words=w, b2_median_s=b2_med, b2_times=b2_ts)
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(PLAN_LIMIT)
        t0 = time.perf_counter()
        try:
            pl = paar.build_plan(masks, beta)
            signal.alarm(0)
            row["plan_s"] = time.perf_counter() - t0
        except Timeout:
            row["plan_s"] = None
            row["plan_not_finished_after_s"] = time.perf_counter() - t0
            row["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            out["rows"].append(row)
            print(json.dumps(row), flush=True)
            continue
        row["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        engine.validate(pl)
        ni = pl.meta["n_inter"]
        ex_med, ex_ts, got = med_runs(cell.cols, cell.k, pl, threads)
        row.update(intermediates=ni, kept_mib=ni * w * 8 / 2 ** 20, exec_median_s=ex_med, exec_times=ex_ts,
                   exact=bool(np.array_equal(got[ni:], want)))
        assert row["exact"], name
        out["rows"].append(row)
        print(json.dumps(row), flush=True)
    json.dump(out, open(path, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
