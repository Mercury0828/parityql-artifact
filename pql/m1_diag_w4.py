"""M1-A1 diagnosis (untimed, single thread, nice 10): where PQL's W4 / W2 session time goes, per call, against B2 at
both blocks. Usage: python -m pql.m1_diag_w4 <threads> <cell:W>..."""
import json, os, sys
import numpy as np
from pql import backends
from pql.d1 import ROOT, load, atomic_json
from pql.m1_explore import SPECS
from pql.m1_timed import Recorder, replay
from pql.requests import gen

MiB = 1 << 20
BLOCKS = [int(b) for b in os.environ.get("PQL_BLOCKS", "256,1024").split(",")]


def main(th, items):
    out = {}
    for it in items:
        cname, wl = it.split(":")
        cell = load(SPECS[cname])
        rec = Recorder(backends.B2Session(cell, th, 256))
        if wl == "W4":
            gen.w4(cell.n, cell.k, rec.counter, rec.moments, cell=cname)
        elif wl == "W2":
            gen.w2(cell.n, cell.k, rec.counter, rec.moments, rec.pair_moments, cell=cname)
        else:  # W1: one counter call with the W1 mask set
            from pql.timed import w1_masks
            rec.counter(w1_masks(cell))
        r = dict(n=cell.n, k=cell.k, words=int(cell.cols.shape[1]),
                 calls=[(op, len(m) if m is not None else 0, int(max((len(y) for y in m), default=0)) if m else 0)
                        for op, m, _ in rec.calls])
        fac = {}
        for bw in BLOCKS:
            fac[f"B2_{bw}"] = (lambda bw=bw: backends.B2Session(cell, th, bw))
            fac[f"PQL_{bw}"] = (lambda bw=bw: backends.PQLSession(cell, th, bw, 8 * MiB))
        for nm, f in fac.items():
            best = None
            for _ in range(2):
                s = f()
                replay(rec.calls, s)
                if best is None or s.total_secs < best.total_secs:
                    best = s
            r[nm] = dict(total=best.total_secs, count=best.count_secs, plan=best.plan_secs,
                         gated=getattr(best, "gated", None), calls=[list(c) for c in best.calls])
            print(cname, wl, nm, "total %.3f count %.3f plan %.3f gated %s" % (best.total_secs, best.count_secs,
                  best.plan_secs, getattr(best, "gated", None)), flush=True)
        out[it] = r
        print(json.dumps(r["calls"]), flush=True)
    atomic_json(os.path.join(ROOT, "derisk", "results", "M1", f"diag_w4_t{th}" + os.environ.get("PQL_DIAG_TAG", "") + ".json"), out)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2:])
