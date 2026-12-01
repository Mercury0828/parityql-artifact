"""Exploratory (untimed, single thread) W4p replay on d5 two-round cells: B2 / PQL / conversion-only / trie route at blocks
64 / 256 / 1024, best of 2 runs each. Needs PQL_KMAXW=16. Usage: python -m pql.m1_w4p_explore <threads> <cell>...
cells: d5slice (d5_at_q6_9 X r13, rounds 5-6), d5pool5 (pooled d5_at_q6_9 X 2-round frames, first 5 instances)."""
import json, os, sys, time
import numpy as np
from pql import andexec, backends, cells
from pql.d1 import ROOT, atomic_json
from pql.m1_tableV import slice_cell
from pql.m1_timed import Recorder, replay
from pql.requests import gen

MiB = 1 << 20
assert andexec.MAXW == 16


def make(nm):
    if nm == "d5slice":
        c = slice_cell(os.path.join(cells.R1, "d5_at_q6_9", "X", "r13"), {5, 6})
    elif nm == "d5pool5":
        c = cells.pooled(5, "X", 2, patch="q6_9", max_instances=5)
    else:
        raise ValueError(nm)
    c.name = nm
    return c


def main(th, names, arms=None, tag=""):
    andexec.set_popcount(int(os.environ.get("W4P_HS", "0")))  # applies to every arm alike
    out = {}
    for nm in names:
        cell = make(nm)
        rec = Recorder(backends.B2Session(cell, th, 256))
        t0 = time.perf_counter()
        log, ev, cache = gen.w4p(cell.n, cell.k, rec.counter, max_weight=16, cell=nm)
        r = dict(n=cell.n, k=cell.k, requests=len(cache.c), calls=[(len(m), max(len(y) for y in m)) for _, m, _ in rec.calls],
                 record_secs=time.perf_counter() - t0, events=len(ev))
        print(nm, json.dumps(r), flush=True)
        for bw in (64, 256, 1024):
            for arm, f in (("B2", lambda: backends.B2Session(cell, th, bw)),
                           ("PQL", lambda: backends.PQLSession(cell, th, bw, 8 * MiB)),
                           ("conv", lambda: backends.PQLSession(cell, th, bw, 8 * MiB, reuse=0)),
                           ("trie", lambda: backends.PQLSession(cell, th, bw, 8 * MiB, route="trie")),
                           ("auto", lambda: backends.PQLSession(cell, th, bw, 8 * MiB, route="auto")),
                           ("proj", lambda: backends.PQLSession(cell, th, bw, 8 * MiB, route="proj"))):
                if arms and arm not in arms:
                    continue
                best = None
                for _ in range(2):
                    s = f()
                    replay(rec.calls, s)
                    best = s if best is None or s.total_secs < best.total_secs else best
                r[f"{arm}_{bw}"] = dict(total=best.total_secs, count=best.count_secs, plan=best.plan_secs,
                                        gated=getattr(best, "gated", None))
                if arm in ("trie", "auto"):  # machine-independent work: column XORs (trie) vs column reads (B2) per block
                    tc = [c for c in best.calls if c[0] == "trie"]
                    r[f"{arm}_{bw}"].update(xors=sum(c[5] for c in tc), reads=sum(c[6] for c in tc),
                                            loads=sum(c[7] for c in tc),
                                            per_call=[(c[2], c[5], c[6], c[7]) for c in tc])
                print("  %s_%d total %.3f count %.3f plan %.3f gated %s" % (arm, bw, best.total_secs, best.count_secs,
                      best.plan_secs, getattr(best, "gated", None)), flush=True)
        out[nm] = r
        atomic_json(os.path.join(ROOT, "derisk", "results", "M1", f"w4p_explore_t{th}{tag}.json"), out)


if __name__ == "__main__":
    a = os.environ.get("W4P_ARMS")
    main(int(sys.argv[1]), sys.argv[2:], arms=a.split(",") if a else None, tag=os.environ.get("W4P_TAG", ""))
