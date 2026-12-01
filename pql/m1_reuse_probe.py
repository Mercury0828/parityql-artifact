"""Exploratory (untimed, single thread, nice 10): v4 with and without kept parents (reuse 1 / 0) against B2 at its best
order on the M1-A1 items, plus the route mix. Usage: python -m pql.m1_reuse_probe <cell:W>..."""
import json, os, sys
from pql import andexec, backends
from pql.d1 import ROOT, load, atomic_json
from pql.m1_explore import SPECS
from pql.m1_proj_probe import record
from pql.m1_timed import replay

MiB = 1 << 20


def main(items):
    path = os.path.join(ROOT, "derisk", "results", "M1", "reuse_probe_t1.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    andexec.set_popcount(1)
    cells = {}
    for it in items:
        cname, wl = it.split(":")
        if cname not in cells:
            cells[cname] = load(SPECS[cname])
            if cname in ("S1", "S4"):
                cells[cname].name = {"S1": "S1_p0.001", "S4": "S4_p0.001"}[cname]
        cell = cells[cname]
        calls = record(cell, wl)
        r = {}
        for bw in (256, 1024):
            for o in ("lex", "loc"):
                s = backends.B2Session(cell, 1, bw, order=o)
                replay(calls, s)
                r[f"B2_{o}_{bw}"] = s.count_secs  # registered: kernel only
            for reuse in (1, 0):
                s = backends.PQLSession(cell, 1, bw, 8 * MiB, route="v4", reuse=reuse)
                t, _ = replay(calls, s)
                r[f"v4r{reuse}_{bw}"] = t
                r[f"v4r{reuse}_{bw}_routes"] = [c[0] for c in s.calls]
        b2 = min(v for k, v in r.items() if k.startswith("B2_"))
        g = {a: b2 / min(v for k, v in r.items() if k.startswith(a + "_") and isinstance(v, float))
             for a in ("v4r1", "v4r0")}
        r.update(b2_best=b2, **{f"gain_{a}": v for a, v in g.items()})
        out[it] = r
        print(it, "B2 %.4f  v4 reuse1 x%.2f  reuse0 x%.2f" % (b2, g["v4r1"], g["v4r0"]), r["v4r1_256_routes"], flush=True)
        atomic_json(path, out)


if __name__ == "__main__":
    main(sys.argv[1:])
