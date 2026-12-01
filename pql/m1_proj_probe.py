"""Exploratory (untimed, single thread, nice 10): the projected route on the M1-A1 items vs B2 at its best request order
and the AND route (M1-A5 PQL). W1 is replayed as one counter call; W2 / W4 replay the recorded native sequence (Gram
pair moments excluded, as in M1-A5). Usage: python -m pql.m1_proj_probe <cell:W>..."""
import json, os, sys, time
from pql import andexec, backends
from pql.d1 import ROOT, load, atomic_json
from pql.m1_explore import SPECS
from pql.m1_timed import Recorder, replay
from pql.requests import gen
from pql.timed import w1_masks

MiB = 1 << 20


def record(cell, wl):
    rec = Recorder(backends.B2Session(cell, 1, 256))
    if wl == "W1":
        rec.counter(w1_masks(cell))
    elif wl == "W4":
        gen.w4(cell.n, cell.k, rec.counter, rec.moments, cell=cell.name)
    else:
        gen.w2(cell.n, cell.k, rec.counter, rec.moments, rec.pair_moments, cell=cell.name)
    return rec.calls


def main(items):
    path = os.path.join(ROOT, "derisk", "results", "M1", os.environ.get("PROBE_OUT", "proj_probe_t1.json"))
    out = json.load(open(path)) if os.path.exists(path) else {}
    cells = {}
    andexec.set_popcount(int(os.environ.get("PQL_HS", "1")))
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
            for o in ("lex", "loc", "walk"):
                r[f"B2_{o}_{bw}"] = replay(calls, backends.B2Session(cell, 1, bw, order=o))[0]
            r[f"AND_{bw}"] = replay(calls, backends.PQLSession(cell, 1, bw, 8 * MiB))[0]
            s4 = backends.PQLSession(cell, 1, bw, 8 * MiB, route="v4")
            r[f"v4_{bw}"] = replay(calls, s4)[0]
            r[f"v4_{bw}_routes"] = [c[0] for c in s4.calls]
            sa = backends.PQLSession(cell, 1, bw, 8 * MiB, route="pauto")
            r[f"pauto_{bw}"] = replay(calls, sa)[0]
            r[f"pauto_{bw}_routes"] = [c[0] for c in sa.calls]
            s = backends.PQLSession(cell, 1, bw, 8 * MiB, route="proj")
            r[f"proj_{bw}"] = replay(calls, s)[0]
            r[f"proj_{bw}_plan"] = s.plan_secs
            r[f"proj_{bw}_groups"] = [(c[5]["proj_groups"], c[5]["direct_groups"], c[5]["aux"]) for c in s.calls]
        b2 = min(v for k, v in r.items() if k.startswith("B2_"))
        best = {a: min(v for k, v in r.items() if k.startswith(a + "_") and isinstance(v, float) and "plan" not in k)
                for a in ("AND", "proj", "pauto", "v4")}
        r.update(b2_best=b2, gain_and=b2 / best["AND"], gain_proj=b2 / best["proj"], gain_pauto=b2 / best["pauto"],
                 gain_v4=b2 / best["v4"])
        out[it] = r
        print(it, "B2 %.4f AND x%.2f proj x%.2f pauto x%.2f v4 x%.2f" % (b2, r["gain_and"], r["gain_proj"],
              r["gain_pauto"], r["gain_v4"]), flush=True)
        atomic_json(path, out)


if __name__ == "__main__":
    main(sys.argv[1:])
