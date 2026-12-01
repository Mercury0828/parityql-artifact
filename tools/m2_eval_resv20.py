"""M2 reserve view (prereg/M2.md "Reserve schedule note"): v20 under F12 on the in-scope reserve cells + the
supplementary cell (timed_resv20, VOID stages replaced by timed_resv20r if present). H-a1 geomean >= 1.5, H-a2 geomean
over the high-order cells (classification committed before timing, classify_resv.json) >= 2.0, H-a3 every gain
>= 1 / 1.05. Items not timed are reported as not run. Usage (repo root): python tools/m2_eval_resv20.py"""
import json, math, os

M2 = "derisk/results/M2"
L = lambda t: {(r["cell"], r["wl"]): r for r in json.load(open(f"{M2}/timed_{t}.json"))["rows"]} \
    if os.path.exists(f"{M2}/timed_{t}.json") else {}
rows = {**L("resv20"), **L("resv20r")}
cls = json.load(open(f"{M2}/classify_resv.json"))["rows"]
IN = {(c["name"], c["workload"]) for c in cls if c["status"] == "in_scope"}
HO = {(c["name"], c["workload"]) for c in cls if c["status"] == "in_scope" and c.get("high_order")}
g = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float("nan")
gain = {k: rows[k]["gain_v20"] for k in IN if k in rows}
miss = sorted(IN - set(gain))
print(f"in scope {len(IN)}, high-order {len(HO)}, timed {len(gain)}, not run {miss}")
for k in sorted(gain):
    r = rows[k]
    print(f"  {k[0]:7s} {k[1]} v20 {gain[k]:.3f} [{r['ci_v20'][0]:.3f}, {r['ci_v20'][1]:.3f}]"
          f"{'  high-order' if k in HO else ''}  {r['v20']} vs {r['b2']}")
if gain:
    ho = [gain[k] for k in gain if k in HO]
    mn = min(gain, key=gain.get)
    a1, a2 = g(list(gain.values())), g(ho)
    print(f"reserve view: H-a1 {a1:.3f} ({'met' if a1 >= 1.5 else 'NOT met'})  H-a2 n={len(ho)} {a2:.3f} "
          f"({'met' if ho and a2 >= 2.0 else 'NOT met' if ho else 'no high-order cell'})  H-a3 min {mn[0]} {mn[1]} "
          f"{gain[mn]:.3f} ({'met' if gain[mn] >= 1 / 1.05 else 'NOT met'})")
