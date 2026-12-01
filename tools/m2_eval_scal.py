"""Exploratory thread scaling (prereg/M2.md "Scaling note"; not a hypothesis, decides nothing). Reads timed_scal_t{1,2,4}
and the 8-thread fixed-76 rows (timed_hav20a/b, plus any registered VOID re-run that replaced a stage) and prints,
per cell and thread count, the v20 speed-up over B2 (gain_v20, B2's best configuration at that thread count) and the
v20 and B2 best times relative to their own 1-thread times. Usage (repo root): python tools/m2_eval_scal.py"""
import json, os

M2 = "derisk/results/M2"
CELLS = [("R2-Z64", "W1"), ("S1", "W1"), ("S1", "W2"), ("S4", "W4"), ("S2", "W3"), ("S3", "W1")]


def load(tag):
    p = f"{M2}/timed_{tag}.json"
    if not os.path.exists(p):
        return {}
    return {(r["cell"], r["wl"]): r for r in json.load(open(p))["rows"]}


T = {th: load(f"scal_t{th}") for th in (1, 2, 4)}
T[8] = {}
for tag in ("hav20a", "hav20b"):
    T[8].update(load(tag))


def best(r, arm):
    return min(v for k, v in r["median"].items() if k.split("|")[0] == arm)


print("cell  wl  | gain_v20 at 1/2/4/8 threads | v20 speed-up vs own 1-thread | B2 speed-up vs own 1-thread")
for c in CELLS:
    g, sv, sb = [], [], []
    base = T[1].get(c)
    for th in (1, 2, 4, 8):
        r = T[th].get(c)
        if r is None:
            g.append("  -  "); sv.append("  -  "); sb.append("  -  ")
            continue
        g.append(f"{r['gain_v20']:5.2f}")
        sv.append(f"{best(base, 'v20') / best(r, 'v20'):5.2f}" if base else "  -  ")
        sb.append(f"{best(base, 'B2') / best(r, 'B2'):5.2f}" if base else "  -  ")
    print(f"{c[0]:6s} {c[1]} | {' '.join(g)} | {' '.join(sv)} | {' '.join(sb)}")
print("missing (not run / crashed):", [(th, c) for th in (1, 2, 4) for c in CELLS if c not in T[th]])
