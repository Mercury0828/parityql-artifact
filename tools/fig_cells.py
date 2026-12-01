"""Fig. 3 (paper/figs/cells.pdf): per-cell speed-up of the frozen method over B2 with 95 % bootstrap intervals, grouped
by workload; filled markers = originally sealed cohort. Source: derisk/results/M2/timed_hav20{a,b,r}.json (later tags
replace earlier rows). Usage (repo root): python tools/fig_cells.py"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt
sys.path.insert(0, '.')
from pql.m2_cells import SEALED

rows = {}
for t in ("hav20a", "hav20b", "hav20r"):
    p = f"derisk/results/M2/timed_{t}.json"
    if os.path.exists(p):
        for r in json.load(open(p))["rows"]:
            rows[(r["cell"], r["wl"])] = r
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.6})
fig, ax = plt.subplots(figsize=(3.33, 1.9))
x = 0
ticks = []
for wl in ("W1", "W2", "W3", "W4"):
    ks = sorted([k for k in rows if k[1] == wl], key=lambda k: rows[k]["gain_v20"])
    x0 = x
    for k in ks:
        r = rows[k]
        g, (lo, hi) = r["gain_v20"], r["ci_v20"]
        sealed = k[0] in SEALED
        ax.plot([x, x], [lo, hi], color="0.55", lw=0.6, zorder=1)
        ax.plot(x, g, marker="o", ms=2.6, mfc="black" if sealed else "white", mec="black", mew=0.6, zorder=2,
                linestyle="none")
        x += 1
    ticks.append(((x0 + x - 1) / 2, f"{wl}\n({len(ks)})"))
    x += 2
ax.axhline(1 / 1.05, color="black", lw=0.6, ls="--")
ax.axhline(1.0, color="0.7", lw=0.5)
ax.set_yscale("log")
ax.set_yticks([1, 2, 4, 8])
ax.set_yticklabels(["1", "2", "4", "8"])
ax.set_ylabel("speed-up over B2")
ax.set_xticks([t for t, _ in ticks])
ax.set_xticklabels([l for _, l in ticks])
ax.tick_params(axis="x", length=0)
ax.set_xlim(-1.5, x - 1.5)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout(pad=0.2)
os.makedirs("paper/figs", exist_ok=True)
fig.savefig("paper/figs/cells.pdf")
fig.savefig("paper/figs/cells.png", dpi=300)
print(len(rows), "cells")
