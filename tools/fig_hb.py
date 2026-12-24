"""Fig. (paper/figs/hb.pdf): H-b (i) - time of each single fixed route, of B2 and of B2 with the scalar-reuse layer,
relative to the frozen method (T_x / T_v20, log scale), one marker per cell, marker shape = workload. Source:
derisk/results/M2/hb_hb20.json (1 warm-up + 3 repetitions per arm, median; registered H-b schedule).
Usage (repo root): python tools/fig_hb.py"""
import json, os
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt

rows = json.load(open("derisk/results/M2/hb_hb20.json"))["rows"]
ARMS = [("direct", "plain"), ("pairs", "pairs"), ("trie", "prefix\nwalk"), ("proj", "proj."),
        ("and_keep", "AND\nkeep"), ("and_nokeep", "AND\nno\nkeep"), ("best", "best\nfixed"), ("B2", "B2"),
        ("B2sc", "B2 +\nreuse")]
MK = {"W1": ("o", "white"), "W2": ("s", "black"), "W4": ("^", "0.55")}
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.6})
fig, ax = plt.subplots(figsize=(3.33, 1.8))
for i, (a, _) in enumerate(ARMS):
    for wl, (m, fc) in MK.items():
        ys = []
        for r in rows:
            if r["wl"] != wl or not r.get("median", {}).get("v20"):
                continue
            md = r["median"]
            t = md.get(r["best_fixed"]) if a == "best" else md.get(a)
            if t:
                ys.append(t / md["v20"])
        off = {"W1": -0.22, "W2": 0.0, "W4": 0.22}[wl]
        ax.plot([i + off] * len(ys), ys, marker=m, ms=2.4, mfc=fc, mec="black", mew=0.4, ls="none", alpha=0.85,
                label=f"{wl}" if i == 0 else None)
ax.axhline(1.0, color="black", lw=0.6)
ax.axhline(1.10, color="black", lw=0.5, ls="--")
ax.set_yscale("log")
ax.set_yticks([1, 2, 5, 10, 20, 50])
ax.set_yticklabels(["1", "2", "5", "10", "20", "50"])
ax.minorticks_off()
ax.set_ylabel("time relative to ParityQL")
ax.set_xticks(range(len(ARMS)))
ax.set_xticklabels([l for _, l in ARMS])
ax.tick_params(axis="x", length=0, labelsize=7)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="upper right", frameon=False, handletextpad=0.2, borderaxespad=0.1, ncol=3, columnspacing=0.8)
fig.tight_layout(pad=0.2)
os.makedirs("paper/figs", exist_ok=True)
fig.savefig("paper/figs/hb.pdf")
fig.savefig("paper/figs/hb.png", dpi=300)
print(len(rows), "rows")
