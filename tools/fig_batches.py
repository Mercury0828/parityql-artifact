"""Artifact figure (paper/figs/batches.pdf, cited in Section 2.4): every batch of every benchmark cell as (requests in the batch, mean request
weight), one panel per workload; parity batches filled, AND batches open. Source: derisk/results/M2/classify_m2.json
(per-call request counts and column reads per word, from the recorded native request streams).
Usage: python tools/fig_batches.py"""
import json
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt

rows = json.load(open("derisk/results/M2/classify_m2.json"))["rows"]
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.6})
fig, axs = plt.subplots(2, 2, figsize=(3.33, 2.3), sharex=True, sharey=True)
WL = ["W1", "W2", "W3", "W4"]
for ax, wl in zip(axs.flat, WL):
    for op, face, lab, mk, ms in (("m", "white", "AND", "s", 3.6), ("c", "black", "parity", "o", 2.0)):
        xs, ys = [], []
        for r in rows:
            if r["workload"] != wl:
                continue
            for o, n, reads in r["calls"]:
                if n > 0 and (o == "c") == (op == "c"):
                    xs.append(n); ys.append(reads / n)
        if xs:
            ax.plot(xs, ys, marker=mk, ms=ms, mew=0.5, mec="black", mfc=face, linestyle="none", label=lab)
    ax.set_xscale("log")
    ax.set_xlim(0.6, 3e8)
    ax.set_ylim(0.8, 4.3)
    ax.set_xticks([1e0, 1e2, 1e4, 1e6, 1e8])
    ax.text(0.03, 0.93, wl, transform=ax.transAxes, va="top", ha="left", fontsize=7, fontweight="bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axs[0, 1].legend(fontsize=6, frameon=False, loc="lower right", handletextpad=0.2, borderaxespad=0.1)
fig.supxlabel("requests in the batch", fontsize=7, y=0.02)
fig.supylabel("mean weight", fontsize=7, x=0.02)
fig.tight_layout(pad=0.3, h_pad=0.4, w_pad=0.4)
fig.savefig("paper/figs/batches.pdf")
fig.savefig("paper/figs/batches.png", dpi=300)
print(sum(len(r["calls"]) for r in rows), "batches")
