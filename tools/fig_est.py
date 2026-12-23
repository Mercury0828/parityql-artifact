"""Fig. (paper/figs/est.pdf): H-b (iii) - the decision procedure's estimate for the chosen counting route against the
measured charged time of the same batch, the frozen method at its best block size, unweighted cells (batches answered
from retained counts excluded; same selection as make_numbers.py HbEst*). Source: derisk/results/M2/timed_hav20{a,b,r}.json
(`preds` records). Usage (repo root): python tools/fig_est.py"""
import ast, json, os
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt

rows = {}
for t in ("hav20a", "hav20b", "hav20r"):
    p = f"derisk/results/M2/timed_{t}.json"
    if os.path.exists(p):
        for r in json.load(open(p))["rows"]:
            rows[(r["cell"], r["wl"])] = r
pts = {}
for k, r in rows.items():
    if k[1] == "W3" or not r.get("v20"):
        continue
    blk = r["v20"].split("|")[1]
    sg = ast.literal_eval(r["sigs"][r["v20"]]) if r.get("sigs") else None
    # a batch accepted by the walk test but run as the grouped plain pass (fewer than 1e5 requests) is its own group
    walked = bool(sg and sg[2] and sg[2][0][0] in ("trie", "gtrie"))
    for p in r.get("preds", []):
        if p[0] == "v20" and p[1] == blk and p[2] in ("direct", "trie", "proj", "pairs") and p[3] and p[4] > 0:
            rt = "grp" if p[2] == "trie" and not walked else p[2]
            key = (rt, round(p[3]))  # one point per distinct batch estimate of a cell (its median measured time)
            pts.setdefault(rt, {}).setdefault((k, key), []).append(p[4])
STY = {"direct": ("o", "white", "plain"), "trie": ("s", "black", "prefix walk"), "grp": ("v", "white", "grouped pass"), "proj": ("^", "0.5", "projection"),
       "pairs": ("D", "0.8", "pairs")}
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.6})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(3.33, 1.95), gridspec_kw={"width_ratios": [1.55, 1]})
lo, hi = 1e9, 0
ratios = {}
for rt, (m, fc, lab) in STY.items():
    xs, ys = [], []
    for (k, (_, pred)), ts in pts.get(rt, {}).items():
        ts = sorted(ts)
        xs.append(pred * 1e-6)
        ys.append(ts[len(ts) // 2] * 1e3)
    if xs:
        ax.plot(xs, ys, marker=m, ms=2.6, mfc=fc, mec="black", mew=0.4, ls="none", label=f"{lab} ({len(xs)})")
        lo, hi = min(lo, *xs, *ys), max(hi, *xs, *ys)
        ratios[rt] = [y / x for x, y in zip(xs, ys)]
lo, hi = lo / 1.5, hi * 1.5
ax.plot([lo, hi], [lo, hi], color="black", lw=0.6)
ax.plot([lo, hi], [lo * 2 ** 0.5, hi * 2 ** 0.5], color="black", lw=0.4, ls="--")
ax.plot([lo, hi], [lo / 2 ** 0.5, hi / 2 ** 0.5], color="black", lw=0.4, ls="--")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(lo, hi)
ax.set_ylim(lo, hi)
ax.set_xlabel("estimated time (ms)")
ax.set_ylabel("measured time (ms)")
ax.legend(loc="upper left", frameon=False, handletextpad=0.2, borderaxespad=0.1, fontsize=6)
# right panel: measured / estimated per route (one strip per route, deterministic jitter)
names = [rt for rt in STY if rt in ratios]
for i, rt in enumerate(names):
    m, fc, lab = STY[rt]
    rs = sorted(ratios[rt])
    n = len(rs)
    xj = [i + 0.28 * ((j % 7) / 6 - 0.5) for j in range(n)]
    bx.plot(xj, rs, marker=m, ms=2.4, mfc=fc, mec="black", mew=0.4, ls="none")
    md = rs[n // 2] if n % 2 else (rs[n // 2 - 1] * rs[n // 2]) ** 0.5
    bx.plot([i - 0.25, i + 0.25], [md, md], color="black", lw=1.0)
bx.axhline(1, color="black", lw=0.6)
for f in (2 ** 0.5, 2 ** -0.5):
    bx.axhline(f, color="black", lw=0.4, ls="--")
bx.set_yscale("log")
bx.set_xticks(range(len(names)))
bx.set_xticklabels([{"direct": "plain", "trie": "prefix", "grp": "grouped", "proj": "proj.", "pairs": "pairs"}[r] for r in names],
                   rotation=35, ha="right", rotation_mode="anchor", fontsize=6)
bx.set_xlim(-0.6, len(names) - 0.4)
bx.set_ylabel("measured / estimated")
for a in (ax, bx):
    for s_ in ("top", "right"):
        a.spines[s_].set_visible(False)
fig.tight_layout(pad=0.2, w_pad=0.6)
fig.savefig("paper/figs/est.pdf")
fig.savefig("paper/figs/est.png", dpi=300)
print({k: len(v) for k, v in pts.items()}, {k: round(sorted(v)[len(v) // 2], 3) for k, v in ratios.items()})
