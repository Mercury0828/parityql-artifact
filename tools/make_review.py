"""Numbers for the revision after the external review (single source: committed result files). Writes
paper/reviewnumbers.tex (macros) and paper/tables/paar.tex. Reads derisk/results/M2/timed_hav20{a,b}.json (fixed-76 v20
rows: W2 first step gram_median_s, per-call route records `preds`), classify_m2.json (per-call request counts),
hd_hd20*.json (H-d rows) and paar_paar1{,b}.json (Paar comparison, prereg/M2.md "Paar comparison note").
Usage (repo root): python tools/make_review.py"""
import json, math, os
from collections import Counter, defaultdict

M2 = "derisk/results/M2"
NAMES = {"R1-d7Z-r13": r"R1 d7 $Z$ r13", "S1": "S1", "S3": "S3"}


def g(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def fx(v):  # ratio, as tools/make_hd.py
    if v >= 1000:
        return f"{float(f'{v:.2g}'):,.0f}".replace(",", "{,}")
    if v >= 10:
        return f"{v:.0f}"
    return f"{v:.2f}"


def fdn(v, d=2):  # round down (lower bounds)
    return f"{math.floor(v * 10 ** d) / 10 ** d:.{d}f}"


def fup(v, d=2):  # round up (upper bounds)
    return f"{math.ceil(v * 10 ** d) / 10 ** d:.{d}f}"


def fs(v):  # seconds, three significant digits
    if v >= 100:
        return f"{v:,.0f}".replace(",", "{,}")
    return f"{v:#.3g}"


rows = {}
for t in ("hav20a", "hav20b"):
    for r in json.load(open(f"{M2}/timed_{t}.json"))["rows"]:
        rows[(r["cell"], r["wl"])] = r
M = {}

# 1. W2 with its shared first step (all pair AND counts by the blocked Gram product; one call per run, timed as the
#    median of three; not in the replay). Counting-only gain = the registered gain_v20 (B2's best median / v20's best).
w2 = []
for (c, wl), r in sorted(rows.items()):
    if wl != "W2":
        continue
    b2, pq, gr = r["median"][r["b2"]], r["median"][r["v20"]], r["gram_median_s"]
    assert abs(b2 / pq - r["gain_v20"]) / r["gain_v20"] < 0.02, (c, b2 / pq, r["gain_v20"])
    w2.append(dict(cell=c, gram=gr, b2=b2, pql=pq, count=r["gain_v20"], full=(gr + b2) / (gr + pq),
                   share=gr / (gr + b2)))
for x in w2:
    print(f"W2 {x['cell']:14s} gram {x['gram']:9.3f} s  B2 {x['b2']:9.4f} s  PQL {x['pql']:9.4f} s  "
          f"count {x['count']:5.2f}  full {x['full']:5.2f}  gram share of B2 full {100 * x['share']:5.1f}%")
mn = min(w2, key=lambda x: x["full"])
M["WtwoN"] = str(len(w2))
M["WtwoCountGeo"] = f"{g([x['count'] for x in w2]):.2f}"
M["WtwoFullGeo"] = f"{g([x['full'] for x in w2]):.2f}"
M["WtwoFullMin"] = f'{mn["full"]:.2f}'  # ranges of measured values: nearest rounding
M["WtwoFullMax"] = f'{max(x["full"] for x in w2):.2f}'
M["WtwoFullMinCell"] = mn["cell"]
M["WtwoGramShareMin"] = f"{100 * min(x['share'] for x in w2):.1f}"
M["WtwoGramShareMax"] = f"{100 * max(x['share'] for x in w2):.1f}"
M["WtwoGramMaxCell"] = max(w2, key=lambda x: x["gram"])["cell"]

# 1a. W3: the weighted route with kept parent slices (PQL|b*) vs without (conv|b*, conversion only), the arms timed in
#     the same interleaved H-a block as v20 (pql/m1_timed.py; H-b (i) W3 handling, pql/m2_hb.py docstring).
w3 = [r for (c, wl), r in rows.items() if wl == "W3"]
kr = [r["gain"] / r["gain_conv"] for r in w3]
M["WthreeN"] = str(len(w3))
M["WthreeKeepGeo"] = f"{g([r['gain'] for r in w3]):.2f}"
M["WthreeNoKeepGeo"] = f"{g([r['gain_conv'] for r in w3]):.2f}"
M["WthreeKeepRatio"] = f"{g(kr):.2f}"
M["WthreeKeepMin"] = f"{min(kr):.2f}"
M["WthreeKeepMax"] = f"{max(kr):.2f}"

# 1b. W2's first step as ONE AND batch in each counting layer (pql/m2_w2first.py; prereg/M2.md "W2 first-step note"
#     and amendment): first_B2 / first_v20 = best medians; full-flow gain = (first_B2 + replay_B2) /
#     (first_v20 + replay_v20), the replay terms from the fixed-76 rows above (sessions measured separately).
fr = {}
for t in ("w2f1", "w2f1b"):
    p = f"{M2}/w2first_{t}.json"
    if os.path.exists(p):
        for r in json.load(open(p))["rows"]:
            fr[r["cell"]] = r
lay = []
for x in w2:
    r = fr.get(x["cell"])
    if r is None:
        continue
    f2, fp = r["median"][r["b2"]], r["median"][r["pql"]]
    lay.append(dict(cell=x["cell"], gram=x["gram"], f2=f2, fp=fp, first=f2 / fp,
                    full=(f2 + x["b2"]) / (fp + x["pql"]), cut=x["gram"] / f2))
for y in lay:
    print(f"W2-layer {y['cell']:14s} gram {y['gram']:9.3f} s  first B2 {y['f2']:9.4f} s  first v20 {y['fp']:9.4f} s  "
          f"first gain {y['first']:5.2f}  full {y['full']:5.2f}  gram/first_B2 {y['cut']:7.1f}")
M["WtwoLayerN"] = str(len(lay))
if lay:
    M["WtwoLayerGeo"] = f"{g([y['full'] for y in lay]):.2f}"
    M["WtwoLayerMin"] = f'{min(y["full"] for y in lay):.2f}'
    M["WtwoLayerMax"] = f'{max(y["full"] for y in lay):.2f}'
    M["WtwoFirstMin"] = f'{min(y["first"] for y in lay):.2f}'
    M["WtwoFirstMax"] = f'{max(y["first"] for y in lay):.2f}'
    M["WtwoGramOverBtwoMin"] = fx(min(y["cut"] for y in lay))
    M["WtwoGramOverBtwoMax"] = fx(max(y["cut"] for y in lay))
    if len(lay) < len(w2):
        M["WtwoLayerMissing"] = ", ".join(sorted(set(x["cell"] for x in w2) - set(y["cell"] for y in lay)))

# 2. How W2 / W4 calls of v20 are answered (selected series, warm-up included, every replay has the same decisions
#    up to timing-dependent gates). Labels: store_hit (retained AND answers), mom_from_parity (AND counts reconstructed
#    from retained parity counts), *+store_part (part from the store), the rest = counting routes.
cls = {}
CN = {"R1-d5_at_q6_5-Z-r13": "R1-d5Z-r13", "R1-d7_at_q6_7-X-r13": "R1-d7X-r13", "R1-d7_at_q6_7-Z-r13": "R1-d7Z-r13",
      "S1_p0.002": "S1-p002", "S2_d15": "S2", "S2_d15_K1e7": "S2-K1e7", "S3_d21": "S3", "S1_p0.001": "S1",
      "S4_p0.001": "S4"}
for c in json.load(open(f"{M2}/classify_m2.json"))["rows"]:
    cls[(CN.get(c["cell"], c["cell"]), c["workload"])] = c
cov = defaultdict(lambda: dict(calls=Counter(), reqs=Counter(), secs=Counter(), cells=0, matched=0))
for (c, wl), r in sorted(rows.items()):
    if wl not in ("W2", "W4"):
        continue
    arm, blk = r["v20"].split("|")
    ps = [p for p in r["preds"] if p[0] == arm and p[1] == blk]
    calls = [x for x in cls[(c, wl)]["calls"] if x[0] != "g"]
    nrun = len(ps) / len(calls) if calls else 0
    d = cov[wl]
    d["cells"] += 1
    if calls and len(ps) % len(calls) == 0:  # aligned: preds are whole replays in call order
        d["matched"] += 1
        for i, p in enumerate(ps):
            lab = "retained" if p[2] == "store_hit" else "reconstructed" if p[2] == "mom_from_parity" else "counted"
            d["calls"][lab] += 1
            d["reqs"][lab] += calls[i % len(calls)][1]
            d["secs"][lab] += p[4]
    else:
        print(f"  {c} {wl}: preds {len(ps)} not a multiple of {len(calls)} calls; skipped")
for wl, d in sorted(cov.items()):
    tc, tr, ts = sum(d["calls"].values()), sum(d["reqs"].values()), sum(d["secs"].values())
    print(f"{wl}: {d['matched']}/{d['cells']} cells aligned; calls " +
          ", ".join(f"{k} {100 * v / tc:.1f}%" for k, v in d["calls"].items()) + "; requests " +
          ", ".join(f"{k} {100 * v / tr:.1f}%" for k, v in d["reqs"].items()) + "; time " +
          ", ".join(f"{k} {100 * v / ts:.1f}%" for k, v in d["secs"].items()))
    nm = {"W2": "Two", "W4": "Four"}[wl]
    M[f"RetCov{nm}Cells"] = str(d["matched"])
    M[f"RetReq{nm}"] = f"{100 * d['reqs']['retained'] / tr:.0f}"
    M[f"RecReq{nm}"] = f"{100 * d['reqs']['reconstructed'] / tr:.0f}"
    M[f"NoReadReq{nm}"] = f"{100 * (d['reqs']['retained'] + d['reqs']['reconstructed']) / tr:.0f}"
    M[f"NoReadCalls{nm}"] = f"{100 * (d['calls']['retained'] + d['calls']['reconstructed']) / tc:.0f}"

# 3. Takou end-to-end ratios over B2 (as Table hd)
hd = {}
for t in ("hd20", "hd20b", "hd20c"):
    p = f"{M2}/hd_{t}.json"
    if os.path.exists(p):
        hd.update(json.load(open(p))["rows"])
tk = [hd[k]["total_B2_over_PQL"]["ratio"] for k in ("takou:R1-d7Z-r13", "takou:S1")]
M["HdTakouMin"], M["HdTakouMax"] = fx(min(tk)), fx(max(tk))

# 4. Paar comparison (B5): planning + execution of Paar's greedy vs ParityQL's fixed-76 time on the same W1 batch
L = ["\\begin{table}[t]", "\\centering",
     "\\caption{Paar's greedy factorisation on single W1 batches (8 threads; ms unless marked s). Plain: the no-sharing "
     "plan in the same executor. \\sys{}: fully charged time of \\Cref{sec:main}. $\\beta$: maximum number of intermediates.}",
     "\\label{tab:paar}", "\\footnotesize", "\\setlength{\\tabcolsep}{2.5pt}",
     "\\begin{tabular}{@{}lrrrrrrr@{}}", "\\toprule",
     "Batch & requests & $\\beta$ & Paar plan & Paar exec. & kept MiB & plain & \\sys{}\\\\", "\\midrule"]


def sig3(v):  # three significant digits, no exponent, no trailing point
    d = max(0, 2 - int(math.floor(math.log10(v))))
    return f"{v:.{d}f}"


def ms(v):
    return f"{sig3(v)}~s" if v >= 1 else sig3(v * 1e3)


pr = []
for t in ("paar1", "paar1b"):
    p = f"{M2}/paar_{t}.json"
    if not os.path.exists(p):
        continue
    d = json.load(open(p))
    for r in d["rows"]:
        r["beta"] = d["beta"]
        pr.append(r)
pr.sort(key=lambda r: (list(NAMES).index(r["cell"]), r["beta"]))
tot, exo, pln = [], [], []
for r in pr:
    h = rows[(r["cell"], "W1")]
    pq = h["median"][h["v20"]]
    if r.get("plan_s") is None:
        plan, ex, km = f"$>${r['plan_not_finished_after_s']:.0f}~s, n/f", "--", "--"
    else:
        plan, ex, km = ms(r["plan_s"]), ms(r["exec_median_s"]), f"{r['kept_mib']:.0f}"
        tot.append((r["plan_s"] + r["exec_median_s"]) / pq)
        exo.append(r["exec_median_s"] / pq)
        pln.append(r["plan_s"])
    L.append(f"{NAMES[r['cell']]} & {r['masks']:,} & {r['beta']:,} & {plan} & {ex} & {km} & {ms(r['b2_median_s'])} & "
             f"{ms(pq)}\\\\".replace(",", "{,}").replace("{,}~", ",~"))
L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
if pr:
    open("paper/tables/paar.tex", "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("\n".join(L))
if pln:
    M["PaarPlanMin"], M["PaarPlanMax"] = fs(min(pln)), fs(max(pln))
    lo = lambda v: str(math.floor(v)) if v >= 10 else fdn(v)  # lower bounds rounded down
    hi = lambda v: str(math.ceil(v)) if v >= 10 else fup(v)  # upper bounds rounded up
    M["PaarExecOverPqlMin"], M["PaarExecOverPqlMax"] = lo(min(exo)), hi(max(exo))
    M["PaarTotalOverPqlMin"], M["PaarTotalOverPqlMax"] = lo(min(tot)), hi(max(tot))
    M["PaarNotFinished"] = str(sum(1 for r in pr if r.get("plan_s") is None))

with open("paper/reviewnumbers.tex", "w", encoding="utf-8", newline="\n") as f:
    f.write("% generated by tools/make_review.py from committed result files; do not edit\n")
    for k, v in M.items():
        f.write(r"\newcommand{" + "\\" + k + "}{" + v + "}\n")
print(M)
