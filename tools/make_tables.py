"""Generated tables (single source: committed result files). Writes paper/tables/perdata.tex (speed-up of the frozen
method over B2 per data set and workload, with the originally sealed cells marked) and paper/tables/routes.tex (share of
batches per physical route chosen by the frozen method at its best block, per workload). Usage: python tools/make_tables.py"""
import ast, json, os, sys
from collections import Counter, defaultdict
sys.path.insert(0, '.')
from pql.m2_cells import SEALED

rows = {}
for t in ("hav20a", "hav20b", "hav20r"):
    p = f"derisk/results/M2/timed_{t}.json"
    if os.path.exists(p):
        for r in json.load(open(p))["rows"]:
            rows[(r["cell"], r["wl"])] = r
ORDER = ["R1-d7Z-r13", "R1-d7X-r13", "R1-d5Z-r13", "R1-d7Z-pool7", "R1-d7X-pool7", "S1", "S1-p002", "S4", "S2",
         "S2-K1e7", "S3"]
LAB = {"R1-d7Z-r13": "R1 d7 $Z$ r13", "R1-d7X-r13": "R1 d7 $X$ r13$^*$", "R1-d5Z-r13": "R1 d5 $Z$ r13",
       "R1-d7Z-pool7": "R1 d7 $Z$ pool", "R1-d7X-pool7": "R1 d7 $X$ pool$^*$", "S1": "S1 $p{=}10^{-3}$",
       "S1-p002": "S1 $p{=}2{\\times}10^{-3}$", "S4": "S4", "S2": "S2$^*$", "S2-K1e7": "S2 $K{=}10^7$$^*$", "S3": "S3$^*$"}
os.makedirs("paper/tables", exist_ok=True)
L = ["\\begin{table}[t]", "\\centering",
     "\\caption{Speed-up of \\sys{} over B2 per data set and workload. $^*$: set-aside cells. R2: range over "
     "the 17 benchmark samples, 16 of them set aside. --: not a cell. $A_{\\oplus}/A_{\\wedge}$: multiplicity-row "
     "additions of the XOR columns over those of the AND route on the W3 batch (\\Cref{sec:weighted}).}",
     "\\label{tab:perdata}", "\\footnotesize", "\\begin{tabular}{@{}lrrrrr@{}}", "\\toprule",
     "Data set & W1 & W2 & W3 & W4 & $A_{\\oplus}/A_{\\wedge}$\\\\", "\\midrule"]
# B03: per-cell work ratio of the two weighted routes (J-0767, counts only)
WW = {}
if os.path.exists("derisk/results/M2/tpc_wwork_b03.json"):
    WW = {r["cell"]: r for r in json.load(open("derisk/results/M2/tpc_wwork_b03.json"))["rows"]}
wr = lambda c: f"{WW[c]['a_ratio']:.1f}" if c in WW else "--"
for c in ORDER:
    cells = []
    for wl in ("W1", "W2", "W3", "W4"):
        r = rows.get((c, wl))
        cells.append(f"{r['gain_v20']:.2f}" if r else "--")
    L.append(f"{LAB[c]} & " + " & ".join(cells) + f" & {wr(c)}\\\\")
r2 = {wl: [r["gain_v20"] for k, r in rows.items() if k[0].startswith("R2-") and k[1] == wl] for wl in ("W1", "W3")}
L.append("R2 (17) & " + (f"{min(r2['W1']):.2f}--{max(r2['W1']):.2f}" if r2["W1"] else "--") + " & -- & "
         + (f"{min(r2['W3']):.2f}--{max(r2['W3']):.2f}" if r2["W3"] else "--") + " & -- & "
         + (f"{min(v['a_ratio'] for k, v in WW.items() if k.startswith('R2-')):.2f}--"
            f"{max(v['a_ratio'] for k, v in WW.items() if k.startswith('R2-')):.2f}" if WW else "--") + "\\\\")
L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
open("paper/tables/perdata.tex", "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")

# routes: physical passes of the frozen method's best-block series (from its F7 signature)
NAMES = {"small": "plain (small batch)", "fallback": "plain", "gdirect": "plain, grouped", "gdirect_t": "plain, grouped",
         "pairs": "pairs", "proj": "projected", "trie": "prefix walk", "gtrie": "prefix walk, group-parallel",
         "pairs_fixed": "pairs"}
by = defaultdict(Counter)
for (c, wl), r in rows.items():
    lab = r.get("v20")
    sig = r.get("sigs", {}).get(lab)
    if not sig or sig == "None":
        continue
    s = ast.literal_eval(sig)
    if s[0] != "PQL":
        continue
    labels, phys = s[1], s[2]
    for p in phys:
        by[wl][NAMES.get(p[0], p[0])] += 1
    for x in labels:
        if x.startswith("mom_from_parit"):
            by[wl]["AND from retained parity counts"] += 1
        if x == "mom_store":
            by[wl]["AND from retained AND counts"] += 1
        if x.startswith("and"):
            by[wl]["AND route"] += 1
allr = sorted({k for v in by.values() for k in v})
L = ["\\begin{table}[t]", "\\centering",
     "\\caption{Data passes by route and batches answered from retained counts, per workload, at the best block size of "
     "\\sys{}. A batch can appear in several rows. W3 uses the weighted AND route.}",
     "\\label{tab:routes}", "\\footnotesize",
     "\\begin{tabular}{@{}l" + "r" * 3 + "@{}}", "\\toprule", "Route & W1 & W2 & W4\\\\", "\\midrule"]
for k in allr:
    L.append(f"{k} & " + " & ".join(str(by[wl].get(k, 0) or "--") for wl in ("W1", "W2", "W4")) + "\\\\")
L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
open("paper/tables/routes.tex", "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print(dict(by))
