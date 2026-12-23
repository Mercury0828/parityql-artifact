"""H-d end-to-end table and macros (single source: committed result files). Reads derisk/results/M2/hd_hd20{,b,c}.json
(the campaign's H-d driver and its remainder, prereg/M2.md "H-d remainder note") and the B6 DuckDB reference
files dd36_D4_duckdb_*.json. Writes paper/tables/hd.tex and paper/hdnumbers.tex. Items without a row are shown as not
run. Usage (repo root): python tools/make_hd.py"""
import json, math, os

M2 = "derisk/results/M2"
rows = {}
for t in ("hd20", "hd20b", "hd20c"):
    p = f"{M2}/hd_{t}.json"
    if os.path.exists(p):
        rows.update(json.load(open(p))["rows"])
R2S = [k for k in rows if k.startswith("arms:R2/")]
ARMS = ["B0", "B1", "B2", "PQL"]


def g(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def med(xs):
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def fs(v):  # seconds, three significant digits, thousands separator
    if v >= 100:
        return f"{v:,.0f}".replace(",", "{,}")
    return f"{v:#.3g}"


def fp(v):  # percent
    return f"{v:.1f}" if v < 1 else f"{v:.0f}"


def fx(v):  # ratio
    if v >= 1000:
        return f"{float(f'{v:.2g}'):,.0f}".replace(",", "{,}")
    if v >= 10:
        return f"{v:.0f}"
    return f"{v:.2f}"


def sampled(r, a):
    return r[a]["provenance"].get("timing", "").startswith("extrapolated")


def line(label, r):
    if r is None:
        return f"{label} & \\multicolumn{{8}}{{c}}{{not run}}\\\\"
    cells = [fs(r[a]["total_s"]) + ("$^\\dagger$" if sampled(r, a) else "") for a in ARMS]
    share = 100 * r["PQL"]["count_s"] / r["PQL"]["total_s"]
    return (f"{label} & " + " & ".join(cells) + f" & {fs(r['PQL']['post_s'])} & {fp(share)} & {fx(r['total_B1_over_PQL']['ratio'])}"
            + ("$^\\dagger$" if sampled(r, "B1") else "")
            + f" & {fx(r['total_B2_over_PQL']['ratio'])}\\\\")


def r2_line(label):
    if not R2S:
        return f"{label} & \\multicolumn{{8}}{{c}}{{not run}}\\\\"
    rr = [rows[k] for k in R2S]
    cells = [fs(med([r[a]["total_s"] for r in rr])) + ("$^\\dagger$" if any(sampled(r, a) for r in rr) else "")
             for a in ARMS]
    share = 100 * med([r["PQL"]["count_s"] / r["PQL"]["total_s"] for r in rr])
    return (f"{label} & " + " & ".join(cells) + f" & {fs(med([r['PQL']['post_s'] for r in rr]))} & {fp(share)} & {fx(g([r['total_B1_over_PQL']['ratio'] for r in rr]))}"
            f" & {fx(g([r['total_B2_over_PQL']['ratio'] for r in rr]))}\\\\")


L = ["\\begin{table*}[t]", "\\centering",
     "\\caption{End-to-end time of three estimators (s, median of five runs) per counting layer; post: post-processing "
     "time in the runs of \\sys{} (the same code runs and is timed with every layer); cnt.: share of counting in the time "
     "of \\sys{} (PQL). "
     f"R2: median over {len(R2S) or 20} samples, ratios as geometric means. $^\\dagger$: extrapolated from a seeded 2\\% "
     "sample of the requests (an estimate)." + (" Not run: not reached before the end of the measurement window." if len(rows) < 25 else "") + "}",
     "\\label{tab:hd}", "\\small", "\\setlength{\\tabcolsep}{6pt}",
     "\\begin{tabular}{@{}llrrrrrrrr@{}}", "\\toprule",
     "Estim. & Cell & B0 & B1 & B2 & \\sys{} & post & cnt.\\% & B1/PQL & B2/PQL\\\\", "\\midrule",
     line("Arms & R1 d7 $Z$ r13", rows.get("arms:R1-d7Z-r13")),
     line("& S1", rows.get("arms:S1")),
     r2_line("& R2"),
     line("Takou & R1 d7 $Z$ r13", rows.get("takou:R1-d7Z-r13")),
     line("& S1", rows.get("takou:S1")),
     line("BK25 & R1 d5 pool", rows.get("bk25:d5pool5")),
     "\\bottomrule", "\\end{tabular}", "\\end{table*}"]
open("paper/tables/hd.tex", "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")

# macros and generated sentences (bounds rounded outward: "at least" floors, "at most" ceils; review)
def floor_sig(v, sig=2):  # round down to `sig` significant digits
    e = math.floor(math.log10(v)) - sig + 1
    return math.floor(v / 10 ** e) * 10 ** e


def big(v):
    return f"{v:,.0f}".replace(",", "{,}") if v >= 100 else f"{v:g}"


share = lambda r: 100 * r["PQL"]["count_s"] / r["PQL"]["total_s"]
M = {}
arms = [rows[k] for k in ("arms:R1-d7Z-r13", "arms:S1") if k in rows] + [rows[k] for k in R2S]
tak = [rows[k] for k in ("takou:R1-d7Z-r13", "takou:S1") if k in rows]
bk = rows.get("bk25:d5pool5")
S = []
SYS, X, PCT, ETAL = r"\sys{}", r"$\times$", r"\%", r"et al.\ "
if tak:
    b2 = [r["total_B2_over_PQL"]["ratio"] for r in tak]
    lo1 = big(floor_sig(min(r["total_B1_over_PQL"]["ratio"] for r in tak)))
    # B10: B1 / B0 times extrapolated from a 2 % sample are marked in the table and kept out of the text
    b1txt = ("" if any(sampled(r, "B1") for r in tak) else f" and more than {lo1}{X} faster than B1")
    S.append(f"The bootstrap of Takou {ETAL}asks for every request again on each resample, so counting takes more than "
             f"{math.floor(min(map(share, tak)))}{PCT} of the time of {SYS}. There, {SYS} is {fx(min(b2))}--{fx(max(b2))}"
             f"{X} faster than B2 end to end{b1txt}.")
if arms:
    sh = [share(r) for r in arms]
    b1 = [r["total_B1_over_PQL"]["ratio"] for r in arms]
    b2 = [r["total_B2_over_PQL"]["ratio"] for r in arms]
    if max(sh) < 50:
        lead = (f"In contrast, the estimator of Arms {ETAL}spends most of its run in its own arithmetic. With {SYS}, "
                f"counting takes at most {math.ceil(max(sh))}{PCT} of the run")
    else:
        lead = f"For the estimator of Arms {ETAL}counting takes {min(sh):.0f}--{max(sh):.0f}{PCT} of the run of {SYS}"
    S.append(f"{lead}, B2 takes {min(b2):.2f} to {max(b2):.2f} times the time of {SYS}, and B1 takes {fx(min(b1))} to "
             f"{fx(max(b1))} times.")
if bk:
    if sampled(bk, "B1"):
        S.append(f"On BK25, counting takes {share(bk):.0f}{PCT} of the time of {SYS}, and B2 takes "
                 f"{fx(bk['total_B2_over_PQL']['ratio'])} times its end-to-end time.")
    else:
        S.append(f"On BK25, counting takes {share(bk):.0f}{PCT} of the time of {SYS}, and B2 and B1 take "
                 f"{fx(bk['total_B2_over_PQL']['ratio'])} and {fx(bk['total_B1_over_PQL']['ratio'])} times its end-to-end time.")
allb1 = [r["total_B1_over_PQL"]["ratio"] for r in rows.values()]
N_ITEMS = 25
if allb1:
    G = g(allb1)
    over = f"all {len(allb1)} items" if len(allb1) == N_ITEMS else f"the {len(allb1)} of {N_ITEMS} items that ran"
    nx = sum(sampled(r, "B1") for r in rows.values())
    ext = f", {nx} of them with extrapolated B1 times" if nx else ""
    S.append(f"Over {over}{ext}, B1 takes {fx(G)} times the end-to-end time of {SYS} in geometric mean, "
             f"and our registered target for this ratio was 10.")
# B6 DuckDB reference: the same W1 masks as the Arms suite's counting (digest-equal rows), 8 threads
for key, f, nm in (("arms:R1-d7Z-r13", "dd36_D4_duckdb_R1-d7_at_q6_7-Z-r13.json", "R"),
                   ("arms:S1", "dd36_D4_duckdb_S1_p0.001.json", "S")):
    p = f"{M2}/{f}"
    if os.path.exists(p) and key in rows:
        d = json.load(open(p))
        assert d["exact"]
        M[f"Duck{nm}Masks"] = f"{d['masks']:,}".replace(",", "{,}")
        M[f"Duck{nm}Secs"] = f"{d['query_secs']:.2f}"
        M[f"Duck{nm}Load"] = f"{d['load_secs']:.2f}"
        M[f"Duck{nm}OverPql"] = fx(d["query_secs"] / rows[key]["PQL"]["count_s"])
        M[f"Duck{nm}OverBone"] = fx(d["query_secs"] / rows[key]["B1"]["count_s"])
        M[f"Duck{nm}Pql"] = f"{rows[key]['PQL']['count_s'] * 1e3:.3g}"
with open("paper/hdnumbers.tex", "w", encoding="utf-8", newline="\n") as f:
    f.write("% generated by tools/make_hd.py from committed result files; do not edit\n")
    for k, v in M.items():
        f.write(r"\newcommand{" + "\\" + k + "}{" + v + "}\n")
    f.write(r"\newcommand{\HdResults}{" + (" ".join(S) if S else r"\pend{H-d}") + "}\n")
print(M)
print(" ".join(S))
