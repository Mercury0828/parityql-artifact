"""F12-cal selection rule (prereg/M2.md): over the valid windows of a schedule (files given), the sample SD of
l_L = ln(median v20 / median B2) for L in {bp1024, mp}; adopt iff both <= 0.0127 (= ln 1.03 / 2.326).
Reported, never deciding: SD of ln(A/A), the restricted best-vs-best log gain g, the one-sided 95 % chi-square upper
limit of each SD, early-vs-late drift. Exit 0 = criterion met, 1 = not met, 2 = inconclusive (< 6 valid windows)."""
import json, math, sys
import numpy as np
from scipy import stats

ws = [w for f in sys.argv[1:] for w in json.load(open(f))["windows"] if "rerun_of" not in w]
valid = [w for w in ws if not w["void"]]
print(f"windows {len(ws)} valid {len(valid)} (VOID twice / excluded: {[w['seed'] for w in ws if w['void']]})")
if len(valid) < 6:
    print("INCONCLUSIVE (< 6 valid windows)")
    sys.exit(2)
L = lambda a, b: np.array([math.log(w["median"][a] / w["median"][b]) for w in valid])
lbp, lmp, laa = L("v20_bp1024", "B2_bp1024"), L("v20_mp256", "B2_mp"), L("B2_bp1024_AA", "B2_bp1024")
g = np.array([math.log(min(w["median"]["B2_bp1024"], w["median"]["B2_mp"]) /
                       min(w["median"]["v20_bp1024"], w["median"]["v20_mp256"])) for w in valid])
n = len(valid)
up = lambda sd: sd * math.sqrt((n - 1) / stats.chi2.ppf(0.05, n - 1))
for nm, x in (("l_bp1024", lbp), ("l_mp", lmp), ("ln A/A", laa), ("g (restricted)", g)):
    sd = float(np.std(x, ddof=1))
    print(f"{nm:15s} mean {x.mean():+.4f} (ratio {math.exp(x.mean()):.4f})  SD {sd:.4f}  one-sided 95 % upper {up(sd):.4f}  "
          f"windows {' '.join(f'{v:+.3f}' for v in x)}")
for w in valid:  # early vs late (first vs last third of each arm's chronological series)
    dr = {}
    for k in ("B2_bp1024", "v20_bp1024", "B2_mp", "v20_mp256"):
        t = [x for a, x in w["chron"] if a == k]
        q = len(t) // 3
        dr[k] = np.median(t[-q:]) / np.median(t[:q]) if q else float("nan")
    print(f"  seed {w['seed']} R {w['R']} host {w['host_median']:.1f} %  late/early " + " ".join(f"{k} {v:.3f}" for k, v in dr.items()))
crit = ln103 = math.log(1.03) / 2.326
ok = float(np.std(lbp, ddof=1)) <= crit and float(np.std(lmp, ddof=1)) <= crit
print(f"CRITERION SD <= {crit:.4f} on both layouts: {'MET' if ok else 'NOT MET'}")
sys.exit(0 if ok else 1)
