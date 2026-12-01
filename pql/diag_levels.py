"""DIAGNOSTIC (derisk/PREREG.md A2 (ii)-(iii)), computed from the D1 request logs only (requests/<cell>/<W>_<level>.txt):
(iii) cross-level single-parent headroom of W2 / W4: modeled work if every earlier level's requested masks could parent
      this level's masks (full-length columns kept across passes, beta = inf), vs. B2;
(ii)  share of W2 / W4 parity requests that are exact integer functions of AND moments the run requests natively:
      for W4 every proper subset of a level-w candidate was itself a candidate (hyperclique rule) whose moment is
      requested; this script checks the condition on the logged candidate sets (= the level's weight-w masks).
Writes derisk/results/D1_diag_levels.json."""
import glob
import itertools
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(p):
    return [tuple(int(v) for v in l.split()) for l in open(p) if l.strip()]


def work(y, parent_w):
    r = len(y) - parent_w + (1 if parent_w else 0)
    return r + (r - 1) + 1


def main():
    out = {}
    for d in sorted(glob.glob(os.path.join(ROOT, "requests", "*"))):
        cell = os.path.basename(d)
        for wl in ("W2", "W4"):
            files = sorted(glob.glob(os.path.join(d, f"{wl}_L*.txt")), key=lambda p: int(re.findall(r"_L(\d+)", p)[0]))
            if not files:
                continue
            earlier = set()
            tot_b2 = tot_x = 0
            per = []
            deriv_ok = deriv_n = 0
            for f in files:
                lev = read(f)
                b2 = sum(work(y, 0) for y in lev)
                x = 0
                for y in lev:
                    best = 0
                    for r in range(len(y) - 1, 1, -1):
                        if any(s in earlier for s in itertools.combinations(y, r)):
                            best = r
                            break
                    x += work(y, best)
                    if len(y) >= 2:
                        deriv_n += 1
                        deriv_ok += all(s in earlier or len(s) == 1
                                        for r in range(2, len(y)) for s in itertools.combinations(y, r))
                per.append(dict(level=os.path.basename(f), n=len(lev), work_b2=b2, work_crosslevel=x))
                tot_b2 += b2
                tot_x += x
                earlier |= set(lev)
            out[f"{cell}|{wl}"] = dict(levels=per, crosslevel_modeled_saving=tot_b2 / max(1, tot_x),
                                       share_parity_derivable_from_requested_subsets=deriv_ok / max(1, deriv_n))
            print(cell, wl, round(tot_b2 / max(1, tot_x), 3), round(deriv_ok / max(1, deriv_n), 3))
    json.dump(out, open(os.path.join(ROOT, "derisk", "results", "D1_diag_levels.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
