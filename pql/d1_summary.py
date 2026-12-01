"""Summarize derisk/results/D1/*.json into derisk/results/D1_summary.md (per cell x workload: masks per level, weight
histogram, mean weight (high-order rule: mean weight >= 3), nesting, modeled saving at beta_mid and beta = inf, B2
untimed seconds)."""
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    rows = []
    for f in sorted(glob.glob(os.path.join(ROOT, "derisk", "results", "D1", "*__W*.json"))):
        r = json.load(open(f))
        lv = "; ".join(f"{l['level']}: {l.get('n', 0)} (w̄ {l.get('mean_weight', 0):.2f}, nest {l.get('nest_mean', 0):.2f})"
                       for l in r["levels"])
        hist = {}
        for l in r["levels"]:
            for k, v in l.get("weight_hist", {}).items():
                hist[k] = hist.get(k, 0) + v
        rows.append((r["cell"], r["workload"], r["k"], r["n"], r["support_size"], lv,
                     " ".join(f"{k}:{v}" for k, v in sorted(hist.items(), key=lambda kv: int(kv[0]))),
                     r["mean_weight_all"], r["mean_weight_all"] >= 3, r["modeled_saving_mid"], r["modeled_saving_inf"],
                     r["b2_parity_secs"], r["b2_moment_secs"], r["total_secs"], r.get("extra", {})))
    out = ["# D1 summary (provisional, Phase 0; untimed single-thread B2 seconds, nice 10, shared host)", "",
           "| cell | W | K | N | support | new masks per level (mean weight, mean nested sub-masks) | weight histogram | "
           "mean w | high-order | saving β_mid | saving β=∞ | B2 parity s | moment s | total s |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append("| " + " | ".join([r[0], r[1], str(r[2]), str(r[3]), str(r[4]), r[5], r[6], f"{r[7]:.2f}",
                                      "yes" if r[8] else "no", f"{r[9]:.3f}", f"{r[10]:.3f}", f"{r[11]:.2f}",
                                      f"{r[12]:.2f}", f"{r[13]:.1f}"]) + " |")
    out.append("")
    out.append("Extra (W2: |G|, frontier sizes, |D|; W4: candidates / alive per level):")
    for r in rows:
        if r[14]:
            out.append(f"- {r[0]} {r[1]}: `{json.dumps(r[14])[:400]}`")
    open(os.path.join(ROOT, "derisk", "results", "D1_summary.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
