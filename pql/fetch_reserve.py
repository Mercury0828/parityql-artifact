"""Fetch the two reserve R2 samples (prereg/SPLIT.md, prereg/M2.md F7 confirmation order: Z/sample_25, X/sample_95) by
HTTP range requests into ~/data/sealed/, CRC32-checked, with the same per-sample file selection as the tuning and
sealed samples (pql/fetch_sealed.py). Only after prereg/FREEZE.md exists; used only after the fixed-76 confirmation of
the frozen method (v20). No whole-archive download.

Usage (WSL, PYTHONPATH=.):
  python -m pql.fetch_reserve plan
  python -m pql.fetch_reserve fetch
"""
import json, os, sys
from pql import fetch_sealed, split_guard


def selection():
    rel2 = fetch_sealed._rel_names_r2()
    cd = json.load(open(os.path.join(fetch_sealed.IDX, "cd29.json")))
    R2 = fetch_sealed.R2
    out = []
    for e in cd:
        if not e["name"].startswith(R2) or e["name"].endswith("/"):
            continue
        parts = e["name"][len(R2):].split("/", 2)
        if len(parts) == 3 and f"{parts[0]}/{parts[1]}" in split_guard.RESERVE_R2 and parts[2] in rel2:
            out.append(e)
    got = {"/".join(e["name"][len(R2):].split("/")[:2]) for e in out}
    assert got == split_guard.RESERVE_R2, got
    assert len(out) == 2 * len(rel2), (len(out), len(rel2))
    for e in out:
        assert split_guard.is_sealed_name(e["name"]), e["name"]
    return [("google_72Q_repetition_code_d29.zip", out)]


if __name__ == "__main__":
    fetch_sealed.selection = selection
    {"plan": fetch_sealed.plan, "fetch": fetch_sealed.fetch}[sys.argv[1]]()
