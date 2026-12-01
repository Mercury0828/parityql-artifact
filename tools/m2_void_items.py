"""Host-load rule (PREREG A3 (e)) per item stage: print the VOID items (cell:wl) of timed_<tag>.json for the given
host-load CSV (VOID iff median total CPU % - 25 > 10 over the stage, or the settle timed out). Usage:
python tools/m2_void_items.py HOSTLOAD_CSV TAG [TAG ...]   (M2 results)"""
import csv, datetime as dt, json, statistics as st, sys
hl, tags = sys.argv[1], sys.argv[2:]
P = lambda s: dt.datetime.fromisoformat(s.lstrip("﻿")[:19])
H = [(P(r["utc"]), float(r["total_pct"])) for r in csv.DictReader(open(hl, encoding="utf-8-sig"))]
out = []
for t in tags:
    for r in json.load(open(f"derisk/results/M2/timed_{t}.json"))["rows"]:
        te = P(r["utc_end"]); ts = te - dt.timedelta(seconds=r.get("wall", 0))
        v = [p for x, p in H if ts <= x <= te]
        md = st.median(v) if v else float("nan")
        if (not v) or md - 25 > 10 or r.get("settle_s") == -1:
            out.append(f"{r['cell']}:{r['wl']}")
            print(f"# VOID {t} {r['cell']} {r['wl']} median {md:.1f} % n={len(v)} settle {r.get('settle_s')}", file=sys.stderr)
print(" ".join(out))
