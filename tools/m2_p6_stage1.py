"""F11 pilot P6 / P7 stage-1 decision point. Usage: python tools/m2_p6_stage1.py TAG_A TAG_B HOSTLOAD_CSV [VOID_LIST]
TAG_A: S4 W1 with B2 fixed to nloc (deciding: matched overhead T_v20 / T_B2 at the same layout <= 1.03 at
mask-parallel (v20|b256 vs B2|b0) and block-parallel 1024 (v20|b1024 vs B2|b1024)); TAG_B: S1-p002 W4 (reported).
Validity per item (registered rules): VOID iff the host-load median total CPU % - 25 > 10 over the stage, or the
settle timed out (settle_s == -1). Each input must hold exactly its expected item, measured (no not_reached).
A valid deciding result is evaluated even if the other item is VOID; only VOID items are re-run (once).
Exit 0 = pass; 1 = valid failure (stop); 2 = missing / malformed input (stop); 3 = VOID items, listed one per line
in derisk/results/M2/p6_stage1_void.txt as 'a' / 'b' (re-run only those)."""
import csv, datetime as dt, json, statistics as st, sys

ta, tb, hl = sys.argv[1:4]
P = lambda s: dt.datetime.fromisoformat(s.lstrip("﻿")[:19])
H = [(P(r["utc"]), float(r["total_pct"])) for r in csv.DictReader(open(hl, encoding="utf-8-sig"))]
VOIDF = sys.argv[4] if len(sys.argv) > 4 else "derisk/results/M2/p6_stage1_void.txt"  # P7: its own file


def item(tag, cell, wl):
    d = json.load(open(f"derisk/results/M2/timed_{tag}.json"))
    rs = d.get("rows", [])
    if d.get("not_reached") or len(rs) != 1 or rs[0].get("cell") != cell or rs[0].get("wl") != wl:
        print(f"{tag}: expected exactly {cell} {wl} measured; got rows {[(r.get('cell'), r.get('wl')) for r in rs]}, "
              f"not_reached {d.get('not_reached')}")
        sys.exit(2)
    return rs[0]


def void(r):
    te = P(r["utc_end"]); ts = te - dt.timedelta(seconds=r["wall"])
    v = [p for t, p in H if ts <= t <= te]
    md = st.median(v) if v else float("nan")
    settle_to = r.get("settle_s") == -1
    return (not v) or md - 25 > 10 or settle_to, md, len(v), settle_to


ra, rb = item(ta, "S4", "W1"), item(tb, "S1-p002", "W4")
B_LABELS = ("v16|b256", "v19|b1024", "v20|b256", "v20|b1024")  # the registered S1-p002 W4 replays (F11 P6 stage 1)
miss = [k for k in B_LABELS if k not in rb.get("median", {}) or k in rb.get("aliases", {})]
if miss:
    print("S1-p002 W4: required label missing or aliased:", miss, "aliases", rb.get("aliases"))
    sys.exit(2)
vd = {}
for key, tag, r in (("a", ta, ra), ("b", tb, rb)):
    v, md, n, to = void(r)
    vd[key] = v
    print(f"{tag} {r['cell']} {r['wl']} host load median {md:.1f} % (n={n}) settle {r.get('settle_s')} "
          f"{'VOID' + (' (settle timeout)' if to else '') if v else 'valid'}")
ok = None
if not vd["a"]:  # the deciding item is valid: decide now (a VOID B never erases a valid failure)
    m = ra["median"]
    ok = True
    for pq, b2 in (("v20|b256", "B2|b0"), ("v20|b1024", "B2|b1024")):
        if pq not in m or b2 not in m or pq in ra.get("aliases", {}) or b2 in ra.get("aliases", {}):
            print("required label missing or aliased:", pq, b2, "aliases", ra.get("aliases"))
            sys.exit(2)
        q = m[pq] / m[b2]
        ok &= q <= 1.03
        print(f"S4 W1 matched overhead {pq} / {b2} = {m[pq] * 1e3:.3f} / {m[b2] * 1e3:.3f} ms = {q:.4f} (<= 1.03)")
    if not ok:
        print("STAGE 1 FAIL (valid): v20 stops")
        sys.exit(1)
if not vd["b"]:
    print("S1-p002 W4 medians (ms):", {k: round(v * 1e3, 1) for k, v in rb["median"].items()})
    print("  pair rejections:", rb.get("pair_rejects"))
voids = [k for k in ("a", "b") if vd[k]]
open(VOIDF, "w").write("".join(k + "\n" for k in voids))
if voids:
    print("STAGE 1 VOID items:", voids, "(re-run once)")
    sys.exit(3)
print("STAGE 1 PASS")
sys.exit(0)
