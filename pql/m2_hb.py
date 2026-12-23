"""M2 H-b (i) + the B2 + scalar-cache ablation (prereg/M2.md §2 H-b (i), §3, amendment F1). Run under a machine-wide lock with
notes, after the H-a block whose rows give PQL's best block and B2's configuration per cell.

Per unweighted cell (W1 / W2 / W4): the native request sequence is recorded once (B2 session), then replayed by fresh
sessions, interleaved in a seeded order, 1 warm-up + 3 repetitions each:
  fixed routes (every one with the frozen lean scalar layer, F1): direct, pairs (only where the workload has a
  weight-2 call of >= 1,000 requests), trie, proj, and_keep (AND route, kept parents), and_nokeep (conversion only);
  the frozen method (v16 since the re-freeze, prereg/M2.md F4; arm name HB_PQL) = PQLSession(route="v4");
  all at PQL's best H-a block (HB_V16=1: the repair-19 pilot mode, v14 vs v16);
  B2 in its H-a configuration, and (W2 / W4) B2 + scalar cache = PQLSession(route="b2") in the same configuration.
Charged time = count + plan secs (deployment accounting). Every replayed answer is checked against the recorded one.
W3: the weighted route's fixed routes (AND with / without kept parents) are the H-a block's PQL|b* / conv|b* arms
(same interleaved block); W1 / W3 B2 + scalar cache = B2 by construction (F1). Output: derisk/results/M2/hb_<tag>.json.
Usage: python -m pql.m2_hb <tag> <threads> <ha_tag[,ha_tag2...]> <name:W> ..."""
import json, os, random, sys, time

import numpy as np

from pql import andexec, backends, m2_cells
from pql.d1 import ROOT, atomic_json, commit, load
from pql.m1_timed import Recorder, replay, boot_ratio_ci
from pql.requests import gen
from pql.timed import w1_masks

MiB = 1 << 20
REPS = 4  # 1 warm-up + 3
FIXED = {"direct": dict(route="direct"), "pairs": dict(route="pairs"), "trie": dict(route="trie"),
         "proj": dict(route="proj"), "and_keep": dict(route="andf", reuse=1), "and_nokeep": dict(route="andf", reuse=0)}


_BEATS = [0]


def _beat():
    _BEATS[0] += 1
    try:
        from cos_kit import job
        job.heartbeat(_BEATS[0])
    except Exception:
        pass


def ha_rows(tags):
    rows = {}
    for t in tags:
        sub, t = t.split("/") if "/" in t else ("M2", t)  # "M1/t8r10" = an M1 matrix (smoke tests only)
        p = os.path.join(ROOT, "derisk", "results", sub, f"timed_{t}.json")
        for r in json.load(open(p))["rows"]:
            rows[(r["cell"], r["wl"])] = r  # a later tag (re-run of a void stage) replaces the earlier row
    return rows


def record(cell, wl, th):
    rec = Recorder(backends.B2Session(cell, th, 1024))
    if wl == "W1":
        rec.counter(w1_masks(cell))
    elif wl == "W4":
        gen.w4(cell.n, cell.k, rec.counter, rec.moments, cell=cell.name)
    else:
        gen.w2(cell.n, cell.k, rec.counter, rec.moments, rec.pair_moments, cell=cell.name)
    return rec.calls


def main(tag, th, ha_tags, items):
    ha = ha_rows(ha_tags.split(","))
    path = os.path.join(ROOT, "derisk", "results", "M2", f"hb_{tag}.json")
    out = json.load(open(path)) if os.path.exists(path) else dict(note="M2 H-b (i) + B2 + scalar cache", threads=th,
                                                                  reps=REPS, rows=[])
    done = {(r["cell"], r["wl"]) for r in out["rows"]}
    rng = random.Random(20261210)
    cells = {}
    for it in items:
        name, wl = it.split(":")
        if (name, wl) in done or wl == "W3":
            continue
        h = ha[(name, wl)]
        if name not in cells:
            cells.clear()
            cells[name] = load(m2_cells.SPECS[name])
            cells[name].name = m2_cells.cell_name(name, cells[name].name)
        cell = cells[name]
        t0 = time.perf_counter()
        andexec.set_popcount(0)
        calls = record(cell, wl, th)
        pilot = os.environ.get("HB_V16", "0") == "1"  # repair-19 pilot mode (prereg/M2.md F2): v14 vs v16 arms
        PK = "v14" if pilot else os.environ.get("HB_PQL", "v18")  # the frozen method's arm name (F9: v18)
        if PK not in h:
            raise KeyError(f"H-a row of {name}:{wl} has no {PK} arm (wrong H-a tag for the frozen method)")
        pbw = int(h[PK].split("|b")[1])  # PQL's best H-a block
        b2bw = int(h["b2"].split("|b")[1])  # B2's best H-a block (0 = mask-parallel)
        bo = h["b2_order"]
        andexec.set_popcount(int(h["b2_hs"]))  # the popcount kernel B2's pre-pass chose (all arms, as in H-a)
        w2big = any(op != "g" and m and sum(1 for y in m if len(y) == 2) >= 1000 for op, m, r in calls)
        mk = {}
        # pilot: the scalar layer's flush-aware gate (repair 19 (c)) for every lean session but v14; otherwise every
        # session runs the frozen defaults (R19 on)
        v16 = True if pilot else None
        for k, kw in FIXED.items():
            if k == "pairs" and not w2big:
                continue
            mk[k] = (lambda kw=kw: backends.PQLSession(cell, th, pbw, 8 * MiB, r19=v16, **kw))
        if pilot:
            mk["v14"] = lambda: backends.PQLSession(cell, th, pbw, 8 * MiB, route="v4", r19=False)
            mk["v16"] = lambda: backends.PQLSession(cell, th, pbw, 8 * MiB, route="v4", r19=True)
        else:
            mk[PK] = lambda: backends.PQLSession(cell, th, pbw, 8 * MiB, route="v4")
        mk["B2"] = lambda: backends.B2Session(cell, th, b2bw, order=bo, sym=True)
        if wl in ("W2", "W4"):
            mk["B2sc"] = lambda: backends.PQLSession(cell, th, b2bw, 8 * MiB, route="b2", b2_order=bo, r19=v16)
        seq = [k for k in mk for _ in range(REPS)]
        rng.shuffle(seq)
        seen = {k: 0 for k in mk}
        times = {k: [] for k in mk}
        labels = {}
        for k in seq:
            s = mk[k]()
            t, _ = replay(calls, s)
            seen[k] += 1
            if seen[k] > 1:
                times[k].append(t)
            labels[k] = sorted({c[0] for c in s.calls})
            del s
            _beat()  # job-system heartbeat between replays (outside the timed replay; no effect outside the job system)
        med = {k: float(np.median(v)) for k, v in times.items()}
        fixed = [k for k in FIXED if k in med]
        bf = min(fixed, key=med.get)
        r = dict(cell=name, wl=wl, pql_block=pbw, b2_block=b2bw, b2_order=bo, b2_hs=int(h["b2_hs"]), times=times,
                 median=med, best_fixed=bf, labels=labels, n_calls=sum(1 for c in calls if c[0] != "g"))
        r["pql_arm"] = PK
        r[f"ratio_bestfixed_over_{PK}"], lo, hi = boot_ratio_ci(times[bf], times[PK])
        r[f"ci_bestfixed_over_{PK}"] = [lo, hi]
        r[f"gain_{PK}"], lo, hi = boot_ratio_ci(times["B2"], times[PK])
        r[f"ci_{PK}"] = [lo, hi]
        if pilot:
            r["gain_v16"], lo, hi = boot_ratio_ci(times["B2"], times["v16"])
            r["ci_v16"] = [lo, hi]
            r["v16_over_v14"], lo, hi = boot_ratio_ci(times["v14"], times["v16"])
            r["ci_v16_over_v14"] = [lo, hi]
            r["ratio_bestfixed_over_v16"] = med[bf] / med["v16"]
        if "B2sc" in med:
            r["gain_b2sc"], lo, hi = boot_ratio_ci(times["B2"], times["B2sc"])
            r["ci_b2sc"] = [lo, hi]
        r.update(wall=time.perf_counter() - t0, utc_end=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 commit=commit(), affinity=sorted(os.sched_getaffinity(0)))
        print(json.dumps({k: v for k, v in r.items() if k not in ("times", "labels")}), flush=True)
        out["rows"].append(r)
        atomic_json(path, out)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4:])
