"""Supplementary measurements (2026-12-23), run on the AMD EPYC 7763 server of the paper's setup section (8 dedicated
CPUs; a job wrapper staged the data and then ran `python -m pql.m2_tpc <mode> ...`). The frozen method v20 and B2 are unchanged; the H-a rows (timed_hav20a/b.json) give each
cell's blocks and B2's configuration, as in pql/m2_hb.py.

  reuse <tag> <threads> <name:W>...   T02. W2 / W4 cells: B2, B2 + kept counts (B2sc, the paper's 1.77x arm),
                                      B2 + kept counts answering only exact hits (B2x: derive=False), and v20.
                                      Protocol of pql/m2_hb.py: native sequence recorded once by a B2 session, fresh
                                      sessions replayed in a seeded interleaved order, 1 warm-up + 3 repetitions, every
                                      answer checked against the recording.
  wbase <tag> <threads> <name>...     T04. W3 (W1 masks x 100 resamples): B2's sparse weighted pass in its H-a
                                      configuration, B2's dense bit-plane pass (engine kernel 1, the multiplicities as
                                      bit planes) at blocks 256 / 1024, and v20's weighted AND route at its H-a block;
                                      1 warm-up + 3 repetitions each, interleaved, every answer checked. The resample
                                      weights are given to every arm precomputed (shot-major bytes or bit planes); their
                                      construction is recorded, not charged, for both B2 layouts alike.
  wwork <tag> <threads> <name>...       B03 (i): weighted-route work counts of the W3 family (no timing).
  overlap <tag> <threads> <name:W>... T10. Exploitable overlap of the native request sequences (no timing; see
                                      overlap()).
  mem <tag> <threads> <name:W>...     T05. Peak resident memory of B2 and v20 per item: one child process per
                                      (item, system) loads the cell, records the sequence, resets the peak counter
                                      (/proc/self/clear_refs 5), replays once and reports VmHWM - VmRSS before replay,
                                      with v20's kept-count bytes. Not a timing run.
Output: derisk/results/M2/tpc_<mode>_<tag>.json"""
import json, os, random, subprocess, sys, time

import numpy as np

from pql import andexec, backends, engine, m2_cells
from pql.d1 import ROOT, atomic_json, commit, load
from pql.m1_timed import replay, boot_ratio_ci
from pql.m1_explore2 import weights_shot_major
from pql.m2_hb import ha_rows, record, MiB
from pql.timed import w1_masks

REPS = 4  # 1 warm-up + 3
HA = "hav20a,hav20b"
OUTD = os.path.join(ROOT, "derisk", "results", "M2")


_UNITS = [int(os.environ.get("PQLJOB_STEP0", "0"))]  # continue from the job wrapper's step (monotonic)


def _hb(_item=None, _n=None):
    """One heartbeat per finished unit (replay, child, item) with a growing step; outside every timed section."""
    _UNITS[0] += 1
    try:
        from cos_kit import job
        job.heartbeat(_UNITS[0])
    except Exception:
        pass


def _cell(cache, name):
    if name not in cache:
        cache.clear()
        c = load(m2_cells.SPECS[name])
        c.name = m2_cells.cell_name(name, c.name)
        cache[name] = c
    return cache[name]


def _out(mode, tag, th):
    path = os.path.join(OUTD, f"tpc_{mode}_{tag}.json")
    out = json.load(open(path)) if os.path.exists(path) else dict(mode=mode, threads=th, reps=REPS, ha=HA, rows=[])
    return path, out


def _rng(seed, name, wl):
    """Per-item seeded order (code review): independent of which items ran before (restart-safe)."""
    return random.Random(f"{seed}|{name}|{wl}")


def _interleave(mk, rng, run, order=None):
    seq = [k for k in mk for _ in range(REPS)]
    rng.shuffle(seq)
    if order is not None:
        order.extend(seq)
    seen = {k: 0 for k in mk}
    times = {k: [] for k in mk}
    for k in seq:
        t = run(k)
        seen[k] += 1
        if seen[k] > 1:
            times[k].append(t)
    return times


def reuse(tag, th, items):
    ha = ha_rows(HA.split(","))
    path, out = _out("reuse", tag, th)
    done = {(r["cell"], r["wl"]) for r in out["rows"]}
    cells = {}
    for i, it in enumerate(items):
        name, wl = it.split(":")
        assert wl in ("W2", "W4"), it
        if (name, wl) in done:
            continue
        h = ha[(name, wl)]
        cell = _cell(cells, name)
        t0 = time.perf_counter()
        andexec.set_popcount(0)
        calls = record(cell, wl, th)
        pbw = int(h["v20"].split("|b")[1])
        b2bw = int(h["b2"].split("|b")[1])
        bo = h["b2_order"]
        andexec.set_popcount(int(h["b2_hs"]))
        mk = {"v20": lambda: backends.PQLSession(cell, th, pbw, 8 * MiB, route="v4"),
              "B2": lambda: backends.B2Session(cell, th, b2bw, order=bo, sym=True),
              "B2sc": lambda: backends.PQLSession(cell, th, b2bw, 8 * MiB, route="b2", b2_order=bo),
              "B2x": lambda: backends.PQLSession(cell, th, b2bw, 8 * MiB, route="b2", b2_order=bo, derive=False)}
        labels = {}

        def run(k):
            s = mk[k]()
            t, _ = replay(calls, s)
            labels[k] = sorted({c[0] for c in s.calls})
            del s
            _hb(i, len(items))
            return t
        order = []
        times = _interleave(mk, _rng(20261223, name, wl), run, order)
        med = {k: float(np.median(v)) for k, v in times.items()}
        r = dict(cell=name, wl=wl, order=order, pql_block=pbw, b2_block=b2bw, b2_order=bo, b2_hs=int(h["b2_hs"]), times=times,
                 median=med, labels=labels, n_calls=sum(1 for c in calls if c[0] != "g"))
        for k in ("v20", "B2sc", "B2x"):
            g, lo, hi = boot_ratio_ci(times["B2"], times[k])
            r[f"gain_{k}"], r[f"ci_{k}"] = g, [lo, hi]
        g, lo, hi = boot_ratio_ci(times["B2x"], times["B2sc"])
        r["derive_over_exact"], r["ci_derive_over_exact"] = g, [lo, hi]
        r.update(wall=time.perf_counter() - t0, utc_end=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 commit=commit())
        print(json.dumps({k: v for k, v in r.items() if k not in ("times", "labels")}), flush=True)
        out["rows"].append(r)
        atomic_json(path, out)


def planes_from_wsm(wsm, R, W):
    """Bit planes (R, P, W) of the multiplicities in wsm (K x >=R bytes, shot-major) — the same weights."""
    K = wsm.shape[0]
    P = int(wsm[:, :R].max()).bit_length()
    planes = np.zeros((R, P, W), np.uint64)
    pad = np.zeros(W * 64, np.uint8)
    for r in range(R):
        pad[:K] = wsm[:, r]
        for p in range(P):
            bits = ((pad >> p) & 1).astype(np.uint8).reshape(W, 64)
            planes[r, p] = np.packbits(bits, axis=1, bitorder="little").view("<u8")[:, 0]
    return planes


def wbase(tag, th, names):
    ha = ha_rows(HA.split(","))
    path, out = _out("wbase", tag, th)
    done = {r["cell"] for r in out["rows"]}
    cells = {}
    for i, name in enumerate(names):
        if name in done:
            continue
        h = ha[(name, "W3")]
        cell = _cell(cells, name)
        t0 = time.perf_counter()
        K, W = cell.k, cell.cols.shape[1]
        masks = w1_masks(cell)
        arr = andexec.mask_array(masks)
        tw = time.perf_counter()
        wsm = weights_shot_major(K)
        t_wsm = time.perf_counter() - tw
        tw = time.perf_counter()
        planes = planes_from_wsm(wsm, 100, W)
        t_planes = time.perf_counter() - tw
        pbw = int(h["v20"].split("|b")[1])
        b2bw = int(h["b2"].split("|b")[1])
        bo = h["b2_order"]
        andexec.set_popcount(int(h["b2_hs"]))
        ref = {}

        def check(c):
            c = np.asarray(c, np.int64).reshape(len(masks), -1)[:, :100]
            if "c" not in ref:
                ref["c"] = c
            assert np.array_equal(c, ref["c"]), "weighted counts mismatch"

        def b2_sparse():
            t = time.perf_counter()
            pb = andexec.AndPlan(masks, cell.n, closure=False, arr=arr)
            od = andexec.order_from_arr(arr, bo) if bo != "hyp" else \
                np.asarray(andexec.request_order(masks, bo, cell.support), np.int32)
            c, _ = andexec.run_b2_fused_weighted(cell.cols, K, pb, wsm, 100, max(b2bw, 64), th, order=od)
            del pb
            t = time.perf_counter() - t
            check(c)
            return t

        def b2_planes(blk):
            def f():
                t = time.perf_counter()
                pl = engine.no_sharing_plan(masks)
                _, wc, _ = engine.run(cell.cols, K, pl, blk, th, kernel=1, planes=planes)
                del pl
                t = time.perf_counter() - t
                check(wc)
                return t
            return f

        def v20():
            t = time.perf_counter()
            pl = andexec.AndPlan(masks, cell.n, arr=arr, threads=th)
            andexec.select(cell.cols, K, pl, pbw, 8 * MiB, cc=0.0)
            c, _ = andexec.run_weighted(cell.cols, K, pl, wsm, 100, pbw, th, reuse=1)
            del pl
            t = time.perf_counter() - t
            check(c)
            return t
        mk = {"B2": b2_sparse, "B2planes|b256": b2_planes(256), "B2planes|b1024": b2_planes(1024), "v20": v20}

        def run(k):
            t = mk[k]()
            _hb(i, len(names))
            return t
        order = []
        times = _interleave(mk, _rng(20261224, name, "W3"), run, order)
        med = {k: float(np.median(v)) for k, v in times.items()}
        bp = min(("B2planes|b256", "B2planes|b1024"), key=med.get)
        best_b2 = min(("B2", bp), key=med.get)
        r = dict(cell=name, wl="W3", order=order, masks=len(masks), k=K, pql_block=pbw, b2_block=b2bw, b2_order=bo,
                 b2_hs=int(h["b2_hs"]), planes_P=int(planes.shape[1]), secs_wsm=t_wsm, secs_planes=t_planes,
                 times=times, median=med, best_planes=bp, best_b2=best_b2)
        r["planes_over_sparse"], lo, hi = boot_ratio_ci(times[bp], times["B2"])
        r["ci_planes_over_sparse"] = [lo, hi]
        r["gain_v20_best_b2"], lo, hi = boot_ratio_ci(times[best_b2], times["v20"])
        r["ci_v20_best_b2"] = [lo, hi]
        r["gain_v20_sparse"], lo, hi = boot_ratio_ci(times["B2"], times["v20"])
        r["ci_v20_sparse"] = [lo, hi]
        r.update(wall=time.perf_counter() - t0, utc_end=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 commit=commit())
        print(json.dumps({k: v for k, v in r.items() if k != "times"}), flush=True)
        out["rows"].append(r)
        atomic_json(path, out)
        del wsm, planes


def _status(key):
    for line in open("/proc/self/status"):
        if line.startswith(key + ":"):
            return int(line.split()[1]) * 1024
    return -1


def mem_child(name, wl, system, th):
    ha = ha_rows(HA.split(","))
    h = ha[(name, wl)]
    cell = _cell({}, name)
    pbw = int(h["v20"].split("|b")[1])
    b2bw = int(h["b2"].split("|b")[1])
    bo = h["b2_order"]
    andexec.set_popcount(int(h["b2_hs"]))
    rec = dict(cell=name, wl=wl, system=system)
    if wl in ("W1", "W3"):
        masks = w1_masks(cell)
        arr = andexec.mask_array(masks)
        wsm = weights_shot_major(cell.k) if wl == "W3" else None
        rec["rss_before"] = rss0 = _status("VmRSS")
        open("/proc/self/clear_refs", "w").write("5")
        if system == "B2":
            if wl == "W3" or bo == "hyp":  # W3 orders are lex / loc / walk / hyp; hyp needs the support
                pb = andexec.AndPlan(masks, cell.n, closure=False, arr=arr)
                od = andexec.order_from_arr(arr, bo) if bo != "hyp" else \
                    np.asarray(andexec.request_order(masks, bo, cell.support), np.int32)
                if wl == "W3":
                    andexec.run_b2_fused_weighted(cell.cols, cell.k, pb, wsm, 100, max(b2bw, 64), th, order=od)
                else:
                    andexec.run_b2_fused(cell.cols, cell.k, pb, max(b2bw, 64), th, order=od)
            else:  # lex / loc / walk / nlex / nloc / grp: B2's session dispatch (as in H-a)
                s = backends.B2Session(cell, th, b2bw, order=bo, sym=True)
                s.counter(masks)
        else:
            if wl == "W3":
                pl = andexec.AndPlan(masks, cell.n, arr=arr, threads=th)
                andexec.select(cell.cols, cell.k, pl, pbw, 8 * MiB, cc=0.0)
                _, st = andexec.run_weighted(cell.cols, cell.k, pl, wsm, 100, pbw, th, reuse=1)
                rec["peak_arena_bytes"] = st.get("peak_arena_bytes")
            else:
                s = backends.PQLSession(cell, th, pbw, 8 * MiB, route="v4")
                s.counter(masks)
                rec["moment_packet_bytes"] = int(getattr(s, "_ret_bytes", 0))
    else:
        calls = record(cell, wl, th)
        rec["rss_before"] = rss0 = _status("VmRSS")
        open("/proc/self/clear_refs", "w").write("5")
        s = backends.B2Session(cell, th, b2bw, order=bo, sym=True) if system == "B2" else \
            backends.PQLSession(cell, th, pbw, 8 * MiB, route="v4")
        replay(calls, s)
        # only the budgeted moment packets (code review); the paper uses peak_extra_bytes (all memory)
        rec["moment_packet_bytes"] = int(getattr(s, "_ret_bytes", 0))
    rec["hwm"] = hwm = _status("VmHWM")
    rec["peak_extra_bytes"] = hwm - rss0
    rec["data_bytes"] = int(cell.cols.nbytes)
    print("MEMROW " + json.dumps(rec), flush=True)


def mem(tag, th, items):
    path, out = _out("mem", tag, th)
    done = {(r["cell"], r["wl"], r["system"]) for r in out["rows"]}
    for i, it in enumerate(items):
        name, wl = it.split(":")
        for system in ("B2", "v20"):
            if (name, wl, system) in done:
                continue
            p = subprocess.run([sys.executable, "-m", "pql.m2_tpc", "memchild", name, wl, system, str(th)],
                               capture_output=True, text=True, cwd=ROOT)
            rows = [json.loads(l[7:]) for l in p.stdout.splitlines() if l.startswith("MEMROW ")]
            if p.returncode or not rows:
                print(p.stdout[-2000:], p.stderr[-4000:], flush=True)
                raise SystemExit(f"memchild {it} {system} rc={p.returncode}")
            r = rows[0]
            r.update(utc_end=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), commit=commit())
            print(json.dumps(r), flush=True)
            out["rows"].append(r)
            atomic_json(path, out)
            _hb(i, len(items))


def _wwork_counts(cols, K, n, masks, th):
    """Work of the two weighted routes on one request family (B03 (i); counts only, no timing).
    a_x = sum over requests of c_y (shots whose XOR column is set: multiplicity rows the XOR route adds);
    a_a = sum over the distinct non-empty downward closure of m_z (multiplicity rows the AND route adds, each shared
    subset once); per_req_and = sum over requests of sum_{z subset y} m_z (AND additions without sharing);
    worse = requests with sum_{z subset y} m_z > c_y (the AND representation alone costs more for that request)."""
    from itertools import combinations
    arr = andexec.mask_array(masks)
    c, _ = andexec.direct(cols, K, arr, 256, th, op=0)
    plan = andexec.AndPlan(masks, n, closure=True, arr=arr, threads=th)
    tg = andexec.targets(plan)
    _, _, mz = andexec.run(cols, K, plan, 256, th, reuse=1, want_moments=True)
    m = dict(zip(tg, (int(v) for v in mz)))
    c = [int(v) for v in c]
    per_req, worse = 0, 0
    for y, cy in zip(masks, c):
        y = tuple(sorted(y))
        s_y = sum(m[z] for k in range(1, len(y) + 1) for z in combinations(y, k))
        per_req += s_y
        worse += s_y > cy
    assert per_req >= sum(c) and per_req >= sum(m.values()), "work invariant violated"
    return dict(requests=len(masks), closure=len(tg), closure_ratio=len(tg) / max(1, len(masks)), a_x=sum(c),
                a_a=sum(m.values()), a_ratio=sum(c) / max(1, sum(m.values())), per_req_and=per_req,
                worse=worse, worse_frac=worse / max(1, len(masks)))


def wwork(tag, th, names):
    """B03 (i): _wwork_counts on the W3 request family of each named cell (the W1 masks; W3 asks for them
    under 100 resamples)."""
    path, out = _out("wwork", tag, th)
    done = {r["cell"] for r in out["rows"]}
    cells = {}
    for i, name in enumerate(names):
        if name in done:
            continue
        cell = _cell(cells, name)
        t0 = time.perf_counter()
        r = dict(cell=name, wl="W3", **_wwork_counts(cell.cols, cell.k, cell.n, w1_masks(cell), th))
        r.update(secs=time.perf_counter() - t0, commit=commit())
        print(json.dumps(r), flush=True)
        out["rows"].append(r)
        atomic_json(path, out)
        done.add(name)
        _hb(i, len(names))


def _all_subsets_known(y, known, le2=False, wmax=12):
    """True iff every non-empty subset of y, y itself included, is in known (frozensets); le2: every single and pair is
    known (W2's first step). Requests above wmax count as not derivable."""
    from itertools import combinations
    if len(y) > wmax:
        return False
    return all((le2 and k <= 2) or frozenset(s) in known for k in range(1, len(y) + 1) for s in combinations(y, k))


def _walk_reads(batch):
    """Raw column reads of a prefix walk over one batch (model of the executor's trie route, code review
    #6): detector sequences walked in reverse; a distinct prefix of length >= 3 costs one read (it extends its kept
    parent), a distinct prefix of length 2 costs two (length-1 prefixes are not kept), a weight-1 request one."""
    pref = set()
    reads = 0
    for y in batch:
        t = tuple(reversed(y))
        if len(t) == 1:
            reads += 1
            continue
        for j in range(2, len(t) + 1):
            p = t[:j]
            if p not in pref:
                pref.add(p)
                reads += 2 if j == 2 else 1
    return reads


def overlap(tag, th, items):
    """T10: exploitable overlap of each item's native request sequence (no timing). Per item: requests and detector
    entries (column reads of independent counting) after the workload cache; walk_saving = 1 - prefix-walk reads /
    detector entries within each batch (_walk_reads); repeats = requests whose count of the same kind (parity / AND)
    was asked in an earlier batch; derivable = new requests of weight >= 2 answerable without reading data by the
    exact conversions: an AND count from the parity counts of all its non-empty subsets (itself included), a parity count
    from the AND counts of all its non-empty subsets (itself included); singles count for both kinds (equal).
    Pair overlap (T10): over the requests of weight >= 2 of each batch (after the workload cache),
    pair_occ = detector pairs contained in them (C(|y|,2) each), pair_distinct = distinct pairs per batch (summed),
    pair_within_saving = 1 - pair_distinct / pair_occ (pair occurrences that repeat a pair of the same batch; 0 when
    pair_occ = 0), and
    pair_cross_frac = share of the distinct pairs of a batch that a request of weight >= 2 of an earlier batch also
    contained (W2's first step, all pairs, is not counted as an earlier batch)."""
    from itertools import combinations
    path, out = _out("overlap", tag, th)
    done = {(r["cell"], r["wl"]) for r in out["rows"]}
    cells = {}
    for i, it in enumerate(items):
        name, wl = it.split(":")
        if (name, wl) in done:
            continue
        cell = _cell(cells, name)
        t0 = time.perf_counter()
        if wl in ("W1", "W3"):
            batches = [("c", [tuple(sorted(y)) for y in w1_masks(cell)])]
        else:
            andexec.set_popcount(0)
            batches = [(op, [tuple(sorted(y)) for y in m]) if op != "g" else ("g", None)
                       for op, m, _ in record(cell, wl, th)]
        kp, ka = set(), set()  # parity / AND counts known from earlier batches
        le2 = False  # W2's first step: AND counts of every single and pair
        R = E = reads = deriv = rep = w2p = 0
        pocc = pdist = pcross = 0
        prev_pairs = set()
        for op, m in batches:
            if op == "g":
                le2 = True
                continue
            for y in m:
                R += 1
                E += len(y)
                fy = frozenset(y)
                same, other = (kp, ka) if op == "c" else (ka, kp)
                if fy in same or (len(y) == 1 and fy in other) or (le2 and (len(y) == 1 or (op != "c" and len(y) == 2))):
                    rep += 1
                elif len(y) >= 2:
                    w2p += 1
                    if _all_subsets_known(y, other, le2 and op == "c"):
                        deriv += 1
            reads += _walk_reads(m)
            bp = set()
            for y in m:
                if len(y) >= 2:
                    for pr in combinations(y, 2):
                        pocc += 1
                        bp.add(pr)
            pdist += len(bp)
            pcross += len(bp & prev_pairs)
            prev_pairs |= bp
            (kp if op == "c" else ka).update(frozenset(y) for y in m)
            _hb()
        r = dict(cell=name, wl=wl, batches=sum(1 for b in batches if b[0] != "g"), requests=R, entries=E,
                 walk_reads=reads, walk_saving=1 - reads / max(1, E), repeats=rep, weight2plus_new=w2p,
                 derivable=deriv, derivable_frac=deriv / max(1, w2p), pair_occ=pocc, pair_distinct=pdist,
                 pair_within_saving=(1 - pdist / pocc) if pocc else 0.0, pair_cross_frac=pcross / max(1, pdist),
                 secs=time.perf_counter() - t0, commit=commit())
        print(json.dumps(r), flush=True)
        out["rows"].append(r)
        atomic_json(path, out)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "memov":  # T05 then T10 in one job; either failing fails the job (code review)
        th, rest = int(sys.argv[3]), sys.argv[4:]
        k = rest.index("--overlap")
        bad = 0
        for f, its in ((mem, rest[:k]), (overlap, rest[k + 1:])):
            try:
                f(sys.argv[2], th, its)
            except BaseException as e:  # noqa: BLE001 — report and continue with the other part
                print(f"FAILED {f.__name__}: {e!r}", flush=True)
                bad = 1
        sys.exit(bad)
    if mode == "memchild":
        mem_child(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]))
    else:
        {"reuse": reuse, "wbase": wbase, "mem": mem, "overlap": overlap, "wwork": wwork}[mode](sys.argv[2], int(sys.argv[3]), sys.argv[4:])
