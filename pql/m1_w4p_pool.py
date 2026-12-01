"""M1-A6: W4p on R1-d3X-pool2 (patch q6_7, X basis, 838 two-round frames x 5e4 = 4.19e7 shots, n = 16).
(1) validation: w4p (B2 counter, engine weight <= 8) vs pyGSTi's own lattice search, mask for mask;
(2) exploratory single-thread replay of the recorded request sequence: B2 / PQL / conversion-only at blocks 256, 1024.
Untimed (single thread, nice 10)."""
import json, os, sys, time
import numpy as np
from pql import backends, cells
from pql.d1 import ROOT, atomic_json, commit
from pql.m1_timed import Recorder, replay
from pql.m1_w4p import pygsti_masks
from pql.requests import gen

MiB = 1 << 20


def counts_dict_fast(cell):
    """{bitstring (char i = detector i): count} from the packed shot rows (n <= 16: one bincount)."""
    assert cell.n <= 16
    raw = cell.raw.astype(np.uint32)
    code = raw[:, 0] | (raw[:, 1] << 8) if raw.shape[1] > 1 else raw[:, 0]
    cnt = np.bincount(code, minlength=1 << cell.n)
    return {"".join("1" if (c >> i) & 1 else "0" for i in range(cell.n)): int(v) for c, v in enumerate(cnt) if v}


def main(patch="q6_7"):
    t0 = time.perf_counter()
    cell = cells.pooled(3, "X", 2, patch=patch)
    t_build = time.perf_counter() - t0
    print("cell", cell.name, cell.n, cell.k, "built in %.1fs" % t_build, flush=True)
    # exact counter from the 2^n outcome histogram (n = 16): parity count of y = sum of counts of odd-overlap outcomes
    raw = cell.raw.astype(np.uint32)
    hist = np.bincount(raw[:, 0] | (raw[:, 1] << 8), minlength=1 << cell.n).astype(np.int64)
    codes = np.arange(1 << cell.n, dtype=np.uint32)

    def hcount(masks):
        out = np.empty(len(masks), np.int64)
        for i, y in enumerate(masks):
            ym = np.uint32(sum(1 << d for d in y))
            out[i] = int(hist[(np.bitwise_count(codes & ym) & 1).astype(bool)].sum())
        return out

    class _Rec:
        calls = []

        def counter(self, m):
            m = list(m); r = hcount(m); self.calls.append(("c", m, r)); return r
    rec = _Rec()
    t0 = time.perf_counter()
    log, ev, cache = gen.w4p(cell.n, cell.k, rec.counter, max_weight=cell.n, cell=cell.name)
    t_w4p = time.perf_counter() - t0
    t0 = time.perf_counter()
    theirs = pygsti_masks(counts_dict_fast(cell))
    t_py = time.perf_counter() - t0
    ours = set(ev)
    byw = lambda S: {w: sum(1 for a in S if len(a) == w) for w in range(1, 17) if any(len(a) == w for a in S)}
    reqw = byw(set(cache.c))
    out = dict(note="M1-A6 W4p on R1-d3X-pool2", patch=patch, n=cell.n, k=cell.k, equal=ours == theirs,
               only_ours=sorted(ours - theirs), only_pygsti=sorted(theirs - ours), events=byw(ours),
               requests_by_weight=reqw, n_calls=len(rec.calls), levels=log.summary(), alive=log.extra["alive"],
               t_build=t_build, t_w4p_b2=t_w4p, t_pygsti_search=t_py, commit=commit())
    print(json.dumps({k: v for k, v in out.items() if k != "levels"}), flush=True)
    path = os.path.join(ROOT, "derisk", "results", "M1", "w4p_pool_validate.json")
    atomic_json(path, out)
    times = {}
    if max(len(y) for y in cache.c) > 8:
        print("max request weight > 8: no engine replay (exploratory timing skipped)", flush=True)
        return
    for nm, f in {"B2_256": lambda: backends.B2Session(cell, 1, 256), "B2_1024": lambda: backends.B2Session(cell, 1, 1024),
                  "PQL_256": lambda: backends.PQLSession(cell, 1, 256, 8 * MiB),
                  "PQL_1024": lambda: backends.PQLSession(cell, 1, 1024, 8 * MiB),
                  "conv_256": lambda: backends.PQLSession(cell, 1, 256, 8 * MiB, reuse=0)}.items():
        best = None
        for _ in range(2):
            s = f()
            replay(rec.calls, s)
            best = s if best is None or s.total_secs < best.total_secs else best
        times[nm] = dict(total=best.total_secs, count=best.count_secs, plan=best.plan_secs,
                         gated=getattr(best, "gated", None))
        print(nm, json.dumps(times[nm]), flush=True)
    out["explore_st"] = times
    atomic_json(path, out)


if __name__ == "__main__":
    main(*sys.argv[1:])
