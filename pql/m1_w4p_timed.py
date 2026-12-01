"""prereg M1-A7: the timed W4p cell (d5pool5) under a machine-wide lock. The request sequence is recorded once (B2 counter,
untimed) and replayed by every arm configuration: B2, PQL route pauto ("pauto", projected execution, M1-A9), PQL
route auto ("auto", the trie walk of M1-A7), the AND route alone
("PQL", the M1-A5 method) and conversion-only ("conv"), each at blocks {64, 256, 1024} x popcount {lookup, Harley-Seal};
1 warm-up + 5, interleaved seeded order (seed 20261205), every arm at its best median; ratio B2 / auto with a bootstrap
95 % CI. B2's request order (lex / loc / walk) from a pre-pass (M1-A8). Needs PQL_KMAXW=16. Usage: python -m pql.m1_w4p_timed <tag> <threads>"""
import json, os, random, sys, time
from pql import andexec, backends
from pql.d1 import ROOT, atomic_json, commit
from pql.m1_timed import Recorder, replay, timed, b2_prepass, BLOCKS, SYM, B2_GRP, settle
from pql.m1_w4p_explore import make
from pql.requests import gen

MiB = 1 << 20
assert andexec.MAXW == 16


def main(tag, th):
    cname = os.environ.get("W4P_CELL", "d5pool5")  # d5slice only for smoke tests
    cell = make(cname)
    settle_s = settle()  # F7 settle rule (with M2_F8 = 1)
    andexec.set_popcount(0)
    rec = Recorder(backends.B2Session(cell, th, 256))
    t0 = time.perf_counter()
    log, ev, cache = gen.w4p(cell.n, cell.k, rec.counter, max_weight=16, cell=cname)
    record_s = time.perf_counter() - t0
    calls = rec.calls

    def mk(factory, hs):
        def f():
            andexec.set_popcount(hs)
            sess = factory()
            t, _ = replay(calls, sess)
            if not hasattr(f, "sig"):
                f.sig = (backends.phys_signature(sess), hs)  # F7: from the warm-up (uncharged bookkeeping)
            if isinstance(sess, backends.B2Session):
                return t, sess.count_secs  # M1-A11: (charged = symmetric if SYM, kernel-only)
            return t
        return f
    # M1-A8: B2's request order from a pre-pass over (order, block, popcount)
    pre_f = {}
    for o in ("lex", "loc", "walk", "nlex", "nloc") + B2_GRP:  # + B2's native raw-mask pass; + 'grp' (F7)
        for hs in (0, 1):
            for bw in BLOCKS + (0,):  # + the mask-parallel variant
                pre_f[(o, f"{bw}|hs{hs}")] = mk(lambda bw=bw, o=o: backends.B2Session(cell, th, bw, order=o, sym=SYM),
                                                hs)
    bo, pre = b2_prepass(pre_f)
    fns = {}
    V4N = os.environ.get("M1_V4_NAME", "v8")  # M1-A19: v9 in run 8
    for hs in (0, 1):
        for bw in BLOCKS + (0,):
            sfx = f"b{bw}|hs{hs}"
            if bw == 0:  # mask-parallel: B2 only (PQL's routes use their own parallel modes)
                fns[f"B2|{sfx}"] = mk(lambda: backends.B2Session(cell, th, 0, order=bo, sym=SYM), hs)
                continue
            fns[f"B2|{sfx}"] = mk(lambda bw=bw: backends.B2Session(cell, th, bw, order=bo, sym=SYM), hs)
            fns[f"auto|{sfx}"] = mk(lambda bw=bw: backends.PQLSession(cell, th, bw, 8 * MiB, route="auto"), hs)
            fns[f"pauto|{sfx}"] = mk(lambda bw=bw: backends.PQLSession(cell, th, bw, 8 * MiB, route="pauto"), hs)
            fns[f"PQL|{sfx}"] = mk(lambda bw=bw: backends.PQLSession(cell, th, bw, 8 * MiB), hs)
            fns[f"{V4N}|{sfx}"] = mk(lambda bw=bw: backends.PQLSession(cell, th, bw, 8 * MiB, route="v4"), hs)  # M1-A18 / A19
            fns[f"conv|{sfx}"] = mk(lambda bw=bw: backends.PQLSession(cell, th, bw, 8 * MiB, reuse=0), hs)
    t1 = time.perf_counter()
    r = timed(fns, random.Random(20261205))
    andexec.set_popcount(0)
    r.update(b2_order=bo, b2_prepass=pre, sym=SYM, settle_s=settle_s)
    r.update(cell=cname, wl="W4p", n=cell.n, k=cell.k, requests=len(cache.c), events=len(ev), n_calls=len(calls),
             record_s=record_s, timed_wall=time.perf_counter() - t1, threads=th,
             utc_end=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), commit=commit())
    print(json.dumps({k: v for k, v in r.items() if k != "times"}), flush=True)
    atomic_json(os.path.join(ROOT, "derisk", "results", "M1", f"w4p_timed_{tag}.json"), r)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
