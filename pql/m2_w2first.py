"""W2's first step as one AND batch in each counting layer (prereg/M2.md "W2 first-step note"; reviewer-driven, not a
hypothesis). W2 (Arms Alg. 4) starts with the AND counts of every single detector and every detector pair. In the
fixed-76 runs both systems take them from the same blocked NumPy Gram product (backends.gram_pair_moments, timed as
gram_median_s, not in the replay). Here the same counts are requested as ONE AND batch (singles + all pairs) from
  B2  : coordinate pre-pass like the replay's (orders lex / loc / nlex at block 256, one run each; then the best order at
        blocks 64 / 256 / 1024 and mask-parallel (0), one run each; configurations within 2x of the best are kept),
  v20 : PQLSession(route="v4") at session blocks 64 / 256 / 1024 (the frozen method, fresh session per run),
each kept series 1 warm-up + N_rep = min(20000, max(5, ceil(12 s / t_w))) runs (F12; t_w = B2's first warm-up),
interleaved in a seeded order; median; exactness: every answer equals the Gram product's counts.
Usage (timed numbers only under a machine-wide lock): python -m pql.m2_w2first <tag> <threads> <cell>..."""
import itertools, json, math, os, random, sys, time

import numpy as np

from pql import backends, m2_cells
from pql.d1 import ROOT, load

BETA = 8 << 20


def charged(sess, masks):
    t0 = sess.total_secs
    got = sess.moments(masks)
    return sess.total_secs - t0, got


def main(tag, threads, *names):
    th = int(threads)
    path = os.path.join(ROOT, "derisk", "results", "M2", f"w2first_{tag}.json")
    assert not os.path.exists(path), path
    out = {"tag": tag, "threads": th, "rows": []}
    rng = random.Random(20261201)
    for name in names:
        cell = load(m2_cells.SPECS[name])
        n = cell.n
        ids = list(range(n))
        masks = [(i,) for i in ids] + list(itertools.combinations(ids, 2))
        t0 = time.perf_counter()
        ci, cij = backends.gram_pair_moments(cell)
        gram_s = time.perf_counter() - t0
        iu = np.triu_indices(n, 1)
        ref = np.concatenate([ci, cij[iu]]).astype(np.int64)
        del cij

        def run(factory):
            sess = factory()
            t, got = charged(sess, masks)
            assert np.array_equal(np.asarray(got, np.int64), ref), (name, "mismatch")
            return t

        # B2 coordinate pre-pass (uncharged selection; charged times)
        pre = {}
        for o in ("lex", "loc", "nlex"):
            pre[(o, 256)] = run(lambda o=o: backends.B2Session(cell, th, 256, order=o, sym=True))
        bo = min(pre, key=pre.get)[0]
        for bw in (64, 1024, 0):
            pre[(bo, bw)] = run(lambda bw=bw: backends.B2Session(cell, th, bw, order=bo, sym=True))
        best = min(v for (o, _), v in pre.items() if o == bo)
        keep = [bw for (o, bw), v in pre.items() if o == bo and v <= 2 * best]
        fns = {f"B2|{bo}|b{bw}": (lambda bw=bw: backends.B2Session(cell, th, bw, order=bo, sym=True)) for bw in keep}
        for bw in (64, 256, 1024):
            fns[f"v20|b{bw}"] = lambda bw=bw: backends.PQLSession(cell, th, bw, BETA, route="v4")
        t_w = None
        times = {k: [] for k in fns}
        for k in fns:  # one warm-up each
            t = run(fns[k])
            if t_w is None and k.startswith("B2"):
                t_w = t
        nrep = min(int(os.environ.get("W2F_NREP_MAX", "20000")), max(5, math.ceil(12.0 / t_w)))
        order = [k for k in fns for _ in range(nrep)]
        rng.shuffle(order)
        for k in order:
            times[k].append(run(fns[k]))
        med = {k: float(np.median(v)) for k, v in times.items()}
        b2k = min((k for k in med if k.startswith("B2")), key=med.get)
        pk = min((k for k in med if k.startswith("v20")), key=med.get)
        row = dict(cell=name, wl="W2", step="first", n=n, masks=len(masks), gram_s=gram_s, prepass=
                   {f"{o}|b{bw}": v for (o, bw), v in pre.items()}, b2_order=bo, n_rep=nrep, median=med, b2=b2k,
                   pql=pk, gain=med[b2k] / med[pk], times=times)
        out["rows"].append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "times"}), flush=True)
        json.dump(out, open(path, "w"), indent=1)
        del masks, ref


if __name__ == "__main__":
    main(*sys.argv[1:])
