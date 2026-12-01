"""D2 validation independent of the authors (derisk/PREREG.md): on a Stim cell with a known DEM, B0-W1 (Arms Alg. 3
as the pseudocode orders it) must recover the true hyperedge rates within 3 standard errors (Arms Eq. (41)) for
>= 95 % of hyperedges. Also runs B0-W3 (Takou Eq. (B8) hierarchy, no bootstrap floor) for the same check.
The true rate of a detector set is the probability that an odd number of the DEM's independent error mechanisms
with exactly that detector set fire. Writes derisk/results/D2_<cell>.json.
Usage: python -m pql.d2_validate stim:S1_p0.001"""
import json
import math
import os
import sys

import numpy as np
import stim

from pql import engine
from pql.d1 import ROOT, load
from pql.requests import gen


def true_rates(dem):
    out = {}
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        s = set()
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                s ^= {t.val}
        if not s:
            continue
        y = tuple(sorted(s))
        p = inst.args_copy()[0]
        q = out.get(y, 0.0)
        out[y] = q * (1 - p) + p * (1 - q)
    return out


def takou_b8(support, cache, k):
    """Takou App. B Eq. (B8): q_E = R_E^(1/2^(|E|-1)) / prod_{F in E<=4, E < F} q_F, estimated from |E| = 4 down."""
    sup = sorted([s for s in support if len(s) <= 4], key=lambda y: (-len(y), y))
    sset = set(sup)
    sup_of = {}
    for f in sup:
        for e in gen.subsets(f, proper=True):
            if e in sset:
                sup_of.setdefault(e, []).append(f)
    q, p, bad = {}, {}, 0
    for e in sup:
        log_r = 0.0
        ok = True
        for a in gen.subsets(e):
            m = 1.0 - 2.0 * cache.c[a] / k  # m_A = <prod s_i> = polarization of A
            if m <= 0:
                ok = False
                break
            log_r += (-1) ** (len(a) + 1) * math.log(m)
        if not ok:
            p[e] = 0.0
            bad += 1
            q[e] = 1.0
            continue
        val = log_r / 2 ** (len(e) - 1) - sum(math.log(q[f]) for f in sup_of.get(e, []))
        q[e] = math.exp(val)
        p[e] = (1 - q[e]) / 2
    return p, bad


def main(spec):
    cell = load(spec)
    c = stim.Circuit.from_file(os.path.join(cell.meta["dir"], "circuit_noisy_si1000.stim"))
    truth = true_rates(c.detector_error_model(decompose_errors=False))

    def counter(masks):
        return engine.run(cell.cols, cell.k, engine.no_sharing_plan(masks), 1024, 1)[0].astype(np.int64)

    log, psi, cache = gen.w1(cell.support, counter, cell.k, cell.name)
    theta = gen.theta_from_psi(psi)
    sup = list(truth)
    mom = engine.run(cell.cols, cell.k, engine.no_sharing_plan(sup), 1024, 1, op=1)[0]
    res = {}
    for name, est in (("B0-W1", theta), ("B0-W3", takou_b8(cell.support, cache, cell.k)[0])):
        within, z = 0, []
        for y, m in zip(sup, mom):
            mu = (1.0 + float(m)) / (2.0 + cell.k)
            sig = math.sqrt(mu * (1 - mu) / cell.k)
            zz = (est[y] - truth[y]) / sig
            z.append(zz)
            within += abs(zz) <= 3
        z = np.array(z)
        res[name] = dict(n=len(sup), frac_within_3se=within / len(sup), z_mean=float(z.mean()), z_sd=float(z.std()),
                         pass_95=bool(within / len(sup) >= 0.95))
    out = dict(cell=cell.name, k=cell.k, n=cell.n, support=len(sup), results=res,
               note="Eq. (41) standard error of the hyperedge moment, as Arms use it (Sec. III E)")
    json.dump(out, open(os.path.join(ROOT, "derisk", "results", f"D2_{cell.name}.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
