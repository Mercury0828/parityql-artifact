"""M2 v20 confirmation (F12) on the fixed 76 (prereg/M2.md §2 H-a; F7 views): rows of hav20a with the void stages replaced by
hav20r (if any), plus hav20b (S3). Compared with v16's registered ha1/ha1b rows (cross-block, reported only)."""
import json, math, sys
sys.path.insert(0, '.')
from pql.m2_cells import SEALED
L = lambda t: {(r['cell'], r['wl']): r for r in json.load(open(f'derisk/results/M2/timed_{t}.json'))['rows']}
import os
rows = {**L('hav20a'), **(L('hav20r') if os.path.exists('derisk/results/M2/timed_hav20r.json') else {}), **L('hav20b')}
v16 = {**L('ha1'), **L('ha1b')}
cls = json.load(open('derisk/results/M2/classify_m2.json'))['rows']
CN = {'R1-d5_at_q6_5-Z-r13': 'R1-d5Z-r13', 'R1-d7_at_q6_7-X-r13': 'R1-d7X-r13', 'R1-d7_at_q6_7-Z-r13': 'R1-d7Z-r13', 'S1_p0.002': 'S1-p002', 'S2_d15': 'S2', 'S2_d15_K1e7': 'S2-K1e7', 'S3_d21': 'S3', 'S1_p0.001': 'S1', 'S4_p0.001': 'S4'}
for c in cls: c['cell'] = CN.get(c['cell'], c['cell'])
HO = {(c['cell'], c['workload']) for c in cls if c.get('high_order')}
IN = {(c['cell'], c['workload']) for c in cls}
name = {'S1_p0.001': 'S1', 'S4_p0.001': 'S4'}
ds = lambda k: name.get(k[0], k[0])
g = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float('nan')
print('rows', len(rows), 'classified', len(IN), 'high-order', len(HO), 'missing', sorted(IN - set(rows)))
allg = {k: r['gain_v20'] for k, r in rows.items()}
for view, sel in (('all', lambda k: True), ('sealed', lambda k: ds(k) in SEALED)):
    ks = [k for k in allg if sel(k)]
    ho = [k for k in ks if k in HO]
    mn = min(ks, key=lambda k: allg[k])
    print(f"{view:6s} n={len(ks)} H-a1 {g([allg[k] for k in ks]):.3f}  H-a2 n={len(ho)} {g([allg[k] for k in ho]):.3f}  "
          f"H-a3 min {mn} {allg[mn]:.3f} {'met' if allg[mn] >= 1/1.05 else 'NOT met'}")
    v = [k for k in ks if k in v16]
    print(f"        v16 (ha1) same cells: H-a1 {g([v16[k]['gain_v16'] for k in v]):.3f} H-a2 {g([v16[k]['gain_v16'] for k in v if k in HO]):.3f}")
print('below 1.0 / vs v16 ratio < 0.85:')
for k in sorted(allg, key=allg.get):
    r16 = v16.get(k, {}).get('gain_v16')
    if allg[k] < 1.0 or (r16 and allg[k] / r16 < 0.85):
        print(f"  {k[0]:13s} {k[1]} v20 {allg[k]:.3f} {[round(x, 2) for x in rows[k]['ci_v20']]} v16 {r16 and round(r16, 3)} "
              f"{'sealed' if ds(k) in SEALED else 'tuning'}")
