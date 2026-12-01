"""Single source of every number in the paper (the self-check headline table): reads the committed result files
and writes paper/numbers.tex as \\newcommand macros. A value whose source is incomplete is written as \\pend{name}
(rendered visibly; never a guess). Usage (repo root): python tools/make_numbers.py"""
import json, math, os, sys
sys.path.insert(0, '.')
from pql.m2_cells import SEALED

M2 = 'derisk/results/M2'
CN = {'R1-d5_at_q6_5-Z-r13': 'R1-d5Z-r13', 'R1-d7_at_q6_7-X-r13': 'R1-d7X-r13', 'R1-d7_at_q6_7-Z-r13': 'R1-d7Z-r13',
      'S1_p0.002': 'S1-p002', 'S2_d15': 'S2', 'S2_d15_K1e7': 'S2-K1e7', 'S3_d21': 'S3', 'S1_p0.001': 'S1',
      'S4_p0.001': 'S4'}
out = {}


def g(xs):
    return math.exp(sum(map(math.log, xs)) / len(xs))


def rows(*tags):
    d = {}
    for t in tags:
        p = f'{M2}/timed_{t}.json'
        if os.path.exists(p):
            for r in json.load(open(p))['rows']:
                d[(r['cell'], r['wl'])] = r
    return d


cls = json.load(open(f'{M2}/classify_m2.json'))['rows']
CELLS = [(CN.get(c['cell'], c['cell']), c['workload']) for c in cls]
HO = {(CN.get(c['cell'], c['cell']), c['workload']) for c in cls if c.get('high_order')}


def ha(prefix, arm, tags):
    d = rows(*tags)
    have = [k for k in CELLS if k in d and d[k].get(f'gain_{arm}')]
    complete = len(have) == len(CELLS)
    for view, sel in (('All', lambda k: True), ('Sealed', lambda k: k[0] in SEALED)):
        ks = [k for k in CELLS if sel(k)]
        out[f'{prefix}{view}N'] = str(len(ks))
        out[f'{prefix}{view}TwoN'] = str(sum(1 for k in ks if k in HO))
        if not complete:
            for s in ('One', 'Two', 'Three', 'ThreeCell', 'Wins', 'Max', 'OneK', 'ThreeK'):
                out[f'{prefix}{view}{s}'] = None
            continue
        gs = {k: d[k][f'gain_{arm}'] for k in ks}
        ho = [gs[k] for k in ks if k in HO]
        mn = min(ks, key=gs.get)
        out[f'{prefix}{view}One'] = f'{g(list(gs.values())):.2f}'
        out[f'{prefix}{view}Two'] = f'{g(ho):.2f}'
        out[f'{prefix}{view}Three'] = f'{gs[mn]:.3f}'
        out[f'{prefix}{view}ThreeCell'] = f'{mn[0]} {mn[1]}'
        out[f'{prefix}{view}N'] = str(len(ks))
        out[f'{prefix}{view}TwoN'] = str(len(ho))
        out[f'{prefix}{view}Wins'] = str(sum(1 for v in gs.values() if v > 1.0))
        out[f'{prefix}{view}Max'] = f'{max(gs.values()):.1f}'
        gk = [d[k].get(f'gain_{arm}_b2kernel') for k in ks]
        if all(v is not None for v in gk):
            out[f'{prefix}{view}OneK'] = f'{g(gk):.2f}'
            out[f'{prefix}{view}ThreeK'] = f'{min(gk):.3f}'
    out[f'{prefix}Have'] = str(len(have))


ha('Ha', 'v20', ['hav20a', 'hav20b', 'hav20r'])
ha('Hn', 'v19', ['hav19a', 'hav19ar', 'hav19b'])
# P7 (26 tuning cells)
p7 = json.load(open(f'{M2}/timed_p7s2.json'))['rows']
TH = {k for k in HO if k[0] not in SEALED}
gp = {(r['cell'], r['wl']): r['gain_v20'] for r in p7}
out['PsevOne'] = f'{g(list(gp.values())):.2f}'
out['PsevTwo'] = f'{g([v for k, v in gp.items() if k in HO]):.2f}'
out['PsevThree'] = f'{min(gp.values()):.3f}'
out['PsevN'] = str(len(gp))

# H-b (iii): per-call route estimates vs charged time, the frozen method at its best block, unweighted cells
import statistics as stt
d20 = rows('hav20a', 'hav20b', 'hav20r')
cellmed, byroute = [], {}
for k, r in d20.items():
    if k[1] == 'W3' or not r.get('v20'):
        continue
    blk = r['v20'].split('|')[1]
    pr = [p for p in r.get('preds', []) if p[0] == 'v20' and p[1] == blk and p[2] in ('direct', 'trie', 'proj', 'pairs')
          and p[3] and p[4] > 0]
    if pr:
        cellmed.append(stt.median(abs(math.log2(p[3] * 1e-9 / p[4])) for p in pr))
        for p in pr:
            byroute.setdefault(p[2], []).append(math.log2(p[3] * 1e-9 / p[4]))
out['HbEstN'] = str(len(cellmed))
out['HbEstOk'] = str(sum(1 for v in cellmed if v <= 0.5))
out['HbEstMed'] = f'{stt.median(cellmed):.2f}'
out['HbEstMedF'] = f'{2 ** stt.median(cellmed):.2f}'
# W2's first step (all pair AND counts by the shared blocked Gram product), timed separately (gram_median_s)
_gr = [r['gram_median_s'] for t in ('hav20a', 'hav20b') for r in json.load(open(f'{M2}/timed_{t}.json'))['rows']
       if r['wl'] == 'W2' and r.get('gram_median_s')]
out['GramMin'], out['GramMax'] = f'{min(_gr):.2f}', f'{max(_gr):.0f}'
out['HbEstPlainFactor'] = f'{2 ** stt.median(byroute["direct"]):.1f}'
import ast
walk = []
for k, r in d20.items():  # physical prefix walks only (W1 single-batch cells whose signature is trie / gtrie)
    if k[1] != 'W1' or not r.get('v20'):
        continue
    sg = ast.literal_eval(r['sigs'][r['v20']])
    if sg[2] and sg[2][0][0] in ('trie', 'gtrie'):
        blk = r['v20'].split('|')[1]
        walk += [math.log2(p[3] * 1e-9 / p[4]) for p in r.get('preds', []) if p[0] == 'v20' and p[1] == blk
                 and p[2] == 'trie' and p[3] and p[4] > 0]
out['HbEstTrieFactor'] = f'{2 ** -stt.median(walk):.1f}'

r2w1 = [r['gain_v20'] for k, r in d20.items() if k[0].startswith('R2-') and k[1] == 'W1' and r.get('gain_v20')]
out['RtwoWoneMin'] = f'{min(r2w1):.2f}' if r2w1 else None
out['RtwoWoneMax'] = f'{max(r2w1):.2f}' if r2w1 else None
CELLG = {f'{k[0]}:{k[1]}': f"{r['gain_v20']:.2f}" for k, r in d20.items() if r.get('gain_v20')}

# H-b (ii): per-call oracle (envelope of fixed-route sessions) on the five small tuning workloads (oracle_hb20o.log)
orc = {}
if os.path.exists(f'{M2}/oracle_hb20o.log'):
    for ln in open(f'{M2}/oracle_hb20o.log'):
        k, _, js = ln.partition(' ')
        if js.startswith('{'):
            orc[k] = json.loads(js)
ok5 = len(orc) == 5
med = [v['median_oracle_over_pql'] for v in orc.values()]
tot = [v['total_oracle_over_pql'] for v in orc.values()]
out['HbOrN'] = str(len(orc)) if ok5 else None
out['HbOrMedMin'] = f'{min(med):.2f}' if ok5 else None
out['HbOrMedMax'] = f'{max(med):.2f}' if ok5 else None
out['HbOrTotMin'] = f'{min(tot):.2f}' if ok5 else None
out['HbOrTotMax'] = f'{max(tot):.2f}' if ok5 else None
out['HbOrMet'] = str(sum(1 for x in med if x >= 0.95)) if ok5 else None

# H-b (i): fixed routes vs the frozen method at its best H-a block (hb_hb20.json; complete = every item of hb20_items.txt)
hbr = json.load(open(f'{M2}/hb_hb20.json'))['rows'] if os.path.exists(f'{M2}/hb_hb20.json') else []
want = open(f'{M2}/hb20_items.txt').read().split() if os.path.exists(f'{M2}/hb20_items.txt') else []
hbr = [r for r in hbr if r.get('ratio_bestfixed_over_v20')]
NOTRUN = {'S3:W4'}  # the driver stopped on its last item (CRLF in hb20_items.txt); not re-run
okb = len(want) > 0 and {f"{r['cell']}:{r['wl']}" for r in hbr} >= set(want) - NOTRUN
rat = {(r['cell'], r['wl']): r['ratio_bestfixed_over_v20'] for r in hbr}
multi = [v for k, v in rat.items() if k[1] in ('W2', 'W4')]
one = [v for k, v in rat.items() if k[1] == 'W1']
mn = min(rat, key=rat.get) if rat else None
out['HbN'] = str(len(rat)) if okb else None
out['HbWithin'] = str(sum(1 for v in rat.values() if v >= 1 / 1.10)) if okb else None
out['HbGeo'] = f'{g(list(rat.values())):.2f}' if okb else None
out['HbGeoMulti'] = f'{g(multi):.2f}' if okb else None
out['HbMultiN'] = str(len(multi)) if okb else None
out['HbGeoOne'] = f'{g(one):.2f}' if okb else None
out['HbOneN'] = str(len(one)) if okb else None
out['HbMin'] = f'{rat[mn]:.2f}' if okb else None
out['HbMinCell'] = f'{mn[0]} {mn[1]}' if okb else None
out['HbMaxMulti'] = f'{max(multi):.2f}' if okb and multi else None
out['HbBestDirect'] = str(sum(1 for r in hbr if r['best_fixed'] == 'direct')) if okb else None
sc = [(r['gain_b2sc'], r['gain_v20']) for r in hbr if r.get('gain_b2sc') and r['wl'] in ('W2', 'W4')]
out['HbScGeo'] = f'{g([a for a, b in sc]):.2f}' if okb and sc else None
out['HbScPql'] = f'{g([b for a, b in sc]):.2f}' if okb and sc else None
out['HbScN'] = str(len(sc)) if okb else None
scr = [r['median']['B2sc'] / r['median']['v20'] for r in hbr if r.get('gain_b2sc') and r['wl'] in ('W2', 'W4')]
out['HbScFaster'] = str(sum(1 for x in scr if x < 1)) if okb else None
out['HbScWorst'] = f'{min(scr):.2f}' if okb and scr else None
out['HbScBest'] = f'{max(scr):.1f}' if okb and scr else None
out['HbScWorstInv'] = f'{1 / min(scr):.2f}' if okb and scr else None
fx = {}
for r in hbr:
    for a in ('direct', 'pairs', 'trie', 'proj', 'and_keep', 'and_nokeep'):
        if r['median'].get(a):
            fx.setdefault(a, []).append(r['median'][a] / r['median']['v20'])
for a, nm in (('direct', 'Plain'), ('pairs', 'Pairs'), ('trie', 'Trie'), ('proj', 'Proj')):
    out[f'HbFix{nm}Geo'] = f'{g(fx[a]):.2f}' if okb else None
    out[f'HbFix{nm}Max'] = f'{max(fx[a]):.1f}' if okb else None
out['HbFixAndMax'] = f"{max(fx['and_keep'] + fx['and_nokeep']):.0f}" if okb else None
out['HbFixAndGeoMin'] = f"{min(g(fx['and_keep']), g(fx['and_nokeep'])):.1f}" if okb else None
from collections import Counter as _C
bf = _C(r['best_fixed'] for r in hbr)
out['HbBestPlain'] = str(bf['direct']) if okb else None
out['HbBestTrie'] = str(bf['trie']) if okb else None
out['HbBestPairs'] = str(bf['pairs']) if okb else None
out['HbBestProj'] = str(bf['proj']) if okb else None
with open('paper/numbers.tex', 'w', encoding='utf-8', newline='\n') as f:
    f.write('% generated by tools/make_numbers.py from committed result files; do not edit\n')
    f.write('\\providecommand{\\pend}[1]{\\textbf{\\textcolor{red}{[#1]}}}\n')
    # \cg{cell}{workload}: the frozen method's speed-up on one cell (point estimate)
    f.write('\\providecommand{\\cg}[2]{\\ifcsname gain:#1:#2\\endcsname\\csname gain:#1:#2\\endcsname'
            '\\else\\pend{#1 #2}\\fi}\n')
    for k, v in sorted(CELLG.items()):
        f.write(f'\\expandafter\\def\\csname gain:{k}\\endcsname{{{v}}}\n')
    for k, v in sorted(out.items()):
        f.write(f'\\newcommand{{\\{k}}}{{{v if v is not None else chr(92) + "pend{" + k + "}"}}}\n')
        if (k[-3:] in ('One', 'Two') or k.endswith('OneK')) and v is not None:
            f.write(f'\\newcommand{{\\{k}X}}{{{v}$\\times$}}\n')
        elif k[-3:] in ('One', 'Two') or k.endswith('OneK'):
            f.write(f'\\newcommand{{\\{k}X}}{{\\pend{{{k}}}}}\n')
print(json.dumps(out, indent=1))
