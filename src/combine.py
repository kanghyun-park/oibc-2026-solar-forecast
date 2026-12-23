"""v3 combination at the group-sum level (the submitted quantity): bottom-up GBDT (layer C), spatio-temporal NN, top-down GBDT.
Weights: non-negative, sum 1, on a 0.05 simplex grid, chosen on the pooled F1..F4 validation windows (local scorer). Then the final
year is built with the same weights -> submission folder (forecast.csv, composition.csv, manifest.json).
usage: python combine.py CNAME[,CNAME2..] COMPFILE OUTDIR  (several layer-C runs allowed; members = each C run + NN + top-down)
"""

import sys, json, itertools, numpy as np, pandas as pd
import core as C

cname, compfile, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
comp = pd.read_csv(compfile).set_index('site_id').group
SMP = C.smp()


def gsum(o, truth=True):
    x = o.assign(g=comp.reindex(o.site_id).to_numpy())
    if truth:
        x = x.dropna(subset=['energy'])
    return x.groupby(['t', 'g']).agg(pred=('pred', 'sum'), y=('energy', 'sum')).reset_index()


CN = cname.split(',')
NAMES = [f'bu_{c}' for c in CN] + ['td']
FILE = lambda c: f'{c}' if c.startswith('NN') else f'C_{c}'


def members(fn):
    m = gsum(pd.read_feather(C.OUT / f'{FILE(CN[0])}_{fn}.feather'), fn != 'final').rename(
        columns={'pred': f'bu_{CN[0]}'}
    )
    for c in CN[1:]:
        m = m.merge(
            gsum(pd.read_feather(C.OUT / f'{FILE(c)}_{fn}.feather'), fn != 'final')[['t', 'g', 'pred']].rename(
                columns={'pred': f'bu_{c}'}
            ),
            on=['t', 'g'],
            how='left',
        )
    td = pd.read_feather(C.OUT / f'TD_{fn}.feather')[['t', 'g', 'pred']].rename(columns={'pred': 'td'})
    m = m.merge(td, on=['t', 'g'], how='left')
    for c in NAMES[1:]:
        m[c] = m[c].fillna(m[NAMES[0]])
    h = C.kst_hour(m.t.to_numpy())
    m['w'] = 0.1 * m.t.map(SMP).to_numpy() * np.where((h >= 11) & (h <= 15), 3, 1)
    return m


def blendp(m, w):
    return sum(wi * m[n] for wi, n in zip(w, NAMES))


def pen(m, w):
    p = blendp(m, w)
    return float((m.w * (p - m.y).abs()).sum())


F = {fn: members(fn) for fn in ('F1', 'F2', 'F3', 'F4')}
STEP = 20 if len(NAMES) <= 4 else 10
grid = [np.array(x) / STEP for x in itertools.product(range(STEP + 1), repeat=len(NAMES)) if sum(x) == STEP]
tot = {tuple(w): sum(pen(F[f], w) for f in F) for w in grid}
wbest = np.array(min(tot, key=tot.get))
print('per-fold penalty (만원):')
for nm, w in [(n, np.eye(len(NAMES))[i]) for i, n in enumerate(NAMES)] + [(f'blend {wbest.round(2).tolist()}', wbest)]:
    r = {f: pen(F[f], np.array(w)) / 1e4 for f in F}
    print(f'  {nm:28s}', ' '.join(f'{f} {v:8,.0f}' for f, v in r.items()), f'| sum {sum(r.values()):9,.0f}')

# final year
m = members('final')
p = blendp(m, wbest)
axis = pd.read_csv(C.DATA / 'smp.csv')
axis['t'] = C.t_of(pd.to_datetime(axis.ts))
rows = []
for g in ('G1', 'G2'):
    s = (
        pd.Series(p[m.g == g].to_numpy(), index=m.t[m.g == g].to_numpy())
        .reindex(axis.t.to_numpy())
        .fillna(0.0)
        .clip(lower=0)
    )
    rows.append(pd.DataFrame({'group': g, 'ts': axis.ts.to_numpy(), 'forecast_kwh': s.to_numpy().round(4)}))
out = C.ROOT / 'submissions' / outdir
out.mkdir(parents=True, exist_ok=True)
pd.concat(rows).to_csv(out / 'forecast.csv', index=False)
comp.rename('group').reset_index().to_csv(out / 'composition.csv', index=False)
json.dump(
    dict(
        weights={n: float(w) for n, w in zip(NAMES, wbest)},
        layer_c=cname,
        composition=compfile,
        annual_GWh=round(float(p.sum()) / 1e6, 3),
    ),
    open(out / 'manifest.json', 'w'),
    indent=1,
)
print('written', out, 'annual GWh', round(float(p.sum()) / 1e6, 3))
