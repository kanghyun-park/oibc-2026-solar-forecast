"""v3 top-down model: one row per (hour, group). features = capacity-weighted means over the group's sites of the shared site x hour
inputs (layer A/B outputs, physics, forecasts) + group capacity; target = group energy / sum(cap * cf_clear) over sites with data.
prediction = ratio * sum(cap * cf_clear) (validation: over the sites that have truth, so it aligns with the scored sums).
usage: python topdown.py COMPFILE F1 F2 F3 F4 final"""

import sys, time, numpy as np, pandas as pd, lightgbm as lgb
import core as C

S = C.sites().set_index('site_id')
CAP = S.capacity_kw


def aggregate(fr, comp):
    fr = fr.copy()
    fr['g'] = comp.reindex(fr.site_id).to_numpy()
    cap = CAP.reindex(fr.site_id).to_numpy()
    fr['_w'] = cap
    fr['_den'] = cap * fr.ph_cf_cs.clip(lower=0).to_numpy()
    num = [c for c in fr.columns if c not in ('site_id', 't', 'energy', 'g', '_w', '_den') and fr[c].dtype.kind == 'f']
    X = fr[num].to_numpy('float32')
    ok = ~np.isnan(X)
    W = fr._w.to_numpy()[:, None]
    key = pd.MultiIndex.from_arrays([fr.t.to_numpy(), fr.g.to_numpy()])
    sx = pd.DataFrame(np.where(ok, X, 0) * W, index=key).groupby(level=[0, 1]).sum()
    sw = pd.DataFrame(ok * W, index=key).groupby(level=[0, 1]).sum()
    G = pd.DataFrame(sx.to_numpy() / np.maximum(sw.to_numpy(), 1e-9), index=sx.index, columns=num)
    G['gcap'] = fr.groupby(['t', 'g'])._w.sum().reindex(G.index).to_numpy()
    G['den'] = fr.groupby(['t', 'g'])._den.sum().reindex(G.index).to_numpy()
    G['y'] = fr.groupby(['t', 'g']).energy.sum(min_count=1).reindex(G.index).to_numpy()
    G = G.reset_index().rename(columns={'level_0': 't', 'level_1': 'g'})
    G['gB'] = (G.g == 'G2').astype('float32')
    return G


def run(compfile, fn, seeds=(0, 1, 2)):
    comp = pd.read_csv(compfile).set_index('site_id').group
    ftr = pd.read_parquet(C.CACHE / f'frame{C.TAG}_tr_{fn}.parquet')
    ftr = ftr[~C.outage_days(ftr)]  # training only
    tr = aggregate(ftr, comp)
    va = aggregate(pd.read_parquet(C.CACHE / f'frame{C.TAG}_va_{fn}.parquet'), comp)
    tr = tr[tr.den > 1]
    y = np.clip(tr.y / tr.den, 0, 1.5)
    h = C.kst_hour(tr.t.to_numpy())
    w = tr.den.to_numpy() * np.where((h >= 11) & (h <= 15), 3, 1) * np.where(tr.t >= C.T('2025-01-01 01:00'), 2.0, 1.0)
    F = [c for c in tr.columns if c not in ('t', 'g', 'y', 'den')]
    P = 0
    for s in seeds:
        m = lgb.LGBMRegressor(
            objective='l2',
            n_estimators=1500,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.5,
            reg_lambda=2.0,
            random_state=s,
            verbose=-1,
            n_jobs=16,
        ).fit(tr[F], y, sample_weight=w)
        P = P + np.clip(m.predict(va[F]), 0, 1.5) / len(seeds)
    fac = C.outage_factor(min(C.fold_bounds(fn)[0], C.OBS_END)) if C.CALIB else 1.0
    out = va[['t', 'g', 'y']].assign(pred=(P * va.den.to_numpy() * fac).astype('float64'))
    out.to_feather(C.OUT / f'TD_{fn}.feather')
    return out


if __name__ == '__main__':
    for fn in sys.argv[2:]:
        t0 = time.time()
        o = run(sys.argv[1], fn)
        print(f'[{fn}] top-down done {time.time() - t0:.0f}s rows {len(o)}', flush=True)
