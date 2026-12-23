"""v3 layer A - regional weather model. external forecasts (same for all sites) -> observed regional clear-sky index / cloud.
Per cutoff: rows <= cutoff get out-of-fold predictions (4 interleaved week blocks), later rows get the full-fit model.
All-source models are trained twice (with / without LDAPS); the output column uses the LDAPS version where LDAPS exists, else the
no-LDAPS version (LDAPS stops 2026-03-31). Per-source models (cams / ecmwf / gefs / gfs / ldaps) for the two national targets.
usage: python layer_a.py F1 F2 F3 F4 final"""

import sys, time, numpy as np, pandas as pd, lightgbm as lgb
import core as C, ext, targets

PRM = dict(
    objective='l2',
    n_estimators=500,
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.5,
    reg_lambda=2.0,
    verbose=-1,
    n_jobs=int(__import__('os').environ.get('V3_NJ', '16')),
    random_state=int(__import__('os').environ.get('V3_SEED', '0')),
)
SRC = {
    'om': ('om_',),
    'ec0': ('ec0_',),
    'gfsf': ('gfsf_',),
    'ecr': ('ecr_',),
    'prov': ('pr_',),
    'kma': ('kg_', 'kf_'),
    'cams': ('cams_',),
    'ecmwf': ('ecmwf_', 'ecmwfpl_', 'ecmwfrad_', 'ens_'),
    'gefs': ('gefs_', 'gefsm_', 'gefsc_', 'gefsc27_', 'gefsc33_', 'aer_'),
    'gfs': ('gfs_', 'gfsx_', 'gfscw_', 'gfss_'),
    'ldaps': ('ld_',),
}
BASE = ['hr', 'doy_s', 'doy_c', 'cz']


def inputs():
    H = ext.build().copy()
    cz, el, az, e0, cs = C.solar(H.t.to_numpy(), np.full(len(H), 36.3), np.full(len(H), 127.8))
    H['hr'] = C.kst_hour(H.t.to_numpy()).astype('float32')
    doy = C.kst(H.t.to_numpy()).dayofyear.to_numpy()
    H['doy_s'] = np.sin(2 * np.pi * doy / 365.25).astype('float32')
    H['doy_c'] = np.cos(2 * np.pi * doy / 365.25).astype('float32')
    H['cz'] = cz
    return H[cs > 30].reset_index(drop=True)


def fit_predict(X, y, cols, cut, fold_id):
    t = X.t.to_numpy()
    lab = (t <= cut) & ~np.isnan(y)
    out = np.full(len(X), np.nan, 'float32')
    for k in range(4):
        tr = lab & (fold_id != k)
        te = (t <= cut) & (fold_id == k)
        if te.any():
            out[te] = lgb.LGBMRegressor(**PRM).fit(X.loc[tr, cols], y[tr]).predict(X.loc[te, cols])
    m = lgb.LGBMRegressor(**PRM).fit(X.loc[lab, cols], y[lab])
    aft = t > cut
    out[aft] = m.predict(X.loc[aft, cols])
    return out


def run(fn):
    cut, v0, v1 = C.fold_bounds(fn)
    cut = min(cut, C.OBS_END)
    X = inputs()
    Y = X[['t']].merge(targets.asos(), on='t', how='left').merge(targets.gk2a(), on='t', how='left')
    fold_id = (C.dday(X.t.to_numpy()) // 7) % 4
    allc = [c for c in X.columns if c != 't']
    nold = [c for c in allc if not c.startswith('ld_')]
    has_ld = X['ld_csi_kor'].notna().to_numpy() if 'ld_csi_kor' in X else np.zeros(len(X), bool)
    tg = [f'as_csi_{b}' for b in C.BOXES] + [f'gk_csi_{b}' for b in C.BOXES] + ['gk_ca_kor', 'as_cld_kor', 'as_sun_kor']
    O = X[['t']].copy()
    N = X[['t']].copy()
    t0 = time.time()
    for c in tg:
        y = Y[c].to_numpy('float64')
        a = fit_predict(X, y, allc, cut, fold_id)
        b = fit_predict(X, y, nold, cut, fold_id)
        O[f'A_{c}'] = np.where(has_ld, a, b)
        N[f'A_{c}'] = b
    for c in ('as_csi_kor', 'gk_csi_kor'):
        y = Y[c].to_numpy('float64')
        for s, pre in SRC.items():
            cols = BASE + [x for x in allc if x.startswith(pre)]
            if len(cols) == len(BASE):
                continue
            O[f'A_{s}_{c}'] = fit_predict(X, y, cols, cut, fold_id)
            if s != 'ldaps':
                N[f'A_{s}_{c}'] = O[f'A_{s}_{c}']
    O.to_feather(C.CACHE / f'layerA{C.BASE}_{fn}.feather')
    N.to_feather(C.CACHE / f'layerA{C.BASE}n_{fn}.feather')
    if fn != 'final':  # accuracy on the fold's validation window (observations exist there)
        w = (O.t >= v0) & (O.t <= v1)
        J = O[w].merge(Y, on='t')
        msg = ' '.join(
            f"{c}:{J[f'A_{c}'].corr(J[c]):.3f}" for c in ('as_csi_kor', 'gk_csi_kor', 'as_csi_gn', 'as_csi_cap')
        )
        src = ' '.join(
            f"{s}:{J[f'A_{s}_as_csi_kor'].corr(J['as_csi_kor']):.3f}" for s in SRC if f'A_{s}_as_csi_kor' in J
        )
        Jn = N[w].merge(Y, on='t')
        src += f" | noLDAPS all-source {Jn['A_as_csi_kor'].corr(Jn['as_csi_kor']):.3f}"
        print(f'[{fn}] {time.time() - t0:.0f}s valid corr  {msg} | per-source as_csi_kor {src}', flush=True)
    else:
        print(f'[final] {time.time() - t0:.0f}s done', flush=True)


def run_roll(fn):
    """Monthly refresh of layer A with the observations that keep arriving (11-12 night). The notice allows any value published before
    D-1 17:00 KST, evaluation-period observations included. For every calendar month of the forecast window after the first one, the
    all-source models are refitted on all observations up to 16:00 KST of the day before the month starts (earlier than D-1 17:00 for
    every delivery day D of that month) and only that month's rows are replaced. Training-period rows (out-of-fold) are unchanged.
    Months with LDAPS: the with-LDAPS model; months without (2026-04 on): the no-LDAPS model. Per-source columns stay as they are.
    reads layerA{BASE}[n]_{fn}.feather, writes layerA{BASE}R[n]_{fn}.feather.   past-window test: analysis/layerA_rolling_test.py (-1.6% hourly MAE)
    """
    cut, v0, v1 = C.fold_bounds(fn)
    cut = min(cut, C.OBS_END)
    t0 = time.time()
    X = inputs()
    Y = X[['t']].merge(targets.asos(roll=True), on='t', how='left').merge(targets.gk2a(roll=True), on='t', how='left')
    O = pd.read_feather(C.CACHE / f'layerA{C.BASE}_{fn}.feather')
    N = pd.read_feather(C.CACHE / f'layerA{C.BASE}n_{fn}.feather')
    assert (O.t.to_numpy() == X.t.to_numpy()).all() and (N.t.to_numpy() == X.t.to_numpy()).all()
    allc = [c for c in X.columns if c != 't']
    nold = [c for c in allc if not c.startswith('ld_')]
    t = X.t.to_numpy()
    has_ld = X['ld_csi_kor'].notna().to_numpy() if 'ld_csi_kor' in X else np.zeros(len(X), bool)
    tg = [f'as_csi_{b}' for b in C.BOXES] + [f'gk_csi_{b}' for b in C.BOXES] + ['gk_ca_kor', 'as_cld_kor', 'as_sun_kor']
    win = (t > cut) if fn == 'final' else ((t >= v0) & (t <= v1))
    ym = C.kst(t - 1).strftime('%Y-%m').to_numpy()
    months = sorted(set(ym[win]))
    for k, m in enumerate(months):
        if k == 0:
            continue
        cm = C.T(m + '-01 00:00') - 8
        rows = win & (ym == m)
        ld = bool(has_ld[rows].mean() > 0.5)
        cols = allc if ld else nold
        n_obs = 0
        for c in tg:
            y = Y[c].to_numpy('float64')
            lab = (t <= cm) & ~np.isnan(y)
            n_obs = int(lab.sum())
            p = lgb.LGBMRegressor(**PRM).fit(X.loc[lab, cols], y[lab]).predict(X.loc[rows, cols]).astype('float32')
            if ld:
                o = O[f'A_{c}'].to_numpy().copy()
                o[rows & has_ld] = p[has_ld[rows]]
                O[f'A_{c}'] = o
            else:
                n_ = N[f'A_{c}'].to_numpy().copy()
                n_[rows] = p
                N[f'A_{c}'] = n_
                o = O[f'A_{c}'].to_numpy().copy()
                o[rows & ~has_ld] = p[~has_ld[rows]]
                O[f'A_{c}'] = o
        print(
            f'[{fn} roll] {m}: observations <= {C.kst(np.array([cm]))[0]:%Y-%m-%d %H:%M} ({n_obs} labelled hours), {"with" if ld else "no"} LDAPS, {int(rows.sum())} rows, {time.time() - t0:.0f}s',
            flush=True,
        )
    O.to_feather(C.CACHE / f'layerA{C.BASE}R_{fn}.feather')
    N.to_feather(C.CACHE / f'layerA{C.BASE}Rn_{fn}.feather')
    if fn != 'final':
        w = (O.t >= v0) & (O.t <= v1)
        J = O[w].merge(Y, on='t')
        S0 = pd.read_feather(C.CACHE / f'layerA{C.BASE}_{fn}.feather')[w].merge(Y, on='t')
        print(
            f'[{fn} roll] valid corr rolled / static: '
            + ' '.join(
                f"{c}:{J[f'A_{c}'].corr(J[c]):.4f}/{S0[f'A_{c}'].corr(S0[c]):.4f}"
                for c in ('as_csi_kor', 'gk_csi_kor', 'as_csi_gn', 'as_csi_gb')
            ),
            flush=True,
        )


if __name__ == '__main__':
    for fn in sys.argv[1:]:
        run_roll(fn[:-4]) if fn.endswith('roll') else run(fn)
