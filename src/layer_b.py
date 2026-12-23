"""v3 layer B - station weather model (provided data). For every provider station: its own A/B forecasts (both rounds, +-2 h
context, day profile), inverse-distance blends of the 4 nearest stations of each provider at the station location, provider-B cloud
mapped to its regime-wise quantile (regime 1 < 2025-01-01 <= regime 2; CDFs fitted on training rows only), and ALL layer-A columns
(same for every station) + station coordinates. Targets: provider observed cloud (A, B), B UV index, B low-cloud share (ceiling < 2 km).
Rows <= cutoff: out-of-fold (4 week blocks); later rows: full-fit. usage: python layer_b.py F1 F2 F3 F4 final"""

import sys, time, numpy as np, pandas as pd, lightgbm as lgb
import core as C

PRM = dict(
    objective='l2',
    n_estimators=400,
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=200,
    subsample=0.7,
    subsample_freq=1,
    colsample_bytree=0.5,
    reg_lambda=2.0,
    verbose=-1,
    n_jobs=int(__import__('os').environ.get('V3_NJ', '16')),
    random_state=int(__import__('os').environ.get('V3_SEED', '0')),
)
REG2 = None


def regime_quantile(w, col, key, cut):
    """per station: value -> empirical CDF rank within its regime, CDF from training rows (t <= cut, daytime 9-17)."""
    global REG2
    REG2 = C.T('2025-01-01 01:00')
    out = np.full(len(w), np.nan, 'float32')
    t = w.t.to_numpy()
    h = C.kst_hour(t)
    v = w[col].to_numpy()
    st = w[key].to_numpy()
    reg = (t >= REG2).astype(int)
    for s in np.unique(st):
        ms = st == s
        for r in (0, 1):
            fit = ms & (reg == r) & (t <= cut) & (h >= 9) & (h <= 17) & ~np.isnan(v)
            if fit.sum() < 200:  # no / too little training data of this regime -> use regime 1 CDF
                fit = ms & (reg == 0) & (t <= cut) & (h >= 9) & (h <= 17) & ~np.isnan(v)
            ref = np.sort(v[fit])
            app = ms & (reg == r) & ~np.isnan(v)
            if len(ref):
                out[app] = (np.searchsorted(ref, v[app], side='right') / len(ref)).astype('float32')
    return out


def idw_block(locs_tgt, prov, W, var, k=4, exclude_self=None):
    """for each target location: inverse-distance blend of the k nearest stations of `prov` for column var. returns (stations x hours) frame."""
    L = C.station_locations()[prov]
    out = {}
    piv = W.pivot(index='t', columns=f'{prov}_station', values=var)
    for name, (la, lo) in locs_tgt.items():
        d = np.hypot((L.lat - la) * 111, (L.lon - lo) * 89)
        if exclude_self is not None:
            d = d.drop(index=name, errors='ignore')
        nn = d.nsmallest(k)
        w = 1 / np.maximum(nn.to_numpy(), 1.0) ** 2
        V = piv[nn.index].to_numpy()
        m = ~np.isnan(V)
        out[name] = (np.nansum(V * w, 1) / np.maximum((m * w).sum(1), 1e-9)).astype('float32')
    return pd.DataFrame(out, index=piv.index)


def station_frame(p, cut, A):
    key = f'{p}_station'
    W = C.forecast_wide(p).copy()
    loc = C.station_locations()[p]
    if (
        __import__('os').environ.get('V3_NOPRESS', '1') == '1'
    ):  # 11-12 night: provider-A ground pressure has a station-wise level drop in the evaluation
        # period (from 2026-01: median -6 .. -20 hPa, down to -80; training-period variation +-1 hPa). Simulation on F4: the 2026 shift makes the
        # provider-A cloud prediction 10.9% worse (MAE) and 3.2 points too cloudy -> the column is not used any more. V3_NOPRESS=0 = old behaviour
        # (everything submitted up to C102a / C105a was built with the column).
        W = W.drop(columns=[c for c in W.columns if 'ground_press' in c])
    W = W[W[key].isin(loc.index)]
    t = W.t.to_numpy()
    cz, el, az, e0, cs = C.solar(t, loc.lat.reindex(W[key]).to_numpy(), loc.lon.reindex(W[key]).to_numpy())
    W['cz'] = cz
    W['hr'] = C.kst_hour(t).astype('float32')
    doy = C.kst(t).dayofyear.to_numpy()
    W['doy_s'] = np.sin(2 * np.pi * doy / 365.25).astype('float32')
    W['doy_c'] = np.cos(2 * np.pi * doy / 365.25).astype('float32')
    W['lat'] = loc.lat.reindex(W[key]).to_numpy().astype('float32')
    W['lon'] = loc.lon.reindex(W[key]).to_numpy().astype('float32')
    cc = f'{p}_cloud_r17'
    W = W.sort_values([key, 't']).reset_index(drop=True)
    for s_ in (-2, -1, 1, 2):
        W[f'{cc}_{s_:+d}'] = W.groupby(key)[cc].shift(-s_)
    dd = C.dday(W.t.to_numpy())
    hh = W.hr.to_numpy()
    day = (hh >= 9) & (hh <= 17)
    W['_d'] = dd
    g = W.assign(_v=W[cc].where(day)).groupby([key, '_d'])._v
    W[f'{cc}_dmean'] = g.transform('mean')
    W[f'{cc}_dmax'] = g.transform('max')
    W[f'{cc}_dmin'] = g.transform('min')
    W[f'{cc}_rev'] = W[cc] - W[f'{p}_cloud_r10']  # revision between the two issues
    # regime-wise quantile mapping removed: with only Jan-Feb of the new B regime before the F4 cutoff the CDF mixes
    # season with regime and shifted spring values upward (mean rank .65-.77 instead of .5) -> systematic under-prediction.
    # neighbour blends of both providers' cloud forecasts at this station's location
    tg = {s: (r.lat, r.lon) for s, r in loc.iterrows()}
    for q in ('wa', 'wb'):
        Wq = C.forecast_wide(q)
        blk = idw_block(tg, q, Wq, f'{q}_cloud_r17', exclude_self=(p == q))
        lng = blk.stack().rename(f'nb_{q}_cloud').reset_index().rename(columns={'level_1': key})
        lng.columns = ['t', key, f'nb_{q}_cloud']
        W = W.merge(lng, on=['t', key], how='left')
    W = W.drop(columns='_d').merge(A, on='t', how='left')
    return W[W.cz > 0.03].reset_index(drop=True)


def targets(p):
    O = C.observed(p)
    key = f'{p}_station'
    if p == 'wa':
        return O[[key, 't', 'wa_cloud']].rename(columns={'wa_cloud': 'y_cloud'})
    lowc = np.where(O.wb_ceiling.notna() & O.wb_cloud.notna(), (O.wb_cloud / 100) * (O.wb_ceiling < 2000), np.nan)
    return pd.DataFrame(
        {key: O[key], 't': O.t, 'y_cloud': O.wb_cloud, 'y_uv': O.wb_uv_idx, 'y_low': lowc.astype('float32')}
    )


def run(fn):
    cut = min(C.fold_bounds(fn)[0], C.OBS_END)
    A = pd.read_feather(C.CACHE / f'layerA{C.TAG}_{fn}.feather')
    if 'x' in C.BX:  # raw regional external forecasts (same value for every station) next to the layer-A summaries
        import re

        E = pd.read_feather(C.CACHE / f'ext_hourly{C.BASE}.feather')
        rx = r'(_csi_|^kg_(sky|ovc)_|^kf_sky|^ld_(4200|6003|6004)_|^cams_(tcc|lcc|tclw)_|^gefs_tcc_|^gfsx_(lcc|mcc)_|^gefsm_tcc_|^ens_tp_p1)'
        keep = [c for c in E.columns if c != 't' and re.search(rx, c) and not (C.NOLD and c.startswith('ld_'))]
        A = A.merge(E[['t'] + keep], on='t', how='left')
        print(f'layer B ext columns: {len(keep)}', flush=True)
    t0 = time.time()
    res = []
    for p in ('wa', 'wb'):
        key = f'{p}_station'
        X = station_frame(p, cut, A)
        Y = X[[key, 't']].merge(targets(p), on=[key, 't'], how='left')
        sw = np.ones(len(X))
        if (
            'r' in C.BX and p == 'wb'
        ):  # provider-B forecast regime (new from 2025-01): flag + x3 weight, so the forecast -> observed-weather mapping can differ
            X['regime'] = (X.t >= C.T('2025-01-01 01:00')).astype('float32')
            sw = np.where(X.regime > 0, 3.0, 1.0)
        feats = [c for c in X.columns if c not in (key, 't')]
        X[key + '_code'] = X[key].astype('category').cat.codes.astype('float32')
        feats.append(key + '_code')
        fold_id = (C.dday(X.t.to_numpy()) // 7) % 4
        t = X.t.to_numpy()
        O = X[[key, 't']].copy()
        for c in [c for c in Y.columns if c.startswith('y_')]:
            y = Y[c].to_numpy('float64')
            lab = (t <= cut) & ~np.isnan(y)
            pr = np.full(len(X), np.nan, 'float32')
            for k in range(4):
                tr = lab & (fold_id != k)
                te = (t <= cut) & (fold_id == k)
                pr[te] = (
                    lgb.LGBMRegressor(**PRM)
                    .fit(X.loc[tr, feats], y[tr], sample_weight=sw[tr])
                    .predict(X.loc[te, feats])
                )
            aft = t > cut
            pr[aft] = (
                lgb.LGBMRegressor(**PRM)
                .fit(X.loc[lab, feats], y[lab], sample_weight=sw[lab])
                .predict(X.loc[aft, feats])
            )
            O[f'B_{p}{c[1:]}'] = pr
            if fn != 'final':
                v0, v1 = C.fold_bounds(fn)[1:]
                w = (t >= v0) & (t <= v1) & ~np.isnan(y)
                raw = X[f'{p}_cloud_r17'].to_numpy() if c == 'y_cloud' else None
                res.append(
                    f"{p}{c[1:]} corr {np.corrcoef(pr[w], y[w])[0, 1]:.3f}"
                    + (
                        f" (raw fcst {np.corrcoef(np.nan_to_num(raw[w], nan=50), y[w])[0, 1]:.3f})"
                        if raw is not None
                        else ''
                    )
                )
        O.to_feather(C.CACHE / f'layerB{C.TAG}{C.BX}_{p}_{fn}.feather')
    print(f'[{fn}] {time.time() - t0:.0f}s ' + ' | '.join(res), flush=True)


if __name__ == '__main__':
    for fn in sys.argv[1:]:
        run(fn)
