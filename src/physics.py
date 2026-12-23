"""v3 physical model chain.
(1) orientation(cut): per site tilt / azimuth / scale fitted on training generation only (t <= cut): the site's clear-sky envelope
    (95th percentile CF per month x hour) is matched by scale * POA_clear / 1000 over a tilt x azimuth grid.
(2) site_hour(d, orient, A): clear-sky POA, beam / diffuse transposition factors, clear-sky CF and a physical CF forecast from the
    NATIONAL layer-A clear-sky index and NATIONAL direct fraction (same value for every site) + site geometry + cell temperature.
"""

import numpy as np, pandas as pd
import core as C

TILTS = np.arange(0, 41, 5)
AZIS = np.arange(110, 251, 10)
ALB = 0.2
import os as _os

RECENT = _os.environ.get('V3_RECENT_SCALE', '1') == '1'
ENVCORR = ('k' in C.BASE) and _os.environ.get(
    'V3_ENVCORR', '1'
) == '1'  # empirical month x hour correction of the clear-sky envelope


def clear_components(t, lat, lon):
    cz, el, az, e0, ghi = C.solar(t, lat, lon)
    am = np.where(
        cz > 0.02,
        1 / (cz + 0.50572 * np.power(np.maximum(96.07995 - np.degrees(np.arccos(np.clip(cz, -1, 1))), 0.1), -1.6364)),
        40,
    )
    dni = np.where(cz > 0.02, e0 * np.power(0.7, np.power(am, 0.678)), 0.0)  # Meinel
    dhi = np.clip(ghi - dni * np.maximum(cz, 0), 0.1 * ghi, None)
    dni = np.where(cz > 0.02, (ghi - dhi) / np.maximum(cz, 0.02), 0.0)  # keep GHI = DNI cz + DHI
    return cz, az, ghi, dni, dhi


def aoi_cos(cz, saz, tilt, pazi):
    zen = np.arccos(np.clip(cz, -1, 1))
    b = np.radians(tilt)
    return np.clip(np.cos(zen) * np.cos(b) + np.sin(zen) * np.sin(b) * np.cos(np.radians(saz - pazi)), 0, None)


def poa(cz, saz, ghi, dni, dhi, tilt, pazi):
    b = np.radians(tilt)
    return dni * aoi_cos(cz, saz, tilt, pazi) + dhi * (1 + np.cos(b)) / 2 + ghi * ALB * (1 - np.cos(b)) / 2


def orientation(cut):
    p = C.CACHE / f'orient_{cut}{"_r" if RECENT else ""}{"_e" if ENVCORR else ""}.feather'
    if p.exists():
        return pd.read_feather(p).set_index('site_id')
    S = C.sites().set_index('site_id')
    g = C.generation()
    g = g[g.t <= cut].copy()
    g['cf'] = g.energy / g.site_id.map(S.capacity_kw)
    k = C.kst(g.t.to_numpy())
    g['m'] = k.month
    g['h'] = C.kst_hour(g.t.to_numpy())
    env = g.groupby(['site_id', 'm', 'h']).cf.quantile(0.95).rename('q').reset_index()
    rows = []
    short = {}
    for sid, e in env.groupby('site_id'):
        la, lo = S.at[sid, 'lat'], S.at[sid, 'lon']
        # representative time: 15th of the month in 2024, hour-ending h
        ts = pd.DatetimeIndex(
            [pd.Timestamp(2024, int(m), 15, tz='Asia/Seoul') + pd.Timedelta(hours=int(h)) for m, h in zip(e.m, e.h)]
        )
        tt = C.t_of(ts)
        cz, saz, ghi, dni, dhi = clear_components(tt, np.full(len(tt), la), np.full(len(tt), lo))
        ok = (cz > 0.15) & (e.q.to_numpy() > 0)
        q = e.q.to_numpy()[ok]
        if (
            ok.sum() < 20 or e.m.nunique() < 6
        ):  # < 6 calendar months: orientation not identifiable -> scale only (pass 2)
            short[sid] = (cz[ok], saz[ok], ghi[ok], dni[ok], dhi[ok], q, int(ok.sum()))
            rows.append(dict(site_id=sid, tilt=np.nan, pazi=np.nan, scale=np.nan, fit_err=np.nan, n=int(ok.sum())))
            continue
        best = None
        for tl in TILTS:
            for pz in AZIS:
                P = poa(cz[ok], saz[ok], ghi[ok], dni[ok], dhi[ok], tl, pz) / 1000
                a = float((P * q).sum() / max((P * P).sum(), 1e-9))
                err = float(np.mean((q - a * P) ** 2))
                if best is None or err < best[0]:
                    best = (err, tl, pz, a)
        rows.append(
            dict(site_id=sid, tilt=float(best[1]), pazi=float(best[2]), scale=best[3], fit_err=best[0], n=int(ok.sum()))
        )
    o = pd.DataFrame(rows)
    # sites without (enough) training history before the cutoff: median orientation / scale of the fitted sites
    fit = o[o.tilt.notna()]
    med = dict(tilt=float(fit.tilt.median()), pazi=float(fit.pazi.median()), scale=float(fit.scale.median()))
    o = o.set_index('site_id').reindex(sorted(S.index))
    miss = o.tilt.isna()
    for c, v in med.items():
        o.loc[miss, c] = v
    # pass 2: short-history sites keep the median orientation; scale from their own envelope if >= 10 usable month-hour cells,
    # shrunk toward the median scale (weight n / (n + 30))
    for sid, (cz, saz, ghi, dni, dhi, q, n) in short.items():
        if n >= 10:
            P = poa(cz, saz, ghi, dni, dhi, med['tilt'], med['pazi']) / 1000
            a = float((P * q).sum() / max((P * P).sum(), 1e-9))
            o.at[sid, 'scale'] = (n * a + 30 * med['scale']) / (n + 30)
    # recent scale: the performance ratio drifts (commissioning ramp of new sites, soiling, degradation) -> refit the scale on the
    # last 365 days before the cutoff with the fitted orientation, if that window has >= 20 usable cells over >= 4 months
    o['scale_all'] = o.scale
    if RECENT:
        gr = g[g.t > cut - 365 * 24]
        er = gr.groupby(['site_id', 'm', 'h']).cf.quantile(0.95).rename('q').reset_index()
        for sid, e in er.groupby('site_id'):
            if e.m.nunique() < 4:
                continue
            la, lo = S.at[sid, 'lat'], S.at[sid, 'lon']
            ts = pd.DatetimeIndex(
                [pd.Timestamp(2024, int(m), 15, tz='Asia/Seoul') + pd.Timedelta(hours=int(h)) for m, h in zip(e.m, e.h)]
            )
            cz, saz, ghi, dni, dhi = clear_components(C.t_of(ts), np.full(len(ts), la), np.full(len(ts), lo))
            ok = (cz > 0.15) & (e.q.to_numpy() > 0)
            if ok.sum() < 20:
                continue
            P = poa(cz[ok], saz[ok], ghi[ok], dni[ok], dhi[ok], o.at[sid, 'tilt'], o.at[sid, 'pazi']) / 1000
            o.at[sid, 'scale'] = float((P * e.q.to_numpy()[ok]).sum() / max((P * P).sum(), 1e-9))
    if ENVCORR:
        # The clear-sky model's seasonal / diurnal shape is not exact; a site with a partial year of history (scale fitted on spring
        # only, say) would then be biased in the other seasons. s(m, h) = median over sites with all 12 calendar months of
        # q95(cf) / (scale * POA_clear); the envelope becomes scale * POA_clear * s(m, h) and every scale is refitted against it.
        def cells(e, sid, tl, pz):
            la, lo = S.at[sid, 'lat'], S.at[sid, 'lon']
            ts = pd.DatetimeIndex(
                [pd.Timestamp(2024, int(m), 15, tz='Asia/Seoul') + pd.Timedelta(hours=int(h)) for m, h in zip(e.m, e.h)]
            )
            cz, saz, ghi, dni, dhi = clear_components(C.t_of(ts), np.full(len(ts), la), np.full(len(ts), lo))
            ok = (cz > 0.15) & (e.q.to_numpy() > 0)
            return ok, poa(cz, saz, ghi, dni, dhi, tl, pz) / 1000

        rr = []
        for sid, e in env.groupby('site_id'):
            if e.m.nunique() < 12 or miss.get(sid, True):
                continue
            ok, P = cells(e, sid, o.at[sid, 'tilt'], o.at[sid, 'pazi'])
            rr.append(
                pd.DataFrame(
                    {
                        'm': e.m.to_numpy()[ok],
                        'h': e.h.to_numpy()[ok],
                        'r': e.q.to_numpy()[ok] / np.maximum(o.at[sid, 'scale_all'] * P[ok], 1e-6),
                    }
                )
            )
        rr = pd.concat(rr)
        sc = rr.groupby(['m', 'h']).r.agg(['median', 'size'])
        sc = sc[sc['size'] >= 10]['median'].clip(0.6, 1.4).rename('s').reset_index()
        sc.to_feather(C.CACHE / f'envcorr_{cut}.feather')
        smap = {(int(m), int(h)): float(v) for m, h, v in zip(sc.m, sc.h, sc.s)}
        sv = lambda e: np.array([smap.get((int(m), int(h)), 1.0) for m, h in zip(e.m, e.h)])
        new = {}
        for sid, e in env.groupby('site_id'):
            ok, P = cells(e, sid, o.at[sid, 'tilt'], o.at[sid, 'pazi'])
            P = P * sv(e)
            n = int(ok.sum())
            if n >= 10:
                new[sid] = (float((P[ok] * e.q.to_numpy()[ok]).sum() / max((P[ok] * P[ok]).sum(), 1e-9)), n)
        full = [v[0] for sid, v in new.items() if not miss.get(sid, True)]
        med2 = float(np.median(full))
        for sid in o.index:
            if sid in new:
                a2, n = new[sid]
                o.at[sid, 'scale'] = a2 if not miss[sid] else (n * a2 + 30 * med2) / (n + 30)
            else:
                o.at[sid, 'scale'] = med2
        o['scale_all'] = o.scale
        if RECENT:
            er = g[g.t > cut - 365 * 24].groupby(['site_id', 'm', 'h']).cf.quantile(0.95).rename('q').reset_index()
            for sid, e in er.groupby('site_id'):
                if e.m.nunique() < 4:
                    continue
                ok, P = cells(e, sid, o.at[sid, 'tilt'], o.at[sid, 'pazi'])
                P = P * sv(e)
                if ok.sum() >= 20:
                    o.at[sid, 'scale'] = float((P[ok] * e.q.to_numpy()[ok]).sum() / max((P[ok] * P[ok]).sum(), 1e-9))
    o['n'] = o.n.fillna(0)
    o['imputed'] = miss.astype('float32')
    o.reset_index().rename(columns={'index': 'site_id'}).to_feather(p)
    return o


def envcorr(cut, t):
    """s(month, hour) for hour indices t (1.0 where undefined or when the correction is off)."""
    if not ENVCORR:
        return np.ones(len(t), 'float32')
    sc = pd.read_feather(C.CACHE / f'envcorr_{cut}.feather')
    smap = {(int(m), int(h)): float(v) for m, h, v in zip(sc.m, sc.h, sc.s)}
    mm = C.kst(np.asarray(t)).month.to_numpy()
    hh = C.kst_hour(np.asarray(t))
    key = mm * 100 + hh
    u = np.unique(key)
    lut = {int(k): smap.get((int(k) // 100, int(k) % 100), 1.0) for k in u}
    return pd.Series(key).map(lut).to_numpy('float32')


def site_hour(d, orient, csi_nat, fdir_nat, tair, scorr=None, wind=None):
    """d: site_id, t. csi_nat / fdir_nat: national layer-A clear-sky index and direct fraction aligned with d (same for all sites).
    tair: site-station forecast air temperature (C). returns dict of feature arrays."""
    S = C.sites().set_index('site_id')
    la = S.lat.reindex(d.site_id).to_numpy()
    lo = S.lon.reindex(d.site_id).to_numpy()
    tl = orient.tilt.reindex(d.site_id).to_numpy()
    pz = orient.pazi.reindex(d.site_id).to_numpy()
    sc = orient.scale.reindex(d.site_id).to_numpy()
    cz, saz, ghi, dni, dhi = clear_components(d.t.to_numpy(), la, lo)
    poa_cs = poa(cz, saz, ghi, dni, dhi, tl, pz)
    tfb = np.where(cz > 0.05, aoi_cos(cz, saz, tl, pz) / np.maximum(cz, 0.05), 0.0)
    tfd = (1 + np.cos(np.radians(tl))) / 2
    k = np.clip(np.nan_to_num(csi_nat, nan=0.7), 0, 1.3)
    fd = np.clip(np.nan_to_num(fdir_nat, nan=0.6), 0, 1)
    G = k * ghi
    Bh = fd * G
    Dh = G - Bh
    P = Bh * tfb + Dh * tfd + G * ALB * (1 - np.cos(np.radians(tl))) / 2
    tc = np.nan_to_num(tair, nan=15.0) + P * 0.03
    FAIMAN = _os.environ.get('V3_TCELL', '') == 'faiman' and wind is not None
    if (
        FAIMAN
    ):  # 11-12 control experiment T1: wind-cooled module temperature (Faiman, fixed literature coefficients U0 = 25, U1 = 6.84 W/m2K per m/s);
        #          a missing wind forecast falls back to the old formula (never read as calm)
        w_ = np.asarray(wind, 'float64')
        tc = np.where(
            np.isnan(w_),
            tc,
            np.nan_to_num(tair, nan=15.0) + P / (25.0 + 6.84 * np.clip(np.nan_to_num(w_, nan=0.0), 0, 30)),
        )
    if scorr is not None:
        sc = sc * scorr  # envelope = scale * s(m, h) * POA_clear
    cf_phys = sc * P / 1000 * (1 - 0.004 * (tc - 25))
    return dict(
        ph_cz=cz,
        ph_saz=saz,
        ph_ghi_cs=ghi,
        ph_poa_cs=poa_cs.astype('float32'),
        ph_tfb=tfb.astype('float32'),
        ph_tfd=tfd.astype('float32'),
        ph_cf_cs=(sc * poa_cs / 1000).astype('float32'),
        ph_cf=cf_phys.astype('float32'),
        ph_poa=P.astype('float32'),
        ph_tilt=tl.astype('float32'),
        ph_pazi=pz.astype('float32'),
        ph_scale=sc.astype('float32'),
        **({'ph_tcell': tc.astype('float32')} if FAIMAN else {}),
    )


if __name__ == '__main__':
    cut = C.fold_bounds('F4')[0]
    o = orientation(cut)
    print(o.describe().round(3))
    print('tilt counts', o.tilt.value_counts().sort_index().to_dict())
    print('azimuth counts', o.pazi.value_counts().sort_index().to_dict())
