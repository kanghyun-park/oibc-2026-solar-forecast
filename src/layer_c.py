"""v3 layer C - site x hour power model (GBDT). target = site clear-sky index cf / cf_clear (physics envelope: scale * POA_clear / 1000).
inputs: physics chain, site static + fitted orientation, provided forecasts at the site's A/B stations (+ B regime quantile),
layer-B outputs at the site's stations + inverse-distance blends of nearby B-station outputs, ALL layer-A columns (same for all
sites), calendar (weekend / holiday). weight = capacity * cf_clear * k(11-15h = 3) * (2025 rows x2).
usage: python layer_c.py NAME [--folds F1,F2,F3,F4] [--final] [--seeds 0]"""

import sys, argparse, time, numpy as np, pandas as pd, lightgbm as lgb, holidays
import core as C, physics as PH, layer_b as LB

ap = argparse.ArgumentParser()
ap.add_argument('name')
ap.add_argument('--folds', default='F1,F2,F3,F4')
ap.add_argument('--final', action='store_true')
ap.add_argument('--seeds', default='0')
ap.add_argument('--trees', type=int, default=2000)
ap.add_argument('--w25', type=float, default=2.0)
ap.add_argument('--dump', action='store_true')
ap.add_argument('--leaves', type=int, default=127)
ap.add_argument('--lr', type=float, default=0.03)
ap.add_argument('--colsample', type=float, default=0.6)
ap.add_argument('--mcs', type=int, default=200)
ap.add_argument('--target', default='csi')
ap.add_argument('--drop-outage', type=float, default=0.0)
ap.add_argument('--ext', default='')
ap.add_argument('--dumpname', default='')
ap.add_argument('--trend', default='')
ap.add_argument('--prof', action='store_true')
ap.add_argument('--ctxa', action='store_true')
ap.add_argument('--engine', default='lgbm')
ap.add_argument('--ridge0', type=float, default=0.0)
ap.add_argument('--exclude', default='')
ap.add_argument('--sitestate', action='store_true')
ap.add_argument('--lgb', default='')
ap.add_argument('--snow', action='store_true')
ap.add_argument('--lomo', default='')
ap.add_argument('--extra', default='')
ap.add_argument('--regimeflag', action='store_true')
ap.add_argument('--ctx', action='store_true')
ap.add_argument('--start', default='2022-01-01 01:00')
ap.add_argument('--keepbig', type=float, default=0.0)
ap.add_argument('--regw', type=float, default=1.0)
ap.add_argument('--regthr', type=float, default=0.85)
ap.add_argument('--iters', default='')
ap.add_argument('--aggday', type=float, default=0.0)
ap.add_argument('--aggfrom', type=int, default=0)
ap.add_argument('--aggclip', type=float, default=0.0)
ap.add_argument('--agg', type=float, default=0.0)
ap.add_argument('--aggby', default='group')
ap.add_argument('--smpw', action='store_true')
a = ap.parse_args() if __name__ == '__main__' else None
S = C.sites().set_index('site_id')
IDS = sorted(S.index)
CAP = S.capacity_kw
START = C.T('2022-01-01 01:00')
NOLDC = (
    __import__('os').environ.get('V3_NOLD_C', '') == '1'
)  # layer C without any raw LDAPS column (for 2026-04/05, after LDAPS ends)
KEEPBIG = 0.0
REGW = 1.0
REGTHR = 0.85
DUMP = False
DUMPNAME = ''
CTX = False
CTXA = False
PROF = False
TREND = ''
TARGET = 'csi'
START_S = ''
DROP_OUT = 0.0
EXT_RE = ''
ENGINE = 'lgbm'
EXCL = ''
SITESTATE = False
LGBX = {}
RIDGE0 = 0.0
NJ = 16
SNOW = False
LOMO = ''
RFLAG = False
EXTRA = ''
DUMP_COLS = {
    'capacity_kw',
    'lat',
    'lon',
    'wa_dist',
    'wb_dist',
    'hr',
    'doy_s',
    'doy_c',
    'offday',
    'wa_cloud_r17',
    'wa_cloud_r10',
    'wb_cloud_r17',
    'wb_cloud_r10',
    'wb_cloud_q17',
    'wa_humidity_r17',
    'wb_rel_hum_r17',
    'wb_vis_r17',
    'wb_ceiling_r17',
    'wb_uv_idx_r17',
    'wb_precip_prob_r17',
    'wa_rain_r17',
    'wb_total_liq_r17',
    'wa_temp_r17',
    'wb_dew_point_r17',
    'cams_fdirr_kor',
    'ld_dirfrac_kor',
}
KR = holidays.KR(years=range(2021, 2027))


def panel(t0, t1, truth):
    if truth:
        g = C.generation()
        d = g[(g.t >= t0) & (g.t <= t1)][['site_id', 't', 'energy']].copy()
    else:
        tt = np.arange(t0, t1 + 1)
        d = pd.DataFrame({'site_id': np.repeat(IDS, len(tt)), 't': np.tile(tt, len(IDS))})
        d['energy'] = np.nan
    cz = C.solar(d.t.to_numpy(), S.lat.reindex(d.site_id).to_numpy(), S.lon.reindex(d.site_id).to_numpy())[0]
    return d[cz > 0.03].reset_index(drop=True)


def build(d, fn, cut):
    A = pd.read_feather(C.CACHE / f'layerA{C.TAG}_{fn}.feather')
    E = pd.read_feather(C.CACHE / f'ext_hourly{C.BASE}.feather', columns=['t', 'cams_fdirr_kor', 'ld_dirfrac_kor'])
    if C.NOLD or NOLDC:
        E['ld_dirfrac_kor'] = np.nan
    d = d.merge(A, on='t', how='left').merge(E, on='t', how='left')
    if EXT_RE:  # raw external summaries (same value for every site) selected by regex
        import re

        X = pd.read_feather(C.CACHE / f'ext_hourly{C.BASE}.feather')
        keep = [
            c
            for c in X.columns
            if c != 't'
            and re.search(EXT_RE, c)
            and c not in d.columns
            and not ((C.NOLD or NOLDC) and c.startswith('ld_'))
        ]
        d = d.merge(X[['t'] + keep], on='t', how='left')
        print(f'ext columns added: {len(keep)}', flush=True)
    for xf in [
        x for x in EXTRA.split(',') if x
    ]:  # extra national tables (same value for every site), e.g. the fixed 0.5-degree lattice
        d = d.merge(pd.read_feather(C.CACHE / f'{xf}.feather'), on='t', how='left')
    for p in ('wa', 'wb'):
        key = f'{p}_station'
        d[key] = S[key].reindex(d.site_id).to_numpy()
        W = C.forecast_wide(p)
        keep = [c for c in W.columns if c.endswith('_r17')] + [f'{p}_cloud_r10']
        d = d.merge(W[[key, 't'] + keep], on=[key, 't'], how='left')
        B = pd.read_feather(C.CACHE / f'layerB{C.TAG}{C.BX}_{p}_{fn}.feather')
        d = d.merge(B, on=[key, 't'], how='left')
        d = d.drop(columns=key)
    # inverse-distance blend of nearby B-station layer-B cloud outputs at the site's (provided) coordinates
    B = pd.read_feather(C.CACHE / f'layerB{C.TAG}{C.BX}_wb_{fn}.feather')
    L = C.station_locations()['wb']
    piv = B.pivot(index='t', columns='wb_station', values='B_wb_cloud')
    nb = {}
    for sid in IDS:
        dist = np.hypot((L.lat - S.at[sid, 'lat']) * 111, (L.lon - S.at[sid, 'lon']) * 89).nsmallest(4)
        w = 1 / np.maximum(dist.to_numpy(), 1.0) ** 2
        V = piv[dist.index].to_numpy()
        m = ~np.isnan(V)
        nb[sid] = np.nansum(V * w, 1) / np.maximum((m * w).sum(1), 1e-9)
    nbl = pd.DataFrame(nb, index=piv.index).stack().rename('B_nb_cloud').reset_index()
    nbl.columns = ['t', 'site_id', 'B_nb_cloud']
    d = d.merge(nbl, on=['t', 'site_id'], how='left')
    dd = C.dday(d.t.to_numpy())
    hh = C.kst_hour(d.t.to_numpy())
    day = (hh >= 9) & (hh <= 17)
    for c in ('B_wb_cloud', 'B_wa_cloud', 'A_as_csi_kor'):
        d[c + '_dm'] = d.assign(_v=d[c].where(day)).groupby(['site_id', dd])._v.transform('mean')
    if CTX:  # temporal context of the key site-level signals: +-1/2 h and day max / min
        d = d.sort_values(['site_id', 't']).reset_index(drop=True)
        dd = C.dday(d.t.to_numpy())
        hh = C.kst_hour(d.t.to_numpy())
        day = (hh >= 9) & (hh <= 17)
        for c in ('wa_cloud_r17', 'wb_cloud_r17', 'B_wb_cloud', 'B_wa_cloud', 'B_nb_cloud'):
            for s_ in (
                -2,
                -1,
                1,
                2,
            ):  # exact hour shift via a keyed join (rows are daytime only, so a row shift would cross days)
                x = d[['site_id', 't', c]].copy()
                x['t'] = x.t - s_
                d = d.merge(x.rename(columns={c: f'{c}_{s_:+d}'}), on=['site_id', 't'], how='left')
            v = d[c].where(day)
            gg = v.groupby([d.site_id, dd])
            d[c + '_dmax'] = gg.transform('max')
            d[c + '_dmin'] = gg.transform('min')
    if (
        CTXA
    ):  # 11-12: temporal context of the regional sky forecast (layer A, same for every site): +-1/2 h, day max / min / spread over the
        #       hours, and the disagreement of the per-source layer-A models (cams / ecmwf / gefs / gfs / ldaps) at that hour
        T_ = (
            d.drop_duplicates('t')[['t'] + [c for c in d.columns if c.startswith('A_')]]
            .sort_values('t')
            .reset_index(drop=True)
        )
        X_ = T_[['t']].copy()
        td = C.dday(T_.t.to_numpy())
        th = C.kst_hour(T_.t.to_numpy())
        tday = (th >= 9) & (th <= 17)
        for c in ('A_as_csi_kor', 'A_as_csi_gb', 'A_as_csi_gn', 'A_gk_csi_kor', 'A_as_cld_kor'):
            if c not in T_:
                continue
            for s_ in (-2, -1, 1, 2):
                X_[f'{c}_{s_:+d}'] = X_.t.map(pd.Series(T_[c].to_numpy(), index=T_.t.to_numpy() - s_)).to_numpy()
            v = T_[c].where(tday)
            gg = v.groupby(td)
            X_[c + '_dmax'] = gg.transform('max').to_numpy()
            X_[c + '_dmin'] = gg.transform('min').to_numpy()
            X_[c + '_dsd'] = gg.transform('std').to_numpy()
        src = [c for c in T_.columns if c.startswith('A_') and c.endswith('_as_csi_kor') and c != 'A_as_csi_kor']
        if len(src) >= 3:
            V_ = T_[src].to_numpy('float64')
            X_['A_src_sd'] = np.nanstd(V_, 1)
            X_['A_src_rng'] = np.nanmax(V_, 1) - np.nanmin(V_, 1)
            X_['A_src_minus'] = T_['A_as_csi_kor'].to_numpy() - np.nanmean(V_, 1)
        d = d.merge(X_, on='t', how='left')
    # physics chain (national csi / direct fraction -> same for every site; geometry site-specific)
    o = PH.orientation(cut)
    fdir = d.ld_dirfrac_kor.fillna(d.cams_fdirr_kor)
    ph = PH.site_hour(
        d[['site_id', 't']],
        o,
        d.A_as_csi_kor.to_numpy(),
        fdir.to_numpy(),
        d.wa_temp_r17.to_numpy(),
        scorr=PH.envcorr(cut, d.t.to_numpy()),
        wind=(d.wa_wind_speed_r17.to_numpy() if 'wa_wind_speed_r17' in d.columns else None),
    )
    for k, v in ph.items():
        d[k] = v
    for c in ('capacity_kw', 'lat', 'lon', 'wa_dist', 'wb_dist'):
        d[c] = S[c].reindex(d.site_id).to_numpy().astype('float32')
    if (
        'time' in TREND
    ):  # 11-12 (user's suggestion): calendar time in years since 2022-01-01. A tree cannot extrapolate it, so evaluation rows fall in
        #                    the newest split region = the model answers with the most recent regime it has seen.
        d['zz_time'] = ((d.t.to_numpy() - C.T('2022-01-01 01:00')) / 8766.0).astype('float32')
    if (
        SNOW
    ):  # snow cover persists on the panels: forecast snowfall of the previous delivery days at the site's stations (forecasts
        #        issued for earlier days, so available before the cutoff), same-day snowfall so far, and the day's minimum temperature
        dd_ = C.dday(d.t.to_numpy())
        for p_, sc_, tc_ in (('wa', 'wa_snow_r17', 'wa_temp_r17'), ('wb', 'wb_snow_r17', 'wb_temp_r17')):
            key = f'{p_}_station'
            W = C.forecast_wide(p_)[[key, 't', sc_, tc_]].copy()
            W['dd'] = C.dday(W.t.to_numpy())
            ds = W.groupby([key, 'dd']).agg(sn=(sc_, 'sum'), tmin=(tc_, 'min'), tmax=(tc_, 'max')).reset_index()
            st = S[key].reindex(d.site_id).to_numpy()
            base = pd.DataFrame({key: st, 'dd': dd_})
            for k in (1, 2, 3):
                x = ds[[key, 'dd', 'sn']].copy()
                x['dd'] = x.dd + k
                d[f'sn_{p_}_d{k}'] = base.merge(x, on=[key, 'dd'], how='left').sn.to_numpy().astype('float32')
            d[f'sn_{p_}_3d'] = d[[f'sn_{p_}_d1', f'sn_{p_}_d2', f'sn_{p_}_d3']].sum(1).astype('float32')
            x = ds[[key, 'dd', 'tmin', 'tmax', 'sn']].rename(
                columns={'tmin': f'sn_{p_}_tmin', 'tmax': f'sn_{p_}_tmax', 'sn': f'sn_{p_}_d0'}
            )
            m_ = base.merge(x, on=[key, 'dd'], how='left')
            for c in (f'sn_{p_}_tmin', f'sn_{p_}_tmax', f'sn_{p_}_d0'):
                d[c] = m_[c].to_numpy().astype('float32')
    if (
        PROF
    ):  # 11-12: the site's own seasonal-hourly profile from its training actuals (t <= cut only): output relative to the all-site median of
        #        the same hour, averaged per (site, calendar month +-1, hour). Training rows use other YEARS only (no value from the row's own
        #        year), prediction rows use the whole history. Sites that have lived through the month get their shading / orientation / seasonal
        #        behaviour as an explicit input (this pipeline is weakest against C76a exactly on such site-months: eval_exp.py).
        g = C.generation()
        g = g[(g.t <= cut) & g.energy.notna()]
        h0 = C.kst_hour(g.t.to_numpy())
        g = g[(h0 >= 7) & (h0 <= 19)]
        g = g[~C.outage_days(g, 0.4)]
        cf = g.energy.to_numpy() / CAP.reindex(g.site_id).to_numpy()
        med = pd.Series(cf).groupby(g.t.to_numpy()).transform('median').to_numpy()
        ok = med > 0.05
        kk = C.kst(g.t.to_numpy()[ok] - 1)
        x0 = pd.DataFrame(
            {
                'site_id': g.site_id.to_numpy()[ok],
                'mon': kk.month,
                'yr': kk.year,
                'h': C.kst_hour(g.t.to_numpy()[ok]),
                'r': np.clip(cf[ok] / med[ok], 0, 3),
                'w': 1.0,
            }
        )
        xs = [x0]
        for sh in (-1, 1):
            y_ = x0.copy()
            y_['mon'] = (y_.mon - 1 + sh) % 12 + 1
            y_['w'] = 0.5
            xs.append(y_)
        x = pd.concat(xs, ignore_index=True)
        x['rw'] = x.r * x.w
        tot = (
            x.groupby(['site_id', 'mon', 'h'])[['rw', 'w']].sum().rename(columns={'rw': 'ps', 'w': 'pn'}).reset_index()
        )
        blk = (
            x.groupby(['site_id', 'mon', 'h', 'yr'])[['rw', 'w']]
            .sum()
            .rename(columns={'rw': 'bs', 'w': 'bn'})
            .reset_index()
        )
        dk = C.kst(d.t.to_numpy() - 1)
        key = pd.DataFrame(
            {'site_id': d.site_id.to_numpy(), 'mon': dk.month, 'h': C.kst_hour(d.t.to_numpy()), 'yr': dk.year}
        )
        m1 = key.merge(tot, on=['site_id', 'mon', 'h'], how='left').merge(
            blk, on=['site_id', 'mon', 'h', 'yr'], how='left'
        )
        istr = d.t.to_numpy() <= cut
        n_ = m1.pn.fillna(0).to_numpy() - np.where(istr, m1.bn.fillna(0).to_numpy(), 0)
        s_ = m1.ps.fillna(0).to_numpy() - np.where(istr, m1.bs.fillna(0).to_numpy(), 0)
        d['pf_r'] = np.where(n_ >= 5, s_ / np.maximum(n_, 1e-9), np.nan).astype('float32')
        d['pf_n'] = n_.astype('float32')
        lv = x0.groupby('site_id').r.mean()
        d['pf_rel'] = (d.pf_r / lv.reindex(d.site_id).to_numpy()).astype(
            'float32'
        )  # profile relative to the site's overall level
        print(
            f'profile features: rows with a value {100 * np.isfinite(d.pf_r).mean():.1f}% ({"train" if istr.all() else "predict"})',
            flush=True,
        )
    if (
        SITESTATE
    ):  # site condition from training actuals only (t <= cut): relative performance vs the all-site median on bright days
        g = C.generation()
        g = g[g.t <= cut]
        hh0 = C.kst_hour(g.t.to_numpy())
        g = g[(hh0 >= 9) & (hh0 <= 17)]
        x = pd.DataFrame(
            {
                's': g.site_id.to_numpy(),
                'd': C.dday(g.t.to_numpy()),
                'cf': g.energy.to_numpy() / CAP.reindex(g.site_id).to_numpy(),
            }
        )
        dc = x.groupby(['s', 'd']).cf.mean().reset_index()
        med = dc.groupby('d').cf.median()
        dc['m'] = dc.d.map(med)
        dc = dc[dc.m > 0.3]
        dc['r'] = dc.cf / dc.m
        dcut = C.dday(np.array([cut]))[0]
        first = g.groupby('site_id').t.min()
        st = pd.DataFrame(
            {
                'ss_rel90': dc[dc.d > dcut - 90].groupby('s').r.median(),
                'ss_rel365': dc[dc.d > dcut - 365].groupby('s').r.median(),
                'ss_relall': dc.groupby('s').r.median(),
            }
        )
        st['ss_drop90'] = st.ss_rel90 / st.ss_relall
        for c in st.columns:
            d[c] = st[c].reindex(d.site_id).to_numpy().astype('float32')
        d['ss_age'] = ((d.t.to_numpy() - first.reindex(d.site_id).to_numpy()) / 8760).astype('float32')
    if RFLAG:  # provider-B forecast regime (new from 2025-01)
        d['regime'] = (d.t.to_numpy() >= C.T('2025-01-01 01:00')).astype('float32')
    kd = C.kst(d.t.to_numpy() - 1)
    d['hr'] = hh.astype('float32')
    d['doy_s'] = np.sin(2 * np.pi * kd.dayofyear / 365.25).astype('float32')
    d['doy_c'] = np.cos(2 * np.pi * kd.dayofyear / 365.25).astype('float32')
    d['offday'] = np.array([(x.dayofweek >= 5) or (x.date() in KR) for x in kd.normalize()]).astype('float32')
    return d


def features(d):
    return [c for c in d.columns if c not in ('site_id', 't', 'energy')]


def train_predict(fn, seeds, trees, w25, leaves=127, lr=0.03, colsample=0.6, mcs=200):
    if (
        LOMO
    ):  # DIAGNOSTIC ONLY (regime-adaptation potential): hold out one month of 2025, train on every other training row incl. later
        #        months, with the 'final' layer-A/B out-of-fold features. Not used to build submissions.
        cut_obs = C.OBS_END
        full = build(panel(C.T(START_S) if START_S else START, cut_obs, True), 'final', cut_obs)
        mk = C.kst(full.t.to_numpy() - 1).strftime('%Y-%m') == LOMO
        tr = full[~mk].reset_index(drop=True)
        va = full[mk].reset_index(drop=True)
        del full
    else:
        cut, v0, v1 = C.fold_bounds(fn)
        cut_obs = min(cut, C.OBS_END)
    if not LOMO:
        tr = build(panel(C.T(START_S) if START_S else START, cut_obs, True), fn, cut_obs)
        va = build(panel(v0, v1, fn != 'final'), fn, cut_obs)
    if DUMP:  # shared site x hour inputs for the NN and the top-down model
        keep = ['site_id', 't', 'energy'] + [
            c
            for c in tr.columns
            if c.startswith(
                (
                    'ph_',
                    'A_',
                    'B_',
                    'gfs',
                    'gefs',
                    'ecmwf',
                    'cams_',
                    'ld_',
                    'aer_',
                    'ens_',
                    'kg_',
                    'kf_',
                    'pr_',
                    'ecr_',
                    'ec0_',
                )
            )
            or c in DUMP_COLS
        ]
        if (
            DUMPNAME
        ):  # 11-12: full frame (every layer-C input, incl. the provided-forecast columns the compact dump leaves out) under its own name
            keep = list(tr.columns)
        for nm, x in (('tr', tr), ('va', va)):
            x[keep].to_parquet(C.CACHE / f'frame{DUMPNAME or C.TAG}_{nm}_{fn}.parquet', index=False)
    if DROP_OUT > 0:  # training only: outage / curtailment site-days (core.outage_days)
        bad = C.outage_days(tr, DROP_OUT)
        if (
            KEEPBIG > 0
        ):  # plants of at least KEEPBIG kW keep their outage / curtailment days: for the large plants a stop is not noise that
            #              cancels in the group sum, so the model should predict their expected (availability-weighted) output
            bad = bad & (CAP.reindex(tr.site_id).to_numpy() < KEEPBIG)
        print(
            f'drop-outage {DROP_OUT}{f" (plants < {KEEPBIG:.0f} kW only)" if KEEPBIG > 0 else ""}: dropped {int(bad.sum()):,} training rows ({bad.mean() * 100:.2f}%)',
            flush=True,
        )
        tr = tr[~bad].reset_index(drop=True)
    env = tr.ph_cf_cs.clip(lower=0.02).to_numpy()
    cf = tr.energy.to_numpy() / CAP.reindex(tr.site_id).to_numpy()
    y = np.clip(cf / env, 0, 3.0) if TARGET == 'csi' else np.clip(cf, 0, 1.1)
    hh = C.kst_hour(tr.t.to_numpy())
    w = (
        CAP.reindex(tr.site_id).to_numpy()
        * (env if TARGET == 'csi' else 1.0)
        * np.where((hh >= 11) & (hh <= 15), 3, 1)
        * np.where(tr.t >= C.T('2025-01-01 01:00'), w25, 1.0)
    )
    if (
        REGW != 1.0
    ):  # regime weight: training days whose forecast regional sky (layer A national clear-sky index, 10-15 KST mean) is below
        #                 REGTHR (cloudy forecast = where most of the penalty is) count REGW times; known at forecast time, training rows only.
        dd_ = C.dday(tr.t.to_numpy())
        m_ = (hh >= 10) & (hh <= 15)
        dm_ = pd.Series(tr.A_as_csi_kor.to_numpy()[m_]).groupby(dd_[m_]).mean()
        cl_ = pd.Series(dd_).map(dm_).to_numpy() < REGTHR
        w = w * np.where(cl_, REGW, 1.0)
        print(
            f'regime weight x{REGW} on {100 * cl_.mean():.1f}% of training rows (forecast sky < {REGTHR})', flush=True
        )
    F = [c for c in features(tr) if not ((C.NOLD or NOLDC) and c.startswith('ld_'))]
    if (
        SMPW
    ):  # settlement weight: the penalty of an hour is proportional to its SMP (training rows carry their own, past SMP)
        sm = SMPS.reindex(tr.t).to_numpy()
        w = w * np.where(np.isfinite(sm), sm, np.nanmean(sm)) / np.nanmean(sm)
    AGGOBJ = None
    if AGG > 0:
        # aggregate-aware boosting (decision-focused): the settlement only sees the error of the two group sums, so the pseudo-residual of
        # a site-hour is (1 - AGG) x its own ratio error + AGG x the ratio error of its aggregate in that hour
        # (aggregate = settlement group of the fixed composition, or the fixed regional box when --aggby box). Site noise that cancels in
        # the sum stops driving the trees. Targets and features are unchanged; only training rows (before the cutoff) enter.
        if AGGBY == 'group':
            gmap = pd.read_csv(C.OUT / 'comp_v3.csv').set_index('site_id').group
            gcode = (gmap.reindex(tr.site_id).fillna('G1') == 'G2').to_numpy().astype('int64')
            ng = 2
        elif AGGBY.startswith(
            'rand'
        ):  # 11-12: --aggby randK = a fresh random partition of the sites into K pools at every boosting iteration
            gcode = np.zeros(len(tr), 'int64')
            ng = int(AGGBY[4:] or 2)
        elif AGGBY == 'nation':
            gcode = np.zeros(len(tr), 'int64')
            ng = 1
        else:
            S_ = C.sites().set_index('site_id')
            la = S_.lat.reindex(tr.site_id).to_numpy()
            lo = S_.lon.reindex(tr.site_id).to_numpy()
            gcode = np.zeros(len(tr), 'int64')
            ng = 1
            for bi, (bn, (a0, a1, o0, o1)) in enumerate([x for x in C.BOXES.items() if x[0] != 'kor']):
                gcode[(la >= a0) & (la <= a1) & (lo >= o0) & (lo <= o1)] = bi + 1
                ng = bi + 2
        tcode = pd.factorize(tr.t.to_numpy())[0]
        gidx = tcode * ng + gcode
        nb = int(gidx.max()) + 1
        dcode = pd.factorize(C.dday(tr.t.to_numpy()))[0]
        didx = dcode * ng + gcode
        nd = int(didx.max()) + 1  # (aggregate, delivery day)
        s_ = CAP.reindex(tr.site_id).to_numpy() * (env if TARGET == 'csi' else 1.0)
        den = np.bincount(gidx, s_, nb)
        dden = np.bincount(didx, s_, nd)
        w0 = w / np.maximum(s_, 1e-9) if TARGET == 'csi' else w
        ybar = float(np.average(y, weights=w))

        IT = [0]
        RK = int(AGGBY[4:] or 2) if AGGBY.startswith('rand') else 0
        sidx, suniq = pd.factorize(tr.site_id.to_numpy())
        RNG = np.random.default_rng(12345)

        def AGGOBJ(yt, pp):
            IT[0] += 1
            r = pp - y
            if IT[0] <= AGGFROM:  # --aggfrom N: plain site-level loss for the first N trees, aggregate loss after
                return w * r, w.astype('float64')
            if RK:  # random pools of this iteration
                gi_ = tcode * ng + (RNG.permutation(len(suniq)) % RK)[sidx]
                eg_ = np.bincount(gi_, s_ * r, nb) / np.maximum(np.bincount(gi_, s_, nb), 1e-9)
                return w * ((1 - AGG) * r + AGG * eg_[gi_]), w.astype('float64')
            eg = np.bincount(gidx, s_ * r, nb) / np.maximum(den, 1e-9)
            if AGGCLIP > 0:
                eg = np.clip(eg, -AGGCLIP, AGGCLIP)
            if (
                AGGDAY > 0
            ):  # --aggday B: B x (ratio error of the aggregate's DAY total) + (1 - B) x (hourly aggregate error): day-level errors are 40% of the settlement loss
                ed = np.bincount(didx, s_ * r, nd) / np.maximum(dden, 1e-9)
                return w * ((1 - AGG) * r + AGG * ((1 - AGGDAY) * eg[gidx] + AGGDAY * ed[didx])), w.astype('float64')
            return w * ((1 - AGG) * r + AGG * eg[gidx]), w.astype('float64')

    if EXCL:
        import re

        F = [c for c in F if not re.search(EXCL, c)]
        print(f'features after exclude: {len(F)}', flush=True)
    if (
        __import__('os').environ.get('V3_NOPRESS', '1') == '1'
    ):  # 11-12 night: provider-A ground pressure drops by station from 2026-01 in the evaluation
        F = [
            c for c in F if 'ground_press' not in c
        ]  # period (see layer_b.station_frame) -> not a model input any more; V3_NOPRESS=0 = old behaviour
        print(f'features without ground pressure: {len(F)}', flush=True)
    b_tr = b_va = None
    if (
        RIDGE0 > 0
    ):  # 11-12: linear base + trees on its remainder. A ridge on the layer A/B outputs and the physics columns extrapolates to
        #              conditions outside the training range (the evaluation year is predicted 1-12 months ahead); the trees add the rest.
        from sklearn.linear_model import Ridge

        RC = [c for c in F if c.startswith(('A_', 'B_', 'ph_'))]
        Xr = tr[RC].to_numpy('float32')
        med = np.nanmedian(Xr, 0)
        med = np.where(np.isfinite(med), med, 0)
        Xr = np.where(np.isfinite(Xr), Xr, med)
        mu_ = Xr.mean(0)
        sd_ = Xr.std(0)
        sd_[sd_ == 0] = 1
        Xr = np.clip((Xr - mu_) / sd_, -6, 6)
        Xq = np.clip(
            (np.where(np.isfinite(va[RC].to_numpy('float32')), va[RC].to_numpy('float32'), med) - mu_) / sd_, -6, 6
        )
        r0 = Ridge(alpha=RIDGE0).fit(Xr, y, sample_weight=w / w.mean())
        b_tr = r0.predict(Xr).astype('float64')
        b_va = r0.predict(Xq).astype('float64')
        del Xr, Xq
        print(
            f'ridge base: {len(RC)} inputs, alpha {RIDGE0}, weighted in-sample RMSE {np.sqrt(np.average((y - b_tr) ** 2, weights=w)):.4f} (target sd {np.sqrt(np.average((y - np.average(y, weights=w)) ** 2, weights=w)):.4f})',
            flush=True,
        )
    B0t = b_tr if b_tr is not None else 0.0
    B0v = b_va if b_va is not None else 0.0
    P = 0
    PK = {}
    for s in seeds:
        if ENGINE == 'catboost':
            from catboost import CatBoostRegressor

            m = CatBoostRegressor(
                loss_function='RMSE',
                iterations=trees,
                learning_rate=0.06,
                depth=8,
                random_seed=s,
                verbose=0,
                thread_count=16,
            )
            m.fit(tr[F], y, sample_weight=w)
            P = P + np.clip(m.predict(va[F]), 0, 3.0) / len(seeds)
            continue
        if (
            ENGINE == 'xgb'
        ):  # 11-12: XGBoost (depth-wise histogram trees) as a different tree family; --lgb JSON overrides its parameters (e.g. {"device": "cuda", "max_depth": 8})
            import xgboost as xgb

            xp = {
                **dict(
                    n_estimators=trees,
                    learning_rate=lr,
                    max_depth=8,
                    min_child_weight=float(mcs),
                    subsample=0.8,
                    colsample_bytree=colsample,
                    reg_lambda=2.0,
                    tree_method='hist',
                    max_bin=255,
                    random_state=s,
                    n_jobs=NJ,
                ),
                **LGBX,
            }
            wn = w / w.mean()
            if AGGOBJ is not None:  # same aggregate-aware pseudo-residual; margin starts at the weighted mean
                IT[0] = 0
                m = xgb.XGBRegressor(
                    objective=AGGOBJ, base_score=ybar, **{**xp, 'min_child_weight': float(mcs) * float(np.mean(w))}
                ).fit(tr[F], y)
                P = P + np.clip(m.predict(va[F], output_margin=True), 0, 3.0) / len(seeds)
                continue
            m = xgb.XGBRegressor(objective='reg:squarederror', **xp).fit(tr[F], y, sample_weight=wn)
            P = P + np.clip(m.predict(va[F]), 0, 3.0) / len(seeds)
            continue
        if AGGOBJ is not None:
            IT[0] = 0
            m = lgb.LGBMRegressor(
                n_estimators=trees,
                learning_rate=lr,
                num_leaves=leaves,
                min_child_samples=mcs,
                **{
                    **dict(
                        objective=AGGOBJ, subsample=0.8, subsample_freq=1, colsample_bytree=colsample, reg_lambda=2.0
                    ),
                    **LGBX,
                },
                random_state=s,
                verbose=-1,
                n_jobs=NJ,
            ).fit(tr[F], y, init_score=(b_tr if b_tr is not None else np.full(len(y), ybar)))
            for k_ in ITERS:
                PK[k_] = PK.get(k_, 0) + np.clip(
                    (b_va if b_va is not None else ybar) + m.predict(va[F], raw_score=True, num_iteration=k_), 0, 3.0
                ) / len(seeds)
            P = P + np.clip((b_va if b_va is not None else ybar) + m.predict(va[F], raw_score=True), 0, 3.0) / len(
                seeds
            )
            continue
        m = lgb.LGBMRegressor(
            n_estimators=trees,
            learning_rate=lr,
            num_leaves=leaves,
            min_child_samples=mcs,
            **{
                **dict(objective='l2', subsample=0.8, subsample_freq=1, colsample_bytree=colsample, reg_lambda=2.0),
                **LGBX,
            },
            random_state=s,
            verbose=-1,
            n_jobs=NJ,
        ).fit(tr[F], y - B0t, sample_weight=w)
        P = P + np.clip(B0v + m.predict(va[F]), 0, 3.0) / len(seeds)
    pred = (P * va.ph_cf_cs.clip(lower=0.02).to_numpy() if TARGET == 'csi' else P) * CAP.reindex(
        va.site_id
    ).to_numpy()  # same envelope floor as in training
    if C.CALIB and DROP_OUT > 0:
        fac = C.outage_factor(cut_obs, thr=DROP_OUT)
        pred = pred * fac
        print(f'outage-loss factor {fac:.4f}', flush=True)
    for k_, pk in PK.items():
        va[['site_id', 't', 'energy']].assign(
            pred=(pk * va.ph_cf_cs.clip(lower=0.02).to_numpy() * CAP.reindex(va.site_id).to_numpy()).astype('float32')
        ).to_feather(C.OUT / f'C_{NAME}i{k_}_{fn}.feather')
    imp = pd.Series(np.asarray(m.feature_importances_), F).sort_values(ascending=False).head(15)
    return va[['site_id', 't', 'energy']].assign(pred=pred.astype('float32')), imp


if __name__ == '__main__':
    import composition as CP

    comp = pd.Series(
        np.where(CP.start_split(), 'G1', 'G2'), index=CP.IDS
    )  # own geographic split (scoring during development)
    SMP = C.smp()
    seeds = [int(x) for x in a.seeds.split(',')]
    res = {}
    DUMP = a.dump or bool(a.dumpname)
    DUMPNAME = a.dumpname
    CTX = a.ctx
    CTXA = a.ctxa
    PROF = a.prof
    TREND = a.trend
    TARGET = a.target
    START_S = a.start
    DROP_OUT = a.drop_outage
    EXT_RE = a.ext
    ENGINE = a.engine
    RIDGE0 = a.ridge0
    EXCL = a.exclude
    SITESTATE = a.sitestate
    import json as _json, os as _os

    LGBX = _json.loads(a.lgb) if a.lgb else {}
    SNOW = a.snow
    AGG = a.agg
    AGGDAY = a.aggday
    ITERS = [int(x) for x in a.iters.split(',')] if a.iters else []
    NAME = a.name
    AGGFROM = a.aggfrom
    AGGCLIP = a.aggclip
    AGGBY = a.aggby
    SMPW = a.smpw
    SMPS = SMP
    REGW = a.regw
    REGTHR = a.regthr
    KEEPBIG = a.keepbig
    LOMO = a.lomo
    RFLAG = a.regimeflag
    EXTRA = a.extra
    NJ = int(_os.environ.get('V3_NJ', '16'))
    for fn in (['final'] if a.final else a.folds.split(',')):
        t0 = time.time()
        out, imp = train_predict(fn, seeds, a.trees, a.w25, a.leaves, a.lr, a.colsample, a.mcs)
        out.to_feather(C.OUT / f'C_{a.name}_{fn}.feather')
        if fn != 'final':
            res[fn] = C.penalty(out, comp, SMP) / 1e4
            print(
                f'[{fn}] {time.time() - t0:.0f}s penalty {res[fn]:,.0f} 만원 | top features: '
                + ', '.join(imp.index[:8]),
                flush=True,
            )
    print(a.name, {k: round(v) for k, v in res.items()}, 'sum', round(sum(res.values())))
