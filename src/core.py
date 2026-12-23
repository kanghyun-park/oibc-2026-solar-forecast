"""v3 core: written from scratch.
Time convention: integer hour index t = hours since 1970-01-01 00:00 UTC of the END of the hour (data are right-closed, KST).
Delivery day D of hour t: the KST calendar day of (end time - 1 h). Prediction cutoff for D: D-1 17:00 KST."""

from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent
import os

DATA = Path(os.environ.get('OIBC_DATA', str(ROOT.parent / 'data')))
EXT = Path(os.environ.get('OIBC_EXT', str(ROOT.parent / 'external')))  # raw downloads (read-only)
CACHE = ROOT.parent / 'cache'
CACHE.mkdir(exist_ok=True)
OUT = ROOT.parent / 'out'
OUT.mkdir(exist_ok=True)
NS_H = 3_600_000_000_000
TAG = os.environ.get('V3_TAG', '')  # '' | 'k' | 'kn'
BASE = TAG.replace('n', '')  # external table version
NOLD = 'n' in TAG
BX = os.environ.get('V3_BX', '')  # 'x' = layer B also sees raw regional external forecasts
OBS_END = None  # set below: last training hour (2025-06-01 00:00 KST); no observation after it is ever read

# fixed boxes defined from Korean geography (not from site coordinates); external data are summarised only over these
BOXES = {
    'kor': (34.0, 38.6, 126.0, 129.6),
    'cap': (36.9, 38.0, 126.3, 127.6),
    'gw': (37.0, 38.6, 127.6, 129.4),
    'cc': (35.9, 37.0, 126.2, 128.0),
    'hn': (34.2, 35.9, 126.0, 127.6),
    'gb': (35.6, 37.0, 128.0, 129.6),
    'gn': (34.5, 35.6, 127.6, 129.4),
}


def t_of(ts):
    """tz-aware timestamps (end of hour) -> int hour index."""
    return (pd.DatetimeIndex(ts).tz_convert('UTC').as_unit('ns').asi8 // NS_H).astype(np.int64)


def T(s):
    return int(t_of(pd.DatetimeIndex([pd.Timestamp(s, tz='Asia/Seoul')]))[0])


def kst(t):
    return pd.DatetimeIndex(pd.to_datetime(np.atleast_1d(np.asarray(t)) * NS_H, utc=True)).tz_convert('Asia/Seoul')


def kst_hour(t):
    """hour-ending in KST: 1..24 (24 = midnight)."""
    h = (np.asarray(t) + 9) % 24
    return np.where(h == 0, 24, h)


def dday(t):
    """delivery-day number (days since 1970-01-01 KST) of hour t."""
    return (np.asarray(t) + 9 - 1) // 24


OBS_END = T('2025-06-01 00:00')


def solar(t, lat, lon):
    """sun position at the MIDDLE of hour t (NOAA approximation). returns cos(zenith), elevation deg, azimuth deg (0=N, 90=E),
    extraterrestrial normal irradiance (W/m2) and Haurwitz clear-sky GHI (W/m2)."""
    tm = pd.DatetimeIndex(pd.to_datetime((np.asarray(t, 'float64') - 0.5) * NS_H, utc=True))
    doy = tm.dayofyear.to_numpy()
    hr = tm.hour.to_numpy() + tm.minute.to_numpy() / 60
    g = 2 * np.pi / 365 * (doy - 1 + (hr - 12) / 24)
    eqt = 229.18 * (
        0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g)
    )
    dec = (
        0.006918
        - 0.399912 * np.cos(g)
        + 0.070257 * np.sin(g)
        - 0.006758 * np.cos(2 * g)
        + 0.000907 * np.sin(2 * g)
        - 0.002697 * np.cos(3 * g)
        + 0.00148 * np.sin(3 * g)
    )
    tst = hr * 60 + eqt + 4 * np.asarray(lon, 'float64')  # true solar time (min), UTC clock + longitude
    ha = np.radians(tst / 4 - 180)
    la = np.radians(np.asarray(lat, 'float64'))
    cz = np.clip(np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha), -1, 1)
    el = 90 - np.degrees(np.arccos(cz))
    az = (np.degrees(np.arctan2(np.sin(ha), np.cos(ha) * np.sin(la) - np.tan(dec) * np.cos(la))) + 180) % 360
    e0 = 1367 * (
        1.00011 + 0.034221 * np.cos(g) + 0.00128 * np.sin(g) + 0.000719 * np.cos(2 * g) + 0.000077 * np.sin(2 * g)
    )
    ghi_cs = np.where(cz > 0, 1098 * cz * np.exp(-0.057 / np.maximum(cz, 0.01)), 0.0)
    return (
        cz.astype('float32'),
        el.astype('float32'),
        az.astype('float32'),
        e0.astype('float32'),
        ghi_cs.astype('float32'),
    )


# ---------------- provided data ----------------
def sites():
    return pd.read_csv(DATA / 'sites.csv')


def generation():
    p = CACHE / 'gen.feather'
    if p.exists():
        return pd.read_feather(p)
    g = pd.read_parquet(DATA / 'train/generation.parquet')
    d = pd.DataFrame(
        {
            'site_id': g.site_id.astype(str).to_numpy(),
            't': t_of(pd.to_datetime(g.ts)),
            'energy': g.energy.astype('float64').to_numpy(),
        }
    )
    d = d[d.t <= OBS_END].drop_duplicates(['site_id', 't']).reset_index(drop=True)
    d.to_feather(p)
    return d


def smp():
    a = pd.read_csv(DATA / 'train/smp.csv')
    b = pd.read_csv(DATA / 'smp.csv')
    s = pd.concat([a[['ts', 'smp']], b[['ts', 'smp']]])
    s['t'] = t_of(pd.to_datetime(s.ts))
    return s.drop_duplicates('t', keep='last').set_index('t').smp.astype('float64')


def regime_match(w):
    """BASE letter 'h' (new-regime matched training). Provider B changed its forecast system on 2025-01-01: the 17:00 issue became much
    closer to the provider's own observations (Jan-May: cloud bias +8.4 -> +1.7, UV error sd x0.71, ceiling error sd x0.66, r17 now clearly
    better than r10). The whole evaluation year is in the new regime, but only five training months are. For TRAINING rows before
    2025-01-01 the forecast is replaced by a pseudo-forecast with the new regime's error level:
        f' = obs + bias_new + (sd_new / sd_old) x (f - obs - bias_old)          (per variable and issue round, hours 08-18)
    bias / sd of the new regime come from 2025-01-01 .. V3_HCUT (default: the observation limit) and those of the old regime from the same
    calendar months of earlier years. Rows from 2025 on (all validation / evaluation inputs) are untouched; observations are never
    used after the cutoff. Rows without an observation only get the bias shift."""
    hc = T(os.environ['V3_HCUT']) if os.environ.get('V3_HCUT') else OBS_END
    NB = (
        os.environ.get('V3_HBIAS', '1') == '0'
    )  # '0': keep the old bias, only shrink the error spread (the bias turned out to be seasonal)
    f = CACHE / f'fc_wb_h{"nb" if NB else ""}_{hc}.feather'
    if f.exists():
        return pd.read_feather(f)
    V = {
        'cloud': (0, 100),
        'uv_idx': (0, 15),
        'ceiling': (0, 16000),
        'dew_point': (-60, 40),
        'rel_hum': (0, 100),
        'wind_speed': (0, 200),
        'temp': (-60, 60),
        'vis': (0, 50),
    }
    O = observed('wb')[['wb_station', 't'] + [f'wb_{v}' for v in V]].rename(columns={f'wb_{v}': f'_o_{v}' for v in V})
    w = w.merge(O, on=['wb_station', 't'], how='left')
    t = w.t.to_numpy()
    t0 = T('2025-01-01 01:00')
    k = kst(t - 1)
    mo = np.asarray(k.month)
    h = kst_hour(t)
    day = (h >= 8) & (h <= 18)
    new = (t >= t0) & (t <= hc) & day
    months = np.unique(mo[new])
    old = (t < t0) & day & np.isin(mo, months)
    pre = t < t0
    for v, (lo, hi) in V.items():
        o = w[f'_o_{v}'].to_numpy('float64')
        for r in ('r17', 'r10'):
            c = f'wb_{v}_{r}'
            x = w[c].to_numpy('float64')
            e = x - o
            bo, so, bn, sn = np.nanmean(e[old]), np.nanstd(e[old]), np.nanmean(e[new]), np.nanstd(e[new])
            al = float(np.clip(sn / so, 0.5, 1.3))
            has = pre & np.isfinite(o) & np.isfinite(x)
            if NB:
                bn = bo
            y = x.copy()
            y[has] = o[has] + bn + al * (e[has] - bo)
            only = pre & ~np.isfinite(o) & np.isfinite(x)
            y[only] = x[only] - bo + bn
            w[c] = np.clip(y, lo, hi).astype('float32')
            print(
                f'regime_match {c}: bias {bo:+.2f} -> {bn:+.2f}, sd ratio {al:.2f}, rows changed {int(has.sum()):,}',
                flush=True,
            )
    w = w.drop(columns=[c for c in w.columns if c.startswith('_o_')])
    w.to_feather(f)
    return w


def forecast_wide(p):
    w = _forecast_wide(p)
    return regime_match(w) if (p == 'wb' and 'h' in BASE) else w


def _forecast_wide(p):
    """provider p in ('wa','wb'): station x hour, both rounds side by side (<var>_r10, <var>_r17). train + test files."""
    f = CACHE / f'fc_{p}.feather'
    if f.exists():
        return pd.read_feather(f)
    key = f'{p}_station'
    parts = []
    for split in ('train', 'test'):
        d = pd.read_parquet(DATA / f'{split}/forecast_{p}.parquet')
        d['t'] = t_of(pd.to_datetime(d.ts))
        parts.append(d.drop(columns='ts'))
    d = pd.concat(parts).drop_duplicates([key, 'round', 't'], keep='last')
    vs = [c for c in d.columns if c not in (key, 'round', 't')]
    w = None
    for r in (10, 17):
        x = d[d['round'] == r].drop(columns='round').rename(columns={c: f'{c}_r{r}' for c in vs})
        w = x if w is None else w.merge(x, on=[key, 't'], how='outer')
    for c in w.columns:
        if c not in (key, 't'):
            w[c] = w[c].astype('float32')
    w = w.sort_values([key, 't']).reset_index(drop=True)
    w.to_feather(f)
    return w


def observed(p):
    """provider observed weather (training targets only). conflicting duplicates dropped; physically impossible values -> NaN."""
    f = CACHE / f'obs_{p}.feather'
    if f.exists():
        return pd.read_feather(f)
    key = f'{p}_station'
    d = pd.read_parquet(DATA / f'train/observed_{p}.parquet')
    d['t'] = t_of(pd.to_datetime(d.ts))
    d = d.drop(columns='ts')
    d = d[~d.duplicated([key, 't'], keep=False)]
    lim = {
        'wa_cloud': (0, 100),
        'wb_cloud': (0, 100),
        'wb_uv_idx': (0, 15),
        'wb_vis': (0, 50),
        'wb_ceiling': (0, 16000),
        'wa_humidity': (0, 100),
        'wb_rel_hum': (0, 100),
    }
    for c, (lo, hi) in lim.items():
        if c in d:
            d.loc[(d[c] < lo) | (d[c] > hi), c] = np.nan
    if (
        p == 'wb'
    ):  # 2021-11: provider-B observed cloud is corrupt for the whole month (values >100, no relation to A) -> drop
        m = (kst(d.t.to_numpy()) - pd.Timedelta(hours=1)).strftime('%Y-%m') == '2021-11'
        d.loc[m, 'wb_cloud'] = np.nan
    d = d[d.t <= OBS_END]
    for c in d.columns:
        if c not in (key, 't'):
            d[c] = d[c].astype('float32')
    d = d.reset_index(drop=True)
    d.to_feather(f)
    return d


def station_locations():
    """approximate station coordinates = mean of the provided coordinates of the sites mapped to that station (provided data only)."""
    S = sites()
    out = {}
    for p in ('wa', 'wb'):
        g = S.groupby(f'{p}_station')[['lat', 'lon']].mean()
        out[p] = g
    return out


# ---------------- scoring ----------------
def penalty(df, comp, SMP):
    """df: site_id, t, pred, energy (rows with truth). settlement penalty (won) on group sums: 0.1 * SMP * k * |sum pred - sum truth|."""
    g = comp.reindex(df.site_id).to_numpy()
    x = (
        pd.DataFrame({'t': df.t.to_numpy(), 'g': g, 'p': df.pred.to_numpy(), 'y': df.energy.to_numpy()})
        .groupby(['t', 'g'])[['p', 'y']]
        .sum()
        .reset_index()
    )
    h = kst_hour(x.t.to_numpy())
    k = np.where((h >= 11) & (h <= 15), 3, 1)
    return float((0.1 * x.t.map(SMP).to_numpy() * k * (x.p - x.y).abs()).sum())


FOLDS = {
    'F1': ('2023-05-31 17:00', '2023-06-01 01:00', '2023-12-01 00:00'),
    'F2': ('2023-11-30 17:00', '2023-12-01 01:00', '2024-06-01 00:00'),
    'F3': ('2024-05-31 17:00', '2024-06-01 01:00', '2024-12-01 00:00'),
    'F4': ('2025-02-28 17:00', '2025-03-01 01:00', '2025-06-01 00:00'),
    'final': ('2025-05-31 17:00', '2025-06-01 01:00', '2026-06-01 00:00'),
    # windows where C76a-type predictions exist (first-generation folds s24 / seasonal) -> C76a + v3 mixing is checked on 3 windows
    'F5': (
        '2025-03-31 17:00',
        '2025-04-01 01:00',
        '2025-06-01 00:00',
    ),  # 3 months of the new provider-B regime in training
    'S24': ('2024-02-29 17:00', '2024-03-01 01:00', '2024-06-01 00:00'),
    'SEA': ('2024-05-31 17:00', '2024-06-01 01:00', '2025-03-01 00:00'),
}


def fold_bounds(fn):
    c, a, b = FOLDS[fn]
    return T(c), T(a), T(b)


def outage_days(df, thr=0.4):
    """training-only filter. df: site_id, t, energy. returns a boolean array: True where the row's site-day looks like an outage /
    curtailment day (09-17 KST mean CF < thr x the median over all sites of that day, on days whose median CF > 0.15).
    """
    cap = sites().set_index('site_id').capacity_kw.reindex(df.site_id).to_numpy()
    h = kst_hour(df.t.to_numpy())
    d = dday(df.t.to_numpy())
    x = pd.DataFrame(
        {'s': df.site_id.to_numpy(), 'd': d, 'cf': np.where((h >= 9) & (h <= 17), df.energy.to_numpy() / cap, np.nan)}
    )
    dc = x.groupby(['s', 'd']).cf.mean()
    med = dc.groupby(level=1).median().reindex(dc.index.get_level_values(1)).to_numpy()
    bad = dc.index[(dc.to_numpy() < thr * med) & (med > 0.15)]
    return pd.MultiIndex.from_arrays([df.site_id.to_numpy(), d]).isin(bad)


CALIB = ('k' in BASE) and os.environ.get('V3_CALIB', '1') == '1'


def outage_factor(cut, days=365, thr=0.4):
    """Models are trained WITHOUT outage / curtailment site-days, so they predict the healthy output; outages keep happening at the
    same rate in the future, so the unbiased forecast is healthy x (1 - expected outage loss). The factor is estimated from the last
    `days` of TRAINING actuals only (t <= cut): sum(actual) / sum(actual on normal days + expected healthy output on outage days),
    expected = the site's median relative performance x the all-site median CF of that day (09-17 KST means, capacity weighted).
    """
    g = generation()
    g = g[(g.t <= cut) & (g.t > cut - days * 24)]
    cap = sites().set_index('site_id').capacity_kw
    h = kst_hour(g.t.to_numpy())
    g = g[(h >= 9) & (h <= 17)]
    x = pd.DataFrame(
        {
            's': g.site_id.to_numpy(),
            'd': dday(g.t.to_numpy()),
            'cf': g.energy.to_numpy() / cap.reindex(g.site_id).to_numpy(),
        }
    )
    dc = x.groupby(['s', 'd']).cf.mean().reset_index()
    dc['med'] = dc.d.map(dc.groupby('d').cf.median())
    dc['bad'] = (dc.cf < thr * dc.med) & (dc.med > 0.15)
    ok = dc[~dc.bad & (dc.med > 0.15)]
    rs = (ok.cf / ok.med).groupby(ok.s).median()
    dc['exp'] = np.where(dc.bad, dc.s.map(rs).fillna(1.0) * dc.med, dc.cf)
    w = cap.reindex(dc.s).to_numpy()
    return float((w * dc.cf).sum() / (w * dc.exp).sum())
