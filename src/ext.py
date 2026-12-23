"""v3 external forecasts -> one hourly table (t, features), SAME value for every site (fixed-box summaries only).
Every run is placed on the delivery day it serves; a run whose upload time is after D-1 17:00 KST is discarded.
Sources (raw npz under external, read-only):
  8-interval 00Z(R=D-1) files: gfs(1deg) gfsx gfscw gfss, gefs(0.25deg mean+spread); 18Z D-2 ECMWF stored under R=D-1: ecmwf ecmwfpl ecmwfrad (1deg cells)
  window files (one 09-15 KST value per day): gefsm (31 members: sw,tcc,apcp), gefsc (31 members: low/mid/high/bl cloud, cwat, vis)
  gefsc27 (09-12), gefsc33 (15-18); gefsaer (AOD at 09/12/15/18 KST); ecmwfens (51-member tp 06-18 KST)
  cams (12Z run of D-2, hourly steps; radiation accumulated -> differenced); LDAPS points (00 UTC run of D-1, 7 fixed points)
"""

import glob, os, warnings, numpy as np, pandas as pd
import core as C

warnings.simplefilter('ignore', RuntimeWarning)


def axes(n_lat, n_lon, kind):
    if kind == 'grid':  # points from 39N down to 33N, 124E to 131E
        return np.linspace(39, 33, n_lat), np.linspace(124, 131, n_lon), (39 - 33) / (n_lat - 1)
    if kind == 'cell':  # 1-degree cell means: centres 38.5..33.5, 124.5..130.5
        return np.arange(38.5, 33, -1.0), np.arange(124.5, 131, 1.0), 1.0
    if kind == 'cams':  # 0.4 deg from 39N / 124E
        return 39 - 0.4 * np.arange(n_lat), 124 + 0.4 * np.arange(n_lon), 0.4


def masks(lat, lon, res):
    LA, LO = np.meshgrid(lat, lon, indexing='ij')
    out = {}
    for b, (a0, a1, o0, o1) in C.BOXES.items():
        m = (LA >= a0) & (LA <= a1) & (LO >= o0) & (LO <= o1)
        if m.sum() < 1:  # coarse grid: widen the fixed box by half a grid step
            h = res / 2
            m = (LA >= a0 - h) & (LA <= a1 + h) & (LO >= o0 - h) & (LO <= o1 + h)
        out[b] = m
    return out


def day0(run_label, plus):
    """t index of D 00:00 KST (start of delivery day) where D = run label date + plus days."""
    return C.T((pd.Timestamp(run_label) + pd.Timedelta(days=plus)).strftime('%Y-%m-%d') + ' 00:00')


def upload_ok(up, run_label):
    if up is None or str(up) in ('', 'nan'):
        return True
    u = (
        pd.Timestamp(str(up).replace('Z', '')).tz_localize('UTC')
        if pd.Timestamp(str(up).replace('Z', '')).tzinfo is None
        else pd.Timestamp(str(up))
    )
    return u <= pd.Timestamp(run_label + ' 08:00', tz='UTC')  # R 08:00 UTC = R 17:00 KST (R = D-1)


SPEC = {  # src: (kind, var names, which vars get 6 regional means)
    'gfs': ('grid', ['sw', 'tcc'], ['sw', 'tcc']),
    'gfsx': ('grid', ['lcc', 'mcc', 'hcc', 'prate', 't2', 'rh2', 'pwat'], ['lcc', 'mcc', 'hcc']),
    'gfscw': ('grid', ['cwat', 'c925', 'c850', 'c700', 'c500', 'c300'], ['cwat', 'c850']),
    'gfss': ('grid', ['sunsd', 'bltcc', 'cvtcc'], []),
    'gefs': ('grid', ['sw', 'tcc', 'apcp', 'pwat', 'sw_sp', 'tcc_sp', 'apcp_sp', 'pwat_sp'], ['sw', 'tcc', 'sw_sp']),
    'ecmwf': ('cell', ['tp', 'tcwv', 't2', 'skt'], ['tp', 'tcwv']),
    'ecmwfpl': ('cell', ['r925', 'r850', 'r700', 'r500', 'r300', 'msl'], ['r850', 'r700']),
    'ecmwfrad': ('cell', ['ssrd', 'strd', 'ttr'], ['ssrd', 'ttr']),
}


def eight_interval(src):
    kind, names, regv = SPEC[src]
    rows = []
    for fp in sorted(glob.glob(str(C.EXT / src / f'{src}_*.npz'))):
        z = np.load(fp)
        x = z['x']
        runs = z['run']
        ups = z['upload'] if 'upload' in z.files else [''] * len(runs)
        lat, lon, res = axes(x.shape[3], x.shape[4], kind)
        M = masks(lat, lon, res)
        # The ECMWF files hold 9 intervals ending at D 00, 03, .., 24 KST (index 0 = the interval ending at D 00 KST), the GFS / GEFS
        # files 8 intervals ending at D 03, .., 24 KST. Until 2026-11-10 the ECMWF arrays were read with the GFS indexing, which put
        # every ECMWF value three hours late (found from the hourly means: ECMWF radiation peaked at 16-18 KST). BASE letter 'a'
        # (aligned) reads index j + 1; tags without 'a' keep the old reading so earlier submissions stay reproducible.
        sh = 1 if (x.shape[1] == 9 and 'a' in C.BASE) else 0
        for r, xr, up in zip(runs, x, ups):
            r = str(r)
            rl = f'{r[:4]}-{r[4:6]}-{r[6:]}'
            if not upload_ok(up, rl):
                continue
            t0 = day0(rl, 1)
            for j in range(8):
                f = {}
                for k, n in enumerate(names):
                    a = xr[j + sh, k]
                    if np.isnan(a).all():
                        continue
                    f[f'{src}_{n}_kor'] = np.nanmean(a[M['kor']])
                    f[f'{src}_{n}_korsd'] = np.nanstd(a[M['kor']])
                    if n in regv:
                        for b in C.BOXES:
                            if b != 'kor':
                                f[f'{src}_{n}_{b}'] = np.nanmean(a[M[b]])
                if f:
                    for h in (1, 2, 3):
                        rows.append(dict(t=t0 + 3 * j + h, **f))
    return pd.DataFrame(rows).drop_duplicates('t', keep='last')


def member_window(src, names, hours):
    """31-member window files -> per delivery day: ensemble mean / sd / p10 / p90 of the kor-box mean, + member-mean regional means."""
    rows = []
    for fp in sorted(glob.glob(str(C.EXT / src / f'{src}_*.npz'))):
        z = np.load(fp)
        x = z['x']
        runs = z['run']
        ups = z['upload']
        lat, lon, res = axes(x.shape[3], x.shape[4], 'grid')
        M = masks(lat, lon, res)
        for r, xr, up in zip(runs, x, ups):
            r = str(r)
            rl = f'{r[:4]}-{r[4:6]}-{r[6:]}'
            if not upload_ok(up, rl) or np.isnan(xr).all():
                continue
            f = {}
            for k, n in enumerate(names):
                mk = np.nanmean(xr[:, k][:, M['kor']], 1)  # per member kor mean
                f[f'{src}_{n}_mean'] = np.nanmean(mk)
                f[f'{src}_{n}_sd'] = np.nanstd(mk)
                f[f'{src}_{n}_p10'], f[f'{src}_{n}_p90'] = np.nanpercentile(mk, [10, 90])
                for b in C.BOXES:
                    if b != 'kor':
                        f[f'{src}_{n}_{b}'] = np.nanmean(xr[:, k][:, M[b]])
            rows.append(dict(d=C.dday(day0(rl, 1) + 1), **f))
    return pd.DataFrame(rows).drop_duplicates('d', keep='last')


def gefsaer():
    rows = []
    for fp in sorted(glob.glob(str(C.EXT / 'gefsaer' / 'gefsaer_*.npz'))):
        z = np.load(fp)
        x = z['x']
        runs = z['run']
        ups = z['upload']
        lat, lon, res = axes(6, 7, 'cell')
        M = masks(lat, lon, res)
        for r, xr, up in zip(runs, x, ups):
            r = str(r)
            rl = f'{r[:4]}-{r[4:6]}-{r[6:]}'
            if not upload_ok(up, rl) or np.isnan(xr).all():
                continue
            t0 = day0(rl, 1)
            for i, hh in enumerate((9, 12, 15, 18)):  # instants -> the 3 hours around them
                f = {'aer_aod_kor': np.nanmean(xr[i, 0][M['kor']]), 'aer_dust_kor': np.nanmean(xr[i, 1][M['kor']])}
                for b in C.BOXES:
                    if b != 'kor':
                        f[f'aer_aod_{b}'] = np.nanmean(xr[i, 0][M[b]])
                for h in (hh - 1, hh, hh + 1, hh + 2) if hh < 18 else (hh, hh + 1):
                    rows.append(dict(t=t0 + h, **f))
    return pd.DataFrame(rows).drop_duplicates('t', keep='last')


def ecmwfens():
    rows = []
    for fp in sorted(glob.glob(str(C.EXT / 'ecmwfens' / 'ecmwfens_*.npz'))):
        z = np.load(fp)
        x = z['x']
        runs = z['run']
        ups = z['upload']
        lat, lon, res = axes(6, 7, 'cell')
        M = masks(lat, lon, res)
        for r, xr, up in zip(runs, x, ups):
            r = str(r)
            rl = f'{r[:4]}-{r[4:6]}-{r[6:]}'
            if not upload_ok(up, rl) or np.isnan(xr).all():
                continue
            mk = np.nanmean(xr[0][:, M['kor']], 1)
            f = dict(
                ens_tp_mean=np.nanmean(mk),
                ens_tp_sd=np.nanstd(mk),
                ens_tp_p01=np.mean(mk > 0.1),
                ens_tp_p1=np.mean(mk > 1.0),
                ens_tp_p5=np.mean(mk > 5.0),
            )
            for b in C.BOXES:
                if b != 'kor':
                    f[f'ens_tp_p1_{b}'] = np.mean(np.nanmean(xr[0][:, M[b]], 1) > 1.0)
            rows.append(dict(d=C.dday(day0(rl, 1) + 1), **f))
    return pd.DataFrame(rows).drop_duplicates('d', keep='last')


def cams():
    """12Z run of R = D-2; step s (h) valid at R 12Z + s. radiation (ssrd, ssrdc, fdir) accumulated in J/m2 -> hourly mean W/m2 by
    differencing consecutive steps; the difference (s-1 -> s) is the hour ENDING at R 12Z + s."""
    V = ['ssrd', 'ssrdc', 'tcc', 'lcc', 'mcc', 'hcc', 'tclw', 'tciw', 'aod', 'fdir']
    acc = {'ssrd', 'ssrdc', 'fdir'}
    rows = []
    for fp in sorted(glob.glob(str(C.EXT / 'cams' / 'cams_*.npz'))):
        z = np.load(fp)
        x = z['x']
        runs = z['run']
        lat, lon, res = axes(16, 18, 'cams')
        M = masks(lat, lon, res)
        for r, xr in zip(runs, x):
            r = str(r)
            rl = f'{r[:4]}-{r[4:6]}-{r[6:]}'
            if np.isnan(xr[:, 0]).all():
                continue
            tr = C.T(rl + ' 21:00')  # R 12Z = R 21:00 KST
            for i in range(1, xr.shape[0]):
                s = 32 + i
                f = {}
                for k, n in enumerate(V):
                    a = (xr[i, k] - xr[i - 1, k]) / 3600.0 if n in acc else xr[i, k]
                    f[f'cams_{n}_kor'] = np.nanmean(a[M['kor']])
                    if n in ('ssrd', 'ssrdc', 'tcc', 'lcc', 'tclw', 'tciw', 'fdir'):
                        for b in C.BOXES:
                            if b != 'kor':
                                f[f'cams_{n}_{b}'] = np.nanmean(a[M[b]])
                    if n == 'ssrd':
                        f['cams_ssrd_korsd'] = np.nanstd(a[M['kor']])
                rows.append(dict(t=tr + s, **f))
    d = pd.DataFrame(rows).drop_duplicates('t', keep='last')
    for b in C.BOXES:  # model clear-sky index and direct fraction (pure CAMS quantities)
        d[f'cams_csi_{b}'] = np.where(d[f'cams_ssrdc_{b}'] > 20, d[f'cams_ssrd_{b}'] / d[f'cams_ssrdc_{b}'], np.nan)
        d[f'cams_fdirr_{b}'] = np.where(d[f'cams_ssrd_{b}'] > 20, d[f'cams_fdir_{b}'] / d[f'cams_ssrd_{b}'], np.nan)
    return d


def ldaps_points():
    """KMA LDAPS 00 UTC run of R = D-1 at 7 fixed points (kor centre + 6 box centres). varn: 4200 GHI, 4198 direct, 4199 diffuse
    (W/m2, hour value), 6003/6004/6005 low/mid/high cloud fraction, 1001 = 2 m RH (assumed; kept as is). tmef is the valid UTC hour.
    """
    p = C.CACHE / 'ldaps_pts_raw.feather'
    if p.exists():
        d = pd.read_feather(p)
    else:
        recs = []
        for fp in sorted(glob.glob(str(C.EXT / 'ldaps' / 'pts' / '*.txt'))):
            for l in open(fp):
                s = l.split()
                if len(s) == 6:
                    recs.append((s[0], s[2], int(s[3]), float(s[5])))
        d = pd.DataFrame(recs, columns=['pt', 'tmef', 'v', 'val'])
        d['t'] = C.t_of(pd.to_datetime(d.tmef, format='%Y%m%d%H').dt.tz_localize('UTC'))
        d = d.drop(columns='tmef')
        d.to_feather(p)
    d = d[d.val.abs() < 1e6]
    w = d.pivot_table(index='t', columns=['v', 'pt'], values='val', aggfunc='last')
    w.columns = [f'ld_{v}_{pt}' for v, pt in w.columns]
    w = w.reset_index()
    return w


def ldaps_boxes():
    """KMA LDAPS 00 UTC run of R = D-1, whole 1.5 km field reduced at download time to the fixed boxes (a separate downloader,
    external/ldaps/day/YYYYMMDD.npz = run date; leads 22..33 h = D 07..18 KST). Box mean of the radiation fields (4200 global, 4198 direct,
    4199 diffuse, 4192), cloud fractions (6003 low / 6004 mid / 6005 high, 6196..6199), p10 / p90 of 4200 and 6003 inside the box.
    Columns ld_bx_* (the ld_ prefix keeps them inside every no-LDAPS switch). Valid hour = run + lead (hour-ending, as the point series).
    """
    rows = []
    for fp in sorted(glob.glob(str(C.EXT / 'ldaps' / 'day' / '*.npz'))):
        z = np.load(fp, allow_pickle=True)
        run = pd.Timestamp(os.path.basename(fp)[:8], tz='UTC')
        cols = [str(c) for c in z['cols']]
        tt = C.t_of(pd.DatetimeIndex([run + pd.Timedelta(hours=int(L)) for L in z['leads']]))
        for i in range(len(tt)):
            rows.append(dict(t=int(tt[i]), **{f'ld_bx_{c[1:]}': float(v) for c, v in zip(cols, z['A'][i])}))
    return pd.DataFrame(rows).drop_duplicates('t', keep='last')


def kmagrid():
    """KMA short-range forecast grid, issue 14:00 KST of R = D-1 (stored as 1-degree cell summaries of the 5 km grid):
    SKY (1 clear / 3 mostly cloudy / 4 overcast) valid at D 09..16 KST -> mean score, overcast share, clear share; POP at 12 KST.
    """
    rows = []
    days = []
    lat, lon, res = axes(6, 7, 'cell')
    M = masks(lat, lon, res)
    for fp in sorted(glob.glob(str(C.EXT / 'kmagrid' / 'kmagrid_*.npz'))):
        z = np.load(fp)
        for r, xr in zip(z['run'], z['x']):
            r = str(r)
            rl = f'{r[:4]}-{r[4:6]}-{r[6:]}'
            if np.isnan(xr[:8, 0]).all():
                continue
            t0 = day0(rl, 1)
            dm = {}
            for b in C.BOXES:
                with np.errstate(all='ignore'):
                    dm[f'kg_sky_dm_{b}'] = np.nanmean([np.nanmean(xr[i, 0][M[b]]) for i in range(8)])
                    dm[f'kg_ovc_dm_{b}'] = np.nanmean([np.nanmean(xr[i, 1][M[b]]) for i in range(8)])
                    dm[f'kg_pop_{b}'] = np.nanmean(xr[8, 0][M[b]])
            days.append(dict(d=C.dday(t0 + 1), **dm))
            for i, hh in enumerate(range(9, 17)):
                f = {}
                for b in C.BOXES:
                    f[f'kg_sky_{b}'] = np.nanmean(xr[i, 0][M[b]])
                    f[f'kg_ovc_{b}'] = np.nanmean(xr[i, 1][M[b]])
                    f[f'kg_clr_{b}'] = np.nanmean(xr[i, 2][M[b]])
                rows.append(dict(t=t0 + hh, **f))
    return pd.DataFrame(rows).drop_duplicates('t', keep='last'), pd.DataFrame(days).drop_duplicates('d', keep='last')


def kmafct():
    """KMA short-range land forecast (forecaster-issued text forecast per region), issue 11:00 KST of R = D-1 (05:00 if 11:00 is missing).
    periods of D: 00-12 (am) and 12-24 (pm). sky DB01/DB03/DB04 -> 1/3/4, st = precipitation probability. region code prefix -> fixed box.
    """
    PRE = {'11B': ['cap'], '11C': ['cc'], '11D': ['gw'], '11F': ['hn'], '21F': ['hn'], '11H': ['gb', 'gn']}
    sk = {'DB01': 1.0, 'DB02': 2.0, 'DB03': 3.0, 'DB04': 4.0}
    out = []
    for fp in sorted(glob.glob(str(C.EXT / 'kmafct' / 'kmafct_*.parquet'))):
        d = pd.read_parquet(fp)
        d = d[d.reg.str[:3].isin(PRE)].copy()
        d['sk'] = d.sky.map(sk)
        d['pre'] = d.reg.str[:3]
        d['R'] = d.tmfc.str[:8]
        d['ih'] = d.tmfc.str[8:10]
        d['D'] = d.tmef.str[:8]
        d['pm'] = d.tmef.str[8:10] == '12'
        nxt = (pd.to_datetime(d.R, format='%Y%m%d') + pd.Timedelta(days=1)).dt.strftime('%Y%m%d')
        d = d[(d.D == nxt) & d.ih.isin(['05', '11'])]
        out.append(d.groupby(['R', 'ih', 'pm', 'pre'])[['sk', 'st']].mean().reset_index())
    g = pd.concat(out)
    g = g.sort_values('ih').drop_duplicates(['R', 'pm', 'pre'], keep='last')  # prefer the 11:00 issue
    rows = {}
    for (R, pm), x in g.groupby(['R', 'pm']):
        f = rows.setdefault(R, {})
        s = 'pm' if pm else 'am'
        f[f'kf_sky_{s}_kor'] = x.sk.mean()
        f[f'kf_pop_{s}_kor'] = x.st.mean()
        for _, r in x.iterrows():
            for b in PRE[r.pre]:
                f.setdefault(f'_n_{s}_{b}', []).append((r.sk, r.st))
    recs = []
    for R, f in rows.items():
        o = {k: v for k, v in f.items() if not k.startswith('_n_')}
        for k, v in f.items():
            if k.startswith('_n_'):
                s, b = k[3:].split('_')
                o[f'kf_sky_{s}_{b}'] = float(np.mean([a for a, _ in v]))
                o[f'kf_pop_{s}_{b}'] = float(np.mean([c for _, c in v]))
        recs.append(dict(d=C.dday(day0(f'{R[:4]}-{R[4:6]}-{R[6:]}', 1) + 1), **o))
    return pd.DataFrame(recs).drop_duplicates('d', keep='last')


def provider_regional():
    """Provided station forecasts (issued D-1 10:00 / 17:00) averaged over ALL stations and over the stations inside each fixed box
    (station position = mean provided coordinate of its sites): the freshest consensus on how cloudy the day is. Same value for every site.
    """
    out = None
    for p, cols in (
        ('wa', ['wa_cloud_r17', 'wa_cloud_r10', 'wa_humidity_r17', 'wa_rain_r17', 'wa_temp_r17']),
        (
            'wb',
            [
                'wb_cloud_r17',
                'wb_cloud_r10',
                'wb_uv_idx_r17',
                'wb_vis_r17',
                'wb_ceiling_r17',
                'wb_precip_prob_r17',
                'wb_rel_hum_r17',
                'wb_total_liq_r17',
            ],
        ),
    ):
        key = f'{p}_station'
        W = C.forecast_wide(p)[[key, 't'] + cols]
        L = C.station_locations()[p]
        la = L.lat.reindex(W[key]).to_numpy()
        lo = L.lon.reindex(W[key]).to_numpy()
        for b, (a0, a1, o0, o1) in C.BOXES.items():
            m = np.ones(len(W), bool) if b == 'kor' else ((la >= a0) & (la <= a1) & (lo >= o0) & (lo <= o1))
            if m.sum() == 0:
                continue
            use = cols if b == 'kor' else cols[:2] + ([cols[2]] if p == 'wb' else [])
            g = W[m].groupby('t')[use].mean()
            g.columns = [f'pr_{c}_{b}' for c in use]
            if b == 'kor':
                sd = W.groupby('t')[cols[:1]].std()
                g[f'pr_{cols[0]}_korsd'] = sd.iloc[:, 0]
            out = g if out is None else out.join(g, how='outer')
    out['pr_ab_gap_kor'] = out['pr_wa_cloud_r17_kor'] - out['pr_wb_cloud_r17_kor']  # disagreement of the two providers
    out['pr_wa_rev_kor'] = out['pr_wa_cloud_r17_kor'] - out['pr_wa_cloud_r10_kor']  # revision between the two issues
    out['pr_wb_rev_kor'] = out['pr_wb_cloud_r17_kor'] - out['pr_wb_cloud_r10_kor']
    return out.reset_index()


def ecens_rad():
    """ECMWF IFS ENS 51-member surface solar radiation, 18 UTC run of R = D-2 (uploaded ~02 UTC of D-1 = 11 KST, before the cutoff).
    steps 27 / 33 / 39 h = D 06 / 12 / 18 KST (accumulated J/m2) -> per member mean flux of the morning (06-12), afternoon (12-18) and
    the day (06-18), divided by the clear-sky mean of the same hours at the box centre -> clear-sky index. Ensemble statistics for the
    Korea box (mean, sd, quantiles, share of cloudy / clear members, control member) and mean / sd per fixed regional box.
    """
    # publication time = upload time on the ORIGINAL AWS bucket. The radiation fields sit in the same grib2 objects as the ENS
    # precipitation downloaded earlier (external/ecmwfens, which stores the AWS LastModified under label = run date + 1 day);
    # the Google mirror's Last-Modified is only its copy time (days late for early 2024) and is used only if no AWS record exists.
    aws = {}
    for fp in sorted(glob.glob(str(C.EXT / 'ecmwfens' / 'ecmwfens_*.npz'))):
        z = np.load(fp)
        aws.update({str(r): str(u) for r, u in zip(z['run'], z['upload'])})
    rows = []
    for fp in sorted(glob.glob(str(C.EXT / 'ecmwfensrad' / 'ecr_*.npz'))):
        z = np.load(fp)
        x = z['x']
        runs = z['run']
        ups = z['upload']
        lat, lon, res = axes(x.shape[3], x.shape[4], 'grid')
        M = masks(lat, lon, res)
        for r, xr, up in zip(runs, x, ups):
            r = str(r)
            rl = f'{r[:4]}-{r[4:6]}-{r[6:]}'
            nxt = (pd.Timestamp(rl) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
            up = aws.get(nxt.replace('-', ''), '') or up
            if not upload_ok(up, nxt) or np.isnan(xr).all():  # upload must precede (R+1) 08:00 UTC = D-1 17:00 KST
                continue
            t0 = day0(rl, 2)
            f = {}
            for b, (a0, a1, o0, o1) in C.BOXES.items():
                tt = np.arange(t0 + 7, t0 + 19)
                cs = C.solar(tt, np.full(12, (a0 + a1) / 2), np.full(12, (o0 + o1) / 2))[4]  # hours ending 07..18 KST
                cam, cpm, cd = cs[:6].mean(), cs[6:].mean(), cs.mean()
                am = np.nanmean((xr[:, 1] - xr[:, 0])[:, M[b]], 1) / 21600 / max(cam, 1)
                pm = np.nanmean((xr[:, 2] - xr[:, 1])[:, M[b]], 1) / 21600 / max(cpm, 1)
                dy = np.nanmean((xr[:, 2] - xr[:, 0])[:, M[b]], 1) / 43200 / max(cd, 1)
                ok = np.isfinite(am) & np.isfinite(pm) & np.isfinite(dy)
                am, pm, dy = am[ok], pm[ok], dy[ok]  # runs from 2026-05-12 carry 50 members (no control)
                if len(dy) < 40:
                    f = None
                    break
                f[f'ecr_d_mean_{b}'] = dy.mean()
                f[f'ecr_d_sd_{b}'] = dy.std()
                f[f'ecr_am_mean_{b}'] = am.mean()
                f[f'ecr_pm_mean_{b}'] = pm.mean()
                if b == 'kor':
                    q = np.percentile(dy, [10, 25, 50, 75, 90])
                    f.update(
                        ecr_d_p10_kor=q[0],
                        ecr_d_p25_kor=q[1],
                        ecr_d_p50_kor=q[2],
                        ecr_d_p75_kor=q[3],
                        ecr_d_p90_kor=q[4],
                        ecr_d_min_kor=dy.min(),
                        ecr_d_max_kor=dy.max(),
                        ecr_am_sd_kor=am.std(),
                        ecr_pm_sd_kor=pm.std(),
                        ecr_am_p50_kor=np.median(am),
                        ecr_pm_p50_kor=np.median(pm),
                        ecr_d_pcloudy_kor=float((dy < 0.4).mean()),
                        ecr_d_pclear_kor=float((dy > 0.75).mean()),
                        ecr_d_cellsd_kor=float(
                            np.nanstd(np.nanmean(xr[:, 2] - xr[:, 0], 0)[M[b]]) / 43200 / max(cd, 1)
                        ),
                    )
            if f is not None:
                rows.append(dict(d=C.dday(t0 + 1), **f))
    return pd.DataFrame(rows).drop_duplicates('d', keep='last')


def gfs_sflux():
    """NOAA GFS surface-flux files (native ~13 km grid, hourly): 00 UTC run of R = D-1 (uploaded ~03:40 UTC = 12:40 KST of D-1).
    raw values are averages since the last 6-hourly bucket start -> de-accumulated to hourly means. step f = hour ending (f - 15) KST of D.
    fields: 0 DSWRF (global horizontal), 1 VBDSF (visible direct beam), 2 CSDSF (clear-sky global horizontal).
    -> per hour and fixed box: mean radiation, model clear-sky index (DSWRF / CSDSF), direct share; for the Korea box also the spread of
    the cell clear-sky index (sd, p10, p90, share of cloudy cells); per day and box: day clear-sky index. Same value for every site.
    """
    rows = []
    drows = []
    for fp in sorted(glob.glob(str(C.EXT / 'gfssflux' / 'gsf_*.npz'))):
        z = np.load(fp)
        x = z['x']
        runs = z['run']
        ups = z['upload']
        steps = list(z['steps'])
        lat, lon = z['lat'], z['lon']
        M = masks(lat, lon, float(abs(lat[0] - lat[1])))
        for r, xr, up in zip(runs, x, ups):
            r = str(r)
            rl = f'{r[:4]}-{r[4:6]}-{r[6:]}'
            if not upload_ok(up, rl) or np.isnan(xr).any():
                continue
            t0 = day0(rl, 1)
            hourly = {}
            for i, f in enumerate(steps):
                n = f - 6 * ((f - 1) // 6)  # hours since the bucket start
                if n == 1:
                    hourly[f] = xr[i]
                elif i > 0 and steps[i - 1] == f - 1:
                    hourly[f] = np.maximum(xr[i] * n - xr[i - 1] * (n - 1), 0)
            ds = {b: [0.0, 0.0] for b in C.BOXES}
            for f, a in hourly.items():
                sw, vb, cs = a
                o = {}
                for b in C.BOXES:
                    m = M[b]
                    s, c, v = sw[m].mean(), cs[m].mean(), vb[m].mean()
                    o[f'gfsf_sw_{b}'] = s
                    o[f'gfsf_csi_{b}'] = s / c if c > 30 else np.nan
                    o[f'gfsf_dir_{b}'] = v / s if s > 20 else np.nan
                    ds[b][0] += s
                    ds[b][1] += c
                m = M['kor']
                ok = cs[m] > 30
                if ok.sum() > 10:
                    k = sw[m][ok] / cs[m][ok]
                    q = np.percentile(k, [10, 90])
                    o.update(
                        gfsf_csi_korsd=k.std(),
                        gfsf_csi_p10_kor=q[0],
                        gfsf_csi_p90_kor=q[1],
                        gfsf_cloudy_kor=float((k < 0.5).mean()),
                        gfsf_clear_kor=float((k > 0.85).mean()),
                    )
                o['gfsf_cs_kor'] = cs[m].mean()
                rows.append(dict(t=t0 + f - 15, **o))
            if len(hourly) >= 12:
                drows.append(dict(d=C.dday(t0 + 1), **{f'gfsf_d_csi_{b}': v[0] / max(v[1], 1) for b, v in ds.items()}))
    return pd.DataFrame(rows).drop_duplicates('t', keep='last'), pd.DataFrame(drows).drop_duplicates('d', keep='last')


def ec00():
    """ECMWF IFS HRES, 00 UTC run of R = D-1 (six hours fresher than the 18 UTC run of D-2). A run is used only if its objects were
    published (AWS LastModified) by R 08:00 UTC = D-1 17:00 KST: true from 2025-10 (~07:34 UTC) and in 2024 (~07:55 UTC), false in
    2025-01..09 (~08:34 UTC) -> those days stay NaN. BASE letter 'Z' (validation experiments only, never for a submission) skips the check.
    steps 21..36 h = D 06..21 KST, 3-hourly. accumulated ssrd / strd / ttr / tp are differenced per interval; the interval value is
    placed on its three hours. fields: 0 ssrd 1 strd 2 ttr 3 tp 4 tcwv 5 2t 6 r925 7 r850 8 r700 9 r500. Same value for every site.
    """
    strict = 'Z' not in C.BASE
    rows = []
    drows = []
    lat, lon, res = axes(25, 29, 'grid')
    M = masks(lat, lon, res)
    for fp in sorted(glob.glob(str(C.EXT / 'ec00' / 'ec00_*.npz'))):
        z = np.load(fp)
        for r, xr, up in zip(z['run'], z['x'], z['upload']):
            r = str(r)
            rl = f'{r[:4]}-{r[4:6]}-{r[6:]}'
            if (strict and not upload_ok(up, rl)) or np.isnan(xr[:, 0]).any():
                continue
            t0 = day0(rl, 1)
            for i in range(1, 6):  # interval ending at KST hour he = step - 15 = 9, 12, 15, 18, 21
                he = 6 + 3 * i
                f = {}
                d = (xr[i] - xr[i - 1]) / 10800.0
                for b, (a0, a1, o0, o1) in C.BOXES.items():
                    tt = np.arange(t0 + he - 2, t0 + he + 1)
                    cs = C.solar(tt, np.full(3, (a0 + a1) / 2), np.full(3, (o0 + o1) / 2))[4].mean()
                    s = d[0][M[b]].mean()
                    f[f'ec0_sw_{b}'] = s
                    f[f'ec0_csi_{b}'] = s / cs if cs > 30 else np.nan
                    f[f'ec0_olr_{b}'] = -d[2][M[b]].mean()
                    f[f'ec0_r850_{b}'] = np.nanmean(xr[i, 7][M[b]])
                    f[f'ec0_r700_{b}'] = np.nanmean(xr[i, 8][M[b]])
                    if b == 'kor' and cs > 30:
                        k = d[0][M[b]] / cs
                        q = np.percentile(k, [10, 90])
                        f.update(
                            ec0_csi_korsd=k.std(),
                            ec0_csi_p10_kor=q[0],
                            ec0_csi_p90_kor=q[1],
                            ec0_cloudy_kor=float((k < 0.4).mean()),
                        )
                m = M['kor']
                f.update(
                    ec0_strd_kor=d[1][m].mean(),
                    ec0_tp_kor=d[3][m].mean() * 10800e3,
                    ec0_tp_korsd=d[3][m].std() * 10800e3,
                    ec0_tcwv_kor=np.nanmean(xr[i, 4][m]),
                    ec0_t2_kor=np.nanmean(xr[i, 5][m]) - 273.15,
                    ec0_r925_kor=np.nanmean(xr[i, 6][m]),
                    ec0_r500_kor=np.nanmean(xr[i, 9][m]),
                )
                for h in (he - 2, he - 1, he):
                    rows.append(dict(t=t0 + h, **f))
            g = {}
            for b, (a0, a1, o0, o1) in C.BOXES.items():
                tt = np.arange(t0 + 7, t0 + 19)
                cs = C.solar(tt, np.full(12, (a0 + a1) / 2), np.full(12, (o0 + o1) / 2))[4]
                g[f'ec0_d_csi_{b}'] = (xr[4, 0] - xr[0, 0])[M[b]].mean() / 43200 / max(cs.mean(), 1)
                if b == 'kor':
                    g['ec0_am_csi_kor'] = (xr[2, 0] - xr[0, 0])[M[b]].mean() / 21600 / max(cs[:6].mean(), 1)
                    g['ec0_pm_csi_kor'] = (xr[4, 0] - xr[2, 0])[M[b]].mean() / 21600 / max(cs[6:].mean(), 1)
                    kk = (xr[4, 0] - xr[0, 0])[M[b]] / 43200 / max(cs.mean(), 1)
                    g['ec0_d_csi_korsd'] = kk.std()
                    g['ec0_d_cloudy_kor'] = float((kk < 0.4).mean())
            drows.append(dict(d=C.dday(t0 + 1), **g))
    return pd.DataFrame(rows).drop_duplicates('t', keep='last'), pd.DataFrame(drows).drop_duplicates('d', keep='last')


def ecmwf_fresh():
    """BASE letter 'f' (freshest timely ECMWF run): on delivery days whose 00 UTC run of D-1 was published by D-1 17:00 KST
    (AWS LastModified <= R 08:00 UTC; true for 2024-03..12 and from 2025-10) the ECMWF columns are computed from that run instead of
    the 18 UTC run of D-2 - same variables, same 1-degree cell means, same boxes, same column names, six hours fresher. Days without
    a timely 00 UTC run keep the 18 UTC values. Variables not stored for the 00 UTC run (skt, r300, msl) keep the 18 UTC values.
    'ecmwf_fresh' = 1 on substituted hours. -> hourly table (t + replaced columns)."""
    cl, co, cr = axes(6, 7, 'cell')
    M = masks(cl, co, cr)
    rows = []
    # ec00 fields: 0 ssrd 1 strd 2 ttr 3 tp 4 tcwv 5 2t 6 r925 7 r850 8 r700 9 r500 ; instants at D 06, 09, .., 21 KST (index 0..5)
    V = [
        ('ecmwfrad', 'ssrd', 0, 'acc', 1 / 10800.0, 0.0),
        ('ecmwfrad', 'strd', 1, 'acc', 1 / 10800.0, 0.0),
        ('ecmwfrad', 'ttr', 2, 'acc', 1 / 10800.0, 0.0),
        ('ecmwf', 'tp', 3, 'tp', 1000.0, 0.0),
        ('ecmwf', 'tcwv', 4, 'ins', 1.0, 0.0),
        ('ecmwf', 't2', 5, 'ins', 1.0, -273.15),
        ('ecmwfpl', 'r925', 6, 'ins', 1.0, 0.0),
        ('ecmwfpl', 'r850', 7, 'ins', 1.0, 0.0),
        ('ecmwfpl', 'r700', 8, 'ins', 1.0, 0.0),
        ('ecmwfpl', 'r500', 9, 'ins', 1.0, 0.0),
    ]
    for fp in sorted(glob.glob(str(C.EXT / 'ec00' / 'ec00_*.npz'))):
        z = np.load(fp)
        for r, xr, up in zip(z['run'], z['x'], z['upload']):
            r = str(r)
            rl = f'{r[:4]}-{r[4:6]}-{r[6:]}'
            if not upload_ok(up, rl) or np.isnan(xr).any():
                continue
            t0 = day0(rl, 1)
            cell = (
                xr[:, :, :24, :28].reshape(6, 10, 6, 4, 7, 4).mean((3, 5))
            )  # 0.25-degree points -> 1-degree cell means
            for i in range(6):
                he = 6 + 3 * i
                f = {'ecmwf_fresh': 1.0}
                for src, n, k, kind, sc, of in V:
                    if kind == 'ins':
                        a = cell[i, k] * sc + of
                    elif i == 0:
                        continue  # the accumulation of 03-06 KST is not stored for the 18 UTC run either
                    else:
                        a = (cell[i, k] - cell[i - 1, k]) * sc
                        if kind == 'tp':
                            a = np.maximum(a, 0)
                    f[f'{src}_{n}_kor'] = np.nanmean(a[M['kor']])
                    f[f'{src}_{n}_korsd'] = np.nanstd(a[M['kor']])
                    if n in SPEC[src][2]:
                        for b in C.BOXES:
                            if b != 'kor':
                                f[f'{src}_{n}_{b}'] = np.nanmean(a[M[b]])
                for h in (he - 2, he - 1, he):
                    rows.append(dict(t=t0 + h, **f))
    return pd.DataFrame(rows).drop_duplicates('t', keep='last')


OM_MODELS = {
    'icon_global': 'icon',
    'gem_global': 'gem',
    'meteofrance_arpege_world': 'arp',
    'cma_grapes_global': 'cma',
    'jma_msm': 'msm',
    'ukmo_global_deterministic_10km': 'ukmo',
    'kma_gdps': 'kgd',
}


def ometeo():
    """BASE letter 'o' - LOCAL EXPERIMENTS ONLY (licence and timing not confirmed by the organisers; never in a submission before that).
    Open-Meteo Previous Runs API: other centres' models on a fixed 1-degree grid of 20 points over Korea (a separate downloader).
    Offset (env V3_OMOFF, default day2): previous_day2 = the value predicted 48 h before the valid time, i.e. always produced before
    D-1 17:00 KST. per hour, model and fixed box: clear-sky index (box-mean shortwave / box-centre clear-sky GHI) and cloud cover;
    across models: mean and spread of the national clear-sky index; per day: day clear-sky index per model. Same value for every site.
    """
    off = os.environ.get('V3_OMOFF', 'day2')
    Z = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(str(C.EXT / 'ometeo' / 'prev_*.npz')))]
    cols = [str(c) for c in Z[0]['cols']]
    lat = Z[0]['lat']
    lon = Z[0]['lon']
    tm = np.concatenate([z['time'] for z in Z])
    x = np.concatenate([z['x'] for z in Z], 1)  # points x hours x cols
    t = np.asarray(
        (pd.to_datetime(tm).tz_localize('UTC') - pd.Timestamp('1970-01-01', tz='UTC')) // pd.Timedelta(hours=1), 'int64'
    )
    H = pd.DataFrame({'t': t})
    d = C.dday(t)
    hh = C.kst_hour(t)
    day = (hh >= 8) & (hh <= 18)
    D = {}
    for b, (a0, a1, o0, o1) in C.BOXES.items():
        m = (lat >= a0 - 0.3) & (lat <= a1 + 0.3) & (lon >= o0 - 0.3) & (lon <= o1 + 0.3)
        cs = C.solar(t, np.full(len(t), (a0 + a1) / 2), np.full(len(t), (o0 + o1) / 2))[4]
        ok = cs > 30
        for mo, k in OM_MODELS.items():
            sw = np.nanmean(x[m][:, :, cols.index(f'shortwave_radiation_previous_{off}_{mo}')], 0)
            H[f'om_{k}_csi_{b}'] = np.where(ok, sw / np.maximum(cs, 1), np.nan)
            if b == 'kor':
                H[f'om_{k}_cc_kor'] = np.nanmean(x[m][:, :, cols.index(f'cloud_cover_previous_{off}_{mo}')], 0)
                pt = x[m][:, :, cols.index(f'shortwave_radiation_previous_{off}_{mo}')] / np.maximum(cs, 1)[None]
                H[f'om_{k}_csi_korsd'] = np.where(ok, np.nanstd(pt, 0), np.nan)
            g = (
                pd.DataFrame({'d': d[day], 's': sw[day], 'c': cs[day]})
                .groupby('d')
                .agg(s=('s', lambda v: v.sum(min_count=8)), c=('c', 'sum'))
            )
            D[f'om_{k}_d_csi_{b}'] = g.s / g.c.clip(lower=1)
        kc = [f'om_{k}_csi_{b}' for k in OM_MODELS.values()]
        H[f'om_mean_csi_{b}'] = H[kc].mean(1)
        if b == 'kor':
            H['om_sd_csi_kor'] = H[kc].std(1)
            H['om_n_kor'] = H[kc].notna().sum(1).astype('float32')
    D = pd.DataFrame(D).reset_index().rename(columns={'index': 'd'})
    return H.drop_duplicates('t', keep='last'), D


def build():
    p = C.CACHE / f'ext_hourly{C.BASE}.feather'
    if p.exists():
        return pd.read_feather(p)
    H = None
    for src in SPEC:
        x = eight_interval(src)
        print(src, x.shape, flush=True)
        H = x if H is None else H.merge(x, on='t', how='outer')
    if 'f' in C.BASE:
        assert 'a' in C.BASE, "'f' needs the aligned ECMWF reading ('a')"
        Fz = ecmwf_fresh().set_index('t')
        H = H.set_index('t')
        H['ecmwf_fresh'] = np.where(H['ecmwf_tcwv_kor'].notna(), 0.0, np.nan)
        idx = Fz.index.intersection(H.index)
        miss = [c for c in Fz.columns if c not in H.columns and c != 'ecmwf_fresh']
        assert not miss, miss
        for c in Fz.columns:
            v = Fz.loc[idx, c]
            ok = v.notna().to_numpy()
            H.loc[idx[ok], c] = v.to_numpy()[ok]
        new_t = Fz.index.difference(H.index)
        if len(new_t):
            H = pd.concat([H, Fz.loc[new_t]])
        H = H.reset_index()
        print('ecmwf_fresh', Fz.shape, 'substituted hours', len(idx), 'new hours', len(new_t), flush=True)
    for f in (gefsaer, cams, ldaps_points):
        x = f()
        print(f.__name__, x.shape, flush=True)
        H = H.merge(x, on='t', how='outer')
    D = None
    for src, names in (
        ('gefsm', ['sw', 'tcc', 'apcp']),
        ('gefsc', ['lcc', 'mcc', 'hcc', 'blcc', 'cwat', 'vis']),
        ('gefsc27', ['lcc', 'mcc', 'hcc', 'blcc', 'cwat']),
        ('gefsc33', ['lcc', 'mcc', 'hcc', 'blcc', 'cwat']),
    ):
        x = member_window(src, names, None)
        print(src, x.shape, flush=True)
        D = x if D is None else D.merge(x, on='d', how='outer')
    x = ecmwfens()
    print('ecmwfens', x.shape, flush=True)
    D = D.merge(x, on='d', how='outer')
    if (
        'y' in C.BASE
    ):  # 11-12: GFS surface-flux fixed lattice (gfslat.py, K = 8 -> 6 x 7 areas over the stored box, clear-sky index and direct share),
        #                    the same value for every site; layer A learns the regional sky from the spatial pattern (hourly MAE -2.2% on F4 / S24 / SEA)
        x = pd.read_feather(C.CACHE / 'gfslat8.feather')
        print('gfs lattice', x.shape, flush=True)
        H = H.merge(x, on='t', how='left')
    if (
        'w' in C.BASE
    ):  # 11-12 evening: finer GFS lattice for layer A (gfslat.py K = 2 -> 25 x 29 areas of ~26 km; regional-sky hourly MAE -3.35%
        #                    against -2.23% with K = 8). Columns gfc_ (clear-sky index) / gfd_ (direct share): same value for every site, areas fixed
        #                    from the stored box only. The names avoid layer B's '_csi_' pattern, so the station layer keeps the coarse lattice only.
        x = pd.read_feather(C.CACHE / 'gfslat2.feather')
        x.columns = [c.replace('gl_csi_', 'gfc_').replace('gl_dir_', 'gfd_') for c in x.columns]
        print('gfs fine lattice', x.shape, flush=True)
        H = H.merge(x, on='t', how='left')
    if 'x' in C.BASE:  # 11-12: LDAPS box means (full 1.5 km field) next to the 7 points
        x = ldaps_boxes()
        print('ldaps_boxes', x.shape, flush=True)
        H = H.merge(x, on='t', how='outer')
    if 'k' in C.BASE:
        kh, kd = kmagrid()
        print('kmagrid', kh.shape, kd.shape, flush=True)
        H = H.merge(kh, on='t', how='outer')
        D = D.merge(kd, on='d', how='outer')
        x = kmafct()
        print('kmafct', x.shape, flush=True)
        D = D.merge(x, on='d', how='outer')
    if 'e' in C.BASE:
        x = ecens_rad()
        print('ecens_rad', x.shape, flush=True)
        D = D.merge(x, on='d', how='outer')
    if 'g' in C.BASE:
        gh, gd = gfs_sflux()
        print('gfs_sflux', gh.shape, gd.shape, flush=True)
        H = H.merge(gh, on='t', how='outer')
        D = D.merge(gd, on='d', how='outer')
    if 'z' in C.BASE.lower():
        zh, zd = ec00()
        print('ec00', zh.shape, zd.shape, flush=True)
        H = H.merge(zh, on='t', how='outer')
        D = D.merge(zd, on='d', how='outer')
    if 'o' in C.BASE:
        oh, od = ometeo()
        print('ometeo', oh.shape, od.shape, flush=True)
        H = H.merge(oh, on='t', how='left')
        D = D.merge(od, on='d', how='left')
    if 'p' in C.BASE:
        x = provider_regional()
        print('provider_regional', x.shape, flush=True)
        H = H.merge(x, on='t', how='left')
    H = H.sort_values('t').reset_index(drop=True)
    H['d'] = C.dday(H.t.to_numpy())
    H = H.merge(D, on='d', how='left').drop(columns='d')
    # clear-sky indices against the box-centre clear-sky GHI (own solar model)
    for b, (a0, a1, o0, o1) in C.BOXES.items():
        cz, el, az, e0, cs = C.solar(H.t.to_numpy(), np.full(len(H), (a0 + a1) / 2), np.full(len(H), (o0 + o1) / 2))
        ok = cs > 30
        for src in ('gfs_sw', 'gefs_sw', 'ecmwfrad_ssrd'):
            c = f'{src}_{b}'
            if c in H:
                H[f'{src}_csi_{b}'] = np.where(ok, H[c] / np.maximum(cs, 1), np.nan)
        pt = 'kor' if b == 'kor' else b
        if f'ld_4200_{pt}' in H:
            H[f'ld_csi_{pt}'] = np.where(ok, H[f'ld_4200_{pt}'] / np.maximum(cs, 1), np.nan)
            H[f'ld_dirfrac_{pt}'] = np.where(
                H[f'ld_4200_{pt}'] > 20, H[f'ld_4198_{pt}'] / np.maximum(H[f'ld_4200_{pt}'], 1), np.nan
            )
        if f'ld_bx_4200_{b}_mean' in H:  # box-mean clear-sky index, its spread inside the box, direct share
            g_ = H[f'ld_bx_4200_{b}_mean']
            H[f'ld_bx_csi_{b}'] = np.where(ok, g_ / np.maximum(cs, 1), np.nan)
            H[f'ld_bx_csip10_{b}'] = np.where(ok, H[f'ld_bx_4200_{b}_p10'] / np.maximum(cs, 1), np.nan)
            H[f'ld_bx_csip90_{b}'] = np.where(ok, H[f'ld_bx_4200_{b}_p90'] / np.maximum(cs, 1), np.nan)
            H[f'ld_bx_dirfrac_{b}'] = np.where(g_ > 20, H[f'ld_bx_4198_{b}_mean'] / np.maximum(g_, 1), np.nan)
    if 'e' in C.BASE:  # half-day value matching the hour (morning statistics up to 12 KST, afternoon after)
        hh = C.kst_hour(H.t.to_numpy())
        for b in C.BOXES:
            H[f'ecr_half_{b}'] = np.where(hh <= 12, H[f'ecr_am_mean_{b}'], H[f'ecr_pm_mean_{b}'])
        H['ecr_half_sd_kor'] = np.where(hh <= 12, H['ecr_am_sd_kor'], H['ecr_pm_sd_kor'])
    H = H.astype({c: 'float32' for c in H.columns if c != 't'})
    H.to_feather(p)
    return H


if __name__ == '__main__':
    H = build()
    print('ext hourly', H.shape, C.kst(H.t.min()), C.kst(H.t.max()))
    cov = H.notna().groupby(C.kst(H.t.to_numpy()).year).mean()
    for pre in (
        'gfs_',
        'gefs_',
        'ecmwf_',
        'ecmwfrad_',
        'cams_',
        'ld_',
        'aer_',
        'gefsm_',
        'gefsc_',
        'ens_',
        'kg_',
        'kf_',
        'pr_',
        'ecr_',
    ):
        cs = [c for c in H.columns if c.startswith(pre)]
        print(pre, len(cs), cov[cs].mean(1).round(2).to_dict())
