"""v3 layer-A targets (observations; used ONLY as training targets, never as inputs; nothing after 2025-06-01 00:00 KST is read).
ASOS hourly (raw txt): tm (KST, end of hour) stn ta td hm ca(total cloud /10) cam(mid-low cloud /10) chm(lowest base, 100 m) vs ss(sunshine h) si(MJ/m2)
  -> station clear-sky index si / clear-sky GHI, sunshine share, cloud; box means over mainland stations inside the fixed boxes.
GK2A (stored box summaries per scan at HH:00 KST, hours 08..18) -> hour-ending h target = mean of scans h-1 and h; DSR -> clear-sky index.
"""

import glob, os, numpy as np, pandas as pd
import core as C


def asos_stations():
    rows = []
    for l in open(C.EXT / 'asos_meta' / 'stn_sfc.txt', encoding='cp949', errors='replace'):
        s = l.split()
        if s and s[0].isdigit():
            rows.append((int(s[0]), float(s[1]), float(s[2])))
    st = pd.DataFrame(rows, columns=['stn', 'lon', 'lat']).drop_duplicates('stn')
    return st[(st.lat > 33.9) & (st.lat < 38.7) & (st.lon > 125.9) & (st.lon < 129.7)]


QOBS = (
    C.ROOT.parent / 'quarantine_eval_period_obs'
)  # observations after 2025-05-31 (kept apart; read only by the rolling layer A, see layer_a.run_roll)


def asos(roll=False):
    p = C.CACHE / ('tgt_asosR.feather' if roll else 'tgt_asos.feather')
    if p.exists():
        return pd.read_feather(p)
    cols = ['tm', 'stn', 'ta', 'td', 'hm', 'ca', 'cam', 'chm', 'vs', 'ss', 'si']
    fs = [f for f in sorted(glob.glob(str(C.EXT / 'asos' / '*.txt'))) if os.path.getsize(f) > 0]
    if roll:
        fs += [f for f in sorted(glob.glob(str(QOBS / 'asos' / '*.txt'))) if os.path.getsize(f) > 0]
    d = pd.concat([pd.read_csv(f, sep=r'\s+', header=None, names=cols, dtype={'tm': str}) for f in fs])
    d = d.replace([-9, -9.0, -99.0], np.nan)
    d['t'] = C.t_of(pd.to_datetime(d.tm, format='%Y%m%d%H%M').dt.tz_localize('Asia/Seoul'))
    d = (d if roll else d[d.t <= C.OBS_END]).drop_duplicates(['stn', 't'])
    st = asos_stations()
    d = d.merge(st, on='stn')
    cz, el, az, e0, cs = C.solar(d.t.to_numpy(), d.lat.to_numpy(), d.lon.to_numpy())
    d = d[cs > 50].copy()
    cs = cs[cs > 50]
    d['csi'] = (d.si.to_numpy() * 1e6 / 3600 / cs).clip(0, 1.4)
    d['sun'] = d.ss.clip(0, 1)
    d['cld'] = d.ca / 10
    out = []
    for b, (a0, a1, o0, o1) in C.BOXES.items():
        m = (d.lat >= a0) & (d.lat <= a1) & (d.lon >= o0) & (d.lon <= o1)
        g = d[m].groupby('t')[['csi', 'sun', 'cld']].mean()
        g.columns = [f'as_{c}_{b}' for c in g.columns]
        out.append(g)
    T = (
        pd.concat(out, axis=1)
        .reset_index()
        .astype({f'as_{c}_{b}': 'float32' for c in ('csi', 'sun', 'cld') for b in C.BOXES})
    )
    T.to_feather(p)
    return T


def gk2a(roll=False):
    p = C.CACHE / ('tgt_gk2aR.feather' if roll else 'tgt_gk2a.feather')
    if p.exists():
        return pd.read_feather(p)
    rec = []
    for fp in sorted(
        glob.glob(str(C.EXT / 'gk2at' / '*.npz')) + (glob.glob(str(QOBS / 'gk2at' / '*.npz')) if roll else [])
    ):
        z = np.load(fp)
        cols = [str(c) for c in z['cols']]
        day = os.path.basename(fp)[:8]
        keep = [i for i, c in enumerate(cols) if c.split('_')[0] in ('dsr', 'ca', 'clr', 'ovc')]
        for h, row in zip(z['hours'], z['A']):
            rec.append(
                dict(
                    scan=C.T(f'{day[:4]}-{day[4:6]}-{day[6:]} {int(h):02d}:00'),
                    **{cols[i]: float(row[i]) for i in keep},
                )
            )
    s = pd.DataFrame(rec).drop_duplicates('scan').set_index('scan').sort_index()
    s = s.reindex(np.arange(s.index.min(), s.index.max() + 1))
    h = (s + s.shift(1)) / 2  # hour ending at scan time h = mean(scan h-1, scan h)
    h = h.dropna(how='all')
    h.index.name = 't'
    h = h.reset_index()
    h = h if roll else h[h.t <= C.OBS_END]
    for b, (a0, a1, o0, o1) in C.BOXES.items():
        cz, el, az, e0, cs = C.solar(h.t.to_numpy(), np.full(len(h), (a0 + a1) / 2), np.full(len(h), (o0 + o1) / 2))
        h[f'gk_csi_{b}'] = np.where(cs > 50, (h[f'dsr_{b}'] / np.maximum(cs, 1)).clip(0, 1.4), np.nan)
        h[f'gk_ca_{b}'] = h[f'ca_{b}']
        h[f'gk_clr_{b}'] = h[f'clr_{b}']
    h = h[['t'] + [c for c in h.columns if c.startswith('gk_')]].astype(
        {c: 'float32' for c in h.columns if c.startswith('gk_')}
    )
    h.to_feather(p)
    return h


if __name__ == '__main__':
    A = asos()
    G = gk2a()
    print('asos', A.shape, C.kst(A.t.min())[0], C.kst(A.t.max())[0])
    print(A.describe().T[['count', 'mean', 'min', 'max']].head(8).round(3))
    print('gk2a', G.shape, C.kst(G.t.min())[0], C.kst(G.t.max())[0])
    print(G.describe().T[['count', 'mean', 'min', 'max']].head(8).round(3))
    j = A.merge(G, on='t')
    print('corr ASOS csi vs GK2A csi (kor):', round(j.as_csi_kor.corr(j.gk_csi_kor), 3))
