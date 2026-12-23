"""GFS surface-flux grid (external/gfssflux, native ~13 km, hourly, 2022-01 ..; 00 UTC run of D-1, uploaded ~12:40 KST of D-1) ->
coarse FIXED lattice features, the same value for every site (rule 7 of the notice: areas fixed without looking at site positions,
any number of areas, all of them given to every site). Lattice = the stored 51 x 59 grid cut into K x K blocks (default 4, ~52 km,
12 x 14 areas over the whole stored box). Per area and hour: model clear-sky index (DSWRF / CSDSF) and direct-beam share.
Same run filter (upload before D-1 17:00 KST) and de-accumulation as ext.gfs_sflux.
usage: python gfslat.py [K]  -> cache/gfslat{K}.feather (t, gl_csi_r_c, gl_dir_r_c)"""

import sys, glob, numpy as np, pandas as pd
import core as C, ext

K = int(sys.argv[1]) if len(sys.argv) > 1 else 4
rows = []
for fp in sorted(glob.glob(str(C.EXT / 'gfssflux' / 'gsf_*.npz'))):
    z = np.load(fp)
    x = z['x']
    runs = z['run']
    ups = z['upload']
    steps = list(z['steps'])
    nr, nc = x.shape[-2] // K, x.shape[-1] // K
    blk = lambda v: v[: nr * K, : nc * K].reshape(nr, K, nc, K).mean(axis=(1, 3))
    for r, xr, up in zip(runs, x, ups):
        r = str(r)
        rl = f'{r[:4]}-{r[4:6]}-{r[6:]}'
        if not ext.upload_ok(up, rl) or np.isnan(xr).any():
            continue
        t0 = ext.day0(rl, 1)
        hourly = {}
        for i, f in enumerate(steps):
            n = f - 6 * ((f - 1) // 6)
            if n == 1:
                hourly[f] = xr[i]
            elif i > 0 and steps[i - 1] == f - 1:
                hourly[f] = np.maximum(xr[i] * n - xr[i - 1] * (n - 1), 0)
        for f, a in hourly.items():
            sw, vb, cs = blk(a[0]), blk(a[1]), blk(a[2])
            csi = np.where(cs > 30, sw / np.maximum(cs, 1), np.nan)
            dr = np.where(sw > 20, vb / np.maximum(sw, 1), np.nan)
            o = {'t': int(t0 + f - 15)}
            for i_ in range(nr):
                for j_ in range(nc):
                    o[f'gl_csi_{i_}_{j_}'] = csi[i_, j_]
                    o[f'gl_dir_{i_}_{j_}'] = dr[i_, j_]
            rows.append(o)
D = pd.DataFrame(rows).drop_duplicates('t', keep='last').sort_values('t').reset_index(drop=True)
D = D.astype({c: 'float32' for c in D.columns if c != 't'})
D.to_feather(C.CACHE / f'gfslat{K}.feather')
d = C.kst(D.t.to_numpy())
print(
    f'gfslat{K}: {D.shape}, hours {len(D)}, {d.min()} .. {d.max()}, NaN share {float(D.drop(columns="t").isna().mean().mean()):.3f}'
)
