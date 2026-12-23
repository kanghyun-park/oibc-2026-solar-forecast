"""NOAA GFS surface-flux files (public domain, AWS open-data bucket noaa-gfs-bdp-pds, re-downloadable): native ~13 km Gaussian grid,
hourly steps. 00 UTC run of R = D-1 (uploaded ~03:40 UTC = 12:40 KST of D-1, before the D-1 17:00 KST cutoff).
steps f021..f034 = D 06..19 KST. Fields (averages since the last 6-hourly bucket start; de-accumulated later in ext.py):
  DSWRF:surface (global horizontal), VBDSF:surface (visible direct beam), CSDSF:surface (clear-sky global horizontal).
Only the fixed Korea box 33-39N x 124-131E is kept (same box for every site). Byte ranges via the .idx files.
usage (Anaconda python, eccodes): python dl_gfs_sflux.py START END [--fill]  -> external/gfssflux/gsf_YYYYMM.npz (resumable)
"""

import sys, time, threading, datetime as dt, urllib.request, concurrent.futures as cf
from pathlib import Path
import numpy as np, eccodes

OUT = Path(__file__).resolve().parent.parent / 'external' / 'gfssflux'
OUT.mkdir(parents=True, exist_ok=True)
HOST = 'https://noaa-gfs-bdp-pds.s3.amazonaws.com'
STEPS = list(range(21, 35))
FIELDS = ['DSWRF:surface', 'VBDSF:surface', 'CSDSF:surface']
LOCK = threading.Lock()
SEL = {}


def get(url, rng=None, tries=5):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={'Range': f'bytes={rng[0]}-{rng[1]}'} if rng else {})
            with urllib.request.urlopen(req, timeout=90) as r:
                return r.read(), r.headers.get('Last-Modified', '')
        except Exception as e:
            if '404' in str(e):
                return None, ''
            time.sleep(1.5 * (k + 1))
    return None, ''


def crop(msg):
    with LOCK:
        h = eccodes.codes_new_from_message(msg)
        try:
            ni, nj = eccodes.codes_get(h, 'Ni'), eccodes.codes_get(h, 'Nj')
            key = (ni, nj)
            if key not in SEL:
                la = eccodes.codes_get_array(h, 'latitudes').reshape(nj, ni)
                lo = eccodes.codes_get_array(h, 'longitudes').reshape(nj, ni) % 360
                rows = np.where((la[:, 0] <= 39.001) & (la[:, 0] >= 32.999))[0]
                cols = np.where((lo[0] >= 123.999) & (lo[0] <= 131.001))[0]
                order = rows[np.argsort(-la[rows, 0])]
                SEL[key] = (order, cols[np.argsort(lo[0, cols])], la[order, 0], lo[0, cols])
            rows, cols = SEL[key][:2]
            return eccodes.codes_get_values(h).reshape(nj, ni)[np.ix_(rows, cols)].astype('float32')
        finally:
            eccodes.codes_release(h)


def one(day, st):
    """-> {field index: array}, upload string  (None if the file / a field is missing)"""
    base = f'{HOST}/gfs.{day}/00/atmos/gfs.t00z.sfluxgrbf{st:03d}.grib2'
    idx, _ = get(base + '.idx')
    if not idx:
        return None, ''
    L = [l.split(':') for l in idx.decode().splitlines() if l]
    res = {}
    up = ''
    for i, l in enumerate(L):
        for fi, f in enumerate(FIELDS):
            v, lev = f.split(':')
            if l[3] == v and l[4] == lev and 'ave' in l[5] and fi not in res:
                if i + 1 >= len(L):
                    return None, ''
                for attempt in range(3):  # a truncated / corrupted response fails in the decoder -> fetch again
                    b, lm = get(base, (int(l[1]), int(L[i + 1][1]) - 1))
                    try:
                        res[fi] = crop(b) if b is not None else None
                    except Exception:
                        res[fi] = None
                    if res[fi] is not None:
                        break
                if res[fi] is None:
                    return None, ''
                up = lm
    return (res, up) if len(res) == len(FIELDS) else (None, '')


def run_day(day):
    with cf.ThreadPoolExecutor(14) as ex:
        got = list(ex.map(lambda st: one(day, st), STEPS))
    if any(g[0] is None for g in got):
        return None, ''
    shp = got[0][0][0].shape
    arr = np.full((len(STEPS), len(FIELDS)) + shp, np.nan, 'float32')
    up = ''
    for si, (res, lm) in enumerate(got):
        for fi, a in res.items():
            if a.shape != shp:
                return None, ''
            arr[si, fi] = a
        up = max(up, lm and dt.datetime.strptime(lm, '%a, %d %b %Y %H:%M:%S %Z').strftime('%Y-%m-%dT%H:%M:%S'))
    return arr, up


if __name__ == '__main__':
    d0, d1 = dt.date.fromisoformat(sys.argv[1]), dt.date.fromisoformat(sys.argv[2])
    days = [d0 + dt.timedelta(i) for i in range((d1 - d0).days + 1)]
    for mo in sorted({d.strftime('%Y%m') for d in days}):
        fp = OUT / f'gsf_{mo}.npz'
        FILL = '--fill' in sys.argv
        old = {}
        if fp.exists():
            if not FILL:
                continue
            z = np.load(fp)
            old = {str(r): (x, str(u)) for r, x, u in zip(z['run'], z['x'], z['upload'])}
            LL = (z['lat'], z['lon'])
        dd = [d.strftime('%Y%m%d') for d in days if d.strftime('%Y%m') == mo]
        t0 = time.time()
        X = []
        U = []
        R = []
        for d in dd:
            a, up = old[d] if d in old else run_day(d)
            if a is not None:
                X.append(a)
                U.append(up)
                R.append(d)
        if X and len({x.shape for x in X}) == 1 and len(R) > len(old):
            if SEL:
                key = next(iter(SEL))
                LL = (SEL[key][2], SEL[key][3])
            np.savez_compressed(
                fp, run=np.array(R), x=np.stack(X), upload=np.array(U), steps=np.array(STEPS), lat=LL[0], lon=LL[1]
            )
        print(
            f'{mo}: {len(R)}/{len(dd)} runs, {time.time() - t0:.0f}s, shape {X[0].shape if X else None}, upload e.g. {U[0] if U else ""}',
            flush=True,
        )
    print('GSF_DONE', flush=True)
