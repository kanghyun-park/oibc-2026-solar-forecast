"""External source: NOAA GFS 1-degree forecasts, public (CC BY 4.0, attribution: NOAA/NCEP GFS),
re-downloadable from the same address: https://noaa-gfs-bdp-pds.s3.amazonaws.com (AWS Open Data, archive from 2021-01-01).

For each run date R (00Z cycle = 09 KST on R; uploaded ~12:30 KST, before the 17:00 KST cutoff for delivery day D = R+1)
we fetch only two fields by HTTP byte range (.idx): DSWRF:surface and TCDC:entire atmosphere, interval averages,
forecast hours 15..39 (3-hourly), cropped to a fixed Korea box 33-39N x 124-131E (no site coordinates involved).
fh 18..39 cover D 01..24 KST (hour-ending); fh15 is only needed to de-accumulate the 6-hour averages.
Upload time (S3 LastModified) of every file is stored so the cutoff can be checked per day.
usage: python gfs_download.py [START END]   (default 2021-01-01 2026-05-31; resumable, one npz per month)"""

import sys, re, io, time, json, datetime as dt, urllib.request, concurrent.futures as cf
from pathlib import Path
import threading
import numpy as np
import eccodes

LOCK = threading.Lock()  # eccodes is not thread-safe: downloads run in parallel, decoding one at a time

URL = 'https://noaa-gfs-bdp-pds.s3.amazonaws.com'
OUT = Path(__file__).resolve().parent.parent / 'external' / 'gfs'
OUT.mkdir(parents=True, exist_ok=True)
FH = list(range(15, 40, 3))
VARS = [('DSWRF', 'surface'), ('TCDC', 'entire atmosphere')]
LAT = np.arange(39, 32, -1)
LON = np.arange(124, 132)  # 7 x 8 points of the 1-degree grid


def get(url, rng=None, tries=5):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={'Range': f'bytes={rng[0]}-{rng[1]}'} if rng else {})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as e:
            if getattr(e, 'code', None) == 404:
                return None
            time.sleep(2 * (k + 1))
    return None


def listing(day, sub):
    x = get(f'{URL}/?list-type=2&prefix=gfs.{day}/00/{sub}gfs.t00z.pgrb2.1p00.f0').decode()
    return {
        k.split('.f')[-1]: m
        for k, m in re.findall(r'<Key>([^<]*?pgrb2\.1p00\.f\d{3})</Key><LastModified>([^<]*)</LastModified>', x)
    }


def field(day, fh, sub):
    base = f'{URL}/gfs.{day}/00/{sub}gfs.t00z.pgrb2.1p00.f{fh:03d}'
    idx = get(base + '.idx')
    if idx is None:
        return None
    lines = idx.decode().strip().split('\n')
    out = []
    for var, lev in VARS:
        hit = None
        for i, ln in enumerate(lines):
            p = ln.split(':')
            if p[3] == var and p[4] == lev and 'ave fcst' in p[5]:
                a, b = map(int, re.match(r'(\d+)-(\d+) hour', p[5]).groups())
                hit = (int(p[1]), int(lines[i + 1].split(':')[1]) - 1 if i + 1 < len(lines) else '', a, b)
                break  # '' = to end of file
        if hit is None:
            return None
        v = None
        for _ in range(4):  # a truncated byte-range response fails to decode -> fetch again
            try:
                msg = get(base, (hit[0], hit[1]))
                if not msg or msg[:4] != b'GRIB' or msg[-4:] != b'7777':  # incomplete message: never hand it to eccodes
                    time.sleep(2)
                    continue
                with LOCK:
                    h = eccodes.codes_new_from_message(msg)
                    v = eccodes.codes_get_values(h).reshape(eccodes.codes_get(h, 'Nj'), eccodes.codes_get(h, 'Ni'))
                    eccodes.codes_release(h)
                break
            except Exception:
                time.sleep(2)
        if v is None:
            return None
        lat0 = 90  # 1-degree grid: rows 90..-90, cols 0..359
        out.append((v[np.ix_(lat0 - LAT, LON)].astype('float32'), hit[2], hit[3]))
    return out


def run_day(day):
    sub = 'atmos/'
    lm = listing(day, sub)
    if not lm:  # before GFS v16 (2021-03-22) files sit directly under the cycle folder
        sub = ''
        lm = listing(day, sub)
    F = {fh: field(day, fh, sub) for fh in FH}
    arr = np.full((len(FH) - 1, len(VARS), len(LAT), len(LON)), np.nan, 'float32')
    for j, fh in enumerate(FH[1:]):
        cur, prv = F[fh], F[fh - 3]
        for k in range(len(VARS)):
            if cur is None:
                continue
            v, a, b = cur[k]
            if b - a == 3:
                arr[j, k] = v
            elif b - a == 6 and prv is not None and prv[k][1] == a:
                arr[j, k] = (6 * v - 3 * prv[k][0]) / 3  # (a..b avg) -> (b-3..b avg)
    up = max((lm.get(f'{fh:03d}', '') for fh in FH), default='')
    return arr, up


if __name__ == '__main__':
    s, e = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ('2021-01-01', '2026-05-31')
    d0, d1 = dt.date.fromisoformat(s), dt.date.fromisoformat(e)
    months = sorted({(d0 + dt.timedelta(i)).strftime('%Y%m') for i in range((d1 - d0).days + 1)})
    for mo in months:
        fp = OUT / f'gfs_{mo}.npz'
        if fp.exists():
            continue
        days = [
            d.strftime('%Y%m%d')
            for d in (d0 + dt.timedelta(i) for i in range((d1 - d0).days + 1))
            if d.strftime('%Y%m') == mo
        ]
        with cf.ThreadPoolExecutor(8) as ex:
            res = list(ex.map(run_day, days))
        np.savez(fp, run=np.array(days), x=np.stack([r[0] for r in res]), upload=np.array([r[1] for r in res]))
        nan = np.mean([np.isnan(r[0]).any() for r in res])
        print(f'{mo}: {len(days)} runs, runs with gaps {nan:.0%}, latest upload {max(r[1] for r in res)}', flush=True)
    print('GFS_DONE')
