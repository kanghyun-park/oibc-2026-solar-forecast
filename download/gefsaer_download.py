"""NOAA GEFS-Aerosols (GEFS v12 chem, control) aerosol optical depth forecasts. Public NOAA data on AWS Open Data
(https://noaa-gefs-pds.s3.amazonaws.com, archive from 2020-09; attribution NOAA/NCEP GEFS-Aerosols), re-downloadable from
the same address. 00Z run of day R (uploaded ~04:15 UTC = 13:15 KST, before the 17:00 KST cutoff for delivery day D = R+1).
Fields: total AOD 550 nm and dust AOD 550 nm (a2d_0p25 files), forecast hours 24..33 (09..18 KST on D), averaged into 1-degree
cells of the fixed Korea box 33-39N x 124-131E (no site coordinates). S3 Last-Modified kept per run for the cutoff check.
usage: python gefsaer_download.py [START END]   (default 2021-05-01 2026-05-31; resumable, one npz per month)"""

import os, sys, time, datetime as dt, urllib.request, concurrent.futures as cf, threading
from pathlib import Path
import numpy as np
import eccodes

LOCK = threading.Lock()
URL = 'https://noaa-gefs-pds.s3.amazonaws.com'
OUT = Path(__file__).resolve().parent.parent / 'external' / 'gefsaer'
OUT.mkdir(parents=True, exist_ok=True)
FH = [24, 27, 30, 33]
FIELDS = [('AOTK', 'aerosol=Total Aerosol:', '5.45e-07'), ('AOTK', 'aerosol=Dust Dry:', '5.45e-07')]
LAT0, LAT1, LON0, LON1 = 39, 33, 124, 131


def get(url, rng=None, tries=5):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={'Range': f'bytes={rng[0]}-{rng[1]}'} if rng else {})
            with urllib.request.urlopen(req, timeout=90) as r:
                return r.read(), r.headers.get('Last-Modified')
        except Exception as e:
            if getattr(e, 'code', None) == 404:
                return None, None
            time.sleep(3 * (k + 1))
    return None, None


def decode(msg):
    with LOCK:
        h = eccodes.codes_new_from_message(msg)
        ni, nj = eccodes.codes_get(h, 'Ni'), eccodes.codes_get(h, 'Nj')
        la0, lo0 = eccodes.codes_get(h, 'latitudeOfFirstGridPointInDegrees'), eccodes.codes_get(
            h, 'longitudeOfFirstGridPointInDegrees'
        )
        dla, dlo = eccodes.codes_get(h, 'jDirectionIncrementInDegrees'), eccodes.codes_get(
            h, 'iDirectionIncrementInDegrees'
        )
        v = eccodes.codes_get_values(h).reshape(nj, ni)
        eccodes.codes_release(h)
    lat = la0 - dla * np.arange(nj)
    lon = (lo0 + dlo * np.arange(ni) + 360) % 360
    out = np.full((LAT0 - LAT1, LON1 - LON0), np.nan, 'float32')
    for i in range(LAT0 - LAT1):
        ri = (lat <= LAT0 - i) & (lat > LAT0 - i - 1)
        for j in range(LON1 - LON0):
            cj = (lon >= LON0 + j) & (lon < LON0 + j + 1)
            out[i, j] = v[np.ix_(ri, cj)].mean()
    return out


def one(day, fh):
    base = f'{URL}/gefs.{day}/00/chem/pgrb2ap25/gefs.chem.t00z.a2d_0p25.f{fh:03d}.grib2'
    idx, _ = get(base + '.idx')
    out = np.full((len(FIELDS), LAT0 - LAT1, LON1 - LON0), np.nan, 'float32')
    lm = None
    if idx is None:
        return out, None
    lines = idx.decode().strip().split('\n')
    offs = [int(l.split(':')[1]) for l in lines]
    for k, (p, a, wl) in enumerate(FIELDS):
        for n, l in enumerate(lines):
            if f':{p}:entire atmosphere:' in l and a.lower() in l.lower() and f'>={wl}' in l:
                end = offs[n + 1] - 1 if n + 1 < len(offs) else ''
                msg, lm = get(base, (offs[n], end))
                if msg and msg[:4] == b'GRIB':
                    try:
                        out[k] = decode(msg)
                    except Exception:
                        pass
                break
    return out, lm


def run_day(day):
    x = np.full((len(FH), len(FIELDS), LAT0 - LAT1, LON1 - LON0), np.nan, 'float32')
    ups = []
    for i, fh in enumerate(FH):
        x[i], lm = one(day, fh)
        if lm:
            ups.append(dt.datetime.strptime(lm, '%a, %d %b %Y %H:%M:%S GMT'))
    return x, (max(ups).strftime('%Y-%m-%dT%H:%M:%S') if ups else '')


def main():
    a = sys.argv[1] if len(sys.argv) > 1 else '2021-05-01'
    b = sys.argv[2] if len(sys.argv) > 2 else '2026-05-31'
    d0, d1 = dt.date.fromisoformat(a), dt.date.fromisoformat(b)
    months = sorted({(d0 + dt.timedelta(k)).strftime('%Y%m') for k in range((d1 - d0).days + 1)})
    for ym in months:
        f = OUT / f'gefsaer_{ym}.npz'
        if f.exists():
            continue
        days = [(d0 + dt.timedelta(k)).strftime('%Y%m%d') for k in range((d1 - d0).days + 1)]
        days = [d for d in days if d[:6] == ym]
        with cf.ThreadPoolExecutor(int(os.environ.get('NTHR', '8'))) as ex:
            res = list(ex.map(run_day, days))
        x = np.stack([r[0] for r in res])
        up = np.array([r[1] for r in res])
        np.savez(f, run=np.array(days), x=x, upload=up)
        print(f'{ym}: {len(days)} runs, missing {int(np.isnan(x[:, :, 0]).all((1, 2, 3)).sum())}', flush=True)
    print('GEFSAER_DONE')


if __name__ == '__main__':
    main()
