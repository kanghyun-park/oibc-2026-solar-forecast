"""ECMWF IFS open data, same rules as nwp_download.py / public (ECMWF open data, CC BY 4.0, commercial use allowed),
re-downloadable from the same address (AWS Open Data bucket ecmwf-forecasts, archive from 2023-01-18), fixed Korea box 33-39N x 124-131E
(no site coordinates; box summaries, same value for every site).

Run used for delivery day D: the 18Z run of D-2 (UTC), uploaded ~00:50Z of D-1 = 09:50 KST < 17:00 KST cutoff. It is stored under
run label R = D-1 (UTC date) with steps 21..45 h = R 00Z + 15..39 h, so src/ext.py maps it exactly like the GFS 00Z run of R.
Open-data surface fields available over the whole archive used here: tp, tcwv, 2t, skt (radiation/cloud only from 2025, not used).
Grid (0.4 deg, later 0.25 deg) is reduced to 1-degree cell means inside the box -> (6 lat, 7 lon), so the shape is fixed.
Array per run: (8 intervals for D 01..24 KST hour-ending, 4 vars, 6, 7); only the 5 daytime intervals (ending 09..21 KST) are filled. tp is the 3-hour accumulation (mm); other fields are
the value at the end of the interval. Upload time (S3 LastModified of the files used, max) is stored.
usage: python ecmwf_download.py [START END]   (resumable, one npz per month under external/ecmwf/)"""

import sys, json, time, socket, datetime as dt, urllib.request, concurrent.futures as cf, threading
from pathlib import Path
import numpy as np
import eccodes

URL = 'https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com'
LOCK = threading.Lock()  # eccodes is not thread-safe
socket.setdefaulttimeout(60)  # a stalled read (CloseWait) hung the 2025-06 month once
FH = list(range(18, 46, 3))  # step 21..45 = D 00..24 KST; 18 only differences tp
USE = set(
    range(27, 43, 3)
)  # downloaded steps: daytime intervals ending 09..21 KST (+27 for tp); others stay NaN (PV is 0 at night)
VARS = [('tp', 1000.0, 0.0), ('tcwv', 1.0, 0.0), ('2t', 1.0, -273.15), ('skt', 1.0, -273.15)]  # (param, scale, offset)
LAT0, LAT1, LON0, LON1 = 39, 33, 124, 131
DIRS = ['0p4-beta', 'ifs/0p4-beta', 'ifs/0p25']


def get(url, rng=None, tries=6):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={'Range': f'bytes={rng[0]}-{rng[1]}'} if rng else {})
            with urllib.request.urlopen(req, timeout=90) as r:
                return r.read(), r.headers.get('Last-Modified')
        except Exception as e:
            if getattr(e, 'code', None) == 404:
                return None, None
            time.sleep(3 * (k + 1))  # 503 slow-downs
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


def step(day, fh):
    """-> (dict param -> field, last-modified) for run (day)18Z step fh, or (None, None)"""
    for d, st in [
        (d, st) for d in DIRS for st in ('scda', 'oper')
    ]:  # 18Z HRES stream renamed scda -> oper on 2026-05-12
        base = f'{URL}/{day}/18z/{d}/{st}/{day}180000-{fh}h-{st}-fc'
        idx, lm = get(base + '.index')
        if idx is None:
            continue
        ent = {}
        for ln in idx.decode().strip().split('\n'):
            e = json.loads(ln)
            if e.get('levtype') == 'sfc' and e['param'] in [p for p, _, _ in VARS]:
                ent[e['param']] = (e['_offset'], e['_offset'] + e['_length'] - 1)
        out = {}
        if not ent:
            return out, lm
        for p, sc, of in VARS:  # one range request per field (~0.5 MB; the surface block spans ~28 MB)
            if p not in ent:
                continue
            for _ in range(4):
                msg, _ = get(base + '.grib2', ent[p])
                if msg and msg[:4] == b'GRIB' and msg[-4:] == b'7777':
                    try:
                        out[p] = decode(msg) * sc + of
                        break
                    except Exception:
                        pass
                time.sleep(2)
        return out, lm
    return None, None


def run_day(R):
    """R = delivery day - 1 (UTC date, YYYYMMDD); uses the 18Z run of R - 1"""
    prev = (dt.date(int(R[:4]), int(R[4:6]), int(R[6:])) - dt.timedelta(1)).strftime('%Y%m%d')
    S = {fh: step(prev, fh) if fh in USE else (None, None) for fh in FH}
    arr = np.full((len(FH) - 1, len(VARS), LAT0 - LAT1, LON1 - LON0), np.nan, 'float32')
    for t, fh in enumerate(FH[1:]):
        cur, prv = S[fh][0], S[fh - 3][0]
        for k, (p, _, _) in enumerate(VARS):
            if not cur or p not in cur:
                continue
            if p == 'tp':
                if prv and p in prv:
                    arr[t, k] = np.maximum(cur[p] - prv[p], 0)
            else:
                arr[t, k] = cur[p]
    ups = [S[fh][1] for fh in FH if S[fh][1]]
    up = (
        max(dt.datetime.strptime(u, '%a, %d %b %Y %H:%M:%S GMT') for u in ups).strftime('%Y-%m-%dT%H:%M:%S')
        if ups
        else ''
    )
    return arr, up


if __name__ == '__main__':
    s, e = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ('2023-01-19', '2026-05-31')
    out = Path(__file__).resolve().parent.parent / 'external' / 'ecmwf'
    out.mkdir(parents=True, exist_ok=True)
    d0, d1 = dt.date.fromisoformat(s), dt.date.fromisoformat(e)
    alld = [d0 + dt.timedelta(i) for i in range((d1 - d0).days + 1)]
    for mo in sorted({d.strftime('%Y%m') for d in alld}):
        fp = out / f'ecmwf_{mo}.npz'
        if fp.exists():
            continue
        days = [d.strftime('%Y%m%d') for d in alld if d.strftime('%Y%m') == mo]
        with cf.ThreadPoolExecutor(8) as ex:
            res = list(ex.map(run_day, days))
        np.savez(fp, run=np.array(days), x=np.stack([r[0] for r in res]), upload=np.array([r[1] for r in res]))
        print(
            f'ecmwf {mo}: {len(days)} runs, runs with gaps {np.mean([np.isnan(r[0]).any() for r in res]):.0%}, latest upload {max(r[1] for r in res)}',
            flush=True,
        )
    print('ECMWF_DONE')
