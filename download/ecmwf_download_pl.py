"""ECMWF IFS open data, pressure-level humidity + MSLP. Same source, run, timing, box and rules as ecmwf_download.py
(public CC BY 4.0, AWS ecmwf-forecasts, 18Z run of D-2 stored under R = D-1, Korea box 33-39N x 124-131E 1-degree cell means,
same value for every site). Fields present over the whole archive: r at 925/850/700/500/300 hPa (cloud-layer proxies), msl.
usage: python ecmwf_download_pl.py [START END]   (resumable, one npz per month under external/ecmwfpl/)"""

import sys, json, time, datetime as dt, concurrent.futures as cf
from pathlib import Path
import numpy as np
import ecmwf_download as E

VARS = [
    ('r', '925', 1.0, 0.0),
    ('r', '850', 1.0, 0.0),
    ('r', '700', 1.0, 0.0),
    ('r', '500', 1.0, 0.0),
    ('r', '300', 1.0, 0.0),
    ('msl', '', 0.01, 0.0),
]  # msl in hPa


def step(day, fh):
    for d, st in [(d, st) for d in E.DIRS for st in ('scda', 'oper')]:
        base = f'{E.URL}/{day}/18z/{d}/{st}/{day}180000-{fh}h-{st}-fc'
        idx, lm = E.get(base + '.index')
        if idx is None:
            continue
        want = {(p, l) for p, l, _, _ in VARS}
        ent = {}
        for ln in idx.decode().strip().split('\n'):
            e = json.loads(ln)
            key = (e['param'], e.get('levelist', ''))
            if key in want:
                ent[key] = (e['_offset'], e['_offset'] + e['_length'] - 1)
        out = {}
        for p, l, sc, of in VARS:
            if (p, l) not in ent:
                continue
            for _ in range(4):
                msg, _ = E.get(base + '.grib2', ent[(p, l)])
                if msg and msg[:4] == b'GRIB' and msg[-4:] == b'7777':
                    try:
                        out[(p, l)] = E.decode(msg) * sc + of
                        break
                    except Exception:
                        pass
                time.sleep(2)
        return out, lm
    return None, None


def run_day(R):
    prev = (dt.date(int(R[:4]), int(R[4:6]), int(R[6:])) - dt.timedelta(1)).strftime('%Y%m%d')
    S = {fh: step(prev, fh) if fh in E.USE else (None, None) for fh in E.FH}
    arr = np.full((len(E.FH) - 1, len(VARS), E.LAT0 - E.LAT1, E.LON1 - E.LON0), np.nan, 'float32')
    for t, fh in enumerate(E.FH[1:]):
        cur = S[fh][0]
        for k, (p, l, _, _) in enumerate(VARS):
            if cur and (p, l) in cur:
                arr[t, k] = cur[(p, l)]
    ups = [S[fh][1] for fh in E.FH if S[fh][1]]
    up = (
        max(dt.datetime.strptime(u, '%a, %d %b %Y %H:%M:%S GMT') for u in ups).strftime('%Y-%m-%dT%H:%M:%S')
        if ups
        else ''
    )
    return arr, up


if __name__ == '__main__':
    s, e = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ('2023-01-19', '2026-05-31')
    out = Path(__file__).resolve().parent.parent / 'external' / 'ecmwfpl'
    out.mkdir(parents=True, exist_ok=True)
    d0, d1 = dt.date.fromisoformat(s), dt.date.fromisoformat(e)
    alld = [d0 + dt.timedelta(i) for i in range((d1 - d0).days + 1)]
    for mo in sorted({d.strftime('%Y%m') for d in alld}):
        fp = out / f'ecmwfpl_{mo}.npz'
        if fp.exists():
            continue
        days = [d.strftime('%Y%m%d') for d in alld if d.strftime('%Y%m') == mo]
        with cf.ThreadPoolExecutor(16) as ex:
            res = list(ex.map(run_day, days))
        np.savez(fp, run=np.array(days), x=np.stack([r[0] for r in res]), upload=np.array([r[1] for r in res]))
        miss = sum(np.isnan(r[0][2:7]).all() for r in res)
        print(f'ecmwfpl {mo}: {len(days)} runs, empty runs {miss}, latest upload {max(r[1] for r in res)}', flush=True)
    print('ECMWFPL_DONE')
