"""ECMWF IFS ENS open data: 51-member ensemble (cf + 50 pf) of the 18Z run of D-2, same source, timing, box and rules as
ecmwf_download.py (public CC BY 4.0, AWS ecmwf-forecasts, uploaded ~02:00Z of D-1 = 11:00 KST < 17:00 KST cutoff, Korea box
33-39N x 124-131E 1-degree cell means, same value for every site). Stored under R = D-1 like the HRES files.
Field: tp accumulated over D 06-18 KST (step 27->39), per member (the bucket throttles at ~16 concurrent range requests, so only
the daytime precipitation is fetched: 102 requests per run). Array per run: (1 field, 51 members, 6, 7). Only per-member box summaries are used downstream (ensemble mean / spread / rain probability).
usage: python ecmwf_download_ens.py [START END]   (resumable, one npz per month under external/ecmwfens/)"""

import sys, json, time, datetime as dt, concurrent.futures as cf
from pathlib import Path
import numpy as np
import ecmwf_download as E

STEPS = [27, 39]
NM = 51


def step(day, fh, params):
    """-> ({(param, member): field}, last-modified)"""
    for d in E.DIRS:
        for st in ('enfo',):
            base = f'{E.URL}/{day}/18z/{d}/{st}/{day}180000-{fh}h-{st}-ef'
            idx, lm = E.get(base + '.index')
            if idx is None:
                continue
            ent = {}
            for ln in idx.decode().strip().split('\n'):
                e = json.loads(ln)
                if e.get('levtype') == 'sfc' and e['param'] in params and e.get('type') in ('cf', 'pf'):
                    m = 0 if e['type'] == 'cf' else int(e.get('number', 0))
                    ent[(e['param'], m)] = (e['_offset'], e['_offset'] + e['_length'] - 1)
            out = {}
            for key, rng in ent.items():
                for _ in range(5):
                    msg, _ = E.get(base + '.grib2', rng)
                    if msg and msg[:4] == b'GRIB' and msg[-4:] == b'7777':
                        try:
                            out[key] = E.decode(msg)
                            break
                        except Exception:
                            pass
                    time.sleep(3)
            return out, lm
    return None, None


def run_day(R):
    prev = (dt.date(int(R[:4]), int(R[4:6]), int(R[6:])) - dt.timedelta(1)).strftime('%Y%m%d')
    S = {f: step(prev, f, {'tp'}) for f in STEPS}
    arr = np.full((1, NM, E.LAT0 - E.LAT1, E.LON1 - E.LON0), np.nan, 'float32')
    a, b = (S[f][0] or {} for f in STEPS)
    for m in range(NM):
        if ('tp', m) in a and ('tp', m) in b:
            arr[0, m] = np.maximum(b[('tp', m)] - a[('tp', m)], 0) * 1000.0  # m -> mm
    ups = [S[f][1] for f in STEPS if S[f][1]]
    up = (
        max(dt.datetime.strptime(u, '%a, %d %b %Y %H:%M:%S GMT') for u in ups).strftime('%Y-%m-%dT%H:%M:%S')
        if ups
        else ''
    )
    return arr, up


if __name__ == '__main__':
    s, e = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ('2023-01-19', '2026-05-31')
    out = Path(__file__).resolve().parent.parent / 'external' / 'ecmwfens'
    out.mkdir(parents=True, exist_ok=True)
    d0, d1 = dt.date.fromisoformat(s), dt.date.fromisoformat(e)
    alld = [d0 + dt.timedelta(i) for i in range((d1 - d0).days + 1)]
    for mo in sorted({d.strftime('%Y%m') for d in alld}):
        fp = out / f'ecmwfens_{mo}.npz'
        if fp.exists():
            continue
        days = [d.strftime('%Y%m%d') for d in alld if d.strftime('%Y%m') == mo]
        t0 = time.time()
        with cf.ThreadPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 12) as ex:
            res = list(ex.map(run_day, days))
        np.savez(fp, run=np.array(days), x=np.stack([r[0] for r in res]), upload=np.array([r[1] for r in res]))
        miss = sum(np.isnan(r[0]).all() for r in res)
        part = sum(np.isnan(r[0]).any() for r in res)
        print(
            f'ecmwfens {mo}: {len(days)} runs, empty {miss}, partial {part}, latest upload {max(r[1] for r in res)}, {time.time()-t0:.0f}s',
            flush=True,
        )
    print('ECMWFENS_DONE')
