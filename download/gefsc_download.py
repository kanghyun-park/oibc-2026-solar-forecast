"""GEFS per-member cloud layers: NOAA GEFS v12 0.5-degree members gec00 + gep01..gep30, pgrb2b files
(noaa-gefs-pds, public, re-downloadable), 00Z run of day R (uploaded ~13 KST < 17 KST) -> delivery day R+1, f030 only
(24-30 h ave = 09-15 KST of D, the k=3 hours): low/middle/high/boundary-layer cloud cover (ave), total column cloud water
CWAT and surface visibility (instant 15 KST). Fixed Korea box 33-39N x 124-131E; src/ext.py turns the 31 member box means into
distribution features (same value for every site).
usage: python gefsc_download.py [START END]   (resumable, one npz per month under external/gefsc/)"""

import sys, datetime as dt, concurrent.futures as cf
from pathlib import Path
import numpy as np
import nwp_download as N

CFG = dict(
    url='https://noaa-gefs-pds.s3.amazonaws.com',
    res=0.5,
    vars=[
        ('TCDC', 'low cloud layer', 'ave'),
        ('TCDC', 'middle cloud layer', 'ave'),
        ('TCDC', 'high cloud layer', 'ave'),
        ('TCDC', 'boundary layer cloud layer', 'ave'),
        ('CWAT', 'entire atmosphere (considered as a single layer)', 'inst'),
        ('VIS', 'surface', 'inst'),
    ],
)
MEM = ['gec00'] + [f'gep{i:02d}' for i in range(1, 31)]


def member(day, m):
    out = N.field(CFG, f'gefs.{day}/00/atmos/pgrb2bp5/{m}.t00z.pgrb2b.0p50.f030', 30)
    a = np.full((len(CFG['vars']), 13, 15), np.nan, 'float32')
    if out:
        for k, v in enumerate(out):
            if v is not None and (v[1] == 'inst' or v[2] == 24):
                a[k] = v[0]
    return a


def run_day(day):
    x = np.stack([member(day, m) for m in MEM])
    up = max(
        ['']
        + [
            lm
            for key, lm in N.listing(CFG, f'gefs.{day}/00/atmos/pgrb2bp5/gep30.t00z.pgrb2b.0p50.f030')
            if key.endswith('.f030')
        ]
    )  # data file only (an .idx can be rewritten later)
    return x, up


if __name__ == '__main__':
    s, e = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ('2021-01-01', '2026-05-31')
    out = Path(__file__).resolve().parent.parent / 'external' / 'gefsc'
    out.mkdir(parents=True, exist_ok=True)
    d0, d1 = dt.date.fromisoformat(s), dt.date.fromisoformat(e)
    alld = [d0 + dt.timedelta(i) for i in range((d1 - d0).days + 1)]
    for mo in sorted({d.strftime('%Y%m') for d in alld}):
        fp = out / f'gefsc_{mo}.npz'
        if fp.exists():
            continue
        days = [d.strftime('%Y%m%d') for d in alld if d.strftime('%Y%m') == mo]
        with cf.ThreadPoolExecutor(31) as ex:
            res = list(ex.map(run_day, days))
        np.savez(fp, run=np.array(days), x=np.stack([r[0] for r in res]), upload=np.array([r[1] for r in res]))
        print(
            f'gefsc {mo}: {len(days)} runs, member-fields missing {np.mean([np.isnan(r[0]).any(axis=(1, 2, 3)).mean() for r in res]):.1%}, latest upload {max(r[1] for r in res)}',
            flush=True,
        )
    print('GEFSC_DONE')
