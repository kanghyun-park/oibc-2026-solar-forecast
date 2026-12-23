"""More external NOAA forecasts, same rules as gfs_download.py / public (CC BY 4.0, NOAA/NCEP),
re-downloadable from the same address, 00Z run of day R only (uploaded ~03:50Z = 12:50 KST < 17:00 KST cutoff for D = R+1),
fixed Korea box 33-39N x 124-131E (no site coordinates; features are box summaries, same value for every site).

  gfsx : GFS 1-degree (noaa-gfs-bdp-pds) extra fields: low/mid/high cloud, precip rate, 2 m temperature/RH, precipitable water
  gefs : GEFS 0.25-degree ensemble mean (geavg) and spread (gespr) (noaa-gefs-pds): shortwave, total cloud, precip, PWAT

Array per run: (8 intervals for D 01..24 KST hour-ending, n_vars, lat, lon). Interval averages/accumulations over 6 h are
reduced to the last 3 h with the previous step (linear: exact for means; for the spread file it is an approximation).
Instantaneous fields take the value at the end of the interval. Upload time (S3 LastModified, max over files) is stored.
usage: python nwp_download.py gfsx|gefs [START END]   (resumable, one npz per month under external/<src>/)"""

import sys, re, time, datetime as dt, urllib.request, concurrent.futures as cf, threading
from pathlib import Path
import numpy as np
import eccodes

LOCK = threading.Lock()  # eccodes is not thread-safe
FH = list(range(15, 40, 3))
SRC = {
    'gfsx': dict(
        url='https://noaa-gfs-bdp-pds.s3.amazonaws.com',
        res=1.0,
        files=lambda day, sub, fh: [f'gfs.{day}/00/{sub}gfs.t00z.pgrb2.1p00.f{fh:03d}'],
        vars=[
            ('LCDC|TCDC', 'low cloud layer', 'ave'),
            ('MCDC|TCDC', 'middle cloud layer', 'ave'),
            ('HCDC|TCDC', 'high cloud layer', 'ave'),  # TCDC:<layer> before v16
            ('PRATE', 'surface', 'ave'),
            ('TMP', '2 m above ground', 'inst'),
            ('RH', '2 m above ground', 'inst'),
            ('PWAT', 'entire atmosphere (considered as a single layer)', 'inst'),
        ],
    ),
    'gefs': dict(
        url='https://noaa-gefs-pds.s3.amazonaws.com',
        res=0.25,
        files=lambda day, sub, fh: [
            f'gefs.{day}/00/atmos/pgrb2sp25/{p}.t00z.pgrb2s.0p25.f{fh:03d}' for p in ('geavg', 'gespr')
        ],
        vars=[
            ('DSWRF', 'surface', 'ave'),
            ('TCDC', 'entire atmosphere', 'ave'),
            ('APCP', 'surface', 'acc'),
            ('PWAT', 'entire atmosphere (considered as a single layer)', 'inst'),
        ],
    ),
    'gfss': dict(
        url='https://noaa-gfs-bdp-pds.s3.amazonaws.com',
        res=1.0,  # unused GFS 1-degree fields (same 00Z run/file family as gfsx)
        files=lambda day, sub, fh: [f'gfs.{day}/00/{sub}gfs.t00z.pgrb2.1p00.f{fh:03d}'],
        vars=[
            ('SUNSD', 'surface', 'inst'),
            ('TCDC', 'boundary layer cloud layer', 'ave'),
            ('TCDC', 'convective cloud layer', 'inst'),
        ],
    ),
    'gfsuv': dict(
        url='https://noaa-gfs-bdp-pds.s3.amazonaws.com',
        res=1.0,  # UV-B all-sky / clear-sky -> cloud transmissivity
        files=lambda day, sub, fh: [f'gfs.{day}/00/{sub}gfs.t00z.pgrb2b.1p00.f{fh:03d}'],
        vars=[('DUVB', 'surface', 'ave'), ('CDUVB', 'surface', 'ave')],
    ),
    'gfscw': dict(
        url='https://noaa-gfs-bdp-pds.s3.amazonaws.com',
        res=1.0,  # cloud water path + cloud cover at 5 pressure levels (vertical structure)
        files=lambda day, sub, fh: [f'gfs.{day}/00/{sub}gfs.t00z.pgrb2.1p00.f{fh:03d}'],
        vars=[
            ('CWAT', 'entire atmosphere (considered as a single layer)', 'inst'),
            ('TCDC', '925 mb', 'inst'),
            ('TCDC', '850 mb', 'inst'),
            ('TCDC', '700 mb', 'inst'),
            ('TCDC', '500 mb', 'inst'),
            ('TCDC', '300 mb', 'inst'),
        ],
    ),
}
LAT0, LAT1, LON0, LON1 = 39, 33, 124, 131


def get(url, rng=None, tries=5):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={'Range': f'bytes={rng[0]}-{rng[1]}'} if rng else {})
            with urllib.request.urlopen(req, timeout=90) as r:
                return r.read()
        except Exception as e:
            if getattr(e, 'code', None) == 404:
                return None
            time.sleep(2 * (k + 1))
    return None


def decode(base, a, b, res):
    for _ in range(4):
        msg = get(base, (a, b))
        if not msg or msg[:4] != b'GRIB' or msg[-4:] != b'7777':
            time.sleep(2)
            continue
        try:
            with LOCK:
                h = eccodes.codes_new_from_message(msg)
                v = eccodes.codes_get_values(h).reshape(eccodes.codes_get(h, 'Nj'), eccodes.codes_get(h, 'Ni'))
                eccodes.codes_release(h)
        except Exception:
            time.sleep(2)
            continue
        n = int(round(1 / res))
        return v[(90 - LAT0) * n : (90 - LAT1) * n + 1, LON0 * n : LON1 * n + 1].astype('float32')
    return None


def field(cfg, path, fh):
    """-> list over vars of (array, kind, a, b) or None per var"""
    base = f"{cfg['url']}/{path}"
    idx = get(base + '.idx')
    if idx is None:
        return None
    lines = idx.decode().strip().split('\n')
    out = []
    for var, lev, kind in cfg['vars']:
        hit = None
        for i, ln in enumerate(lines):
            p = ln.split(':')
            if p[3] not in var.split('|') or p[4] != lev:
                continue
            if kind in ('ave', 'acc'):
                m = re.match(rf'(\d+)-(\d+) hour {kind} fcst', p[5])
                if not m or int(m.group(2)) != fh or int(m.group(1)) == 0 and fh > 6:
                    continue
                a, b = map(int, m.groups())
            else:
                if p[5] != f'{fh} hour fcst':
                    continue
                a, b = fh, fh
            hit = (int(p[1]), int(lines[i + 1].split(':')[1]) - 1 if i + 1 < len(lines) else '', a, b)
            break
        v = None if hit is None else decode(base, hit[0], hit[1], cfg['res'])
        out.append(None if v is None else (v, kind, hit[2], hit[3]))
    return out


def listing(cfg, prefix):
    x = get(f"{cfg['url']}/?list-type=2&prefix={prefix}")
    return re.findall(r'<Key>([^<]*)</Key><LastModified>([^<]*)</LastModified>', x.decode()) if x else []


def run_day(src, day):
    cfg = SRC[src]
    sub = 'atmos/'
    if src in ('gfsx', 'gfss', 'gfsuv') and not listing(cfg, f'gfs.{day}/00/atmos/gfs.t00z.pgrb2.1p00.f015'):
        sub = ''  # before GFS v16 (2021-03-22)
    paths = {fh: cfg['files'](day, sub, fh) for fh in FH}
    F = {(fh, j): field(cfg, p, fh) for fh in FH for j, p in enumerate(paths[fh])}
    nf = len(paths[FH[0]])
    nv = len(cfg['vars'])
    n = int(round(1 / cfg['res']))
    arr = np.full((len(FH) - 1, nf * nv, (LAT0 - LAT1) * n + 1, (LON1 - LON0) * n + 1), np.nan, 'float32')
    for t, fh in enumerate(FH[1:]):
        for j in range(nf):
            cur, prv = F[(fh, j)], F[(fh - 3, j)]
            for k in range(nv):
                if cur is None or cur[k] is None:
                    continue
                v, kind, a, b = cur[k]
                if kind == 'inst' or b - a == 3:
                    arr[t, j * nv + k] = v
                elif b - a == 6 and prv is not None and prv[k] is not None and prv[k][2] == a:
                    arr[t, j * nv + k] = (6 * v - 3 * prv[k][0]) / 3 if kind == 'ave' else v - prv[k][0]
    want = {p for fh in FH for p in paths[fh]}
    up = ''
    for pre in {p.rsplit('.f', 1)[0] + '.f0' for p in want}:  # one listing per file family (f000..f099)
        up = max([up] + [lm for key, lm in listing(cfg, pre) if key in want])
    return arr, up


if __name__ == '__main__':
    src = sys.argv[1]
    s, e = (sys.argv[2], sys.argv[3]) if len(sys.argv) > 3 else ('2021-01-01', '2026-05-31')
    out = Path(__file__).resolve().parent.parent / 'external' / src
    out.mkdir(parents=True, exist_ok=True)
    d0, d1 = dt.date.fromisoformat(s), dt.date.fromisoformat(e)
    alld = [d0 + dt.timedelta(i) for i in range((d1 - d0).days + 1)]
    for mo in sorted({d.strftime('%Y%m') for d in alld}):
        fp = out / f'{src}_{mo}.npz'
        if fp.exists():
            continue
        days = [d.strftime('%Y%m%d') for d in alld if d.strftime('%Y%m') == mo]
        with cf.ThreadPoolExecutor(32) as ex:
            res = list(ex.map(lambda d: run_day(src, d), days))
        np.savez(fp, run=np.array(days), x=np.stack([r[0] for r in res]), upload=np.array([r[1] for r in res]))
        print(
            f'{src} {mo}: {len(days)} runs, runs with gaps {np.mean([np.isnan(r[0]).any() for r in res]):.0%}, latest upload {max(r[1] for r in res)}',
            flush=True,
        )
    print(f'{src.upper()}_DONE')
