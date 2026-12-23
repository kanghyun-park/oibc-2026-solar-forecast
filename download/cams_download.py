"""CAMS global atmospheric composition forecasts (Copernicus Atmosphere Data Store, CC BY 4.0, re-downloadable
with a free ECMWF account; key read from ADS_API_KEY). IFS-COMPO 0.4 deg, 12 UTC run of day R = D-2
(dissemination guaranteed by 22 UTC of R = 07 KST of D-1, before the 17 KST cutoff) -> delivery day D at lead 32..46 h
(hour-ending 05..19 KST of D). Fields: surface solar radiation downwards (all-sky, clear-sky; accumulated -> hourly),
total/low/medium/high cloud cover, total column cloud liquid / ice water, total AOD 550 nm, direct-beam surface radiation (fdir). Fixed Korea box 33-39N x 124-131E
(no site coordinates). One npz per month: run (R dates), x (runs, 15 steps, 9 vars, lat, lon), upload ('' = archive).
usage: python cams_download.py [START END]   (resumable; tape-resident data, one request per month)"""

import os, sys, time, datetime as dt
from pathlib import Path
import numpy as np
import cdsapi, eccodes
from common import key

LAB = Path(__file__).resolve().parent.parent
OUT = LAB / 'external' / 'cams'
OUT.mkdir(parents=True, exist_ok=True)
RAW = LAB / 'external' / 'cams_raw'
RAW.mkdir(parents=True, exist_ok=True)
VARS = [
    'surface_solar_radiation_downwards',
    'surface_solar_radiation_downward_clear_sky',
    'total_cloud_cover',
    'low_cloud_cover',
    'medium_cloud_cover',
    'high_cloud_cover',
    'total_column_cloud_liquid_water',
    'total_column_cloud_ice_water',
    'total_aerosol_optical_depth_550nm',
    'total_sky_direct_solar_radiation_at_surface',
]
SHORT = ['ssrd', 'ssrdc', 'tcc', 'lcc', 'mcc', 'hcc', 'tclw', 'tciw', 'aod550', 'fdir']
STEPS = list(range(32, 47))  # 32 kept only to difference the accumulated radiation at step 33


def client():
    token = key('ADS_API_KEY')
    return cdsapi.Client(url='https://ads.atmosphere.copernicus.eu/api', key=token, quiet=True)


def decode(path, runs):
    ix = {r: i for i, r in enumerate(runs)}
    x = np.full((len(runs), len(STEPS), len(SHORT), 16, 18), np.nan, 'float32')
    with open(path, 'rb') as f:
        while True:
            h = eccodes.codes_grib_new_from_file(f)
            if h is None:
                break
            try:
                sn = eccodes.codes_get(h, 'shortName')
                d = str(eccodes.codes_get(h, 'dataDate'))
                st = int(eccodes.codes_get(h, 'step'))
                if sn in ('ssrdc', 'ssrdcs'):
                    sn = 'ssrdc'
                if sn in SHORT and d in ix and st in STEPS:
                    ni, nj = eccodes.codes_get(h, 'Ni'), eccodes.codes_get(h, 'Nj')
                    v = eccodes.codes_get_values(h).reshape(nj, ni)
                    x[ix[d], STEPS.index(st), SHORT.index(sn), :nj, :ni] = v[:16, :18]
            finally:
                eccodes.codes_release(h)
    return x


def main():
    a = sys.argv[1] if len(sys.argv) > 1 else '2020-12-30'
    b = sys.argv[2] if len(sys.argv) > 2 else '2026-05-30'
    d0, d1 = dt.date.fromisoformat(a), dt.date.fromisoformat(b)
    months = sorted({(d0 + dt.timedelta(k)).strftime('%Y%m') for k in range((d1 - d0).days + 1)})
    if os.environ.get('MONTHS'):  # explicit priority order, e.g. MONTHS=202605,202604,...
        months = [m for m in os.environ['MONTHS'].split(',') if m in months]
    c = client()
    for ym in months:
        f = OUT / f'cams_{ym}.npz'
        if f.exists():
            continue
        days = [(d0 + dt.timedelta(k)) for k in range((d1 - d0).days + 1)]
        days = [d for d in days if d.strftime('%Y%m') == ym]
        CH = int(os.environ.get('CHUNK', '4'))  # monthly requests are refused (400) -> a few days per request
        parts = []
        for i in range(0, len(days), CH):
            dd = days[i : i + CH]
            raw = RAW / f'cams_{ym}_{dd[0].day:02d}.grib'
            parts.append(raw)
            while not raw.exists():  # ADS caps queued requests per dataset: wait and retry instead of failing
                try:
                    c.retrieve(
                        'cams-global-atmospheric-composition-forecasts',
                        {
                            'variable': VARS,
                            'date': f'{dd[0]}/{dd[-1]}',
                            'time': '12:00',
                            'type': 'forecast',
                            'leadtime_hour': [str(s) for s in STEPS],
                            'area': [39, 124, 33, 131],
                            'data_format': 'grib',
                        },
                        str(raw) + '.part',
                    )
                    Path(str(raw) + '.part').rename(raw)
                    print(f'{ym} {dd[0]}..{dd[-1]} ok', flush=True)
                except Exception as e:
                    print(f'{ym} {dd[0]}: retry in 5 min ({str(e)[:160]})', flush=True)
                    time.sleep(300)
        runs = [d.strftime('%Y%m%d') for d in days]
        x = np.nanmean(np.stack([decode(pp, runs) for pp in parts]), 0) if len(parts) > 1 else decode(parts[0], runs)
        np.savez(f, run=np.array(runs), x=x, upload=np.array([''] * len(runs)))
        print(f'{ym}: {len(runs)} runs, missing {int(np.isnan(x[:, :, 0]).all((1, 2, 3)).sum())}', flush=True)
    print('CAMS_DONE')


if __name__ == '__main__':
    main()
