"""GK2A (천리안 2A) L2 Korea-area (KO, 2 km LCC 900x900) products as TEACHER TARGETS (observations used only as
training targets; never as model inputs). 대용량 키 (apihub-org, 15-24 KST). Hours 08..18 KST of each delivery day D.
Products: SWRAD (DSR surface downward SW = how bright), CLA (CA cloud amount, CT cloud type), CTPS (CTH cloud-top height).
Reduced at once to fixed boxes ('kor' mainland box + REGIONS): DSR mean/p10/p90, CA mean, clear share (CA<.1), overcast share
(CA>.9), CT shares per code 1..9, CTH mean over cloudy pixels, high-top share (CTH>6 km). Output external/gk2at/YYYYMMDD.npz.
usage: python gk2a_teacher_dl.py [START END]"""

import sys, os, time, datetime as dt, io, urllib.request, urllib.error, concurrent.futures as cf, numpy as np, pandas as pd, h5py
import common

OUT = common.ROOT / 'external' / 'gk2at'
OUT.mkdir(parents=True, exist_ok=True)
GENERAL = os.environ.get('GK_GENERAL') == '1'  # general key (apihub, any hour) — same files as the bulk host
KEY = common.key('KMA_API_KEY' if GENERAL else 'KMA_BULK_API_KEY')
URL = (
    ('https://apihub.kma.go.kr' if GENERAL else 'https://apihub-org.kma.go.kr')
    + '/api/typ05/api/GK2A/LE2/{p}/KO/data?date={d}&authKey='
    + KEY
)


def lcc_inverse(x, y, lat0=38.0, lon0=126.0, p1=30.0, p2=60.0, R=6371008.8):
    f1, f2, f0 = np.radians([p1, p2, lat0])
    n = np.log(np.cos(f1) / np.cos(f2)) / np.log(np.tan(np.pi / 4 + f2 / 2) / np.tan(np.pi / 4 + f1 / 2))
    F = np.cos(f1) * np.tan(np.pi / 4 + f1 / 2) ** n / n
    r0 = R * F / np.tan(np.pi / 4 + f0 / 2) ** n
    r = np.sign(n) * np.sqrt(x**2 + (r0 - y) ** 2)
    th = np.arctan2(x, r0 - y)
    lat = 2 * np.arctan((R * F / r) ** (1 / n)) - np.pi / 2
    return np.degrees(lat), lon0 + np.degrees(th / n)


xs = -899000 + 2000 * np.arange(900)
ys = 899000 - 2000 * np.arange(900)
LA, LO = lcc_inverse(*np.meshgrid(xs, ys))
BOX = {'kor': (34.0, 38.6, 126.0, 129.6), **common.REGIONS}
MASK = {b: (LA >= a0) & (LA <= a1) & (LO >= o0) & (LO <= o1) for b, (a0, a1, o0, o1) in BOX.items()}
s0, s1 = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ('2022-03-01', '2025-05-31')  # training period only
days = pd.date_range(s0, s1, freq='D')[::-1]
HOURS = list(range(8, 19))


def wait_window():
    if GENERAL:
        return
    while not (15 <= dt.datetime.now().hour <= 23):
        time.sleep(300)


def fetch(p, d):
    for k in range(6):
        wait_window()
        try:
            b = urllib.request.urlopen(URL.format(p=p, d=d), timeout=120).read()
            return h5py.File(io.BytesIO(b), 'r') if b[:4] == b'\x89HDF' else None
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            err = e
        except Exception as e:
            err = e
        time.sleep(15 * (k + 1))
    print('FAIL', p, d, str(err)[:80], flush=True)
    return None


def var(f, v):
    a = f[v][:].astype('float32')
    fill = f[v].attrs.get('_FillValue')
    sc = f[v].attrs.get('scale_factor')
    if fill is not None:
        a[a == float(np.ravel(fill)[0])] = np.nan
    return a * (float(np.ravel(sc)[0]) if sc is not None else 1.0)


def hour_row(day, h):
    t = pd.Timestamp(day) + pd.Timedelta(hours=h - 9)  # KST -> UTC (scan at HH:00 UTC ~ representative of the KST hour)
    d = f'{t:%Y%m%d%H}00'
    row = {}
    f = fetch('SWRAD', d)
    if f is not None:
        dsr = var(f, 'DSR')
        for b, m in MASK.items():
            x = dsr[m]
            if np.isfinite(x).mean() > 0.5:
                row[f'dsr_{b}'] = np.nanmean(x)
                row[f'dsr10_{b}'], row[f'dsr90_{b}'] = np.nanpercentile(x, [10, 90])
    f = fetch('CLA', d)
    if f is not None:
        ca, ct = var(f, 'CA'), f['CT'][:]
        for b, m in MASK.items():
            x = ca[m]
            if np.isfinite(x).mean() > 0.5:
                row[f'ca_{b}'] = np.nanmean(x)
                row[f'clr_{b}'] = np.nanmean(x < 0.1)
                row[f'ovc_{b}'] = np.nanmean(x > 0.9)
                c = ct[m]
                c = c[c < 255]
                for code in range(1, 10):
                    row[f'ct{code}_{b}'] = float(np.mean(c == code)) if len(c) else np.nan
    f = fetch('CTPS', d)
    if f is not None:
        cth = var(f, 'CTH')
        for b, m in MASK.items():
            x = cth[m]
            row[f'cth_{b}'] = np.nanmean(x) if np.isfinite(x).any() else np.nan
            row[f'hi_{b}'] = np.nanmean(x > 6) if np.isfinite(x).any() else np.nan
    return row


def day_job(day):
    fo = OUT / f'{day:%Y%m%d}.npz'
    if fo.exists():
        return 'skip'
    rows = [hour_row(day, h) for h in HOURS]
    cols = sorted(set().union(*rows))
    if not cols:
        return 'empty'
    A = np.array([[r.get(c, np.nan) for c in cols] for r in rows], 'f4')
    np.savez_compressed(fo, A=A, cols=np.array(cols), hours=np.array(HOURS))
    return 'ok'


t0 = time.time()
if os.environ.get('GK_ORDER') == 'asc':
    days = list(days)[::-1]  # oldest first (bulk instance goes newest first)
with cf.ThreadPoolExecutor(int(os.environ.get('GK_WORKERS', '6'))) as ex:
    for i, (day, r) in enumerate(zip(days, ex.map(day_job, days))):
        if i % 20 == 0 or r == 'empty':
            print(f'{i}/{len(days)} {day.date()} {r} {time.time() - t0:.0f}s', flush=True)
print('DONE', len(list(OUT.glob('*.npz'))), flush=True)
