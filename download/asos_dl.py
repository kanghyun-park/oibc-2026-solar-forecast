"""KMA ASOS hourly observations (kma_sfctm3, period query per station-month) + KMA PM10 hourly (dst_pm10_hr,
org=kma, all stations, hours 09/12/15 KST). General key (KMA_API_KEY). Used only as D-1 (<= 16 KST, before the 17:00 cutoff)
observations summarised over fixed boxes (same value for every site), and as teacher targets for training.
Keeps: TM STN TA TD HM CA_TOT CA_MID CH_MIN VS SS SI. Output external/asos/YYYYMM_STN.txt, external/pm10/YYYYMMDD.txt.
usage: python asos_dl.py"""

import time, urllib.request, urllib.error, concurrent.futures as cf, pandas as pd
import common

KEY = common.key('KMA_API_KEY')
B = 'https://apihub.kma.go.kr/api/typ01/url'
OA = common.ROOT / 'external' / 'asos'
OA.mkdir(parents=True, exist_ok=True)
OP = common.ROOT / 'external' / 'pm10'
OP.mkdir(parents=True, exist_ok=True)


def get(url):
    for k in range(5):
        try:
            t = urllib.request.urlopen(url, timeout=120).read().decode('cp949', 'ignore')
            if t.lstrip().startswith('{'):
                raise RuntimeError(t[:120])
            return t
        except Exception as e:
            err = e
            time.sleep(10 * (k + 1))
    print('FAIL', url.split('authKey')[0][-90:], str(err)[:80], flush=True)
    return None


rows = lambda t: [l for l in t.splitlines() if l and l[0].isdigit()]
# station list (all ASOS reporting at one hour)
t = get(f'{B}/kma_sfctm2.php?tm=202406011200&stn=0&help=0&authKey={KEY}')
STN = sorted({int(l.split()[1]) for l in rows(t)})
print('stations', len(STN), flush=True)
KEEP = [0, 1, 11, 12, 13, 25, 26, 27, 32, 33, 34]  # TM STN TA TD HM CA_TOT CA_MID CH_MIN VS SS SI


def asos(stn, m):
    fp = OA / f'{m:%Y%m}_{stn}.txt'
    if fp.exists():
        return
    m1 = (m + pd.offsets.MonthEnd(0)).replace(hour=23)
    t = get(f'{B}/kma_sfctm3.php?tm1={m:%Y%m%d}0000&tm2={m1:%Y%m%d}2300&stn={stn}&help=0&authKey={KEY}')
    if t is not None:
        fp.write_text('\n'.join(' '.join(l.split()[i] for i in KEEP) for l in rows(t) if len(l.split()) > 34))


def pm(day):
    fp = OP / f'{day:%Y%m%d}.txt'
    if fp.exists():
        return
    out = []
    for h in (9, 12, 15):
        t = get(f'{B}/dst_pm10_hr.php?tm={day:%Y%m%d}{h:02d}00&org=%27kma%27&stn=&mode=1&help=0&authKey={KEY}')
        if t is None:
            return
        out += rows(t)
    fp.write_text('\n'.join(out))


months = pd.date_range('2022-01-01', '2026-05-01', freq='MS')[::-1]
days = pd.date_range('2022-01-01', '2026-05-31', freq='D')[::-1]
with cf.ThreadPoolExecutor(6) as ex:
    list(ex.map(lambda a: asos(*a), [(s, m) for m in months for s in STN]))
    print('ASOS done', len(list(OA.glob('*.txt'))), flush=True)
    list(ex.map(pm, days))
print('DONE', len(list(OP.glob('*.txt'))), flush=True)
