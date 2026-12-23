"""LDAPS at 7 fixed points (Korea centre + 6 REGIONS centres, fixed in advance, same for every site) with the
general API Hub key (KMA_API_KEY, apihub.kma.go.kr, 20,000 calls/day) - runs any time, needs 활용신청 of
'10.4 임의 격자점의 시계열자료(발표시간 기준)'. One call = one point x 7 vars x leads 15..39 of the D-1 00 UTC run.
While the key is not subscribed (403) it re-checks every 20 min. Output external/ldaps/pts/YYYYMMDD.txt (run date).
usage: python ldaps_pts.py"""

import time, urllib.request, urllib.error, concurrent.futures as cf, pandas as pd
import common

OUT = common.ROOT / 'external' / 'ldaps' / 'pts'
OUT.mkdir(parents=True, exist_ok=True)
KEY = common.key('KMA_API_KEY')
PTS = {'kor': (36.0, 127.5), **{r: ((a0 + a1) / 2, (o0 + o1) / 2) for r, (a0, a1, o0, o1) in common.REGIONS.items()}}
VARN = '4200,4198,4199,6003,6004,6005,1001'
runs = pd.date_range('2022-02-28', '2026-03-31', freq='D')[::-1]
calls = 0


def get(run, la, lo):
    global calls
    url = (
        f'https://apihub.kma.go.kr/api/typ06/url/um_grib_pt_tmfc.php?group=UMKR&nwp=N512&data=U&varn={VARN}'
        f'&tmfc={run:%Y%m%d}00&ef=15,39,1&lon={lo}&lat={la}&authKey={KEY}'
    )
    calls += 1
    try:
        return urllib.request.urlopen(url, timeout=120).read().decode('latin-1')
    except urllib.error.HTTPError as e:
        return e.read().decode('utf-8', 'ignore') or '{"http": %d}' % e.code


while True:  # wait for subscription
    t = get(pd.Timestamp('2025-06-01'), 36.0, 127.5)
    if not t.lstrip().startswith('{'):
        break
    print(time.strftime('%H:%M'), 'not subscribed yet:', t.strip()[:80].replace('\n', ' '), flush=True)
    time.sleep(1200)
print('access OK', flush=True)


def day(run):
    fp = OUT / f'{run:%Y%m%d}.txt'
    if fp.exists():
        return 'skip'
    parts = []
    for n, (la, lo) in PTS.items():
        for k in range(5):
            try:
                t = get(run, la, lo)
                if t.lstrip().startswith('{'):
                    raise RuntimeError(t.strip()[:100])
                parts.append('\n'.join(f'{n} {l}' for l in t.splitlines() if l and l[0].isdigit()))
                break
            except Exception as e:
                print('retry', run.date(), n, str(e)[:100], flush=True)
                time.sleep(30 * (k + 1))
        else:
            return 'fail'
    fp.write_text('\n'.join(parts))
    return 'ok'


t0 = time.time()
with cf.ThreadPoolExecutor(8) as ex:
    for i, (run, r) in enumerate(zip(runs, ex.map(day, runs))):
        if i % 50 == 0 or r == 'fail':
            print(f'{i}/{len(runs)} {run.date()} {r} calls {calls} {time.time() - t0:.0f}s', flush=True)
        if calls > 19000:
            print('daily call budget reached', flush=True)
            break
print('DONE', len(list(OUT.glob('*.txt'))), flush=True)
