"""L1 (median) end calibration of a group forecast by its own predicted clear fraction.

Why: the settlement penalty is an absolute error (0.1 x SMP x k x |forecast - actual|), so the best point forecast is the conditional MEDIAN.
The members are trained on mean-type losses; where the conditional distribution is skewed the mean sits off the median:
  - darkest forecasts (clear fraction c < 0.20): actual / forecast is right-skewed -> the forecast is above the median (actual > forecast in only 35-39 % of hours,
    all four validation windows) -> multiply by M_DARK
  - clearest forecasts (c >= 0.96): the forecast sits slightly above the ceiling (actual > forecast in 36-49 %) -> multiply by M_TOP
The two multipliers are the weighted medians of actual / forecast (weights = k x SMP x forecast) pooled over the four training-period validation windows
(y23, s24, seasonal, h25; out-of-fold forecasts; analysis/l1cal_val.py prints the leave-one-window-out check). Nothing from the evaluation period is used.

c uses no future information:  kc = forecast / clear-sky proxy (pure solar geometry at one fixed point, 36.3N 127.8E; no weather, no site position),
c = kc / max(kc over the trailing TRAIL delivery days of the same group and hour, current day included).  Fewer than MINP days of history -> no change.
Only hours ending 9..17 KST are touched."""

import numpy as np, pandas as pd

TRAIL, MINP = 45, 10
DARK_THR, TOP_THR = 0.20, 0.96
M_DARK, M_TOP = 0.8883, 0.9904  # pooled weighted medians, analysis/l1cal_val.py


def clearsky(time_end):
    """Haurwitz clear-sky GHI averaged over the hour ending at time_end (tz-aware DatetimeIndex), fixed point 36.3N 127.8E."""
    out = np.zeros(len(time_end))
    for off in (52.5, 37.5, 22.5, 7.5):
        t = (time_end - pd.Timedelta(minutes=off)).tz_convert('UTC')
        doy = t.dayofyear.to_numpy()
        hr = (t.hour + t.minute / 60).to_numpy()
        g = 2 * np.pi * (doy - 1) / 365
        dec = (
            0.006918
            - 0.399912 * np.cos(g)
            + 0.070257 * np.sin(g)
            - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g)
            - 0.002697 * np.cos(3 * g)
            + 0.00148 * np.sin(3 * g)
        )
        eot = 229.18 * (
            0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g)
        )
        ha = np.deg2rad((hr * 60 + eot + 4 * 127.8) / 4 - 180)
        la = np.deg2rad(36.3)
        cz = np.clip(np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha), 0, 1)
        out += np.where(cz > 0.02, 1098 * cz * np.exp(-0.057 / np.maximum(cz, 0.02)), 0) / 4
    return out


def clear_fraction(group, ts, p):
    """group, ts (ISO strings, hour ending), p (kWh) -> DataFrame [h, d, cs, c] in the input row order."""
    f = pd.DataFrame({'group': np.asarray(group), 'p': np.asarray(p, dtype=float)})
    t = pd.to_datetime(pd.Series(np.asarray(ts)), utc=True).dt.tz_convert('Asia/Seoul')
    f['h'] = t.dt.hour.replace(0, 24).to_numpy()
    f['d'] = (t - pd.Timedelta(hours=1)).dt.normalize().to_numpy()
    f['cs'] = clearsky(pd.DatetimeIndex(t))
    f['i'] = np.arange(len(f))
    f = f.sort_values(['group', 'h', 'd'])
    f['kc'] = np.where(f.cs > 50, f.p / f.cs.clip(lower=50), np.nan)
    f['ref'] = f.groupby(['group', 'h']).kc.transform(lambda x: x.rolling(TRAIL, min_periods=MINP).max())
    f['c'] = f.kc / f.ref
    return f.sort_values('i')[['h', 'd', 'cs', 'c']].reset_index(drop=True)


def apply(group, ts, p, m_dark=M_DARK, m_top=M_TOP):
    """-> (calibrated forecast, mask dark, mask top)."""
    p = np.asarray(p, dtype=float)
    z = clear_fraction(group, ts, p)
    ok = z.h.between(9, 17).to_numpy() & (p > 0) & z.c.notna().to_numpy()
    c = z.c.to_numpy()
    dark = ok & (c < DARK_THR)
    top = ok & (c >= TOP_THR)
    return np.where(dark, m_dark * p, np.where(top, m_top * p, p)), dark, top
