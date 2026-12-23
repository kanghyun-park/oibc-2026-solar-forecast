"""Expected outage loss of one calendar month, from the training period only (same computation as ocal.py, importable).

The models are trained WITHOUT outage site-days (core.outage_days: a site-day below 40 % of the fleet's daily median), so they forecast a fleet in
which every site runs. The energy removed that way is largest in January and has grown with the fleet (January: 2022 0.3 %, 2023 1.1 %, 2024 3.4 %,
2025 3.9 % of the expected energy) - deep-winter shading / snow cover on particular sites, which the models never see and therefore cannot forecast.
In both validation Januaries the final forecast was too high by about that amount (2024-01 optimal multiplier .966, 2025-01 .954; 20/31 and 25/31
days over-forecast), while December and February show no such bias.  loss(month, cutoff) = energy lost on flagged site-days / expected energy of all
site-days of that calendar month, 2022-01-01 .. cutoff, hours 7-19; expected energy of a site-hour = capacity x median capacity factor of the
non-flagged sites in that hour. No validation residual and nothing from the evaluation period is used.
analysis/janloss_val.py: applying the loss known at each fold's cutoff to the following January (out of sample)."""

import numpy as np, pandas as pd
import core as C


def loss(month=1, cut=None, thr=0.4):
    cut = C.OBS_END if cut is None else min(cut, C.OBS_END)
    g = C.generation()
    g = g[(g.t >= C.T('2022-01-01 01:00')) & (g.t <= cut) & g.energy.notna()].reset_index(drop=True)
    h = C.kst_hour(g.t.to_numpy())
    g = g[(h >= 7) & (h <= 19)].reset_index(drop=True)
    g['cap'] = C.sites().set_index('site_id').capacity_kw.reindex(g.site_id).to_numpy()
    m = C.kst(g.t.to_numpy() - 1).month
    bad = C.outage_days(g, thr)
    med = (g.energy / g.cap)[~bad].groupby(g.t[~bad]).median()
    ex = g.cap.to_numpy() * med.reindex(g.t).to_numpy()
    d = pd.DataFrame(dict(m=np.asarray(m), lost=np.where(bad, ex - g.energy.to_numpy(), 0.0), ex=ex)).dropna()
    d = d[d.m == month]
    return float(d.lost.sum() / d.ex.sum())


if __name__ == '__main__':
    print('January outage loss, training period 2022-01 .. 2025-05: %.4f -> factor %.4f' % (loss(1), 1 - loss(1)))
