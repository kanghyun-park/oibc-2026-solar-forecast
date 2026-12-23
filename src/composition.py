"""v3 composition: choose G1/G2 to minimise the expected penalty sqrt(2/pi) * (sigma_G1 + sigma_G2) where sigma_g^2 = g' S g and
S = SMP*k-weighted second-moment matrix of the layer-C site errors (kWh) over the validation windows of F1..F4 (out-of-sample errors).
start: geographic alternating split by longitude; local search: single-site moves / pair swaps; each group >= 20,000 kW.
usage: python composition.py NAME   (reads out/C_NAME_F*.feather) -> out/comp_v3.csv"""

import sys, numpy as np, pandas as pd
import core as C

S = C.sites().set_index('site_id')
IDS = sorted(S.index)
CAP = S.capacity_kw.reindex(IDS).to_numpy()
SIX = {s: i for i, s in enumerate(IDS)}
MINCAP = 20000.0


def second_moment(name):
    SMP = C.smp()
    num = 0
    den = 0
    for fn in ('F1', 'F2', 'F3', 'F4'):
        o = pd.read_feather(C.OUT / f'C_{name}_{fn}.feather').dropna(subset=['energy'])
        h = C.kst_hour(o.t.to_numpy())
        w = 0.1 * o.t.map(SMP).to_numpy() * np.where((h >= 11) & (h <= 15), 3, 1)
        tt = np.unique(o.t.to_numpy())
        ti = {x: i for i, x in enumerate(tt)}
        E = np.zeros((len(IDS), len(tt)))
        E[o.site_id.map(SIX).to_numpy(), o.t.map(ti).to_numpy()] = (o.pred - o.energy).to_numpy() * np.sqrt(w)
        num = num + E @ E.T
        den += len(tt)
    return num / den


def obj(Sm, g):
    a = g.astype(float)
    b = 1 - a
    return np.sqrt(max(a @ Sm @ a, 0)) + np.sqrt(max(b @ Sm @ b, 0))


def start_split():
    o = np.argsort(S.lon.reindex(IDS).to_numpy() + 0.3 * S.lat.reindex(IDS).to_numpy())
    g = np.zeros(len(IDS), bool)
    c = [0.0, 0.0]
    for i in o:  # walk west -> east, give each site to the group with less capacity so far
        j = int(c[1] < c[0])
        g[i] = j == 0
        c[j] += CAP[i]
    return g


def search(Sm, g, it=2000):
    g = g.copy()
    best = obj(Sm, g)
    for _ in range(it):
        improved = False
        c1 = CAP[g].sum()
        a = g.astype(float)
        Sa = Sm @ a
        Sb = Sm @ (1 - a)
        va = a @ Sa
        vb = (1 - a) @ Sb
        dg = np.diag(Sm)
        for i in np.random.permutation(len(IDS)):  # single moves
            if g[i]:
                if c1 - CAP[i] < MINCAP:
                    continue
                na, nb = va - 2 * Sa[i] + dg[i], vb + 2 * Sb[i] + dg[i]
            else:
                if CAP.sum() - c1 - CAP[i] < MINCAP:
                    continue
                na, nb = va + 2 * Sa[i] + dg[i], vb - 2 * Sb[i] + dg[i]
            v = np.sqrt(max(na, 0)) + np.sqrt(max(nb, 0))
            if v < best - 1e-9:
                g[i] = ~g[i]
                best = v
                improved = True
                break
        if not improved:
            break
    return g, best


if __name__ == '__main__':
    Sm = second_moment(sys.argv[1])
    g0 = start_split()
    f0 = obj(Sm, g0)
    np.random.seed(0)
    g, f = search(Sm, g0)
    print(
        f'start split sigma-sum {f0:,.0f} -> optimised {f:,.0f} ({100 * (f / f0 - 1):+.2f}%); moves {int((g != g0).sum())}; '
        f'G1 {int(g.sum())} sites {CAP[g].sum():,.1f} kW / G2 {int((~g).sum())} sites {CAP[~g].sum():,.1f} kW'
    )
    pd.DataFrame({'site_id': IDS, 'group': np.where(g, 'G1', 'G2')}).to_csv(C.OUT / 'comp_v3.csv', index=False)
    pd.DataFrame({'site_id': IDS, 'group': np.where(g0, 'G1', 'G2')}).to_csv(C.OUT / 'comp_v3_start.csv', index=False)
