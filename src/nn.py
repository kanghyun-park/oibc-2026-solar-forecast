"""v3 spatio-temporal NN with group loss (torch; uses CUDA when available).
One sample = one delivery day: sites (253) x daytime hours (hour-ending 06..19 KST, 14) x features (shared layer-C inputs).
Per-hour MLP encoder -> bidirectional GRU over the hours of each site -> self-attention across sites at each hour (absent sites masked)
-> clear-sky index (softplus) -> kWh = csi * cf_clear * capacity.
Loss = sum over (hour, group) of k(h) * |sum pred - sum truth| / group capacity (the settlement form) + 0.2 * site-level squared error.
usage: python nn.py COMPFILE F1 F2 F3 F4 final [--seeds 0,1,2] [--epochs 30]"""

import sys, time, argparse, numpy as np, pandas as pd, torch, torch.nn as nn
import core as C

FRAME = __import__('os').environ.get('V3_FRAME', C.TAG)  # frame set to read (default: the tag's compact dump)

ap = argparse.ArgumentParser()
ap.add_argument('comp')
ap.add_argument('folds', nargs='+')
ap.add_argument('--seeds', default='0,1,2')
ap.add_argument('--epochs', type=int, default=30)
ap.add_argument('--wd', type=float, default=1e-4)
ap.add_argument('--drop', type=float, default=0.0)
ap.add_argument('--tag', default='NN')
ap.add_argument('--hid', type=int, default=128)
ap.add_argument('--exclude', default='')
ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--bs', type=int, default=8)
ap.add_argument('--day-w', type=float, default=0.0)
ap.add_argument('--site-w', type=float, default=0.2)
ap.add_argument('--heads', type=int, default=4)
ap.add_argument('--skip', action='store_true')
ap.add_argument('--rg', type=float, default=0.0)
ap.add_argument('--rgk', type=int, default=2)
ap.add_argument('--gl', type=int, default=1)
ap.add_argument('--att', type=int, default=1)
ap.add_argument('--trend', default='')
ap.add_argument('--kpeak', type=float, default=3.0)
ap.add_argument('--ema', type=float, default=0.0)
ap.add_argument('--w25', type=float, default=2.0)
ap.add_argument('--clipx', type=float, default=0.0)
ap.add_argument('--extra', default='')
# 11-13: extra hourly tables (cache/NAME.feather, same value for every site), merged on t
ap.add_argument('--save', default='')
ap.add_argument('--load', default='')
ap.add_argument('--dev', default='')  # 11-12: keep / reuse the trained weights
a = ap.parse_args()
DEV = a.dev or ('cuda' if torch.cuda.is_available() else 'cpu')
HRS = np.arange(6, 20)
S = C.sites().set_index('site_id')
IDS = sorted(S.index)
SIX = {s: i for i, s in enumerate(IDS)}
CAP = S.capacity_kw.reindex(IDS).to_numpy('float32')
comp = pd.read_csv(a.comp).set_index('site_id').group.reindex(IDS)
GB = (comp == 'G2').to_numpy()


def tensors(fr, cols, mu, sd):
    d = C.dday(fr.t.to_numpy())
    h = C.kst_hour(fr.t.to_numpy())
    keep = (h >= HRS[0]) & (h <= HRS[-1])
    fr = fr[keep]
    d = d[keep]
    h = h[keep]
    days = np.unique(d)
    di = {x: i for i, x in enumerate(days)}
    X = np.zeros((len(days), len(IDS), len(HRS), len(cols)), 'float32')
    M = np.zeros((len(days), len(IDS), len(HRS)), 'float32')
    Y = np.zeros_like(M)
    E = np.zeros_like(M)
    ii = np.array([di[x] for x in d])
    ss = fr.site_id.map(SIX).to_numpy()
    hh = h - HRS[0]
    V = (fr[cols].to_numpy('float32') - mu) / sd
    V = np.nan_to_num(V, nan=0.0)
    if a.clipx > 0:
        V = np.clip(V, -a.clipx, a.clipx)
    X[ii, ss, hh] = V
    M[ii, ss, hh] = 1.0
    E[ii, ss, hh] = np.clip(fr.ph_cf_cs.to_numpy('float32'), 0, None) * CAP[ss]
    y = fr.energy.to_numpy('float32')
    Y[ii, ss, hh] = np.nan_to_num(y, nan=0.0)
    if np.isnan(y).all():
        pass
    else:
        M[ii, ss, hh] = (~np.isnan(y)).astype('float32')  # train/valid: only rows with truth count
    T = np.zeros((len(days), len(HRS)), 'int64')
    T[ii, hh] = fr.t.to_numpy()
    return days, X, M, Y, E, T


class Net(nn.Module):
    def __init__(self, f, d=None):
        d = d or a.hid
        super().__init__()
        self.enc = nn.Sequential(
            nn.Dropout(a.drop), nn.Linear(f, d), nn.GELU(), nn.Dropout(a.drop), nn.Linear(d, d), nn.GELU()
        )
        self.gru = nn.GRU(
            d, d // 2, batch_first=True, bidirectional=True, num_layers=a.gl, dropout=(0.1 if a.gl > 1 else 0.0)
        )
        self.att = nn.MultiheadAttention(d, a.heads, batch_first=True, dropout=0.1)
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.att2 = nn.ModuleList(
            [nn.MultiheadAttention(d, a.heads, batch_first=True, dropout=0.1) for _ in range(a.att - 1)]
        )
        self.ln3 = nn.ModuleList([nn.LayerNorm(d) for _ in range(a.att - 1)])
        self.ff = nn.ModuleList(
            [nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)) for _ in range(a.att - 1)]
        )
        self.ln4 = nn.ModuleList([nn.LayerNorm(d) for _ in range(a.att - 1)])
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.lin = (
            nn.Linear(f, 1) if a.skip else None
        )  # 11-12 wide & deep: a linear path from the inputs straight to the output (extrapolates where the deep path saturates)

    def forward(self, x, present):
        B, Ns, Hh, F = x.shape
        z = self.enc(x)  # B,Ns,H,d
        z = self.ln1(z + self.gru(z.reshape(B * Ns, Hh, -1))[0].reshape(B, Ns, Hh, -1))
        q = z.permute(0, 2, 1, 3).reshape(B * Hh, Ns, -1)  # attention across sites per hour
        pad = ~present.unsqueeze(1).expand(B, Hh, Ns).reshape(B * Hh, Ns)
        pad[pad.all(1)] = False
        o = self.att(q, q, q, key_padding_mask=pad)[0]
        q = self.ln2(q + o)
        for at_, l3_, ff_, l4_ in zip(self.att2, self.ln3, self.ff, self.ln4):  # extra site-attention blocks (--att N)
            q = l3_(q + at_(q, q, q, key_padding_mask=pad)[0])
            q = l4_(q + ff_(q))
        z = q.reshape(B, Hh, Ns, -1).permute(0, 2, 1, 3)
        o = self.head(z).squeeze(-1)
        if self.lin is not None:
            o = o + self.lin(x).squeeze(-1)
        return nn.functional.softplus(o)  # B,Ns,H clear-sky index


def loss_fn(csi, X_E, Y, M, kh, gB, capg):
    P = csi * X_E * M
    T_ = Y * M
    l = 0
    gi = np.asarray(gB).astype('int64')
    ng = len(capg)
    for g in range(ng):  # 2 settlement groups, or the K random pools of --rgk
        sel = torch.as_tensor(gi == g, device=DEV)
        e = (P[:, sel].sum(1) - T_[:, sel].sum(1)).abs() / capg[int(g)]
        l = l + (e * kh).mean() * (2.0 / ng)
        if a.day_w > 0:  # day-level group error (11-11: the gain of aggregate-loss members comes from the day totals)
            l = l + a.day_w * (
                (P[:, sel].sum(1) - T_[:, sel].sum(1)).sum(-1).abs() / capg[int(g)] / P.shape[-1]
            ).mean() * float(kh.mean())
    site = (((P - T_) / torch.clamp(X_E, min=1.0)) ** 2 * M).sum() / torch.clamp(M.sum(), min=1)
    return l + a.site_w * site


def rows_of(va, dva, P):
    d = C.dday(va.t.to_numpy())
    h = C.kst_hour(va.t.to_numpy())
    di = {x: i for i, x in enumerate(dva)}
    pred = np.zeros(len(va), 'float32')
    ok = (h >= HRS[0]) & (h <= HRS[-1])
    pred[ok] = P[np.array([di[x] for x in d[ok]]), va.site_id[ok].map(SIX).to_numpy(), h[ok] - HRS[0]]
    return pred


def run_load(fn, seeds):
    """Prediction only, from saved weights (--load DIR): no training frame and no GPU needed (--dev cpu). Reads DIR/{tag}_{fn}_meta.npz
    (input column list, mean / sd used for scaling) and DIR/{tag}_{fn}_seed{s}.pt for every seed, predicts the rows of frame{FRAME}_va_{fn}.
    """
    import os

    meta = np.load(os.path.join(a.load, f'{a.tag}_{fn}_meta.npz'), allow_pickle=True)
    cols = [str(c) for c in meta['cols']]
    mu = meta['mu']
    sd = meta['sd']
    va = pd.read_parquet(C.CACHE / f'frame{FRAME}_va_{fn}.parquet')
    dva, Xv, Mv, Yv, Ev, Tv = tensors(va, cols, mu, sd)
    present_v = np.abs(Xv).sum((2, 3)) > 0
    P = np.zeros_like(Mv)
    for s in seeds:
        net = Net(len(cols)).to(DEV)
        net.load_state_dict(torch.load(os.path.join(a.load, f'{a.tag}_{fn}_seed{s}.pt'), map_location=DEV))
        net.eval()
        with torch.no_grad():
            for b in range(0, len(dva), 16):
                P[b : b + 16] += (
                    net(torch.tensor(Xv[b : b + 16], device=DEV), torch.tensor(present_v[b : b + 16], device=DEV))
                    .cpu()
                    .numpy()
                    * Ev[b : b + 16]
                    / len(seeds)
                )
        print(f'  loaded seed {s}', flush=True)
    pred = rows_of(va, dva, P)
    if C.CALIB:
        pred = pred * C.outage_factor(min(C.fold_bounds(fn)[0], C.OBS_END))
    out = va[['site_id', 't', 'energy']].assign(pred=pred)
    out.to_feather(C.OUT / f'{a.tag}_{fn}.feather')
    return out


def run(fn, seeds, epochs):
    if a.load:
        return run_load(fn, seeds)
    tr = pd.read_parquet(C.CACHE / f'frame{FRAME}_tr_{fn}.parquet')
    va = pd.read_parquet(C.CACHE / f'frame{FRAME}_va_{fn}.parquet')
    tr = tr[~C.outage_days(tr)].reset_index(drop=True)  # training only: outage / curtailment site-days removed (masked)
    for nm_ in [x for x in a.extra.split(',') if x]:
        E_ = pd.read_feather(C.CACHE / f'{nm_}.feather')
        tr = tr.merge(E_, on='t', how='left')
        va = va.merge(E_, on='t', how='left')
        print(f'extra {nm_}: +{E_.shape[1] - 1} columns', flush=True)
    if (
        a.trend
    ):  # calendar time / site age in years; validation values are capped at the training maximum (the net must not extrapolate them)
        g0 = C.generation()
        first = g0[g0.energy.notna()].groupby('site_id').t.min()
        t00 = C.T('2022-01-01 01:00')
        if 'time' in a.trend:
            tr['zz_time'] = ((tr.t.to_numpy() - t00) / 8766.0).astype('float32')
            va['zz_time'] = np.minimum((va.t.to_numpy() - t00) / 8766.0, float(tr.zz_time.max())).astype('float32')
        if 'age' in a.trend:
            tr['zz_age'] = ((tr.t.to_numpy() - first.reindex(tr.site_id).to_numpy()) / 8766.0).astype('float32')
            va['zz_age'] = ((va.t.to_numpy() - first.reindex(va.site_id).to_numpy()) / 8766.0).astype('float32')
    import re

    cols = [
        c
        for c in tr.columns
        if c not in ('site_id', 't', 'energy')
        and tr[c].dtype.kind == 'f'
        and not (a.exclude and re.search(a.exclude, c))
    ]
    print(f'NN inputs: {len(cols)}', flush=True)
    mu = tr[cols].mean().to_numpy('float32')
    sd = tr[cols].std().replace(0, 1).fillna(1).to_numpy('float32')
    if a.save:
        __import__('os').makedirs(a.save, exist_ok=True)
        np.savez(
            __import__('os').path.join(a.save, f'{a.tag}_{fn}_meta.npz'),
            cols=np.array(cols),
            mu=mu,
            sd=sd,
            args=np.array(' '.join(sys.argv[1:])),
        )
    dtr, Xt, Mt, Yt, Et, _ = tensors(tr, cols, mu, sd)
    dva, Xv, Mv, Yv, Ev, Tv = tensors(va, cols, mu, sd)
    present_t = np.abs(Xt).sum((2, 3)) > 0
    present_v = np.abs(Xv).sum((2, 3)) > 0
    kh = torch.tensor(np.where((HRS >= 11) & (HRS <= 15), a.kpeak, 1.0), device=DEV, dtype=torch.float32)
    capg = torch.tensor([CAP[~GB].sum(), CAP[GB].sum()], device=DEV, dtype=torch.float32) / 100
    wday = np.where(dtr >= C.dday(C.T('2025-01-01 01:00')), a.w25, 1.0)  # 2025 delivery days x2
    P = np.zeros_like(Mv)
    for s in seeds:
        torch.manual_seed(s)
        np.random.seed(s)
        net = Net(len(cols)).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=a.wd)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=epochs * int(np.ceil(len(dtr) / a.bs)))
        pr = wday / wday.sum()
        ema = [p.detach().clone() for p in net.parameters()] if a.ema > 0 else None
        for ep in range(epochs):
            net.train()
            order = np.random.choice(len(dtr), len(dtr), p=pr)
            for b in range(0, len(order), a.bs):
                ix = order[b : b + a.bs]
                x = torch.tensor(Xt[ix], device=DEV)
                m = torch.tensor(Mt[ix], device=DEV)
                y = torch.tensor(Yt[ix], device=DEV)
                e = torch.tensor(Et[ix], device=DEV)
                csi = net(x, torch.tensor(present_t[ix], device=DEV))
                gb_, cg_ = GB, capg
                if (
                    a.rg > 0 and np.random.rand() < a.rg
                ):  # 11-12: random half/half partition of the sites for this batch (the settlement groups are one such partition)
                    gb_ = np.random.permutation(len(IDS)) % a.rgk
                    cg_ = (
                        torch.tensor([CAP[gb_ == j].sum() for j in range(a.rgk)], device=DEV, dtype=torch.float32) / 100
                    )
                loss = loss_fn(csi, e, y, m, kh, gb_, cg_)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sch.step()
                if ema is not None:
                    with torch.no_grad():
                        for e_, p_ in zip(ema, net.parameters()):
                            e_.mul_(a.ema).add_(p_.detach(), alpha=1 - a.ema)
        if ema is not None:  # evaluate with the exponential moving average of the weights
            with torch.no_grad():
                for e_, p_ in zip(ema, net.parameters()):
                    p_.copy_(e_)
        net.eval()
        if a.save:
            torch.save(net.state_dict(), __import__('os').path.join(a.save, f'{a.tag}_{fn}_seed{s}.pt'))
        with torch.no_grad():
            for b in range(0, len(dva), 16):
                x = torch.tensor(Xv[b : b + 16], device=DEV)
                csi = net(x, torch.tensor(present_v[b : b + 16], device=DEV)).cpu().numpy()
                P[b : b + 16] += csi * Ev[b : b + 16] / len(seeds)
    # back to rows of the validation frame
    d = C.dday(va.t.to_numpy())
    h = C.kst_hour(va.t.to_numpy())
    di = {x: i for i, x in enumerate(dva)}
    pred = np.zeros(len(va), 'float32')
    ok = (h >= HRS[0]) & (h <= HRS[-1])
    pred[ok] = P[np.array([di[x] for x in d[ok]]), va.site_id[ok].map(SIX).to_numpy(), h[ok] - HRS[0]]
    if C.CALIB:
        pred = pred * C.outage_factor(min(C.fold_bounds(fn)[0], C.OBS_END))
    out = va[['site_id', 't', 'energy']].assign(pred=pred)
    out.to_feather(C.OUT / f'{a.tag}_{fn}.feather')
    return out


if __name__ == '__main__':
    SMP = C.smp()
    comp_s = comp
    for fn in a.folds:
        t0 = time.time()
        o = run(fn, [int(x) for x in a.seeds.split(',')], a.epochs)
        msg = '' if fn == 'final' else f'penalty {C.penalty(o, comp_s, SMP) / 1e4:,.0f} 만원'
        print(f'[{fn}] NN {time.time() - t0:.0f}s {msg}', flush=True)
