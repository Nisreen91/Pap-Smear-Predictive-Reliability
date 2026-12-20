"""Herlev referral outcomes at the calibration-derived thresholds with BCa intervals (Table 6 intervals, Supplementary Table S23).
Targets 70% and 90%; paired cluster bootstrap (training seeds x test images within folds; image draws default_rng(20261217)
per fold in fold order, seed draws default_rng(20261218), B = 10,000, as in analysis/statistics/paired_bootstrap.py).
Per seed, counts are pooled over the five folds and the outcome is the mean of the seed-level ratios. FOR is undefined (NaN)
when no predicted-Normal image is retained and is excluded from means. Also reports calibration-subset coverage at each threshold.
Output: OUTDIR/herlev_referral_bca.csv
Usage: python analysis/herlev/referral_bca.py OUTDIR"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import norm
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
import loaders as LD
E = LD.E; H = LD.H
OUT = sys.argv[1]; B = 10000; os.makedirs(OUT, exist_ok=True)
R, seeds, store, raw = LD.herlev_store()
CF = LD.CONFIGS; FOLDS = range(H.N_FOLDS)
rng = np.random.default_rng(20261217)
Wf = {k: rng.multinomial(len(store[(seeds[0], k)][CF[0]][2]), np.full(len(store[(seeds[0], k)][CF[0]][2]), 1 / len(store[(seeds[0], k)][CF[0]][2])), size=B).astype(float)
      for k in FOLDS}
Sseed = np.random.default_rng(20261218).multinomial(len(seeds), np.full(len(seeds), 1 / len(seeds)), size=B)
W = np.concatenate([Wf[k] for k in FOLDS], axis=1)                     # B x 917, same images for every seed
MET = ['coverage', 'abn_retained_as_normal', 'FOR', 'retained_pred_normal_frac', 'calib_coverage']

def ratio(a, b):
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)

def accel(stages):
    num = den = 0.0
    for th in stages:
        th = np.asarray(th, float); th = th[~np.isnan(th)]; m = len(th); u = (m - 1) * (th.mean() - th) / m
        num += np.sum(u ** 3); den += np.sum(u ** 2)
    return num / (6 * den ** 1.5) if den > 0 else 0.0

def bca(Db, D, a):
    Db = Db[~np.isnan(Db)]; Bv = len(Db)
    z0 = norm.ppf(np.clip((np.sum(Db < D) + 0.5 * np.sum(Db == D)) / Bv, 1 / (Bv + 1), Bv / (Bv + 1)))
    q = lambda al: norm.cdf(z0 + (z0 + norm.ppf(al)) / (1 - a * (z0 + norm.ppf(al))))
    al, ah = q(.025), q(.975); lo, hi = np.quantile(Db, [al, ah])
    return lo, hi, bool(min(al, 1 - ah) < 0.001 or not (0 < al < ah < 1))

rows = []
for t in [0.7, 0.9]:
    for c in CF:
        ind = {}; calcov = []
        for s in seeds:
            parts = {m: [] for m in ['n', 'ret', 'fn', 'rpn', 'ab']}; cc = []
            for k in FOLDS:
                cf = store[(s, k)]; y, p = cf[c][2], cf[c][3]; thr = E.thresholds(cf, c)[t]
                conf, pred = p.max(1), p.argmax(1); ret = conf >= thr
                for m, v in dict(n=np.ones(len(y)), ret=ret, fn=ret & (y == 1) & (pred == 0), rpn=ret & (pred == 0), ab=y == 1).items():
                    parts[m].append(np.asarray(v, float))
                cc.append((cf[c][1].max(1) >= thr).mean())
            ind[s] = {m: np.concatenate(v) for m, v in parts.items()}; calcov.append(np.mean(cc))
        def outc(S):   # S: dict of summed counts (arrays)
            return dict(coverage=S['ret'] / S['n'], abn_retained_as_normal=S['fn'] / S['ab'], FOR=ratio(S['fn'], S['rpn']),
                        retained_pred_normal_frac=S['rpn'] / S['n'])
        pt = {s: outc({m: v.sum() for m, v in ind[s].items()}) for s in seeds}
        rep = {s: outc({m: W @ v for m, v in ind[s].items()}) for s in seeds}
        jk = {s: outc({m: v.sum() - v for m, v in ind[s].items()}) for s in seeds}     # delete one image (per position)
        for m in MET[:-1]:
            du = np.array([pt[s][m] for s in seeds], float); D = np.nanmean(du)
            sm = np.stack([rep[s][m] for s in seeds])                                    # 5 x B
            with np.errstate(invalid='ignore'):
                Db = np.nansum(Sseed.T * sm, 0) / np.sum(Sseed.T * ~np.isnan(sm), 0)
            img_stage = np.nanmean(np.stack([jk[s][m] for s in seeds]), 0)
            seed_stage = [np.nanmean(np.delete(du, i)) for i in range(len(seeds))]
            lo, hi, un = bca(Db, D, accel([img_stage, seed_stage]))
            rows.append(dict(target=t, config=c, metric=m, estimate=D, ci_lo=lo, ci_hi=hi, bca_unstable=un,
                             seed_min=np.nanmin(du), seed_max=np.nanmax(du)))
        rows.append(dict(target=t, config=c, metric='calib_coverage', estimate=np.mean(calcov), ci_lo=np.nan, ci_hi=np.nan,
                         bca_unstable=False, seed_min=np.min(calcov), seed_max=np.max(calcov)))
T = pd.DataFrame(rows); T.to_csv(f'{OUT}/herlev_referral_bca.csv', index=False)
print(T.to_string(float_format=lambda v: f'{v:.4f}'))
