"""A10. APACC referral outcomes at the Herlev-fitted thresholds (targets 0.7 and 0.9) with the adopted seed x smear paired
cluster bootstrap and BCa intervals (same smear and seed draws as A6/A7). Outcomes per unit are ratios of smear-level counts:
coverage, abnormal retained as Normal (retained FN / all Abnormal), FOR (retained FN / retained predicted Normal),
retained predicted-Normal fraction, retained FN count. Also the retrospective matched-coverage diagnostic (no inference).
Version b (15 Dec 2026): FOR is undefined (NaN) when no predicted-Normal image is retained and is excluded from
all means (point estimates, bootstrap replicates, jackknife). Outputs carry the suffix _FORnan. The earlier FOR = 0 version (a10) was removed after v1.1.
Usage: python a10b_apacc_referral_bca_FORnan.py OUTDIR"""
import sys
import numpy as np, pandas as pd
from scipy.stats import norm
import rev_common as RC
OUT = sys.argv[1]; B = 10000
R, seeds, store, raw = RC.herlev_store()
y, smear, units = RC.apacc_units(R, seeds)
sn = sorted(set(smear)); sidx = np.array([sn.index(v) for v in smear]); G = len(sn)
Csm = np.random.default_rng(20261219).multinomial(G, np.full(G, 1 / G), size=B).astype(float)
Sseed = np.random.default_rng(20261220).multinomial(5, np.full(5, 0.2), size=B)
onehot = np.zeros((len(y), G)); onehot[np.arange(len(y)), sidx] = 1
MET = ['coverage', 'abn_retained_as_normal', 'FOR', 'retained_pred_normal_frac', 'retained_FN']


def ratio(num, den):
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)   # FOR undefined when no predicted-Normal retained


def outcomes(W, agg):
    n, ret, fn, rpn, ab = (W @ agg[k] for k in ['n', 'ret', 'fn', 'rpn', 'ab'])
    return dict(coverage=ret / n, abn_retained_as_normal=fn / ab, FOR=ratio(fn, rpn), retained_pred_normal_frac=rpn / n, retained_FN=fn)


def accel(stages):
    num = den = 0.0
    for th in stages:
        th = np.asarray(th, float); m = len(th); u = (m - 1) * (th.mean() - th) / m
        num += np.sum(u ** 3); den += np.sum(u ** 2)
    return num / (6 * den ** 1.5) if den > 0 else 0.0


def bca(Db, D, a):
    z0 = norm.ppf(np.clip((np.sum(Db < D) + 0.5 * np.sum(Db == D)) / B, 1 / (B + 1), B / (B + 1)))
    q = lambda al: norm.cdf(z0 + (z0 + norm.ppf(al)) / (1 - a * (z0 + norm.ppf(al))))
    al, ah = q(.025), q(.975); lo, hi = np.quantile(Db, [al, ah])
    return lo, hi, bool(min(al, 1 - ah) < 0.001 or not (0 < al < ah < 1))


rows, mrows = [], []
NE, NB = {}, {}
for t in [0.7, 0.9]:
    per = {}
    for u in units:
        for c in RC.CONFIGS:
            p = u['P'][c]; conf, pred = p.max(1), p.argmax(1); ret = conf >= u['thr'][c][t]
            agg = {k: v @ onehot for k, v in dict(n=np.ones(len(y)), ret=ret * 1.0, fn=(ret & (y == 1) & (pred == 0)) * 1.0,
                                                     rpn=(ret & (pred == 0)) * 1.0, ab=(y == 1) * 1.0).items()}
            per[(u['seed'], u['fold'], c)] = (outcomes(Csm, agg), outcomes(np.ones((1, G)), agg),
                                               outcomes(np.ones((G, G)) - np.eye(G), agg))
    for c in RC.CONFIGS:
        for m in MET:
            du = np.array([[per[(s, k, c)][1][m][0] for k in range(5)] for s in seeds]); D = np.nanmean(du)
            NE[(t, c, m)] = int(np.isnan(du).sum()); NB[(t, c, m)] = int(sum(np.isnan(per[(s, k, c)][0][m]).sum() for s in seeds for k in range(5)))
            sm = np.stack([np.stack([per[(s, k, c)][0][m] for k in range(5)]) for s in seeds])
            sm = np.nanmean(sm, 1)
            Db = (Sseed.T * sm).sum(0) / 5
            st = np.nanmean([per[(s, k, c)][2][m] for s in seeds for k in range(5)], axis=0)
            lo, hi, un = bca(Db, D, accel([st, [np.nanmean(np.delete(du, i, 0)) for i in range(5)]]))
            rows.append(dict(target=t, config=c, metric=m, estimate=D, ci_lo=lo, ci_hi=hi, bca_unstable=un,
                             undefined_units=NE[(t, c, m)], undefined_unit_replicates=NB[(t, c, m)]))
# retrospective matched coverage (thresholds set on the APACC test scores; diagnostic only)
for cov in [0.476, 0.62]:
    for u in units:
        for c in RC.CONFIGS:
            p = u['P'][c]; conf, pred = p.max(1), p.argmax(1)
            kk = int(round(cov * len(y))); thr = np.sort(conf)[::-1][kk - 1]; ret = conf >= thr
            mrows.append(dict(coverage_target=cov, seed=u['seed'], fold=u['fold'], config=c, coverage=ret.mean(),
                              retained_FN=int((ret & (y == 1) & (pred == 0)).sum())))
T = pd.DataFrame(rows); T.to_csv(f'{OUT}/A10_apacc_referral_bca_FORnan.csv', index=False)
M = pd.DataFrame(mrows); MS = M.groupby(['coverage_target', 'config'])[['coverage', 'retained_FN']].mean()
MS.to_csv(f'{OUT}/A10_apacc_matched_coverage_FORnan.csv')
print(T[T.target == 0.9].to_string(float_format=lambda v: f'{v:.4f}')); print(MS)
