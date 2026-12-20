"""APACC referral outcomes at the Herlev-fitted thresholds (Supplementary Table S16; Table 8 caption; Section 4).

Targets 0.7 and 0.9; seed x smear paired cluster bootstrap with BCa intervals (same smear and seed draws as
analysis/statistics/paired_bootstrap.py: default_rng(20261219) and default_rng(20261220), B = 10,000). Outcomes per unit are
ratios of smear-level counts: coverage, Abnormal images retained as Normal (retained FN / all Abnormal), FOR (retained FN /
retained predicted Normal; undefined, NaN, when no predicted-Normal image is retained, and excluded from all means),
retained predicted-Normal fraction and retained FN count.
Leave-one-smear-out sensitivity (Table S16 note): Abnormal images retained as Normal at the 90% target, as a percentage of the
remaining Abnormal images, with each smear excluded in turn (the three smears with the most Abnormal images are reported).
These are the leave-one-smear-out values already used for the BCa acceleration, averaged over the 25 evaluations.
Also the retrospective matched-coverage diagnostic (no inference).
Outputs (OUTDIR): apacc_referral_bca.csv, apacc_leave_one_smear_out.csv, apacc_referral_matched_coverage.csv
Usage: python analysis/apacc/referral_bca.py OUTDIR"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import norm
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
import loaders as LD
OUT = sys.argv[1]; B = 10000; os.makedirs(OUT, exist_ok=True)
R, seeds, store, raw = LD.herlev_store()
y, smear, units = LD.apacc_units(R, seeds)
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


rows, mrows, loso = [], [], []
NE, NB = {}, {}
for t in [0.7, 0.9]:
    per = {}
    for u in units:
        for c in LD.CONFIGS:
            p = u['P'][c]; conf, pred = p.max(1), p.argmax(1); ret = conf >= u['thr'][c][t]
            agg = {k: v @ onehot for k, v in dict(n=np.ones(len(y)), ret=ret * 1.0, fn=(ret & (y == 1) & (pred == 0)) * 1.0,
                                                     rpn=(ret & (pred == 0)) * 1.0, ab=(y == 1) * 1.0).items()}
            per[(u['seed'], u['fold'], c)] = (outcomes(Csm, agg), outcomes(np.ones((1, G)), agg),
                                               outcomes(np.ones((G, G)) - np.eye(G), agg))
    for c in LD.CONFIGS:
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
    if t == 0.9:
        # leave-one-smear-out: Abnormal retained as Normal among the remaining Abnormal images, mean over the 25 evaluations
        n_abn = pd.Series(y).groupby(smear).sum().reindex(sn)
        for gi, g in enumerate(sn):
            for c in LD.CONFIGS:
                loso.append(dict(target=t, excluded_smear=g, abnormal_in_smear=int(n_abn[g]), abnormal_remaining=int(n_abn.sum() - n_abn[g]),
                                 config=c, abn_retained_as_normal=float(np.mean([per[(s, k, c)][2]['abn_retained_as_normal'][gi]
                                                                                for s in seeds for k in range(5)])),
                                 all_smears=float(np.mean([per[(s, k, c)][1]['abn_retained_as_normal'][0] for s in seeds for k in range(5)]))))
# retrospective matched coverage (thresholds set on the APACC test scores; diagnostic only)
for cov in [0.476, 0.62]:
    for u in units:
        for c in LD.CONFIGS:
            p = u['P'][c]; conf, pred = p.max(1), p.argmax(1)
            kk = int(round(cov * len(y))); thr = np.sort(conf)[::-1][kk - 1]; ret = conf >= thr
            mrows.append(dict(coverage_target=cov, seed=u['seed'], fold=u['fold'], config=c, coverage=ret.mean(),
                              retained_FN=int((ret & (y == 1) & (pred == 0)).sum())))
T = pd.DataFrame(rows); T.to_csv(f'{OUT}/apacc_referral_bca.csv', index=False)
L = pd.DataFrame(loso).sort_values(['abnormal_in_smear', 'excluded_smear', 'config'], ascending=[False, True, True], kind='stable')
L['top3_by_abnormal'] = L.excluded_smear.isin(L.drop_duplicates('excluded_smear').excluded_smear.iloc[:3])
L.to_csv(f'{OUT}/apacc_leave_one_smear_out.csv', index=False)
M = pd.DataFrame(mrows); MS = M.groupby(['coverage_target', 'config'])[['coverage', 'retained_FN']].mean()
MS.to_csv(f'{OUT}/apacc_referral_matched_coverage.csv')
print(T[T.target == 0.9].to_string(float_format=lambda v: f'{v:.4f}')); print(MS)
print((100 * L[L.top3_by_abnormal].pivot(index='config', columns='excluded_smear', values='abn_retained_as_normal')).round(2))
