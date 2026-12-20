"""APACC precision-recall and Abnormal-class calibration summaries with BCa intervals (Supplementary Table S18).
Seed x smear paired cluster bootstrap (B = 10,000) with exactly the resamples of analysis/statistics/paired_bootstrap.py
(smears: default_rng(20261219), seeds: default_rng(20261220)). Metrics per unit: PR-AUC (average precision of P(Abnormal),
sklearn definition), Abnormal-class ECE (15 equal-width bins of P(Abnormal)), mean predicted P(Abnormal), NLL minus the
constant-prevalence NLL (reference recomputed on each resample), mean NLL. Descriptive references on the full set are also written.
Outputs: OUTDIR/apacc_reference_bca.csv, OUTDIR/apacc_references.csv
Usage: python analysis/apacc/reference_bca.py OUTDIR"""
import os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.metrics import average_precision_score
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
import loaders as LD
H = LD.H
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
B = 10000; CH = 500
R, seeds, store, raw = LD.herlev_store()
y, smear, units = LD.apacc_units(R, seeds)
sn = sorted(set(smear)); sidx = np.array([sn.index(v) for v in smear]); G = len(sn)
CF = LD.CONFIGS; FOLDS = range(H.N_FOLDS)
UA = {(u['seed'], u['fold'], c): u['P'][c] for u in units for c in CF}
MET = ['pr_auc', 'ece15_abnormal', 'mean_p_abnormal', 'nll', 'nll_minus_const']
Csm = np.random.default_rng(20261219).multinomial(G, np.full(G, 1 / G), size=B)
Sseed = np.random.default_rng(20261220).multinomial(len(seeds), np.full(len(seeds), 1 / len(seeds)), size=B)
Wl = np.stack([(smear != g).astype(float) for g in sn])


def mets(p, W):
    W = np.asarray(W, float); q = p[:, 1]; N = W.sum(1); out = {}
    # average precision: sum over distinct thresholds (descending) of (recall increment) x precision
    d = np.argsort(-q, kind='stable'); qd = q[d]
    last = np.r_[np.nonzero(qd[1:] != qd[:-1])[0], len(q) - 1]
    Wd = W[:, d]; tp = np.cumsum(Wd * y[d], 1)[:, last]; cnt = np.cumsum(Wd, 1)[:, last]
    P = tp[:, -1]
    prec = np.divide(tp, cnt, out=np.zeros_like(tp), where=cnt > 0)   # groups not drawn add no recall
    out['pr_auc'] = (np.diff(np.c_[np.zeros(len(W)), tp], axis=1) * prec).sum(1) / P
    # Abnormal-class ECE, 15 equal-width bins on q, bin i = (e_i, e_i+1], q == 0 in bin 0 (as in a3)
    e = np.linspace(0, 1, 16); b = np.clip(np.searchsorted(e, q, side='left') - 1, 0, 14)
    Bm = np.zeros((len(q), 15)); Bm[np.arange(len(q)), b] = 1
    out['ece15_abnormal'] = np.abs((W * y) @ Bm - (W * q) @ Bm).sum(1) / N
    out['mean_p_abnormal'] = W @ q / N
    nll = W @ (-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))) / N
    pi = W @ y / N
    out['nll'] = nll; out['nll_minus_const'] = nll - (-(pi * np.log(pi) + (1 - pi) * np.log(1 - pi)))
    return out


def run(p):
    acc = {k: [] for k in MET}
    for i in range(0, B, CH):
        r = mets(p, Csm[i:i + CH][:, sidx])
        for k in MET: acc[k].append(r[k])
    full = {k: np.concatenate(v) for k, v in acc.items()}
    pt = {k: v[0] for k, v in mets(p, np.ones((1, len(y)))).items()}
    lo = mets(p, Wl)
    return full, pt, lo


def accel(stages):
    num = den = 0.0
    for th in stages:
        th = np.asarray(th, float); n = len(th); u = (n - 1) * (th.mean() - th) / n
        num += np.sum(u ** 3); den += np.sum(u ** 2)
    return num / (6 * den ** 1.5) if den > 0 else 0.0


def bca(Db, D, a):
    z0 = norm.ppf(np.clip((np.sum(Db < D) + 0.5 * np.sum(Db == D)) / B, 1 / (B + 1), B / (B + 1)))
    q = lambda al: norm.cdf(z0 + (z0 + norm.ppf(al)) / (1 - a * (z0 + norm.ppf(al))))
    al, ah = q(0.025), q(0.975)
    lo, hi = np.quantile(Db, [al, ah])
    return lo, hi, bool(min(al, 1 - ah) < 0.001 or not (0 < al < ah < 1))


if __name__ == '__main__':
    # check the vectorised AP against sklearn on one unit
    p0 = UA[(seeds[0], 0, CF[0])]
    assert abs(mets(p0, np.ones((1, len(y))))['pr_auc'][0] - average_precision_score(y, p0[:, 1])) < 1e-12
    t0 = time.time()
    jobs = [(s, k, c) for s in seeds for k in FOLDS for c in CF]
    with Pool(2) as pool:
        res = pool.map(run, [UA[j] for j in jobs])
    M = {j: r[0] for j, r in zip(jobs, res)}; Pt = {j: r[1] for j, r in zip(jobs, res)}; L = {j: r[2] for j, r in zip(jobs, res)}
    print(f'bootstrap {time.time() - t0:.0f} s', flush=True)
    rows = []
    for c in CF:
        for m in MET:
            du = np.array([[Pt[(s, k, c)][m] for k in FOLDS] for s in seeds]); D = du.mean()
            sm = np.stack([np.stack([M[(s, k, c)][m] for k in FOLDS]) for s in seeds]).mean(1)
            Db = (Sseed.T * sm).sum(0) / len(seeds)
            a = accel([np.mean([L[(s, k, c)][m] for s in seeds for k in FOLDS], axis=0),
                       [np.delete(du, i, 0).mean() for i in range(len(seeds))]])
            lo, hi, un = bca(Db, D, a)
            extra = dict(units_below_zero=int((du < 0).sum())) if m == 'nll_minus_const' else {}
            rows.append(dict(config=c, metric=m, estimate=D, ci_lo=lo, ci_hi=hi, sd_units=du.std(ddof=1),
                             acceleration=a, bca_unstable=un, **extra))
    T = pd.DataFrame(rows); T.to_csv(f'{OUT}/apacc_reference_bca.csv', index=False)
    pi = y.mean()
    pd.DataFrame([dict(n_images=len(y), n_abnormal=int(y.sum()), abnormal_class_proportion=pi,
                       all_normal_accuracy=1 - pi, all_normal_sensitivity=0.0, all_normal_specificity=1.0,
                       constant_prevalence_nll=-(pi * np.log(pi) + (1 - pi) * np.log(1 - pi)),
                       pr_auc_no_skill=pi)]).T.to_csv(f'{OUT}/apacc_references.csv', header=['value'])
    print(T.to_string(float_format=lambda x: f'{x:.4f}'))
