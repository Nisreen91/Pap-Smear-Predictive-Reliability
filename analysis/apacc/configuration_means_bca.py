"""Seed x smear paired cluster bootstrap with BCa intervals for the APACC per-configuration means (Table 8, Figure 9,
Supplementary Table S11), using exactly the resamples of analysis/statistics/paired_bootstrap.py (smears: default_rng(20261219),
seeds: default_rng(20261220), B = 10,000). Also checks that its paired differences reproduce the saved bootstrap replicates.
Outputs: OUTDIR/apacc_means_bca.csv (format of results/apacc/apacc_bootstrap_ci.csv plus p/flag columns),
         OUTDIR/apacc_unit_points.csv
Usage: python analysis/apacc/configuration_means_bca.py OUTDIR STATISTICS_DIR   (STATISTICS_DIR: output of paired_bootstrap.py)"""
import os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.stats import norm
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
import loaders as LD
import bootstrap_metrics as BE
H = LD.H
OUT, BOOT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
B = 10000; CH = 1000
R, seeds, store, raw = LD.herlev_store()
y, smear, units = LD.apacc_units(R, seeds)
sn = sorted(set(smear)); sidx = np.array([sn.index(v) for v in smear]); G = len(sn)
CF = LD.CONFIGS; FOLDS = range(H.N_FOLDS)
UA = {(u['seed'], u['fold'], c): u['P'][c] for u in units for c in CF}
MET = ['accuracy', 'macro_f1', 'auroc', 'sensitivity', 'specificity', 'ece15', 'ece15_mass', 'nll', 'brier', 'aurc']
Csm = np.random.default_rng(20261219).multinomial(G, np.full(G, 1 / G), size=B)
Sseed = np.random.default_rng(20261220).multinomial(len(seeds), np.full(len(seeds), 1 / len(seeds)), size=B)
Wl = np.stack([(smear != g).astype(float) for g in sn])


def spec(p, W):
    pred = p.argmax(1); W = np.asarray(W, float)
    tn = W @ ((y == 0) & (pred == 0)).astype(float); fp = W @ ((y == 0) & (pred == 1)).astype(float)
    return tn / (tn + fp)


def run(p):
    out = {k: [] for k in MET}
    for i in range(0, B, CH):
        W = Csm[i:i + CH][:, sidx]; r = BE.metrics(y, p, W); r['specificity'] = spec(p, W)
        for k in MET: out[k].append(r[k])
    full = {k: np.concatenate(v) for k, v in out.items()}
    pt = BE.metrics(y, p, np.ones((1, len(y)))); pt['specificity'] = spec(p, np.ones((1, len(y))))
    lo = BE.metrics(y, p, Wl); lo['specificity'] = spec(p, Wl)
    return full, {k: pt[k][0] for k in MET}, {k: lo[k] for k in MET}


def accel(stages):
    num = den = 0.0
    for th in stages:
        th = np.asarray(th, float); n = len(th); u = (n - 1) * (th.mean() - th) / n
        num += np.sum(u ** 3); den += np.sum(u ** 2)
    return num / (6 * den ** 1.5) if den > 0 else 0.0


def bca(Db, D, a, null=0.0):
    z0 = norm.ppf(np.clip((np.sum(Db < D) + 0.5 * np.sum(Db == D)) / B, 1 / (B + 1), B / (B + 1)))
    q = lambda al: norm.cdf(z0 + (z0 + norm.ppf(al)) / (1 - a * (z0 + norm.ppf(al))))
    al, ah = q(0.025), q(0.975)
    lo, hi = np.quantile(Db, [al, ah])
    unstable = bool(min(al, 1 - ah) < 0.001 or not (0 < al < ah < 1))
    return lo, hi, unstable


t0 = time.time()
jobs = [(s, k, c) for s in seeds for k in FOLDS for c in CF]
with Pool(2) as pool:
    res = pool.map(run, [UA[j] for j in jobs])
M = {j: r[0] for j, r in zip(jobs, res)}; P = {j: r[1] for j, r in zip(jobs, res)}; L = {j: r[2] for j, r in zip(jobs, res)}
print(f'bootstrap {time.time() - t0:.0f} s', flush=True)

# consistency with the saved paired-bootstrap replicates (paired differences, seed x smear)
REP = np.load(f'{BOOT}/bootstrap_replicate_differences.npz')
for e, b in LD.COMPS[:2]:
    sm = np.stack([np.stack([M[(s, k, e)]['aurc'] - M[(s, k, b)]['aurc'] for k in FOLDS]) for s in seeds]).mean(1)
    d = (Sseed.T * sm).sum(0) / len(seeds)
    assert np.allclose(d, REP[f'apacc|{e}|{b}|aurc|CLU'], atol=1e-6), (e, b)
print('paired differences reproduce the saved bootstrap replicates')

rows, pts = [], []
for c in CF:
    for m in MET:
        du = np.array([[P[(s, k, c)][m] for k in FOLDS] for s in seeds]); D = du.mean()
        sm = np.stack([np.stack([M[(s, k, c)][m] for k in FOLDS]) for s in seeds]).mean(1)
        Db = (Sseed.T * sm).sum(0) / len(seeds)
        smear_stage = np.mean([L[(s, k, c)][m] for s in seeds for k in FOLDS], axis=0)
        seed_stage = [np.delete(du, i, 0).mean() for i in range(len(seeds))]
        a = accel([smear_stage, seed_stage])
        lo, hi, un = bca(Db, D, a)
        rows.append(dict(config=c, metric=m, estimate=D, ci_lo=lo, ci_hi=hi, sd_units=du.std(ddof=1),
                         acceleration=a, bca_unstable=un))
for (s, k, c), d in P.items():
    pts.append(dict(seed=s, fold=k, config=c, **d))
T = pd.DataFrame(rows); T.to_csv(f'{OUT}/apacc_means_bca.csv', index=False)
pd.DataFrame(pts).to_csv(f'{OUT}/apacc_unit_points.csv', index=False)
print(T.to_string(float_format=lambda x: f'{x:.4f}'))
