"""Sensitivity analysis excluding seed 42 (Supplementary Table S14), with the paired cluster bootstrap and BCa intervals.
Four seeds (123, 456, 789, 2026) x five folds = 20 units. Same resampling design as paired_bootstrap.py: Herlev images
resampled within folds (default_rng(20261217)), APACC smears (default_rng(20261219)); training seeds resampled from the four
remaining seeds (Herlev default_rng(20261222), APACC default_rng(20261223)). B = 10,000; BCa with jackknife acceleration over
images/smears and seeds; p by inverting the BCa interval (floor 2/(B+1)); Holm within each comparison over the 10-metric family.
Outputs: OUTDIR/exclude_seed42.csv, OUTDIR/exclude_seed42_raw.csv (OUTDIR must hold the outputs of paired_bootstrap.py and
bca_inference.py, which supply the five-seed Holm p values)
Usage: python analysis/statistics/exclude_seed42.py OUTDIR"""
import os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.stats import norm
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
import loaders as LD
import bootstrap_metrics as BE
H = LD.H
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
B, CH = 10000, 1000
R, seeds_all, store, raw = LD.herlev_store()
SEEDS = [s for s in seeds_all if s != 42]; assert len(SEEDS) == 4
FOLDS = range(H.N_FOLDS); CF = LD.CONFIGS; MET = BE.FAMILY


def accel(stages):
    num = den = 0.0
    for th in stages:
        th = np.asarray(th, float); n = len(th); u = (n - 1) * (th.mean() - th) / n
        num += np.sum(u ** 3); den += np.sum(u ** 2)
    return num / (6 * den ** 1.5) if den > 0 else 0.0


def bca(Db, D, a):
    z0 = norm.ppf(np.clip((np.sum(Db < D) + 0.5 * np.sum(Db == D)) / B, 1 / (B + 1), B / (B + 1)))
    q = lambda al: norm.cdf(z0 + (z0 + norm.ppf(al)) / (1 - a * (z0 + norm.ppf(al))))
    al, ah = q(0.025), q(0.975); lo, hi = np.quantile(Db, [al, ah])
    unst = bool(min(al, 1 - ah) < 0.001 or not (0 < al < ah < 1))
    p0 = np.clip((np.sum(Db < 0) + 0.5 * np.sum(Db == 0) + 0.5) / (B + 1), 1 / (B + 1), B / (B + 1))
    z = norm.ppf(p0); den = 1 + a * (z - z0)
    if den <= 0 or D == 0: p = np.nan
    else:
        za = (z - z0) / den - z0; p = float(min(1.0, max(2 / (B + 1), 2 * min(norm.cdf(za), norm.sf(za)))))
    return lo, hi, p, unst


# ---------------- Herlev
n_k = {k: len(store[(SEEDS[0], k)][CF[0]][2]) for k in FOLDS}
rng = np.random.default_rng(20261217)
Wf = {k: rng.multinomial(n_k[k], np.full(n_k[k], 1 / n_k[k]), size=B) for k in FOLDS}   # identical to the paired_bootstrap.py draws
S_h = np.random.default_rng(20261222).multinomial(4, np.full(4, 0.25), size=B)


def run_h(args):
    y, p, W, n = args
    out = {m: [] for m in MET}
    for i in range(0, B, CH):
        r = BE.metrics(y, p, W[i:i + CH])
        for m in MET: out[m].append(r[m])
    full = {m: np.concatenate(v) for m, v in out.items()}
    pt = {m: v[0] for m, v in BE.metrics(y, p, np.ones((1, n))).items()}
    lo = BE.metrics(y, p, np.ones((n, n)) - np.eye(n))
    return full, pt, lo


def run_a(p):
    out = {m: [] for m in MET}
    for i in range(0, B, CH):
        r = BE.metrics(yA, p, Csm[i:i + CH][:, sidx])
        for m in MET: out[m].append(r[m])
    full = {m: np.concatenate(v) for m, v in out.items()}
    pt = {m: v[0] for m, v in BE.metrics(yA, p, np.ones((1, len(yA)))).items()}
    lo = BE.metrics(yA, p, Wl)
    return full, pt, lo


yA, smear, units = LD.apacc_units(R, seeds_all)
sn = sorted(set(smear)); sidx = np.array([sn.index(v) for v in smear]); G = len(sn)
Csm = np.random.default_rng(20261219).multinomial(G, np.full(G, 1 / G), size=B)      # identical to the paired_bootstrap.py draws
S_a = np.random.default_rng(20261223).multinomial(4, np.full(4, 0.25), size=B)
Wl = np.stack([(smear != g).astype(float) for g in sn])
UA = {(u['seed'], u['fold'], c): u['P'][c] for u in units for c in CF}

if __name__ == '__main__':
    t0 = time.time()
    jobs = [(s, k, c) for s in SEEDS for k in FOLDS for c in CF]
    with Pool(2) as pool:
        rh = pool.map(run_h, [(store[(s, k)][c][2], store[(s, k)][c][3], Wf[k], n_k[k]) for s, k, c in jobs])
        ra = pool.map(run_a, [UA[j] for j in jobs])
    print(f'bootstraps {time.time() - t0:.0f} s', flush=True)
    rows = []
    for ds, res, S in [('Herlev', rh, S_h), ('APACC', ra, S_a)]:
        M = {j: r[0] for j, r in zip(jobs, res)}; P = {j: r[1] for j, r in zip(jobs, res)}; L = {j: r[2] for j, r in zip(jobs, res)}
        for e, b in LD.COMPS:
            for m in MET:
                du = np.array([[P[(s, k, e)][m] - P[(s, k, b)][m] for k in FOLDS] for s in SEEDS]); D = du.mean()
                sf = np.stack([np.stack([M[(s, k, e)][m] - M[(s, k, b)][m] for k in FOLDS]) for s in SEEDS]).mean(1)
                Db = (S.T * sf).sum(0) / 4
                seed_stage = [np.delete(du, i, 0).mean() for i in range(4)]
                if ds == 'Herlev':
                    stages = []
                    for k in FOLDS:
                        lk = np.stack([L[(s, k, e)][m] - L[(s, k, b)][m] for s in SEEDS])
                        stages.append(D + (lk - du[:, [k]]).sum(0) / du.size)
                else:
                    stages = [np.mean([L[(s, k, e)][m] - L[(s, k, b)][m] for s in SEEDS for k in FOLDS], axis=0)]
                lo, hi, p, un = bca(Db, D, accel(stages + [seed_stage]))
                rows.append(dict(dataset=ds, comparison=f'{e} - {b}', metric=m, estimate=D, lo=lo, hi=hi, p=p, unstable=un))
    T = pd.DataFrame(rows); T['holm'] = np.nan
    T.to_csv(f'{OUT}/exclude_seed42_raw.csv', index=False)
    T['estimate_all5'] = np.nan; T['holm_all5'] = np.nan; T['unstable_all5'] = False
    for _, g in T.groupby(['dataset', 'comparison']):
        T.loc[g.index, 'holm'] = H.holm(g.p.fillna(1).values)
    T.to_csv(f'{OUT}/exclude_seed42_raw.csv', index=False)
    # compare with the primary analysis (all five seeds)
    for ds, f, pre in [('Herlev', 'paired_comparisons_herlev.csv', 'CLU'), ('APACC', 'paired_comparisons_apacc.csv', 'CLU')]:
        A = pd.read_csv(f'{OUT}/{f}').set_index(['comparison', 'metric'])
        idx = T.dataset == ds
        T.loc[idx, 'estimate_all5'] = [A.loc[(c, m), 'estimate'] for c, m in zip(T[idx].comparison, T[idx].metric)]
        T.loc[idx, 'holm_all5'] = [A.loc[(c, m), f'{pre}_bca_p_holm_cmp'] for c, m in zip(T[idx].comparison, T[idx].metric)]
        T.loc[idx, 'unstable_all5'] = [bool(A.loc[(c, m), f'{pre}_bca_ci_unstable']) for c, m in zip(T[idx].comparison, T[idx].metric)]
    T['sig'] = (T.holm < .05) & ~T.unstable.astype(bool); T['sig_all5'] = (T.holm_all5 < .05) & ~T.unstable_all5.astype(bool)
    T['same_sign'] = np.sign(T.estimate) == np.sign(T.estimate_all5)
    T.to_csv(f'{OUT}/exclude_seed42.csv', index=False)
    for ds in ['Herlev', 'APACC']:
        X = T[T.dataset == ds]
        print(ds, 'sig without 42:', int(X.sig.sum()), 'sig all5:', int(X.sig_all5.sum()), 'changed:', int((X.sig != X.sig_all5).sum()),
              'sign changes:', int((~X.same_sign).sum()))
        print(X[X.sig != X.sig_all5][['comparison', 'metric', 'estimate', 'lo', 'hi', 'holm', 'holm_all5', 'unstable']].to_string(float_format=lambda v: f'{v:.4g}'))
