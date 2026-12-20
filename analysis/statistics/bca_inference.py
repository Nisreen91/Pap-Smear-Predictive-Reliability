"""BCa intervals and BCa-inverted p values for the paired bootstrap comparisons (the reported inference in Tables S8 and S13).

Why: the percentile rule inverts the percentile interval; the centred rule inverts the basic (reflected) interval.
Both are first-order accurate and disagree when the bootstrap distribution is skewed or median-biased.
The BCa interval (Efron, 1987) corrects for median bias (z0) and skewness (acceleration a); the p value is obtained by
inverting the BCa interval, so interval and p value agree by construction. Chosen on these grounds before computation.

Acceleration from jackknife influence values of every resampling stage (images within folds or smears; training seeds):
  a = sum_s sum_i (U_si/n_s)^3 / (6 * (sum_s sum_i (U_si/n_s)^2)^1.5),  U_si = (n_s - 1) * (mean_j theta_(s,j) - theta_(s,i)).
With one stage this is the usual jackknife acceleration. Bootstrap replicates are those of paired_bootstrap.py.
Applied to the eight comparisons on Herlev and APACC and to the direct H2-CalAfter - H2-Uncal comparison on Herlev
(Holm across its four calibration metrics).
Usage: python analysis/statistics/bca_inference.py OUTDIR   (OUTDIR of paired_bootstrap.py)
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy.stats import norm
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
import loaders as LD
import bootstrap_metrics as BE
H = LD.H
OUT = sys.argv[1]
R, seeds, store, raw = LD.herlev_store()
FOLDS = range(H.N_FOLDS); CF = LD.CONFIGS; MET = BE.ALL
REP = np.load(f'{OUT}/bootstrap_replicate_differences.npz')
HT = pd.read_csv(f'{OUT}/paired_comparisons_herlev.csv'); AT = pd.read_csv(f'{OUT}/paired_comparisons_apacc.csv')
HD = pd.read_csv(f'{OUT}/direct_comparison_herlev.csv')


def accel(stages):
    num = den = 0.0
    for th in stages:                      # th: leave-one-out estimates of one stage
        th = np.asarray(th, float); n = len(th)
        u = (n - 1) * (th.mean() - th) / n
        num += np.sum(u ** 3); den += np.sum(u ** 2)
    return num / (6 * den ** 1.5) if den > 0 else 0.0


def bca(Db, D, a, alpha=0.05):
    Db = np.asarray(Db, float); B = len(Db)
    z0 = norm.ppf(np.clip((np.sum(Db < D) + 0.5 * np.sum(Db == D)) / B, 1 / (B + 1), B / (B + 1)))
    def q(al):
        z = norm.ppf(al); return norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z)))
    al, ah = q(alpha / 2), q(1 - alpha / 2)
    lo, hi = np.quantile(Db, [al, ah])
    global LAST_FLAG
    LAST_FLAG = bool(min(al, 1 - ah) < 0.001 or max(al, 1 - ah) > 0.999 or not (0 < al < ah < 1))   # adjusted level in outer 0.1%
    p0 = np.clip((np.sum(Db < 0) + 0.5 * np.sum(Db == 0) + 0.5) / (B + 1), 1 / (B + 1), B / (B + 1))
    z = norm.ppf(p0); den = 1 + a * (z - z0)
    if den <= 0 or D == 0: p = np.nan
    else:
        za = (z - z0) / den - z0; p = float(min(1.0, max(2 / (B + 1), 2 * min(norm.cdf(za), norm.sf(za)))))  # floor: resolution of B replicates
    return lo, hi, p, z0


# ---------------- Herlev: leave-one-image-out within each fold, leave-one-seed-out
LOO = {}
for s in seeds:
    for k in FOLDS:
        for c in CF:
            y, p = store[(s, k)][c][2], store[(s, k)][c][3]; n = len(y)
            LOO[(s, k, c)] = BE.metrics(y, p, np.ones((n, n)) - np.eye(n))
PT = {(s, k, c): {m: v[0] for m, v in BE.metrics(store[(s, k)][c][2], store[(s, k)][c][3], np.ones((1, len(store[(s, k)][c][2])))).items()}
      for s in seeds for k in FOLDS for c in CF}


def herlev_bca(e, b, m, key):
    du = np.array([[PT[(s, k, e)][m] - PT[(s, k, b)][m] for k in FOLDS] for s in seeds]); D = du.mean()
    img_stages = []
    for k in FOLDS:
        # replace fold k's 5 unit differences by their leave-one-image-out versions
        lk = np.stack([LOO[(s, k, e)][m] - LOO[(s, k, b)][m] for s in seeds])          # 5 x n_k
        img_stages.append(D + (lk - du[:, [k]]).sum(0) / du.size)
    seed_stage = [np.delete(du, i, 0).mean() for i in range(len(seeds))]
    a_img, a_clu = accel(img_stages), accel(img_stages + [seed_stage])
    r = dict(comparison=f'{e} - {b}', metric=m, a_IMG=a_img, a_CLU=a_clu)
    for w, a in [('IMG', a_img), ('CLU', a_clu)]:
        Db = REP[f'{key}|{e}|{b}|{m}|{w}']
        lo, hi, p, z0 = bca(Db, D, a)
        r |= {f'{w}_bca_lo': lo, f'{w}_bca_hi': hi, f'{w}_bca_p': p, f'{w}_z0': z0, f'{w}_bca_ci_unstable': LAST_FLAG,
              f'{w}_skew': float(pd.Series(Db.astype(float)).skew())}
    return r


rows = [herlev_bca(e, b, m, 'herlev') for e, b in LD.COMPS for m in MET]
HB = pd.DataFrame(rows)
HDB = pd.DataFrame([herlev_bca(*r.comparison.split(' - '), r.metric, 'herlev_direct') for r in HD.itertuples()])

# ---------------- APACC: leave-one-smear-out, leave-one-seed-out
y, smear, units = LD.apacc_units(R, seeds)
sn = sorted(set(smear)); Wl = np.stack([(smear != g).astype(float) for g in sn])
UA = {(u['seed'], u['fold'], c): u['P'][c] for u in units for c in CF}
LA = {j: BE.metrics(y, p, Wl) for j, p in UA.items()}
PA = {j: {m: v[0] for m, v in BE.metrics(y, p, np.ones((1, len(y)))).items()} for j, p in UA.items()}
rows = []
for e, b in LD.COMPS:
    for m in MET:
        du = np.array([[PA[(s, k, e)][m] - PA[(s, k, b)][m] for k in FOLDS] for s in seeds]); D = du.mean()
        sm_stage = np.mean([LA[(s, k, e)][m] - LA[(s, k, b)][m] for s in seeds for k in FOLDS], axis=0)   # 20
        seed_stage = [np.delete(du, i, 0).mean() for i in range(len(seeds))]
        a_sm, a_clu = accel([sm_stage]), accel([sm_stage, seed_stage])
        r = dict(comparison=f'{e} - {b}', metric=m, a_SMEAR=a_sm, a_CLU=a_clu)
        for w, a in [('SMEAR', a_sm), ('CLU', a_clu)]:
            Db = REP[f'apacc|{e}|{b}|{m}|{w}']
            lo, hi, p, z0 = bca(Db, D, a)
            r |= {f'{w}_bca_lo': lo, f'{w}_bca_hi': hi, f'{w}_bca_p': p, f'{w}_z0': z0, f'{w}_bca_ci_unstable': LAST_FLAG,
                  f'{w}_skew': float(pd.Series(Db.astype(float)).skew())}
        rows.append(r)
AB = pd.DataFrame(rows)


def holm(T, cols):
    for c in cols:
        T[f'{c}_holm_cmp'] = np.nan
        fam = T[T.metric.isin(BE.FAMILY)]
        for _, g in fam.groupby('comparison'):
            T.loc[g.index, f'{c}_holm_cmp'] = H.holm(g[c].fillna(1).values)
    return T


HB = holm(HB, ['IMG_bca_p', 'CLU_bca_p']); AB = holm(AB, ['SMEAR_bca_p', 'CLU_bca_p'])
for c in ['IMG_bca_p', 'CLU_bca_p']:                                   # direct comparison: own family of four metrics
    HDB[f'{c}_holm_cmp'] = H.holm(HDB[c].fillna(1).values)
HT = HT.drop(columns=[c for c in HB.columns if c in HT.columns and c not in ('comparison', 'metric')]).merge(HB, on=['comparison', 'metric'])
AT = AT.drop(columns=[c for c in AB.columns if c in AT.columns and c not in ('comparison', 'metric')]).merge(AB, on=['comparison', 'metric'])
HD = HD.drop(columns=[c for c in HDB.columns if c in HD.columns and c not in ('comparison', 'metric')]).merge(HDB, on=['comparison', 'metric'])
HT.to_csv(f'{OUT}/paired_comparisons_herlev.csv', index=False); AT.to_csv(f'{OUT}/paired_comparisons_apacc.csv', index=False)
HD.to_csv(f'{OUT}/direct_comparison_herlev.csv', index=False)

# disagreement table: percentile vs centred vs BCa (significance at 0.05, raw and Holm within comparison)
dis = []
for nm, T, ms in [('Herlev', HT, ['IMG', 'CLU']), ('APACC', AT, ['SMEAR', 'CLU'])]:
    F = T[T.in_holm_family]
    for w in ms:
        pct, cen, bc = F[f'{w}_p_pct'] < .05, F[f'{w}_p'] < .05, F[f'{w}_bca_p'] < .05
        hp, hc, hb = F[f'{w}_p_pct_holm_cmp'] < .05, F[f'{w}_holm_cmp'] < .05, F[f'{w}_bca_p_holm_cmp'] < .05
        dis.append(dict(dataset=nm, method=w, n=len(F), raw_pct_vs_centred_disagree=int((pct != cen).sum()),
                        raw_bca_vs_pct=int((bc != pct).sum()), raw_bca_vs_centred=int((bc != cen).sum()),
                        holm_sig_pct=int(hp.sum()), holm_sig_centred=int(hc.sum()), holm_sig_bca=int(hb.sum()),
                        bca_ci_vs_bca_p_disagree=int((((F[f'{w}_bca_lo'] > 0) | (F[f'{w}_bca_hi'] < 0)) != bc).sum()),
                        bca_ci_unstable=int(F[f'{w}_bca_ci_unstable'].sum()),
                        median_abs_a=float(F[f'a_{w}'].abs().median()), max_abs_a=float(F[f'a_{w}'].abs().max()),
                        median_abs_z0=float(F[f'{w}_z0'].abs().median())))
DIS = pd.DataFrame(dis); DIS.to_csv(f'{OUT}/pvalue_rule_comparison.csv', index=False)
print(DIS.to_string(index=False))
