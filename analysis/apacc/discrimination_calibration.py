"""APACC discrimination and calibration in context (Table 8, Supplementary Table S18, Section 4).
Sensitivity, specificity, AUROC and PR-AUC; all-Normal reference and constant-probability NLL/Brier reference at the observed
Abnormal class proportion; Abnormal-class calibration; H2-Uncal vs H2-CalAfter referral differences on APACC; effect of treating
an undefined FOR as 0 (v1.0 convention) instead of excluding it.
All thresholds and temperatures are the frozen Herlev ones. Reference values that use the observed APACC label
proportion are descriptive benchmarks computed on the same images, not independently fitted models.
Usage: python analysis/apacc/discrimination_calibration.py OUTDIR [B]"""
import os, sys
import numpy as np, pandas as pd
from multiprocessing import Pool
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
import loaders as LD
H = LD.H
OUT = sys.argv[1]; B = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
os.makedirs(OUT, exist_ok=True)
BOOT_SEED = 20261215

R, seeds, store, raw = LD.herlev_store()
y, smear, units = LD.apacc_units(R, seeds)
pi = y.mean(); n = len(y)


def ece_abnormal(y, q, nb=15, scheme='width'):
    """Calibration of the Abnormal-class probability q = P(Abnormal): |mean q - fraction Abnormal| per bin."""
    if scheme == 'mass':
        groups = [g for g in np.array_split(np.argsort(q, kind='stable'), nb) if len(g)]
    else:
        e = np.linspace(0, 1, nb + 1); groups = [np.where((q > e[i]) & (q <= e[i + 1]) | ((i == 0) & (q == 0)))[0] for i in range(nb)]
    return float(sum(len(g) / len(y) * abs(y[g].mean() - q[g].mean()) for g in groups if len(g)))


def disc(y, p):
    q = p[:, 1]; pred = p.argmax(1)
    tp = ((y == 1) & (pred == 1)).sum(); tn = ((y == 0) & (pred == 0)).sum(); fp = ((y == 0) & (pred == 1)).sum(); fn = ((y == 1) & (pred == 0)).sum()
    return dict(accuracy=(pred == y).mean(), sensitivity=tp / (tp + fn), specificity=tn / (tn + fp),
                balanced_accuracy=(tp / (tp + fn) + tn / (tn + fp)) / 2,
                ppv=tp / (tp + fp) if tp + fp else np.nan, npv=tn / (tn + fn) if tn + fn else np.nan,
                roc_auc=roc_auc_score(y, q), pr_auc_ap=average_precision_score(y, q),
                mean_q_abnormal=q.mean(), observed_abnormal=y.mean(),
                ece15_abnormal_width=ece_abnormal(y, q, 15), ece15_abnormal_mass=ece_abnormal(y, q, 15, 'mass'),
                ece15_conf=H.ece(y, p, 15), nll=float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()),
                brier=float(((p - np.eye(2)[y]) ** 2).sum(1).mean()), FN=int(fn), FP=int(fp))

rows = []
for u in units:
    for c in LD.CONFIGS:
        rows.append(dict(seed=u['seed'], fold=u['fold'], config=c, **disc(y, u['P'][c])))
D = pd.DataFrame(rows)
pub = pd.read_csv(f'{LD.REPO}/results/apacc/apacc_per_unit_metrics.csv')
mg = D.merge(pub, on=['seed', 'fold', 'config'], suffixes=('', '_pub'))
assert np.allclose(mg.roc_auc, mg.auroc) and np.allclose(mg.sensitivity, mg.sensitivity_pub) and np.allclose(mg.nll, mg.nll_pub)
summ = D.groupby('config').agg(['mean', 'std', 'min', 'max']).drop(columns=['seed', 'fold']).reindex(LD.CONFIGS)

# references on the same 6,402 images (descriptive)
ref = dict(n_images=n, n_abnormal=int(y.sum()), abnormal_class_proportion=pi,
           all_normal_accuracy=1 - pi, all_normal_sensitivity=0.0, all_normal_specificity=1.0,
           constant_prevalence_nll=float(-(pi * np.log(pi) + (1 - pi) * np.log(1 - pi))),
           constant_prevalence_brier_two_class_sum=float(2 * pi * (1 - pi)),
           pr_auc_random_reference=pi, roc_auc_random_reference=0.5)

# smear-level bootstrap of 25-unit means (discrimination metrics)
groups = [np.nonzero(smear == g)[0] for g in sorted(set(smear))]
PRE = {(u['seed'], u['fold'], c): u['P'][c] for u in units for c in LD.CONFIGS}
KEYS = ['sensitivity', 'specificity', 'balanced_accuracy', 'roc_auc', 'pr_auc_ap', 'ece15_abnormal_width', 'nll', 'brier']
def _boot(b):
    rng = np.random.default_rng(BOOT_SEED + b); pick = rng.integers(0, len(groups), len(groups))
    idx = np.concatenate([groups[i] for i in pick]); yy = y[idx]; pp = yy.mean()
    out = []
    for (s, k, c), p in PRE.items():
        d = disc(yy, p[idx]); out.append(dict(config=c, **{kk: d[kk] for kk in KEYS}))
    m = pd.DataFrame(out).groupby('config').mean()
    m['ref_constant_nll'] = -(pp * np.log(pp) + (1 - pp) * np.log(1 - pp)); m['ref_prevalence'] = pp
    return m
cache = f'{OUT}/bootstrap_cache_B{B}.pkl'
if os.path.exists(cache): res = pd.read_pickle(cache)
else:
    with Pool(2) as pool: res = pool.map(_boot, range(B))
    pd.to_pickle(res, cache)
BS = np.stack([r.reindex(LD.CONFIGS).values for r in res]); bcols = list(res[0].columns)
lo, hi = np.percentile(BS, 2.5, axis=0), np.percentile(BS, 97.5, axis=0)
point = D.groupby('config')[KEYS].mean().reindex(LD.CONFIGS)
CI = pd.DataFrame([dict(config=c, metric=m, estimate=point.loc[c, m], ci_lo=lo[i, j], ci_hi=hi[i, j])
                   for i, c in enumerate(LD.CONFIGS) for j, m in enumerate(bcols) if m in KEYS])
# NLL difference to the constant-prevalence reference, bootstrapped on the same resamples
jn = bcols.index('nll'); jr = bcols.index('ref_constant_nll')
dN = BS[:, :, jn] - BS[:, :, jr]
NLLREF = pd.DataFrame([dict(config=c, nll_mean=point.loc[c, 'nll'], ref_nll=ref['constant_prevalence_nll'],
                            diff=point.loc[c, 'nll'] - ref['constant_prevalence_nll'], ci_lo=np.percentile(dN[:, i], 2.5),
                            ci_hi=np.percentile(dN[:, i], 97.5), units_below_ref=int((D[D.config == c].nll < ref['constant_prevalence_nll']).sum()))
                       for i, c in enumerate(LD.CONFIGS)])

# H2-Uncal vs H2-CalAfter referral differences on APACC and the effect of quantile interpolation
ua = []
for u in units:
    pu, pa = u['P']['H2-Uncal'], u['P']['H2-CalAfter']; cfu, cfa = u['cf']['H2-Uncal'][1].max(1), u['cf']['H2-CalAfter'][1].max(1)
    for t in LD.TARGETS:
        for m in ('linear', 'inverted_cdf', 'lower'):
            ru = pu.max(1) >= np.quantile(cfu, 1 - t, method=m); ra = pa.max(1) >= np.quantile(cfa, 1 - t, method=m)
            ua.append(dict(seed=u['seed'], fold=u['fold'], target=t, method=m, n_differ=int((ru != ra).sum()),
                           FN_uncal=int((ru & (y == 1) & (pu.argmax(1) == 0)).sum()), FN_calafter=int((ra & (y == 1) & (pa.argmax(1) == 0)).sum())))
UA = pd.DataFrame(ua)
UAs = UA.groupby(['method', 'target']).agg(units_with_difference=('n_differ', lambda x: int((x > 0).sum())), images_differing=('n_differ', 'sum'),
                                           FN_uncal_mean=('FN_uncal', 'mean'), FN_calafter_mean=('FN_calafter', 'mean')).reset_index()

# FOR: undefined (NaN) vs the original clip-to-1 convention (which reports 0 when no predicted-Normal image is retained)
rf = pd.read_csv(f'{LD.REPO}/results/apacc/apacc_referral_per_unit.csv')
rf['FOR_nan'] = np.where(rf.retained_pred_normal > 0, rf.retained_FN / rf.retained_pred_normal.replace(0, np.nan), np.nan)
rf['FOR_clip1'] = rf.retained_FN / rf.retained_pred_normal.clip(lower=1)  # v1.0 convention, recomputed explicitly
FORc = rf.groupby(['config', 'target_cov']).agg(FOR_original=('FOR_clip1', 'mean'),
                                                 FOR_excluding_undefined=('FOR_nan', 'mean'),
                                                 n_undefined=('FOR_nan', lambda x: int(x.isna().sum()))).reset_index()
FORc = FORc[FORc.n_undefined > 0]

# figures: PR curves (pooled over units for display) and Abnormal-class reliability (10 equal-mass bins, pooled)
col = {'Swin-Tiny': '#0072B2', 'TinyViT-5M': '#E69F00', 'H2-Uncal': '#7F7F7F', 'H2-CalFirst': '#D55E00', 'H2-CalAfter': '#009E73'}
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
for c in ['Swin-Tiny', 'TinyViT-5M', 'H2-CalFirst', 'H2-CalAfter']:
    curves = []
    rg = np.linspace(0, 1, 101)
    for u in units:
        pr, rc, _ = precision_recall_curve(y, u['P'][c][:, 1])
        curves.append(np.interp(rg, rc[::-1], pr[::-1]))
    axs[0].plot(rg, np.mean(curves, 0), color=col[c], label=f"{c} (AP {D[D.config == c].pr_auc_ap.mean():.3f})")
    q = np.concatenate([u['P'][c][:, 1] for u in units]); yy = np.tile(y, len(units))
    g = np.array_split(np.argsort(q, kind='stable'), 10)
    axs[1].plot([q[x].mean() for x in g], [yy[x].mean() for x in g], 'o-', ms=3, color=col[c], label=c)
axs[0].axhline(pi, color='k', ls=':', lw=1, label=f'Abnormal class proportion ({pi:.3f})')
axs[0].set_xlabel('Recall (sensitivity)'); axs[0].set_ylabel('Precision'); axs[0].set_title('APACC precision-recall (mean over 25 units)', fontsize=10)
axs[0].legend(fontsize=7)
axs[1].plot([0, 1], [0, 1], 'k--', lw=.8); axs[1].set_xlabel('Mean predicted P(Abnormal)'); axs[1].set_ylabel('Observed Abnormal fraction')
axs[1].set_title('APACC Abnormal-class calibration (pooled, 10 equal-mass bins)', fontsize=10); axs[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_apacc_pr_and_abnormal_calibration.png', dpi=300); fig.savefig(f'{OUT}/fig_apacc_pr_and_abnormal_calibration.pdf')

# Herlev counterpart (PR-AUC, sensitivity, specificity) for completeness
hr = []
for (s, k), cf in store.items():
    for c in LD.CONFIGS:
        hr.append(dict(seed=s, fold=k, config=c, **disc(cf[c][2], cf[c][3])))
HD = pd.DataFrame(hr)

with pd.ExcelWriter(f'{OUT}/apacc_discrimination_calibration.xlsx') as W:
    pd.DataFrame({'item': ['data', 'PR_AUC', 'abnormal_calibration', 'references', 'bootstrap', 'status'],
                  'value': ['APACC analyzed subset, 6,402 images (576 Abnormal), 20 smears; frozen Herlev models, temperatures and thresholds',
                            'average precision (sklearn average_precision_score) of P(Abnormal); random-classifier reference = Abnormal class proportion',
                            'ECE of P(Abnormal) against the observed Abnormal fraction (15 equal-width and 15 equal-mass bins); differs from the reported confidence ECE',
                            'computed from the observed APACC label proportion on the same images; descriptive benchmarks, not fitted deployable models',
                            f'smear-level bootstrap of the 25-unit mean, B = {B}, seed {BOOT_SEED} + b, percentile 95% intervals',
                            'exploratory analysis; see the article and its Supplementary Materials']}).to_excel(W, sheet_name='README', index=False)
    pd.DataFrame([ref]).T.rename(columns={0: 'value'}).to_excel(W, sheet_name='References')
    summ.to_excel(W, sheet_name='APACC_summary'); CI.to_excel(W, sheet_name='APACC_bootstrapCI', index=False)
    NLLREF.to_excel(W, sheet_name='NLL_vs_constant_ref', index=False)
    D.to_excel(W, sheet_name='APACC_perUnit', index=False)
    HD.groupby('config').mean(numeric_only=True).drop(columns=['seed', 'fold']).reindex(LD.CONFIGS).to_excel(W, sheet_name='Herlev_summary')
    UAs.to_excel(W, sheet_name='Uncal_vs_CalAfter_APACC', index=False)
    FORc.to_excel(W, sheet_name='FOR_undefined_effect', index=False)
print('APACC discrimination and calibration done', {k: round(v, 4) if isinstance(v, float) else v for k, v in ref.items()})
