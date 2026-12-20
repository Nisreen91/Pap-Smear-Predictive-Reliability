"""Referral diagnostics (Herlev, with APACC counterparts): false negatives and their denominators, the gap between target and
realized coverage at the 90% target (with the two-sided Kolmogorov-Smirnov test of calibration vs test confidences, unadjusted
and Holm-adjusted across the 25 evaluations of each configuration), quantile interpolation and ties, H2-Uncal vs H2-CalAfter
referral differences, retrospective matched-coverage comparisons, and undefined false omission rates (Tables S5 and S12; Section 4).
Thresholds are always the ORIGINAL calibration-subset thresholds unless a section is explicitly labelled
'retrospective matched coverage', where test scores are used for diagnosis only (not a deployable policy).
Usage: python analysis/herlev/referral_diagnostics.py OUTDIR [B]
"""
import os, sys
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
import loaders as LD
H = LD.H
OUT = sys.argv[1]; B = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
os.makedirs(OUT, exist_ok=True)
BOOT_SEED = 20261214

R, seeds, store, raw = LD.herlev_store()


def outcomes(y, p, thr):
    conf, pred = p.max(1), p.argmax(1); ret = conf >= thr
    n_ab = int((y == 1).sum())
    return dict(n=len(y), retained=int(ret.sum()), coverage=ret.mean(), referral_rate=1 - ret.mean(),
                retained_FN=int((ret & (y == 1) & (pred == 0)).sum()), retained_FP=int((ret & (y == 0) & (pred == 1)).sum()),
                abnormal_total=n_ab, retained_pred_normal=int((ret & (pred == 0)).sum()),
                retained_pred_abnormal=int((ret & (pred == 1)).sum()),
                referred_abnormal=int((~ret & (y == 1)).sum()), retained_abnormal=int((ret & (y == 1)).sum()))


def derived(d):
    d = d.copy()
    d['FN_over_all_abnormal'] = d.retained_FN / d.abnormal_total            # abnormal images labelled Normal without review
    d['FOR'] = np.where(d.retained_pred_normal > 0, d.retained_FN / d.retained_pred_normal.where(d.retained_pred_normal > 0), np.nan)
    d['retained_pred_normal_frac'] = d.retained_pred_normal / d.n            # would avoid human assessment entirely
    d['retained_pred_abnormal_frac'] = d.retained_pred_abnormal / d.n        # retained but still sent for confirmation
    d['human_review_frac'] = 1 - d.retained_pred_normal_frac                 # referred + retained Abnormal (confirmation)
    return d

# ================================================================ Herlev
rows, gap = [], []
for (s, k), cf in store.items():
    for c in LD.CONFIGS:
        yc, pc, yt, pt, _ = cf[c]
        cc = pc.max(1)
        for t in LD.TARGETS:
            thr = float(np.quantile(cc, 1 - t))                              # original rule (numpy default 'linear')
            rows.append(dict(seed=s, fold=k, config=c, target=t, threshold=thr, **outcomes(yt, pt, thr)))
            if t == 0.9:
                alt = {m: float(np.quantile(cc, 1 - t, method=m)) for m in ('lower', 'higher', 'nearest', 'inverted_cdf')}
                gap.append(dict(seed=s, fold=k, config=c, n_cal=len(yc), n_test=len(yt), threshold=thr,
                                cal_coverage_at_thr=float((cc >= thr).mean()), test_coverage=float((pt.max(1) >= thr).mean()),
                                cal_ties_at_thr=int((cc == thr).sum()), cal_distinct=int(len(np.unique(cc))),
                                cal_median_conf=float(np.median(cc)), test_median_conf=float(np.median(pt.max(1))),
                                cal_q10_conf=float(np.quantile(cc, .1)), test_q10_conf=float(np.quantile(pt.max(1), .1)),
                                ks_p=float(stats.ks_2samp(cc, pt.max(1)).pvalue),
                                **{f'test_cov_{m}': float((pt.max(1) >= v).mean()) for m, v in alt.items()},
                                **{f'cal_cov_{m}': float((cc >= v).mean()) for m, v in alt.items()}))
HF = derived(pd.DataFrame(rows))
G = pd.DataFrame(gap)
# per seed: counts summed over the 5 folds (fold-specific thresholds), as in Table 5 / Table S5
HS = derived(HF.groupby(['config', 'target', 'seed']).sum(numeric_only=True).drop(columns=['fold', 'threshold', 'coverage', 'referral_rate']).reset_index())
HS['coverage'] = HS.retained / HS.n; HS['referral_rate'] = 1 - HS.coverage
for nm, x, n in [('coverage', 'retained', 'n'), ('FN_over_all_abnormal', 'retained_FN', 'abnormal_total'),
                 ('FOR', 'retained_FN', 'retained_pred_normal'), ('retained_pred_normal_frac', 'retained_pred_normal', 'n')]:
    ci = [H.wilson(a, b) for a, b in zip(HS[x], HS[n])]
    HS[nm + '_wilson_lo'] = [c[0] for c in ci]; HS[nm + '_wilson_hi'] = [c[1] for c in ci]
HSum = HS.groupby(['config', 'target']).agg(
    coverage_mean=('coverage', 'mean'), coverage_min=('coverage', 'min'), coverage_max=('coverage', 'max'),
    referral_rate_mean=('referral_rate', 'mean'),
    retained_FN_mean=('retained_FN', 'mean'), retained_FN_min=('retained_FN', 'min'), retained_FN_max=('retained_FN', 'max'),
    abnormal_total=('abnormal_total', 'first'),
    FN_over_all_abnormal_mean=('FN_over_all_abnormal', 'mean'), FOR_mean=('FOR', 'mean'),
    retained_pred_normal_frac_mean=('retained_pred_normal_frac', 'mean'),
    retained_pred_abnormal_frac_mean=('retained_pred_abnormal_frac', 'mean'),
    human_review_frac_mean=('human_review_frac', 'mean')).reset_index()

# gap analysis summary
G['gap_test_minus_cal'] = G.test_coverage - G.cal_coverage_at_thr
G['ks_p_holm'] = G.groupby('config').ks_p.transform(lambda v: H.holm(v.values))   # Holm across the 25 evaluations
gsum = G.groupby('config').agg(cal_cov_mean=('cal_coverage_at_thr', 'mean'), test_cov_mean=('test_coverage', 'mean'),
                               gap_mean=('gap_test_minus_cal', 'mean'), gap_sd=('gap_test_minus_cal', 'std'),
                               units_test_below_cal=('gap_test_minus_cal', lambda x: int((x < 0).sum())),
                               ks_p_below_005=('ks_p', lambda x: int((x < 0.05).sum())),
                               ks_p_min=('ks_p', 'min'), ks_p_holm_below_005=('ks_p_holm', lambda x: int((x < 0.05).sum())),
                               ks_p_holm_min=('ks_p_holm', 'min'),
                               cal_median=('cal_median_conf', 'mean'), test_median=('test_median_conf', 'mean'),
                               cal_q10=('cal_q10_conf', 'mean'), test_q10=('test_q10_conf', 'mean'),
                               **{f'test_cov_{m}_mean': (f'test_cov_{m}', 'mean') for m in ('lower', 'higher', 'nearest', 'inverted_cdf')}).reindex(LD.CONFIGS)
# expected sampling SD of realized coverage if calibration and test confidences shared one distribution:
# threshold set at the empirical 10th percentile of n_cal values -> population coverage ~ Beta; test count ~ Binomial
q, ncal, ntest = 0.9, G.n_cal.iloc[0], G.n_test.mean()
gsum['expected_sd_unit_same_distribution'] = np.sqrt(q * (1 - q) / ncal + q * (1 - q) / ntest)
# seed-level test of the gap (seed means of 5 fold gaps; one-sample t on 5 seeds)
gs = G.groupby(['config', 'seed']).gap_test_minus_cal.mean().reset_index()
gsum['seedmean_gap_t_p'] = [stats.ttest_1samp(gs[gs.config == c].gap_test_minus_cal, 0).pvalue for c in gsum.index]

# H2-Uncal vs H2-CalAfter: do the retained sets differ, and why?
ua = []
for (s, k), cf in store.items():
    pcu, ptu = cf['H2-Uncal'][1], cf['H2-Uncal'][3]; pca, pta = cf['H2-CalAfter'][1], cf['H2-CalAfter'][3]
    for t in LD.TARGETS:
        for m in ('linear', 'inverted_cdf', 'lower'):
            tu = np.quantile(pcu.max(1), 1 - t, method=m); ta = np.quantile(pca.max(1), 1 - t, method=m)
            ru, ra = ptu.max(1) >= tu, pta.max(1) >= ta
            ua.append(dict(seed=s, fold=k, target=t, quantile_method=m, retained_uncal=int(ru.sum()), retained_calafter=int(ra.sum()),
                           n_differ=int((ru != ra).sum()),
                           cal_ranks_identical=bool((np.argsort(-pcu.max(1), kind='stable') == np.argsort(-pca.max(1), kind='stable')).all())))
UA = pd.DataFrame(ua)
UAsum = UA.groupby(['quantile_method', 'target']).agg(units_with_difference=('n_differ', lambda x: int((x > 0).sum())),
                                                     images_differing_total=('n_differ', 'sum')).reset_index()

# FOR: empty retained predicted-Normal groups
for_empty = dict(herlev_fold_units_empty=int((HF.retained_pred_normal == 0).sum()), herlev_fold_units=len(HF),
                 herlev_seed_pooled_empty=int((HS.retained_pred_normal == 0).sum()),
                 herlev_fold_empty_by_config_target=HF[HF.retained_pred_normal == 0].groupby(['config', 'target']).size().to_dict())

# retrospective matched coverage (test scores; diagnostic only)
MC = [0.5, 0.6, 0.7, 0.8, 0.88, 0.9]
def matched(y, p, c):
    conf, pred = p.max(1), p.argmax(1); n = len(y); kk = max(1, int(np.ceil(c * n)))
    thr = np.sort(conf)[::-1][kk - 1]; ret = conf >= thr                      # tie-aware: ties enter together
    return dict(coverage_target=c, coverage_realized=ret.mean(), retained_FN=int((ret & (y == 1) & (pred == 0)).sum()),
                retained_errors=int((ret & (pred != y)).sum()), retained_pred_normal=int((ret & (pred == 0)).sum()))
hm = []
for (s, k), cf in store.items():
    for c in LD.CONFIGS:
        for cv in MC: hm.append(dict(seed=s, fold=k, config=c, **matched(cf[c][2], cf[c][3], cv)))
HM = pd.DataFrame(hm)
HMs = HM.groupby(['config', 'coverage_target', 'seed']).sum(numeric_only=True).reset_index().groupby(['config', 'coverage_target']).agg(
    retained_FN_seedsum_mean=('retained_FN', 'mean'), retained_FN_min=('retained_FN', 'min'), retained_FN_max=('retained_FN', 'max'),
    retained_errors_mean=('retained_errors', 'mean')).reset_index()

# ================================================================ APACC
y, smear, units = LD.apacc_units(R, seeds)
arows, amatch = [], []
for u in units:
    for c in LD.CONFIGS:
        for t in LD.TARGETS:
            arows.append(dict(seed=u['seed'], fold=u['fold'], config=c, target=t, threshold=u['thr'][c][t], **outcomes(y, u['P'][c], u['thr'][c][t])))
        for cv in [0.476, 0.5, 0.6, 0.62, 0.64, 0.7, 0.8, 0.9]:
            amatch.append(dict(seed=u['seed'], fold=u['fold'], config=c, **matched(y, u['P'][c], cv)))
AF = derived(pd.DataFrame(arows)); AM = pd.DataFrame(amatch)
pub = pd.read_csv(f'{LD.REPO}/results/apacc/apacc_referral_per_unit.csv')
chk = AF.merge(pub, left_on=['seed', 'fold', 'config', 'target'], right_on=['seed', 'fold', 'config', 'target_cov'], suffixes=('', '_pub'))
assert (chk.retained_FN == chk.retained_FN_pub).all() and np.allclose(chk.coverage, chk.coverage_pub)
ACOLS = ['coverage', 'referral_rate', 'retained_FN', 'FN_over_all_abnormal', 'FOR', 'retained_pred_normal_frac',
         'retained_pred_abnormal_frac', 'human_review_frac']
ASum = AF.groupby(['config', 'target'])[ACOLS].agg(['mean', 'min', 'max'])
for_empty.update(apacc_units_empty=int((AF.retained_pred_normal == 0).sum()), apacc_units=len(AF))
AMs = AM.groupby(['config', 'coverage_target']).agg(coverage_realized=('coverage_realized', 'mean'),
                                                     retained_FN_mean=('retained_FN', 'mean'), retained_FN_min=('retained_FN', 'min'),
                                                     retained_FN_max=('retained_FN', 'max')).reset_index()

# smear-level bootstrap of the 25-unit means of the referral outcomes (thresholds fixed from Herlev)
groups = [np.nonzero(smear == g)[0] for g in sorted(set(smear))]
PRE = {(u['seed'], u['fold'], c): (u['P'][c].max(1), u['P'][c].argmax(1), u['thr'][c]) for u in units for c in LD.CONFIGS}
def _boot(b):
    rng = np.random.default_rng(BOOT_SEED + b); pick = rng.integers(0, len(groups), len(groups))
    idx = np.concatenate([groups[i] for i in pick]); yy = y[idx]; nab = (yy == 1).sum()
    out = []
    for (s, k, c), (conf, pred, thr) in PRE.items():
        cf, pr = conf[idx], pred[idx]
        for t in (0.7, 0.9):
            ret = cf >= thr[t]; fn = (ret & (yy == 1) & (pr == 0)).sum(); rpn = (ret & (pr == 0)).sum()
            out.append((c, t, ret.mean(), fn / nab, fn / rpn if rpn else np.nan, rpn / len(yy), fn))
    d = pd.DataFrame(out, columns=['config', 'target', 'coverage', 'FN_over_all_abnormal', 'FOR', 'retained_pred_normal_frac', 'retained_FN'])
    return d.groupby(['config', 'target']).mean()
with Pool(2) as pool: res = pool.map(_boot, range(B))
BS = np.stack([r.values for r in res]); idx = res[0].index; cols = list(res[0].columns)
lo, hi = np.nanpercentile(BS, 2.5, axis=0), np.nanpercentile(BS, 97.5, axis=0)
pt = AF[AF.target.isin([0.7, 0.9])].groupby(['config', 'target'])[cols].mean().reindex(idx)
ABOOT = []
for i, (c, t) in enumerate(idx):
    for j, m in enumerate(cols):
        ABOOT.append(dict(config=c, target=t, metric=m, estimate=pt.iloc[i, j], ci_lo=lo[i, j], ci_hi=hi[i, j]))
ABOOT = pd.DataFrame(ABOOT)

# ================================================================ figure: realized vs target coverage (Herlev and APACC)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
col = {'Swin-Tiny': '#0072B2', 'TinyViT-5M': '#E69F00', 'H2-Uncal': '#7F7F7F', 'H2-CalFirst': '#D55E00', 'H2-CalAfter': '#009E73'}
for ax, D, ttl in [(axs[0], HS, 'Herlev (per seed, pooled over folds)'), (axs[1], AF, 'APACC (per fold-by-seed unit)')]:
    for i, c in enumerate(LD.CONFIGS):
        d = D[D.config == c]
        ax.scatter(d.target * 100 + (i - 2) * 0.9, d.coverage * 100, s=8, color=col[c], label=c, alpha=.8)
    ax.plot([45, 95], [45, 95], 'k--', lw=.8); ax.set_xlabel('Target coverage (%)'); ax.set_ylabel('Realized coverage (%)'); ax.set_title(ttl, fontsize=10)
axs[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_target_vs_realized_coverage.png', dpi=300); fig.savefig(f'{OUT}/fig_target_vs_realized_coverage.pdf')

with pd.ExcelWriter(f'{OUT}/referral_diagnostics.xlsx') as W:
    pd.DataFrame({'item': ['thresholds', 'quantile_rule', 'retention', 'FN_over_all_abnormal', 'FOR', 'retained_pred_normal_frac',
                           'human_review_frac', 'matched_coverage', 'APACC_bootstrap', 'status'],
                  'value': ['fitted on each fold-by-seed calibration subset (n = 110); unchanged on test (Herlev) and APACC',
                            "numpy.quantile(conf_cal, 1 - target), default method 'linear' (interpolates between order statistics)",
                            'confidence >= threshold (ties retained together)',
                            'retained false negatives / all truly Abnormal images (abnormal images labelled Normal without review)',
                            'retained false negatives / retained predicted-Normal images (undefined when no predicted-Normal image is retained)',
                            'retained predicted-Normal images / all images (would avoid human assessment in the proposed workflow)',
                            '1 - retained_pred_normal_frac (referred images plus retained Abnormal predictions sent for confirmation)',
                            'RETROSPECTIVE: threshold chosen on test scores to reach a coverage; diagnostic comparison only, not a deployable policy',
                            f'smear-level bootstrap of the 25-unit mean, B = {B}, seed {BOOT_SEED} + b, percentile 95% intervals',
                            'exploratory analysis; see the article and its Supplementary Materials']}).to_excel(W, sheet_name='README', index=False)
    HSum.to_excel(W, sheet_name='Herlev_summary', index=False); HS.to_excel(W, sheet_name='Herlev_perSeed', index=False)
    HF.to_excel(W, sheet_name='Herlev_perFold', index=False)
    gsum.to_excel(W, sheet_name='Gap90_summary'); G.to_excel(W, sheet_name='Gap90_perUnit', index=False)
    UAsum.to_excel(W, sheet_name='Uncal_vs_CalAfter_sets', index=False); UA.to_excel(W, sheet_name='Uncal_vs_CalAfter_perUnit', index=False)
    HMs.to_excel(W, sheet_name='Herlev_matchedCoverage', index=False)
    ASum.to_excel(W, sheet_name='APACC_summary'); AF.to_excel(W, sheet_name='APACC_perUnit', index=False)
    ABOOT.to_excel(W, sheet_name='APACC_bootstrapCI', index=False)
    AMs.to_excel(W, sheet_name='APACC_matchedCoverage', index=False)
    pd.DataFrame([{k: str(v) for k, v in for_empty.items()}]).T.to_excel(W, sheet_name='FOR_empty_groups')
print('referral diagnostics done', for_empty)
