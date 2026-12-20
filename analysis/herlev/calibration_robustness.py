"""Calibration robustness on Herlev and member complementarity (Supplementary Tables S20 to S22).
 (a) Temperatures at the lower search bound: refit with a wider interval on the SAME calibration subsets (never on test labels)
     and report the effect on test metrics.
 (b) ECE binning sensitivity and reliability diagrams: equal-width 5-30 bins, equal-mass 10-20 bins, Abnormal-class ECE,
     per-unit ranking stability.
 (c) Complementarity of Swin-Tiny and TinyViT-5M: disagreement, double-fault, Yule's Q, error correlation, on Herlev test
     folds and APACC.
Outputs: OUTDIR/calibration_robustness.xlsx, OUTDIR/fig_herlev_reliability_pooled.png/.pdf
Usage: python analysis/herlev/calibration_robustness.py OUTDIR"""
import os, sys
import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
import torch
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
import loaders as LD
H = LD.H
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
R, seeds, store, raw = LD.herlev_store()

# ---------------------------------------------------------------- (a) temperature bounds
WIDE = (0.01, 20.0)
def fit_T_bounds(z, yv, bounds):
    zt = torch.tensor(np.asarray(z), dtype=torch.float32); yt = torch.tensor(np.asarray(yv), dtype=torch.long)
    f = lambda T: torch.nn.functional.nll_loss(torch.log_softmax(zt / T, dim=1), yt).item()
    r = minimize_scalar(f, bounds=bounds, method='bounded'); return float(r.x), float(r.fun)

tb = []
for (s, k), cf in store.items():
    for m, name in H.MODELS.items():
        zc = np.array(R[(s, m, k, 'calib')]['y_logit']); yc = np.array(R[(s, m, k, 'calib')]['y_true'])
        zt = np.array(R[(s, m, k, 'test')]['y_logit']); yt = np.array(R[(s, m, k, 'test')]['y_true'])
        T0, f0 = fit_T_bounds(zc, yc, H.T_BOUNDS); T1, f1 = fit_T_bounds(zc, yc, WIDE)
        assert abs(T0 - cf[name][4]['T']) < 1e-12
        p0, p1 = H.sm(zt, T0), H.sm(zt, T1)
        tb.append(dict(seed=s, fold=k, model=name, T_original=T0, at_lower_bound=T0 < H.T_BOUNDS[0] + 1e-3, T_wide=T1,
                       calib_nll_original=f0, calib_nll_wide=f1,
                       test_ece15_original=H.ece(yt, p0, 15), test_ece15_wide=H.ece(yt, p1, 15),
                       test_nll_original=float(-np.log(np.clip(p0[np.arange(len(yt)), yt], 1e-12, 1)).mean()),
                       test_nll_wide=float(-np.log(np.clip(p1[np.arange(len(yt)), yt], 1e-12, 1)).mean()),
                       test_brier_original=float(((p0 - np.eye(2)[yt]) ** 2).sum(1).mean()),
                       test_brier_wide=float(((p1 - np.eye(2)[yt]) ** 2).sum(1).mean())))
    # ensemble temperature after averaging
    yc, pcu = cf['H2-Uncal'][0], cf['H2-Uncal'][1]; ytt, ptu = cf['H2-Uncal'][2], cf['H2-Uncal'][3]
    lc, lt = np.log(np.clip(pcu, 1e-12, 1)), np.log(np.clip(ptu, 1e-12, 1))
    T0, f0 = fit_T_bounds(lc, yc, H.T_BOUNDS); T1, f1 = fit_T_bounds(lc, yc, WIDE)
    assert abs(T0 - cf['H2-CalAfter'][4]['T']) < 1e-12
    p0, p1 = H.sm(lt, T0), H.sm(lt, T1)
    # CalAfter referral threshold with the wider temperature (calibration subset only)
    th0 = np.quantile(H.sm(lc, T0).max(1), 0.1); th1 = np.quantile(H.sm(lc, T1).max(1), 0.1)
    tb.append(dict(seed=s, fold=k, model='H2-CalAfter (ensemble)', T_original=T0, at_lower_bound=T0 < H.T_BOUNDS[0] + 1e-3, T_wide=T1,
                   calib_nll_original=f0, calib_nll_wide=f1,
                   test_ece15_original=H.ece(ytt, p0, 15), test_ece15_wide=H.ece(ytt, p1, 15),
                   test_nll_original=float(-np.log(np.clip(p0[np.arange(len(ytt)), ytt], 1e-12, 1)).mean()),
                   test_nll_wide=float(-np.log(np.clip(p1[np.arange(len(ytt)), ytt], 1e-12, 1)).mean()),
                   test_brier_original=float(((p0 - np.eye(2)[ytt]) ** 2).sum(1).mean()),
                   test_brier_wide=float(((p1 - np.eye(2)[ytt]) ** 2).sum(1).mean()),
                   test_cov90_original=float((p0.max(1) >= th0).mean()), test_cov90_wide=float((p1.max(1) >= th1).mean()),
                   aurc_original=H.aurc_standard(ytt, p0), aurc_wide=H.aurc_standard(ytt, p1)))
TB = pd.DataFrame(tb)
TBb = TB[TB.at_lower_bound]
TBsum = TB.groupby('model').agg(n_at_bound=('at_lower_bound', 'sum'), T_mean_original=('T_original', 'mean'), T_mean_wide=('T_wide', 'mean'),
                                ece_orig=('test_ece15_original', 'mean'), ece_wide=('test_ece15_wide', 'mean'),
                                nll_orig=('test_nll_original', 'mean'), nll_wide=('test_nll_wide', 'mean'),
                                brier_orig=('test_brier_original', 'mean'), brier_wide=('test_brier_wide', 'mean'))

# ---------------------------------------------------------------- (b) ECE binning sensitivity, Abnormal-class ECE
def ece_abn(y, q, nb, scheme):
    if scheme == 'mass':
        g = [x for x in np.array_split(np.argsort(q, kind='stable'), nb) if len(x)]
    else:
        e = np.linspace(0, 1, nb + 1); g = [np.where(((q > e[i]) | ((i == 0) & (q == 0))) & (q <= e[i + 1]))[0] for i in range(nb)]
    return float(sum(len(x) / len(y) * abs(y[x].mean() - q[x].mean()) for x in g if len(x)))
SCHEMES = [('width', b) for b in (5, 10, 15, 20, 25, 30)] + [('mass', b) for b in (10, 15, 20)]
eb = []
for (s, k), cf in store.items():
    for c in LD.CONFIGS:
        yt, pt = cf[c][2], cf[c][3]
        for sc, b in SCHEMES:
            eb.append(dict(seed=s, fold=k, config=c, scheme=f'{b} equal-{sc}', ece_conf=H.ece(yt, pt, b, sc), ece_abnormal=ece_abn(yt, pt[:, 1], b, sc)))
EB = pd.DataFrame(eb)
EBsum = EB.pivot_table(index='scheme', columns='config', values='ece_conf', aggfunc='mean')[LD.CONFIGS]
EBabn = EB.pivot_table(index='scheme', columns='config', values='ece_abnormal', aggfunc='mean')[LD.CONFIGS]
# which configuration has the lowest ECE in each unit, per scheme (ranking stability)
EB['rank'] = EB.groupby(['seed', 'fold', 'scheme']).ece_conf.rank(method='min')
WIN = EB[EB['rank'] == 1].groupby(['scheme', 'config']).size().unstack(fill_value=0).reindex(columns=LD.CONFIGS, fill_value=0)
# does the mean ordering CalAfter < CalFirst < members < Uncal hold for every scheme?
ORD = EBsum.apply(lambda r: ' < '.join(r.sort_values().index), axis=1).rename('mean_ECE_order')

# reliability diagrams: all 25 units pooled, 10 equal-mass bins, confidence and Abnormal-class panels
col = {'Swin-Tiny': '#0072B2', 'TinyViT-5M': '#E69F00', 'H2-Uncal': '#7F7F7F', 'H2-CalFirst': '#D55E00', 'H2-CalAfter': '#009E73'}
fig, axs = plt.subplots(1, 2, figsize=(10, 4.3))
for c in LD.CONFIGS:
    yy = np.concatenate([store[u][c][2] for u in store]); pp = np.concatenate([store[u][c][3] for u in store])
    conf, cor = pp.max(1), (pp.argmax(1) == yy).astype(float)
    g = np.array_split(np.argsort(conf, kind='stable'), 10)
    axs[0].plot([conf[x].mean() for x in g], [cor[x].mean() for x in g], 'o-', ms=3, color=col[c], label=c)
    q = pp[:, 1]; g = np.array_split(np.argsort(q, kind='stable'), 10)
    axs[1].plot([q[x].mean() for x in g], [yy[x].mean() for x in g], 'o-', ms=3, color=col[c], label=c)
axs[0].plot([0.5, 1], [0.5, 1], 'k--', lw=.8); axs[0].set_xlabel('Mean confidence'); axs[0].set_ylabel('Accuracy')
axs[0].set_title('Herlev confidence reliability (pooled 25 units, 10 equal-mass bins)', fontsize=9)
axs[1].plot([0, 1], [0, 1], 'k--', lw=.8); axs[1].set_xlabel('Mean predicted P(Abnormal)'); axs[1].set_ylabel('Observed Abnormal fraction')
axs[1].set_title('Herlev Abnormal-class reliability (pooled, 10 equal-mass bins)', fontsize=9); axs[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_herlev_reliability_pooled.png', dpi=300); fig.savefig(f'{OUT}/fig_herlev_reliability_pooled.pdf')

# ---------------------------------------------------------------- (c) complementarity
def comp(y, pa, pb):
    ea, eb_ = pa.argmax(1) != y, pb.argmax(1) != y
    n11 = (ea & eb_).sum(); n00 = (~ea & ~eb_).sum(); n10 = (ea & ~eb_).sum(); n01 = (~ea & eb_).sum()
    Q = (n00 * n11 - n01 * n10) / (n00 * n11 + n01 * n10) if (n00 * n11 + n01 * n10) else np.nan
    return dict(n=len(y), errors_swin=int(ea.sum()), errors_tiny=int(eb_.sum()), both_wrong=int(n11), only_swin_wrong=int(n10),
                only_tiny_wrong=int(n01), disagreement_rate=float((pa.argmax(1) != pb.argmax(1)).mean()),
                double_fault_rate=float(n11 / len(y)), yules_Q=float(Q),
                error_correlation=float(np.corrcoef(ea, eb_)[0, 1]) if ea.any() and eb_.any() and ea.std() > 0 and eb_.std() > 0 else np.nan,
                prob_abnormal_correlation=float(np.corrcoef(pa[:, 1], pb[:, 1])[0, 1]))
cp = []
for (s, k), cf in store.items():
    cp.append(dict(dataset='Herlev', seed=s, fold=k, **comp(cf['Swin-Tiny'][2], cf['Swin-Tiny'][3], cf['TinyViT-5M'][3])))
y_a, smear, units = LD.apacc_units(R, seeds)
for u in units:
    cp.append(dict(dataset='APACC', seed=u['seed'], fold=u['fold'], **comp(y_a, u['P']['Swin-Tiny'], u['P']['TinyViT-5M'])))
CP = pd.DataFrame(cp)
CPs = CP.groupby('dataset').agg(['mean', 'min', 'max']).drop(columns=['seed', 'fold'])

with pd.ExcelWriter(f'{OUT}/calibration_robustness.xlsx') as W:
    pd.DataFrame({'item': ['temperature_refit', 'ECE_schemes', 'abnormal_class_ECE', 'complementarity', 'status'],
                  'value': [f'same objective (float32 NLL, bounded Brent) and same calibration subsets; interval widened from {H.T_BOUNDS} to {WIDE}; no test labels used for fitting',
                            'confidence ECE with 5-30 equal-width and 10-20 equal-mass bins (empty bins skipped)',
                            'ECE of P(Abnormal) against the observed Abnormal fraction in the same bins',
                            'computed on the calibrated member predictions; Yule Q > 0 means errors tend to co-occur',
                            'exploratory analysis; see the article and its Supplementary Materials']}).to_excel(W, sheet_name='README', index=False)
    TBsum.to_excel(W, sheet_name='Temp_bound_summary'); TBb.to_excel(W, sheet_name='Temp_at_bound_units', index=False)
    TB.to_excel(W, sheet_name='Temp_all_units', index=False)
    EBsum.to_excel(W, sheet_name='ECE_conf_by_scheme'); EBabn.to_excel(W, sheet_name='ECE_abnormal_by_scheme')
    WIN.to_excel(W, sheet_name='Lowest_ECE_counts'); ORD.to_frame().to_excel(W, sheet_name='Mean_ECE_order')
    EB.to_excel(W, sheet_name='ECE_perUnit', index=False)
    CPs.to_excel(W, sheet_name='Complementarity_summary'); CP.to_excel(W, sheet_name='Complementarity_perUnit', index=False)
print('calibration robustness done'); print(TBsum.round(4).to_string()); print(TBb.round(4).to_string())
print(EBsum.round(4).to_string()); print(ORD.to_string()); print(WIN.to_string()); print(EBabn.round(4).to_string())
print(CPs.round(3).to_string())
