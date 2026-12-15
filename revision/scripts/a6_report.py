"""A6c. Final report of the statistical-test sensitivity analysis (after a6_test_sensitivity.py, a6_postprocess.py, a6_bca.py).

Bootstrap inference reported: BCa 95% interval and the p value obtained by inverting it (floored at 2/(B+1)).
Percentile and centred p values are kept as diagnostics. BCa cells whose adjusted quantile falls in the outer 0.1% of the
replicates are flagged 'unstable' (bootstrap inference not relied on there).

Robustness rule, fixed before tabulation (Holm within comparison over the 10-metric family, alpha 0.05):
  Herlev: 'robust' = significant under NB5 and under CLU-BCa (stable cell); 'bootstrap only' = significant under CLU-BCa
          but not NB5; 'NB5 only' = significant under NB5 but not CLU-BCa (or CLU cell unstable); 'not significant' = neither.
  APACC:  'robust' = significant under SMEAR-BCa, CLU-BCa and SEEDt; 'not robust to training seeds' = significant under
          SMEAR-BCa but not under CLU-BCa or SEEDt; 'not significant' = not under SMEAR-BCa.
Usage: python a6_report.py OUTDIR
"""
import sys, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = sys.argv[1]
S = json.load(open(f'{OUT}/A6_settings.json')); B = S['B']
HT = pd.read_csv(f'{OUT}/A6_herlev_methods.csv'); AT = pd.read_csv(f'{OUT}/A6_apacc_methods.csv')
DIS = pd.read_csv(f'{OUT}/A6b_pvalue_rule_comparison.csv')
FH, FA = HT[HT.in_holm_family].copy(), AT[AT.in_holm_family].copy()


def cls_h(r):
    nb = r.NB5_holm_cmp < .05
    cl = (r.CLU_bca_p_holm_cmp < .05) and not r.CLU_bca_ci_unstable
    return 'robust' if nb and cl else 'bootstrap only' if cl else 'NB5 only' if nb else 'not significant'


def cls_a(r):
    sm = (r.SMEAR_bca_p_holm_cmp < .05) and not r.SMEAR_bca_ci_unstable
    cl = (r.CLU_bca_p_holm_cmp < .05) and not r.CLU_bca_ci_unstable
    st = r.SEEDt_holm_cmp < .05
    if not sm: return 'not significant'
    return 'robust' if (cl and st) else 'robust to seeds by CLU only' if cl else 'not robust to training seeds'


FH['robustness'] = FH.apply(cls_h, axis=1); FA['robustness'] = FA.apply(cls_a, axis=1)
HT = HT.merge(FH[['comparison', 'metric', 'robustness']], on=['comparison', 'metric'], how='left')
AT = AT.merge(FA[['comparison', 'metric', 'robustness']], on=['comparison', 'metric'], how='left')

# supplementary-style tables (one row per comparison x metric in the family)
def fmt_ci(lo, hi, unst=False):
    return f'{lo:.4f} to {hi:.4f}' + (' †' if unst else '')
SN1 = pd.DataFrame([dict(Comparison=r.comparison, Metric=r.metric, Difference=r.estimate,
                         NB_CI=fmt_ci(r.NB5_lo, r.NB5_hi), NB_p=r.NB5_p, NB_p_Holm=r.NB5_holm_cmp,
                         IMG_BCa_CI=fmt_ci(r.IMG_bca_lo, r.IMG_bca_hi, r.IMG_bca_ci_unstable), IMG_p=r.IMG_bca_p, IMG_p_Holm=r.IMG_bca_p_holm_cmp,
                         CLU_BCa_CI=fmt_ci(r.CLU_bca_lo, r.CLU_bca_hi, r.CLU_bca_ci_unstable), CLU_p=r.CLU_bca_p, CLU_p_Holm=r.CLU_bca_p_holm_cmp,
                         Robustness=r.robustness) for r in HT[HT.in_holm_family].itertuples()])
SN2 = pd.DataFrame([dict(Comparison=r.comparison, Metric=r.metric, Difference=r.estimate,
                         SMEAR_BCa_CI=fmt_ci(r.SMEAR_bca_lo, r.SMEAR_bca_hi, r.SMEAR_bca_ci_unstable), SMEAR_p=r.SMEAR_bca_p, SMEAR_p_Holm=r.SMEAR_bca_p_holm_cmp,
                         CLU_BCa_CI=fmt_ci(r.CLU_bca_lo, r.CLU_bca_hi, r.CLU_bca_ci_unstable), CLU_p=r.CLU_bca_p, CLU_p_Holm=r.CLU_bca_p_holm_cmp,
                         SEEDt_CI=fmt_ci(r.SEEDt_lo, r.SEEDt_hi), SEEDt_p=r.SEEDt_p, SEEDt_p_Holm=r.SEEDt_holm_cmp,
                         Robustness=r.robustness) for r in AT[AT.in_holm_family].itertuples()])
rob = pd.concat([FH.groupby('robustness').size().rename('Herlev'), FA.groupby('robustness').size().rename('APACC')], axis=1).fillna(0).astype(int)

# figure: BCa intervals (hollow marker = unstable BCa cell)
comps = ['H2-CalAfter - Swin-Tiny', 'H2-CalAfter - TinyViT-5M', 'H2-CalFirst - Swin-Tiny', 'H2-CalFirst - TinyViT-5M', 'H2-CalAfter - H2-CalFirst']
mets = [('aurc', 'AURC'), ('auroc', 'AUROC'), ('nll', 'NLL'), ('ece15', 'ECE')]
col = ['#257de0', '#f47230', '#00b894']; mk = ['o', 's', '^']
fig, axs = plt.subplots(2, 4, figsize=(15, 7.2), sharey=True)
for r_, (T, meths, lab) in enumerate([
        (HT, [('NB5', 'NB5_lo', 'NB5_hi', None, 'Nadeau–Bengio t (primary)'), ('IMG', 'IMG_bca_lo', 'IMG_bca_hi', 'IMG_bca_ci_unstable', 'Image bootstrap, models fixed (BCa)'),
              ('CLU', 'CLU_bca_lo', 'CLU_bca_hi', 'CLU_bca_ci_unstable', 'Seed × image cluster bootstrap (BCa)')], 'Herlev'),
        (AT, [('SMEAR', 'SMEAR_bca_lo', 'SMEAR_bca_hi', 'SMEAR_bca_ci_unstable', 'Smear bootstrap, models fixed (BCa)'), ('CLU', 'CLU_bca_lo', 'CLU_bca_hi', 'CLU_bca_ci_unstable', 'Seed × smear cluster bootstrap (BCa)'),
              ('SEEDt', 'SEEDt_lo', 'SEEDt_hi', None, 't over 5 seed means')], 'APACC')]):
    for c_, (m, ml) in enumerate(mets):
        ax = axs[r_, c_]
        for i, cp in enumerate(comps):
            row = T[(T.comparison == cp) & (T.metric == m)].iloc[0]
            for j, (_, lo, hi, un, _) in enumerate(meths):
                yy = i + (j - 1) * 0.22; unst = bool(row[un]) if un else False
                ax.plot([row[lo] * 1e3, row[hi] * 1e3], [yy, yy], color=col[j], lw=2, solid_capstyle='round', ls=':' if unst else '-')
                ax.plot(row.estimate * 1e3, yy, mk[j], color=col[j] if not unst else 'white', mec=col[j], ms=6, mew=1.3)
        ax.axvline(0, color='#666666', lw=0.8)
        ax.set_yticks(range(len(comps))); ax.set_yticklabels([c.replace(' - ', ' − ') for c in comps], fontsize=8, color='#191919')
        ax.invert_yaxis(); ax.grid(axis='x', color='#e6e6e6', lw=0.6); ax.set_axisbelow(True)
        for s in ['top', 'right']: ax.spines[s].set_visible(False)
        ax.tick_params(colors='#666666', labelsize=8); ax.set_title(f'{lab}: {ml} (×10⁻³)', fontsize=9.5, color='#191919')
    h = [plt.Line2D([], [], color=col[j], marker=mk[j], lw=2, label=t) for j, (*_, t) in enumerate(meths)]
    h.append(plt.Line2D([], [], color='#666666', marker='o', mfc='white', ls=':', lw=1.5, label='BCa unstable (outer 0.1%)'))
    axs[r_, 3].legend(handles=h, fontsize=7.5, loc='center left', bbox_to_anchor=(1.03, 0.5), frameon=False, title=lab, title_fontsize=8)
fig.supxlabel('Paired difference (first minus second configuration), mean of 25 fold-by-seed units, with 95% interval', fontsize=9, color='#191919')
fig.tight_layout(); fig.savefig(f'{OUT}/figA6_methods_forest.png', dpi=300, bbox_inches='tight'); fig.savefig(f'{OUT}/figA6_methods_forest.pdf', bbox_inches='tight')

readme = pd.read_excel(f'{OUT}/A6_statistical_test_sensitivity.xlsx', sheet_name='README')
readme = pd.concat([readme, pd.DataFrame({'item': ['BCa (final bootstrap inference)', 'BCa p value', 'BCa stability flag', 'robustness rule'],
    'value': ['Bias-corrected and accelerated interval (Efron 1987); z0 from the share of replicates below the estimate; acceleration from jackknife influence values of every resampling stage (images within folds or smears; seeds)',
              'Inversion of the BCa interval, floored at 2/(B+1) = resolution of B replicates; agrees with the BCa interval by construction',
              'Flagged when an adjusted BCa quantile falls in the outer 0.1% of replicates (interval truncated by the replicate range); occurs only for binned ECE and zero-error coverage',
              'See Robustness sheet header and a6_report.py docstring; fixed before tabulation']})])
with pd.ExcelWriter(f'{OUT}/A6_statistical_test_sensitivity.xlsx') as W:
    readme.to_excel(W, sheet_name='README', index=False)
    DIS.to_excel(W, sheet_name='Pvalue_rule_comparison', index=False)
    rob.to_excel(W, sheet_name='Robustness_counts')
    SN1.to_excel(W, sheet_name='TableSN1_Herlev', index=False); SN2.to_excel(W, sheet_name='TableSN2_APACC', index=False)
    HT.to_excel(W, sheet_name='Herlev_all_columns', index=False); AT.to_excel(W, sheet_name='APACC_all_columns', index=False)
    pd.read_csv(f'{OUT}/A6_apacc_engine_check.csv').to_excel(W, sheet_name='APACC_engine_check', index=False)
HT.to_csv(f'{OUT}/A6_herlev_methods.csv', index=False); AT.to_csv(f'{OUT}/A6_apacc_methods.csv', index=False)
print(rob)
for nm, F in [('Herlev', FH), ('APACC', FA)]:
    print(nm); print(F[F.metric.isin(['aurc', 'auroc', 'nll', 'brier', 'ece15', 'accuracy', 'sensitivity'])].pivot(index='comparison', columns='metric', values='robustness').to_string())
