"""Supplementary Tables S8 and S13 and the inference-method report (run after paired_bootstrap.py, bootstrap_pvalue_rules.py
and bca_inference.py, on the same OUTDIR).

Reported bootstrap inference: BCa 95% interval and the p value obtained by inverting it (floored at 2/(B+1)), Holm-adjusted
within each comparison over the ten metrics. Percentile and centred p values are kept as diagnostics. BCa cells whose adjusted
quantile falls in the outer 0.1% of the replicates are flagged as unstable (marked with a dagger in the tables).

Robustness rule, fixed before tabulation (Holm within comparison over the 10-metric family, alpha 0.05):
  Herlev: 'robust' = significant under NB5 and under CLU-BCa (stable cell); 'bootstrap only' = significant under CLU-BCa
          but not NB5; 'NB5 only' = significant under NB5 but not CLU-BCa (or CLU cell unstable); 'not significant' = neither.
  APACC:  'robust' = significant under SMEAR-BCa, CLU-BCa and SEEDt; 'not robust to training seeds' = significant under
          SMEAR-BCa but not under CLU-BCa or SEEDt; 'not significant' = not under SMEAR-BCa.
Outputs (OUTDIR): paired_comparisons_tables.xlsx (sheets Table_S8_Herlev, Table_S13_APACC, README, diagnostics),
fig_inference_methods_forest.png/.pdf; the CSVs gain a 'robustness' column.
Usage: python analysis/statistics/statistics_report.py OUTDIR
"""
import sys, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = sys.argv[1]
S = json.load(open(f'{OUT}/bootstrap_settings.json')); B = S['B']
HT = pd.read_csv(f'{OUT}/paired_comparisons_herlev.csv'); AT = pd.read_csv(f'{OUT}/paired_comparisons_apacc.csv')
HD = pd.read_csv(f'{OUT}/direct_comparison_herlev.csv')
DIS = pd.read_csv(f'{OUT}/pvalue_rule_comparison.csv')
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
# Supplementary Tables S8 and S13, in the article layout (CLU: paired cluster bootstrap with BCa)
MNAME = {'accuracy': 'Accuracy', 'macro_f1': 'Macro-F1', 'auroc': 'AUROC', 'sensitivity': 'Sensitivity', 'ece15': 'ECE (15 equal-width)',
         'ece15_mass': 'ECE (15 equal-mass)', 'nll': 'NLL', 'brier': 'Brier', 'aurc': 'AURC', 'zero_err_cov': 'Zero-error coverage'}
f4 = lambda v: f'{v:.4f}'


def article_table(T, lower_col, lower_label):
    return pd.DataFrame([{'Comparison': r.comparison.replace(' - ', ' \u2212 '), 'Metric': MNAME[r.metric], 'Mean diff.': f4(r.estimate),
                          'SD diff.': f4(r.sd_units), 'Units lower (of 25)': int(r.units_lower), lower_label: int(getattr(r, lower_col)),
                          '95% CI (BCa)': fmt_ci(r.CLU_bca_lo, r.CLU_bca_hi, r.CLU_bca_ci_unstable),
                          'p': f4(r.CLU_bca_p), 'Holm p': f4(r.CLU_bca_p_holm_cmp)} for r in T.itertuples()])


TS8 = pd.concat([article_table(HT[HT.in_holm_family], 'folds_lower', 'Folds lower (of 5)'),
                 article_table(HD, 'folds_lower', 'Folds lower (of 5)')], ignore_index=True)
TS13 = article_table(AT[AT.in_holm_family], 'seeds_lower', 'Seeds lower (of 5)')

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
fig.tight_layout(); fig.savefig(f'{OUT}/fig_inference_methods_forest.png', dpi=300, bbox_inches='tight'); fig.savefig(f'{OUT}/fig_inference_methods_forest.pdf', bbox_inches='tight')

readme = pd.DataFrame({'item': [
    'purpose', 'statistic', 'pairing', 'NB5', 'NB25', 'IMG', 'CLU (Herlev)', 'SEED (Herlev)', 'SMEAR (APACC)', 'CLU (APACC)',
    'SEEDt (APACC)', 'IMGu (APACC)', 'percentile CI', 'percentile p (diagnostic)', 'centred p (sensitivity)', 'multiplicity', 'B and seeds',
    'validation', 'status'],
    'value': [
    'Paired comparisons of the five configurations on Herlev and APACC (Supplementary Tables S8 and S13) and their sensitivity to the inference method',
    'Mean over the 25 fold-by-seed units of the per-unit paired metric difference (identical point estimate in every method)',
    'Every resample uses the same images/smears and the same seeds for both configurations of a comparison',
    'Original test (v1.0): Nadeau-Bengio corrected resampled t on the 5 seed-averaged fold differences, ratio 0.25, df 4',
    'Corrected t on all 25 fold-by-seed differences (df 24); treats repeated seeds on identical folds as independent repetitions (not justified; reference only)',
    'Images resampled with replacement within each fold (fold sizes fixed); the 50 trained models fixed. Estimand conditional on the trained models',
    'Training seeds resampled with replacement (5 clusters, each holding its 5 fold models), crossed with the IMG image resample',
    'Seed resample only (images fixed); used only to split the CLU variance; with 5 clusters its p values are not interpretable',
    'The 20 APACC smears resampled with replacement; all 25 frozen units evaluated on the same resample (original APACC design, now B = 10,000 with p values)',
    'Training seeds resampled (5 clusters) crossed with the SMEAR resample',
    'One-sample t on the 5 seed-mean differences (df 4); images fixed: training variability only, not generalisation to new smears',
    'APACC images resampled ignoring smears; shown only to quantify how much ignoring clustering understates uncertainty',
    'Percentile 2.5 and 97.5',
    'Percentile inversion, dual to the reported CI: p = 2 * (1 + min(#D* < 0, #D* >= 0)) / (B + 1)',
    'Centred (null-shifted): p = (1 + #|D* - D| >= |D|) / (B + 1); can disagree with the percentile CI when the bootstrap distribution is skewed',
    'Holm within each comparison over the original 10-metric family (as in the paper); Holm over all 80 family tests also given (*_holm_all80, centred p)',
    f"B = {B}; Herlev images {S['herlev_image_resample_seed']}, Herlev seeds {S['herlev_seed_resample_seed']}, APACC smears {S['apacc_smear_seed']}, APACC seeds {S['apacc_seed_resample_seed']}, APACC images {S['apacc_image_seed']}",
    'Engine equals H.core / H.aurc_standard / excess AURC on 240 resamples (max |diff| < 1e-15); reproduces the original APACC B = 1000 diff CIs exactly (ECE-mass within 3.2e-5: tie order); NB5 p and Holm values reproduced exactly',
    'All comparisons are exploratory. Reported inference: CLU (Herlev) and CLU (APACC) with BCa intervals and BCa-inverted p values']})
readme = pd.concat([readme, pd.DataFrame({'item': ['BCa (final bootstrap inference)', 'BCa p value', 'BCa stability flag', 'robustness rule'],
    'value': ['Bias-corrected and accelerated interval (Efron 1987); z0 from the share of replicates below the estimate; acceleration from jackknife influence values of every resampling stage (images within folds or smears; seeds)',
              'Inversion of the BCa interval, floored at 2/(B+1) = resolution of B replicates; agrees with the BCa interval by construction',
              'Flagged when an adjusted BCa quantile falls in the outer 0.1% of replicates (interval truncated by the replicate range); occurs only for binned ECE and zero-error coverage',
              'See Robustness sheet header and statistics_report.py docstring; fixed before tabulation']})])
with pd.ExcelWriter(f'{OUT}/paired_comparisons_tables.xlsx') as W:
    readme.to_excel(W, sheet_name='README', index=False)
    TS8.to_excel(W, sheet_name='Table_S8_Herlev', index=False); TS13.to_excel(W, sheet_name='Table_S13_APACC', index=False)
    DIS.to_excel(W, sheet_name='Pvalue_rule_comparison', index=False)
    rob.to_excel(W, sheet_name='Robustness_counts')
    SN1.to_excel(W, sheet_name='Methods_Herlev', index=False); SN2.to_excel(W, sheet_name='Methods_APACC', index=False)
    HD.to_excel(W, sheet_name='Direct_CalAfter_vs_Uncal', index=False)
    HT.to_excel(W, sheet_name='Herlev_all_columns', index=False); AT.to_excel(W, sheet_name='APACC_all_columns', index=False)
    pd.read_csv(f'{OUT}/engine_check_apacc.csv').to_excel(W, sheet_name='APACC_engine_check', index=False)
HT.to_csv(f'{OUT}/paired_comparisons_herlev.csv', index=False); AT.to_csv(f'{OUT}/paired_comparisons_apacc.csv', index=False)
print(rob)
for nm, F in [('Herlev', FH), ('APACC', FA)]:
    print(nm); print(F[F.metric.isin(['aurc', 'auroc', 'nll', 'brier', 'ece15', 'accuracy', 'sensitivity'])].pivot(index='comparison', columns='metric', values='robustness').to_string())
