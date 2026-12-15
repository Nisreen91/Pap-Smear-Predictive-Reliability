"""A6 post-processing: CI-dual bootstrap p values, Holm, key-comparison tables, forest figure and Excel workbook.
Reads the CSVs written by a6_test_sensitivity.py; changes no estimate. Usage: python a6_postprocess.py OUTDIR
"""
import sys, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import rev_common as RC
H = RC.H
OUT = sys.argv[1]
S = json.load(open(f'{OUT}/A6_settings.json')); B = S['B']
HT = pd.read_csv(f'{OUT}/A6_herlev_methods.csv'); AT = pd.read_csv(f'{OUT}/A6_apacc_methods.csv')


def add_pct(T, methods):
    """Percentile-inversion p value, dual to the reported percentile 95% CI: p = 2 * min(#D*<0, #D*>=0)+1 over B+1."""
    for m in methods:
        cb = np.round(T[f'{m}_frac_below0'] * B)
        T[f'{m}_p_pct'] = np.minimum(1, 2 * (1 + np.minimum(cb, B - cb)) / (B + 1))
        T.loc[T.estimate == 0, f'{m}_p_pct'] = np.nan
        T[f'{m}_p_pct_holm_cmp'] = np.nan
        fam = T[T.in_holm_family]
        for _, g in fam.groupby('comparison'):
            T.loc[g.index, f'{m}_p_pct_holm_cmp'] = H.holm(g[f'{m}_p_pct'].fillna(1).values)
        T[f'{m}_ci_excl0'] = (T[f'{m}_lo'] > 0) | (T[f'{m}_hi'] < 0)
    return T


HT = add_pct(HT, ['IMG', 'CLU', 'SEED']); AT = add_pct(AT, ['SMEAR', 'CLU', 'IMGu'])
HT['NB5_ci_excl0'] = (HT.NB5_lo > 0) | (HT.NB5_hi < 0)
AT['SEEDt_ci_excl0'] = (AT.SEEDt_lo > 0) | (AT.SEEDt_hi < 0)

# concise key table: Holm-adjusted p (within comparison, original 10-metric family) per method
keyH = HT[HT.in_holm_family][['comparison', 'metric', 'estimate', 'NB5_lo', 'NB5_hi', 'NB5_p', 'NB5_holm_cmp',
                              'IMG_lo', 'IMG_hi', 'IMG_p_pct', 'IMG_p_pct_holm_cmp',
                              'CLU_lo', 'CLU_hi', 'CLU_p_pct', 'CLU_p_pct_holm_cmp', 'CLU_p', 'CLU_holm_cmp',
                              'NB25_p', 'NB25_holm_cmp']]
keyA = AT[AT.in_holm_family][['comparison', 'metric', 'estimate', 'ORIG1000_lo', 'ORIG1000_hi',
                              'SMEAR_lo', 'SMEAR_hi', 'SMEAR_p_pct', 'SMEAR_p_pct_holm_cmp',
                              'CLU_lo', 'CLU_hi', 'CLU_p_pct', 'CLU_p_pct_holm_cmp', 'CLU_p', 'CLU_holm_cmp',
                              'SEEDt_lo', 'SEEDt_hi', 'SEEDt_p', 'SEEDt_holm_cmp', 'IMGu_lo', 'IMGu_hi', 'IMGu_p_pct']]
sig = lambda T, c: int((T[c] < .05).sum())
FH, FA = HT[HT.in_holm_family], AT[AT.in_holm_family]
counts = pd.DataFrame([
    dict(dataset='Herlev', method='NB5 (original primary)', holm_sig_within_comparison=sig(FH, 'NB5_holm_cmp'), raw_sig=sig(FH, 'NB5_p')),
    dict(dataset='Herlev', method='NB25 (all 25 units; inappropriate, see README)', holm_sig_within_comparison=sig(FH, 'NB25_holm_cmp'), raw_sig=sig(FH, 'NB25_p')),
    dict(dataset='Herlev', method='IMG (image bootstrap, models fixed)', holm_sig_within_comparison=sig(FH, 'IMG_p_pct_holm_cmp'), raw_sig=sig(FH, 'IMG_p_pct')),
    dict(dataset='Herlev', method='CLU (seed x image cluster bootstrap)', holm_sig_within_comparison=sig(FH, 'CLU_p_pct_holm_cmp'), raw_sig=sig(FH, 'CLU_p_pct')),
    dict(dataset='APACC', method='SMEAR (smear bootstrap, models fixed)', holm_sig_within_comparison=sig(FA, 'SMEAR_p_pct_holm_cmp'), raw_sig=sig(FA, 'SMEAR_p_pct')),
    dict(dataset='APACC', method='CLU (seed x smear cluster bootstrap)', holm_sig_within_comparison=sig(FA, 'CLU_p_pct_holm_cmp'), raw_sig=sig(FA, 'CLU_p_pct')),
    dict(dataset='APACC', method='SEEDt (t over 5 seed means, images fixed)', holm_sig_within_comparison=sig(FA, 'SEEDt_holm_cmp'), raw_sig=sig(FA, 'SEEDt_p')),
    dict(dataset='APACC', method='IMGu (image bootstrap ignoring smears; anti-conservative)', holm_sig_within_comparison=np.nan, raw_sig=sig(FA, 'IMGu_p_pct')),
]).assign(n_tests=80)

# ---------------------------------------------------------------- figure: forest plot, key comparisons
comps = ['H2-CalAfter - Swin-Tiny', 'H2-CalAfter - TinyViT-5M', 'H2-CalFirst - Swin-Tiny', 'H2-CalFirst - TinyViT-5M', 'H2-CalAfter - H2-CalFirst']
mets = [('aurc', 'AURC (×10⁻³)', 1e3), ('auroc', 'AUROC (×10⁻³)', 1e3), ('nll', 'NLL (×10⁻³)', 1e3), ('ece15', 'ECE (×10⁻³)', 1e3)]
col = ['#257de0', '#f47230', '#00b894']; mk = ['o', 's', '^']
fig, axs = plt.subplots(2, 4, figsize=(15, 7.2), sharey=True)
for r, (T, meths, lab) in enumerate([(HT, [('NB5', 'Nadeau–Bengio t (original)'), ('IMG', 'Image bootstrap, models fixed'), ('CLU', 'Seed × image cluster bootstrap')], 'Herlev'),
                                     (AT, [('SMEAR', 'Smear bootstrap, models fixed'), ('CLU', 'Seed × smear cluster bootstrap'), ('SEEDt', 't over 5 seed means')], 'APACC')]):
    for c_, (m, ml, sc) in enumerate(mets):
        ax = axs[r, c_]
        for i, cp in enumerate(comps):
            row = T[(T.comparison == cp) & (T.metric == m)].iloc[0]
            for j, (mm, _) in enumerate(meths):
                yy = i + (j - 1) * 0.22
                ax.plot([row[f'{mm}_lo'] * sc, row[f'{mm}_hi'] * sc], [yy, yy], color=col[j], lw=2, solid_capstyle='round')
                ax.plot(row.estimate * sc, yy, mk[j], color=col[j], ms=6, mec='white', mew=1)
        ax.axvline(0, color='#666666', lw=0.8)
        ax.set_yticks(range(len(comps))); ax.set_yticklabels([c.replace(' - ', ' − ') for c in comps], fontsize=8, color='#191919')
        ax.invert_yaxis(); ax.grid(axis='x', color='#e6e6e6', lw=0.6); ax.set_axisbelow(True)
        for s in ['top', 'right']: ax.spines[s].set_visible(False)
        ax.tick_params(colors='#666666', labelsize=8)
        ax.set_title(f'{lab}: {ml}', fontsize=9.5, color='#191919')
    h = [plt.Line2D([], [], color=col[j], marker=mk[j], lw=2, label=t) for j, (_, t) in enumerate(meths)]
    axs[r, 3].legend(handles=h, fontsize=7.5, loc='center left', bbox_to_anchor=(1.03, 0.5), frameon=False, title=lab, title_fontsize=8)
fig.supxlabel('Paired difference (first minus second configuration), mean of 25 fold-by-seed units, with 95% interval', fontsize=9, color='#191919')
fig.tight_layout()
fig.savefig(f'{OUT}/figA6_methods_forest.png', dpi=300, bbox_inches='tight'); fig.savefig(f'{OUT}/figA6_methods_forest.pdf', bbox_inches='tight')

# ---------------------------------------------------------------- workbook
readme = pd.DataFrame({'item': [
    'purpose', 'statistic', 'pairing', 'NB5', 'NB25', 'IMG', 'CLU (Herlev)', 'SEED (Herlev)', 'SMEAR (APACC)', 'CLU (APACC)',
    'SEEDt (APACC)', 'IMGu (APACC)', 'bootstrap CI', 'bootstrap p (primary)', 'bootstrap p (secondary)', 'multiplicity', 'B and seeds',
    'validation', 'status'],
    'value': [
    'Sensitivity analysis of the statistical tests used for R1-C9, R2-M1, R2-M6 and the APACC comparisons; nothing replaces the original analysis',
    'Mean over the 25 fold-by-seed units of the per-unit paired metric difference (identical point estimate in every method)',
    'Every resample uses the same images/smears and the same seeds for both configurations of a comparison',
    'Original primary test: Nadeau-Bengio corrected resampled t on the 5 seed-averaged fold differences, ratio 0.25, df 4',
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
    'Exploratory sensitivity analysis; manuscript not modified']})
with pd.ExcelWriter(f'{OUT}/A6_statistical_test_sensitivity.xlsx') as W:
    readme.to_excel(W, sheet_name='README', index=False)
    counts.to_excel(W, sheet_name='Significance_counts', index=False)
    keyH.to_excel(W, sheet_name='Herlev_key', index=False); keyA.to_excel(W, sheet_name='APACC_key', index=False)
    HT.to_excel(W, sheet_name='Herlev_all_columns', index=False); AT.to_excel(W, sheet_name='APACC_all_columns', index=False)
    pd.read_csv(f'{OUT}/A6_apacc_engine_check.csv').to_excel(W, sheet_name='APACC_engine_check', index=False)
HT.to_csv(f'{OUT}/A6_herlev_methods.csv', index=False); AT.to_csv(f'{OUT}/A6_apacc_methods.csv', index=False)
print(counts.to_string(index=False))
# CI / centred-p disagreements
for nm, T, ms in [('Herlev', HT, ['IMG', 'CLU']), ('APACC', AT, ['SMEAR', 'CLU'])]:
    for m in ms:
        d = T[T.in_holm_family & (T[f'{m}_ci_excl0'] != (T[f'{m}_p'] < .05))]
        print(nm, m, 'CI vs centred-p disagreements:', len(d), d[['comparison', 'metric']].values.tolist()[:6])
