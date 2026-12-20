"""Percentile-inversion bootstrap p values (dual to the percentile 95% interval) and their Holm adjustment, added to the
tables written by paired_bootstrap.py. Changes no estimate. These p values are diagnostics; the reported inference is the BCa
interval and BCa-inverted p value (bca_inference.py).
Usage: python analysis/statistics/bootstrap_pvalue_rules.py OUTDIR   (OUTDIR of paired_bootstrap.py)
"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
import loaders as LD
H = LD.H
OUT = sys.argv[1]
S = json.load(open(f'{OUT}/bootstrap_settings.json')); B = S['B']
HT = pd.read_csv(f'{OUT}/paired_comparisons_herlev.csv'); AT = pd.read_csv(f'{OUT}/paired_comparisons_apacc.csv')
HD = pd.read_csv(f'{OUT}/direct_comparison_herlev.csv')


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


HT = add_pct(HT, ['IMG', 'CLU', 'SEED']); AT = add_pct(AT, ['SMEAR', 'CLU', 'IMGu']); HD = add_pct(HD, ['IMG', 'CLU', 'SEED'])

for T in (HT, HD):
    T['NB5_ci_excl0'] = (T.NB5_lo > 0) | (T.NB5_hi < 0)
AT['SEEDt_ci_excl0'] = (AT.SEEDt_lo > 0) | (AT.SEEDt_hi < 0)
HT.to_csv(f'{OUT}/paired_comparisons_herlev.csv', index=False); AT.to_csv(f'{OUT}/paired_comparisons_apacc.csv', index=False)
HD.to_csv(f'{OUT}/direct_comparison_herlev.csv', index=False)
# percentile-interval vs centred-p disagreements (diagnostic)
for nm, T, ms in [('Herlev', HT, ['IMG', 'CLU']), ('APACC', AT, ['SMEAR', 'CLU'])]:
    for m in ms:
        d = T[T.in_holm_family & (T[f'{m}_ci_excl0'] != (T[f'{m}_p'] < .05))]
        print(nm, m, 'CI vs centred-p disagreements:', len(d), d[['comparison', 'metric']].values.tolist()[:6])
