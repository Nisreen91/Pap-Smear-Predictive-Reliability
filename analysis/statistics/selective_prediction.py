"""Excess AURC, paired AURC differences, effect sizes and seed-42 sensitivity (Supplementary Table S15 and Figure S1).
Excess AURC is the AURC minus the AURC of an optimal ranking with the same number of errors. Uses saved calibration/test logits
and the primary Herlev pipeline only; nothing is refitted on test data. BCa intervals for the paired differences are in
paired_comparisons_herlev.csv (paired_bootstrap.py and bca_inference.py).
Outputs: OUTDIR/selective_prediction.xlsx, OUTDIR/figS1_paired_aurc_differences.png/.pdf
Usage: python analysis/statistics/selective_prediction.py OUTDIR"""
import os, sys
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
import loaders as LD
H = LD.H
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)

R, seeds, store, raw = LD.herlev_store()
rows = []
for (s, k), cf in store.items():
    for c in LD.CONFIGS:
        _, _, yt, pt, _ = cf[c]
        a, o, e = LD.excess_aurc(yt, pt)
        m = H.core(yt, pt)
        rows.append(dict(seed=s, fold=k, config=c, n=len(yt), errors=m['errors'], error_rate=m['errors'] / len(yt),
                         aurc=a, oracle_aurc=o, excess_aurc=e, accuracy=m['accuracy'], macro_f1=m['macro_f1'],
                         auroc=m['auroc'], sensitivity=m['sensitivity'], specificity=m['specificity'],
                         ece15=m['ece15'], ece15_mass=m['ece15_mass'], nll=m['nll'], brier=m['brier'],
                         zero_err_cov=m['zero_err_cov'], pred=pt.argmax(1), conf=pt.max(1)))
U = pd.DataFrame(rows)
# consistency with the published per-unit metrics
pub = pd.read_csv(f'{LD.REPO}/results/herlev/per_fold_per_seed_metrics.csv')
mrg = U.merge(pub, on=['seed', 'fold', 'config'], suffixes=('', '_pub'))
for mtr in ['aurc', 'auroc', 'ece15', 'nll', 'brier', 'accuracy', 'sensitivity']:
    assert np.allclose(mrg[mtr], mrg[mtr + '_pub'], atol=1e-12, rtol=0), mtr

# ---- identity of H2-Uncal and H2-CalAfter (monotone transformation of a binary score)
idt = []
for (s, k), cf in store.items():
    pu, pa = cf['H2-Uncal'][3], cf['H2-CalAfter'][3]
    ou, oa = np.argsort(-pu[:, 1], kind='stable'), np.argsort(-pa[:, 1], kind='stable')
    cu, ca = pu.max(1), pa.max(1)
    idt.append(dict(seed=s, fold=k, labels_identical=bool((pu.argmax(1) == pa.argmax(1)).all()),
                    abnormal_score_rank_identical=bool((ou == oa).all()),
                    confidence_rank_identical=bool((np.argsort(-cu, kind='stable') == np.argsort(-ca, kind='stable')).all()),
                    auroc_equal=U[(U.seed == s) & (U.fold == k) & (U.config == 'H2-Uncal')].auroc.item() ==
                                U[(U.seed == s) & (U.fold == k) & (U.config == 'H2-CalAfter')].auroc.item(),
                    aurc_absdiff=abs(U[(U.seed == s) & (U.fold == k) & (U.config == 'H2-Uncal')].aurc.item() -
                                     U[(U.seed == s) & (U.fold == k) & (U.config == 'H2-CalAfter')].aurc.item()),
                    n_tied_conf_uncal=int(len(cu) - len(np.unique(cu))), n_tied_conf_calafter=int(len(ca) - len(np.unique(ca))),
                    T_after=cf['H2-CalAfter'][4]['T']))
IDT = pd.DataFrame(idt)

METRICS = ['accuracy', 'macro_f1', 'auroc', 'sensitivity', 'specificity', 'ece15', 'ece15_mass', 'nll', 'brier',
           'aurc', 'excess_aurc', 'oracle_aurc', 'errors', 'zero_err_cov']
ORIG_FAMILY = ['accuracy', 'macro_f1', 'auroc', 'sensitivity', 'ece15', 'ece15_mass', 'nll', 'brier', 'aurc', 'zero_err_cov']


def paired(Ud, seeds_used):
    """Paired ensemble-vs-member statistics on the given unit table (same tests as the original analysis)."""
    out, per_unit = [], []
    for e, b in LD.COMPS:
        A = Ud[Ud.config == e].set_index(['seed', 'fold']); B = Ud[Ud.config == b].set_index(['seed', 'fold'])
        for mtr in METRICS:
            d = (A[mtr] - B[mtr]).astype(float)
            d5 = d.groupby(level='fold').mean().values
            t5, p5 = H.corrected_t(d5); t25, p25 = H.corrected_t(d.values)
            mean5, lo5, hi5 = LD.corrected_ci(d5) if np.var(d5) > 0 else (d5.mean(), np.nan, np.nan)
            ds = d.groupby(level='seed').mean()
            row = dict(comparison=f'{e} - {b}', metric=mtr, seeds=str(seeds_used), n_units=len(d),
                       mean_diff=d.mean(), median_diff=d.median(), q25=d.quantile(.25), q75=d.quantile(.75),
                       min_diff=d.min(), max_diff=d.max(), units_lower=int((d < 0).sum()), units_higher=int((d > 0).sum()),
                       units_equal=int((d == 0).sum()), seeds_lower=int((ds < 0).sum()),
                       folds_lower_seedavg=int((d5 < 0).sum()),
                       ci95_lo_seedavg=lo5, ci95_hi_seedavg=hi5,
                       dz_seedavg=d5.mean() / d5.std(ddof=1) if d5.std(ddof=1) > 0 else np.nan,
                       p_corrected_seedavg=p5, p_corrected_25units=p25,
                       p_paired_t_uncorrected=stats.ttest_rel(A[mtr], B[mtr]).pvalue if np.var(d.values) > 0 else np.nan)
            if mtr in ('aurc', 'excess_aurc'):
                tot = d.sum(); srt = d.sort_values()
                row['top2_share_of_sum'] = float(srt.iloc[:2].sum() / tot) if tot != 0 else np.nan
                row['top2_units'] = ';'.join(f's{a}f{b + 1}' for a, b in srt.index[:2])
                for (s, k), v in d.items():
                    per_unit.append(dict(comparison=f'{e} - {b}', metric=mtr, seed=s, fold=k, diff=v))
            out.append(row)
    T = pd.DataFrame(out)
    # Holm families: (i) original family = 10 metrics within each comparison (seed-averaged primary test)
    T['holm_within_comparison_origfamily'] = np.nan
    for cmp_, g in T[T.metric.isin(ORIG_FAMILY)].groupby('comparison'):
        T.loc[g.index, 'holm_within_comparison_origfamily'] = H.holm(g.p_corrected_seedavg.fillna(1).values)
    # (ii) sensitivity family = the 6 ensemble-vs-member comparisons for one metric
    T['holm_across_6_ens_member_comparisons'] = np.nan
    em = T.comparison.isin([f'{e} - {b}' for e in LD.ENS for b in LD.MEM])
    for mtr, g in T[em].groupby('metric'):
        T.loc[g.index, 'holm_across_6_ens_member_comparisons'] = H.holm(g.p_corrected_seedavg.fillna(1).values)
    return T, pd.DataFrame(per_unit)


TT, PU = paired(U, seeds)
# the original seed-averaged p values must be reproduced exactly
orig = pd.read_excel(f'{LD.REPO}/results/herlev/herlev_revision_results.xlsx', sheet_name='Paired_tests')
chk = TT.merge(orig[['comparison', 'metric', 'corrected_p_seedavg', 'holm_p_seedavg']], on=['comparison', 'metric'])
assert np.allclose(chk.p_corrected_seedavg.fillna(-1), chk.corrected_p_seedavg.fillna(-1), rtol=0, atol=1e-12)
assert np.allclose(chk.holm_within_comparison_origfamily.fillna(-1), chk.holm_p_seedavg.fillna(-1), rtol=0, atol=1e-12)

# seed-42 exclusion sensitivity
seeds4 = [s for s in seeds if s != 42]
TT4, _ = paired(U[U.seed.isin(seeds4)], seeds4)

# summaries
summ = U.groupby('config')[['errors', 'error_rate', 'aurc', 'oracle_aurc', 'excess_aurc']].agg(['mean', 'std', 'median']).reindex(LD.CONFIGS)
summ4 = U[U.seed.isin(seeds4)].groupby('config')[METRICS].mean().reindex(LD.CONFIGS)
summ5 = U.groupby('config')[METRICS].mean().reindex(LD.CONFIGS)

# ---- figure: paired differences (AURC, excess AURC), ensemble minus member, one dot per fold-by-seed unit
cols = {42: '#000000', 123: '#E69F00', 456: '#56B4E9', 789: '#009E73', 2026: '#D55E00'}
em_comps = [f'{e} - {b}' for e in LD.ENS for b in LD.MEM]
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), sharey=False)
for ax, mtr, ttl in zip(axs, ['aurc', 'excess_aurc'], ['AURC', 'Excess AURC']):
    for i, c in enumerate(em_comps):
        d = PU[(PU.comparison == c) & (PU.metric == mtr)]
        jit = np.linspace(-0.25, 0.25, len(d))
        ax.scatter(i + jit, d['diff'] * 1000, s=12, c=[cols[s] for s in d.seed], zorder=3)
        ax.plot([i - 0.3, i + 0.3], [d['diff'].median() * 1000] * 2, color='k', lw=1.5)
        ax.plot([i - 0.3, i + 0.3], [d['diff'].mean() * 1000] * 2, color='k', lw=1, ls='--')
    ax.axhline(0, color='grey', lw=0.8)
    ax.set_xticks(range(len(em_comps))); ax.set_xticklabels([c.replace(' - ', '\n− ') for c in em_comps], fontsize=7)
    ax.set_ylabel(f'{ttl} difference (×10⁻³)'); ax.set_title(f'{ttl}: ensemble minus member', fontsize=10)
h = [plt.Line2D([], [], marker='o', ls='', color=v, label=f'seed {k}') for k, v in cols.items()]
h += [plt.Line2D([], [], color='k', lw=1.5, label='median'), plt.Line2D([], [], color='k', lw=1, ls='--', label='mean')]
axs[1].legend(handles=h, fontsize=7, loc='lower right')
fig.tight_layout(); fig.savefig(f'{OUT}/figS1_paired_aurc_differences.png', dpi=300); fig.savefig(f'{OUT}/figS1_paired_aurc_differences.pdf')

with pd.ExcelWriter(f'{OUT}/selective_prediction.xlsx') as W:
    pd.DataFrame({'item': ['source', 'excess_AURC', 'oracle_AURC', 'primary_test', 'CI', 'effect_size', 'Holm_families',
                           'seed42_sensitivity', 'status'],
                  'value': ['saved Herlev calibration/test logits; original pipeline (herlev_analysis.py) imported unchanged',
                            'AURC minus oracle AURC for the same unit (same discrete convention as the reported AURC)',
                            'AURC with all errors ranked last: (1/n) * sum_k max(0, k-(n-m))/k, k = 1..n, m = errors',
                            'Nadeau-Bengio corrected resampled t on the 5 seed-averaged fold differences (df = 4), as in the original analysis',
                            '95% CI from the same corrected t (df = 4)',
                            'dz = mean / SD of the 5 seed-averaged fold differences (descriptive; small n)',
                            '(i) original: 10 metrics within each comparison; (ii) sensitivity: 6 ensemble-vs-member comparisons per metric',
                            'all analyses repeated with seeds 123, 456, 789, 2026 (20 units)',
                            'exploratory analysis; see the article and its Supplementary Materials']}).to_excel(W, sheet_name='README', index=False)
    U.drop(columns=['pred', 'conf']).to_excel(W, sheet_name='PerUnit', index=False)
    summ.to_excel(W, sheet_name='Summary_excessAURC')
    TT.to_excel(W, sheet_name='Paired_5seeds', index=False)
    TT4.to_excel(W, sheet_name='Paired_without_seed42', index=False)
    summ5.to_excel(W, sheet_name='Means_5seeds'); summ4.to_excel(W, sheet_name='Means_without_seed42')
    PU.to_excel(W, sheet_name='PairedDiff_perUnit', index=False)
    IDT.to_excel(W, sheet_name='Uncal_vs_CalAfter_identity', index=False)
print('selective prediction done; identity all:', IDT[['labels_identical', 'abnormal_score_rank_identical', 'auroc_equal']].all().to_dict(), 'max |dAURC|', IDT.aurc_absdiff.max())
