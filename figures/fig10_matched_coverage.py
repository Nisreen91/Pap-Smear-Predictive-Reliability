"""Figure 10: matched-coverage curves for Herlev and APACC.
Usage: python figures/fig10_matched_coverage.py MATCHED_COVERAGE_DIR OUT_DIR   (input: output of analysis/apacc/matched_coverage.py)"""
import os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
IN, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7.5,
                     'ytick.labelsize': 7.5, 'legend.fontsize': 7.5, 'axes.linewidth': 0.6, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.facecolor': 'white', 'pdf.fonttype': 42})
C = {'Swin-Tiny': '#0072B2', 'TinyViT-5M': '#E69F00', 'H2-Uncal': '#7F7F7F', 'H2-CalFirst': '#D55E00', 'H2-CalAfter': '#009E73'}
ORDER = ['Swin-Tiny', 'TinyViT-5M', 'H2-Uncal', 'H2-CalFirst', 'H2-CalAfter']
T = pd.read_csv(f'{IN}/matched_coverage_curves.csv'); OP = pd.read_csv(f'{IN}/matched_coverage_operating_points.csv')
fig, axs = plt.subplots(2, 2, figsize=(6.6, 5.4))
panels = [('Herlev', 'abnormal_retained_as_normal', 'a'), ('APACC', 'abnormal_retained_as_normal', 'b'),
          ('Herlev', 'normal_retained_as_abnormal', 'c'), ('APACC', 'normal_retained_as_abnormal', 'd')]
YL = {'abnormal_retained_as_normal': 'Abnormal images retained as Normal (%)', 'normal_retained_as_abnormal': 'Normal images retained as Abnormal (%)'}
for ax, (ds, m, pl) in zip(axs.ravel(), panels):
    for c in ORDER:
        x = T[(T.dataset == ds) & (T.config == c) & (T.metric == 'coverage')].sort_values('target_coverage').estimate.values * 100
        d = T[(T.dataset == ds) & (T.config == c) & (T.metric == m)].sort_values('target_coverage')
        y, lo, hi = d.estimate.values * 100, d.ci_lo.values * 100, d.ci_hi.values * 100
        un = d.bca_unstable.values.astype(bool); lo = np.where(un, np.nan, lo); hi = np.where(un, np.nan, hi)   # no band where BCa unstable
        if c != 'H2-Uncal':
            ax.fill_between(x, lo, hi, color=C[c], alpha=0.13, lw=0)
        ax.plot(x, y, color=C[c], lw=1.1 if c != 'H2-Uncal' else 1.6, ls='-' if c != 'H2-Uncal' else (0, (2, 2)), zorder=3 if c != 'H2-Uncal' else 2)
        for t, mk in [(0.7, '^'), (0.9, 'o')]:
            o = OP[(OP.dataset == ds) & (OP.config == c) & (OP.target == t)].iloc[0]
            ax.plot(o.coverage * 100, o[m] * 100, mk, color=C[c], ms=4.5, mec='white', mew=0.6, zorder=5)
    ax.set_xlim(0, 100); ax.set_ylim(0, None); ax.set_xlabel('Realized coverage (%)'); ax.set_ylabel(YL[m])
    ax.grid(lw=0.4, color='#DDDDDD'); ax.set_title(f'({pl}) {ds}', loc='left', fontsize=8.5, fontweight='bold')
h = [Line2D([], [], color=C[c], lw=1.4, ls='-' if c != 'H2-Uncal' else (0, (2, 2)), label=c) for c in ORDER]
h += [Line2D([], [], marker='^', ls='', color='#555555', ms=4.5, label='Herlev threshold, 70% target'),
      Line2D([], [], marker='o', ls='', color='#555555', ms=4.5, label='Herlev threshold, 90% target')]
fig.legend(handles=h[:5], loc='upper center', ncol=5, frameon=False, fontsize=7, handlelength=2.2, columnspacing=1.2, bbox_to_anchor=(0.5, 1.0))
fig.legend(handles=h[5:], loc='upper center', ncol=2, frameon=False, fontsize=7, columnspacing=1.6, bbox_to_anchor=(0.5, 0.965))
fig.tight_layout(rect=(0, 0, 1, 0.91))
fig.savefig(f'{OUT}/fig10_matched_coverage_curves.png', dpi=600); fig.savefig(f'{OUT}/fig10_matched_coverage_curves.pdf')
print('saved')
