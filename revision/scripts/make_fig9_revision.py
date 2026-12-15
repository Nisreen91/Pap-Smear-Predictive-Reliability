"""Revision copy of the Figure 9 section of figures/make_result_figures.py (repository commit 2506d25), unchanged except:
intervals now come from the seed x smear paired cluster bootstrap with BCa intervals (a7_apacc_means_bca.py), the legend label
says so, and a BCa-unstable interval is drawn with an open diamond. The original script is not modified.
Usage: python make_fig9_revision.py HERLEV_RESULTS_DIR APACC_RESULTS_DIR OUT_DIR CI_FILE"""

import sys, os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
HD, AD, OUT, CIFILE = sys.argv[1:5]; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7.5,
                     'ytick.labelsize': 7.5, 'legend.fontsize': 7.5, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.facecolor': 'white', 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
C = {'Swin-Tiny': '#0072B2', 'TinyViT-5M': '#E69F00', 'H2-Uncal': '#7F7F7F', 'H2-CalFirst': '#D55E00', 'H2-CalAfter': '#009E73'}
ORDER = ['Swin-Tiny', 'TinyViT-5M', 'H2-Uncal', 'H2-CalFirst', 'H2-CalAfter']
SHOW = ['Swin-Tiny', 'TinyViT-5M', 'H2-CalFirst', 'H2-CalAfter']   # H2-Uncal has the same ranking as H2-CalAfter
SEEDS = [42, 123, 456, 789, 2026]
def save(fig, name):
    fig.savefig(f'{OUT}/{name}.png', dpi=600); fig.savefig(f'{OUT}/{name}.pdf'); plt.close(fig)
def panel(ax, s): ax.text(-0.13, 1.04, s, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom')

# ---------------- Figure 9: APACC (saved per-evaluation metrics and smear-level bootstrap intervals)
A = pd.read_csv(f'{AD}/apacc_per_unit_metrics.csv')
CI = pd.read_csv(CIFILE)   # revision: seed x smear paired cluster bootstrap, BCa (a7_apacc_means_bca.py)
R = pd.read_csv(f'{AD}/apacc_referral_per_unit.csv')
H = pd.read_excel(f'{HD}/herlev_revision_results.xlsx', 'Referral_devThresholds')
fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.65))
for ax, met, lab, pl in [(axs[0], 'aurc', 'AURC (lower is better)', 'a'), (axs[1], 'ece15', 'ECE, 15 equal-width bins', 'b')]:
    for i, c in enumerate(ORDER):
        v = A[A.config == c][met].values
        ax.scatter(np.full(len(v), i) + np.linspace(-0.18, 0.18, len(v)), v, s=4, color=C[c], alpha=0.55, lw=0)
        r = CI[(CI.config == c) & (CI.metric == met)].iloc[0]
        un = bool(r.bca_unstable)
        ax.errorbar(i + 0.32, r.estimate, yerr=[[r.estimate - r.ci_lo], [r.ci_hi - r.estimate]], fmt='D', ms=3, color='black', elinewidth=0.8, capsize=1.5,
                    mfc='white' if un else 'black', ls='none')
    ax.set_xticks(range(5)); ax.set_xticklabels(ORDER, rotation=35, ha='right'); ax.set_ylabel(lab); ax.set_ylim(0, None)
    ax.grid(axis='y', lw=0.4, color='#DDDDDD'); panel(ax, pl)
ax = axs[2]
for i, c in enumerate(ORDER):
    h = H[(H.config == c) & (H.target_cov == 0.9)].coverage.values * 100
    a = R[(R.config == c) & (R.target_cov == 0.9)].coverage.values * 100
    ax.scatter(np.full(len(h), i - 0.15), h, s=6, marker='o', facecolors='none', edgecolors=C[c], lw=0.6)
    ax.scatter(np.full(len(a), i + 0.15) + np.linspace(-0.1, 0.1, len(a)), a, s=5, marker='o', color=C[c], lw=0, alpha=0.8)
ax.axhline(90, ls='--', lw=0.7, color='#999999')
ax.set_xticks(range(5)); ax.set_xticklabels(ORDER, rotation=35, ha='right'); ax.set_ylabel('Realized coverage at 90% target (%)'); ax.set_ylim(0, 100)
ax.grid(axis='y', lw=0.4, color='#DDDDDD'); panel(ax, 'c')
fig.legend([Line2D([], [], marker='o', ls='', color='#555555', alpha=0.6, ms=3), Line2D([], [], marker='D', ls='', color='black', ms=3.5),
            Line2D([], [], marker='o', ls='', mfc='none', mec='black', ms=3.5), Line2D([], [], marker='o', ls='', color='black', ms=3.5)],
           ['APACC, individual evaluations (a, b)', 'Mean with cluster-bootstrap BCa 95% CI (a, b)', 'Herlev, per seed (c)', 'APACC, per evaluation (c)'],
           frameon=False, loc='upper center', ncol=4, fontsize=6.6, handletextpad=0.3, columnspacing=1.0)
fig.tight_layout(rect=(0, 0, 1, 0.92)); save(fig, 'fig9_apacc_external_validation')
print('saved', sorted(os.listdir(OUT)))
