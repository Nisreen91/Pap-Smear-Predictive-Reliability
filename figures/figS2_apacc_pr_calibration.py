"""Supplementary Figure S2: APACC precision-recall curves and Abnormal-class calibration, all five configurations.
Display only; the numbers with BCa intervals are in apacc_reference_bca.csv (analysis/apacc/reference_bca.py).
Usage: python figures/figS2_apacc_pr_calibration.py REFERENCE_BCA_DIR OUT_DIR"""
import os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.metrics import precision_recall_curve
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'analysis', 'common'))
import loaders as LD
IN, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7.5,
                     'ytick.labelsize': 7.5, 'legend.fontsize': 7, 'axes.linewidth': 0.6, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.facecolor': 'white', 'pdf.fonttype': 42})
C = {'Swin-Tiny': '#0072B2', 'TinyViT-5M': '#E69F00', 'H2-Uncal': '#7F7F7F', 'H2-CalFirst': '#D55E00', 'H2-CalAfter': '#009E73'}
ORDER = ['Swin-Tiny', 'TinyViT-5M', 'H2-Uncal', 'H2-CalFirst', 'H2-CalAfter']
LS = {c: '-' for c in ORDER}; LS['H2-Uncal'] = (0, (2, 2))
REF = pd.read_csv(f'{IN}/apacc_reference_bca.csv').set_index(['config', 'metric'])
R, seeds, store, raw = LD.herlev_store()
y, smear, units = LD.apacc_units(R, seeds)
pi = y.mean(); rg = np.linspace(0, 1, 201)
fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.1))
for c in ORDER:
    curves = []
    for u in units:
        pr, rc, _ = precision_recall_curve(y, u['P'][c][:, 1])
        pr, rc = pr[::-1], rc[::-1]                                   # ascending recall
        curves.append(pr[np.minimum(np.searchsorted(rc, rg, side='left'), len(rc) - 1)])
    ap = REF.loc[(c, 'pr_auc'), 'estimate']
    axs[0].plot(rg, np.mean(curves, 0), color=C[c], lw=1.1 if c != 'H2-Uncal' else 1.6, ls=LS[c],
                zorder=3 if c != 'H2-Uncal' else 2, label=f'{c} (AP {ap:.3f})')
    q = np.concatenate([u['P'][c][:, 1] for u in units]); yy = np.tile(y, len(units))
    g = np.array_split(np.argsort(q, kind='stable'), 10)
    axs[1].plot([q[x].mean() for x in g], [yy[x].mean() for x in g], 'o', ls=LS[c], ms=2.8, lw=1.0, color=C[c], label=c)
axs[0].axhline(pi, color='k', ls=':', lw=0.8)
axs[0].text(0.02, pi - 0.012, f'No-skill reference ({pi:.3f})', ha='left', va='top', fontsize=6.5)
axs[0].set_xlabel('Recall (sensitivity)'); axs[0].set_ylabel('Precision'); axs[0].set_xlim(0, 1); axs[0].set_ylim(0, 0.65)
axs[0].set_title('(a) Precision-recall', loc='left', fontweight='bold'); axs[0].legend(frameon=False, loc='upper right')
axs[1].plot([0, 1], [0, 1], color='k', ls='--', lw=0.7)
axs[1].set_xlabel('Mean predicted P(Abnormal)'); axs[1].set_ylabel('Observed Abnormal fraction')
axs[1].set_xlim(0, 0.8); axs[1].set_ylim(0, 0.8); axs[1].set_aspect('equal')
axs[1].set_title('(b) Abnormal-class calibration', loc='left', fontweight='bold'); axs[1].legend(frameon=False, loc='upper left')
for a in axs: a.grid(lw=0.4, color='#DDDDDD')
fig.tight_layout(); fig.savefig(f'{OUT}/figS2_apacc_pr_calibration.png', dpi=300); fig.savefig(f'{OUT}/figS2_apacc_pr_calibration.pdf')
print('saved')
