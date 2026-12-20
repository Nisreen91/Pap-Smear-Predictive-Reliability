"""Supplementary Figure S3: Herlev Abnormal-class reliability diagram, predictions pooled over the 25 fold-by-seed
evaluations, 10 equal-mass bins.
Usage: python figures/figS3_herlev_abnormal_reliability.py OUT_DIR"""
import os, sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'analysis', 'common'))
import loaders as LD
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7.5,
                     'ytick.labelsize': 7.5, 'legend.fontsize': 7, 'axes.linewidth': 0.6, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.facecolor': 'white', 'pdf.fonttype': 42})
C = {'Swin-Tiny': '#0072B2', 'TinyViT-5M': '#E69F00', 'H2-Uncal': '#7F7F7F', 'H2-CalFirst': '#D55E00', 'H2-CalAfter': '#009E73'}
R, seeds, store, raw = LD.herlev_store()
fig, ax = plt.subplots(figsize=(3.4, 3.3))
ax.plot([0, 1], [0, 1], color='k', ls='--', lw=0.7)
for c in C:
    q = np.concatenate([d[c][3][:, 1] for d in store.values()]); yy = np.concatenate([d[c][2] for d in store.values()])
    g = np.array_split(np.argsort(q, kind='stable'), 10)
    ax.plot([q[x].mean() for x in g], [yy[x].mean() for x in g], 'o', ls=(0, (2, 2)) if c == 'H2-Uncal' else '-', ms=2.8, lw=1.0, color=C[c], label=c)
ax.set_xlabel('Mean predicted P(Abnormal)'); ax.set_ylabel('Observed Abnormal fraction')
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect('equal'); ax.grid(lw=0.4, color='#DDDDDD')
ax.legend(frameon=False, loc='upper left')
fig.tight_layout(); fig.savefig(f'{OUT}/figS3_herlev_abnormal_reliability.png', dpi=300); fig.savefig(f'{OUT}/figS3_herlev_abnormal_reliability.pdf')
print('saved')
