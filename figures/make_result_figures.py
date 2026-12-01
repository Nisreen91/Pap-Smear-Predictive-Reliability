"""Publication figures for the experimental results (Herlev five seeds, APACC).
Inputs are saved results only: per-fold metrics, per-image test probabilities, APACC per-evaluation metrics and bootstrap intervals.
Usage: python figures/make_result_figures.py HERLEV_RESULTS_DIR APACC_RESULTS_DIR OUT_DIR
(for example outputs/herlev outputs/apacc outputs/figures, or results/herlev results/apacc outputs/figures)"""
import sys, os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
HD, AD, OUT = sys.argv[1:4]; os.makedirs(OUT, exist_ok=True)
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

P = pd.read_csv(f'{HD}/per_fold_per_seed_metrics.csv')
D = pd.read_csv(f'{HD}/herlev_test_predictions_with_ids_5seeds.csv')
COL = {'Swin-Tiny': 'p_abnormal_swin_cal', 'TinyViT-5M': 'p_abnormal_tinyvit_cal', 'H2-Uncal': 'p_abnormal_H2_Uncal',
       'H2-CalFirst': 'p_abnormal_H2_CalFirst', 'H2-CalAfter': 'p_abnormal_H2_CalAfter'}
RAW = {'Swin-Tiny': 'p_abnormal_swin_raw', 'TinyViT-5M': 'p_abnormal_tinyvit_raw'}

# ---------------- Figure 5: AURC per fold, five seeds (saved per-fold values)
fig, ax = plt.subplots(figsize=(6.5, 2.7))
w = 0.18
for i, c in enumerate(SHOW):
    x0 = np.arange(5) + (i - 1.5) * w
    m = P[P.config == c].groupby('fold').aurc.mean().reindex(range(5))
    ax.bar(x0, m.values, w * 0.92, color=C[c], label=c, zorder=2)
    for k in range(5):
        v = P[(P.config == c) & (P.fold == k)].aurc.values
        ax.scatter(np.full(len(v), x0[k]) + np.linspace(-0.045, 0.045, len(v)), v, s=5, color='black', lw=0, zorder=3)
ax.set_xticks(range(5)); ax.set_xticklabels([f'Fold {k + 1}' for k in range(5)])
ax.set_ylabel('AURC (lower is better)'); ax.set_ylim(0, None); ax.grid(axis='y', lw=0.4, color='#DDDDDD', zorder=0)
h, l = ax.get_legend_handles_labels()
h.append(Line2D([], [], marker='o', ls='', color='black', ms=2.5)); l.append('Individual seeds')
ax.legend(h, l, ncol=5, frameon=False, loc='upper center', bbox_to_anchor=(0.5, 1.13), handletextpad=0.4, columnspacing=1.0)
fig.tight_layout(); save(fig, 'fig5_aurc_per_fold_5seeds')

# ---------------- Figure 6: risk-coverage curves (saved per-image probabilities)
def rc_curve(y, p, grid):
    conf = np.maximum(p, 1 - p); err = ((p >= 0.5).astype(int) != y).astype(float)
    o = np.argsort(-conf, kind='stable'); cr = np.cumsum(err[o]) / np.arange(1, len(y) + 1)
    k = np.clip(np.ceil(grid * len(y)).astype(int), 1, len(y)) - 1
    return cr[k]
grid = np.linspace(0.01, 1.0, 100)
curves = {}
for c in SHOW:
    per_seed = []
    for s in SEEDS:
        per_seed.append(np.mean([rc_curve(g.label_idx.values, g[COL[c]].values, grid) for _, g in D[D.train_seed == s].groupby('fold')], axis=0))
    curves[c] = np.array(per_seed)
fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.7))
for ax, (lo, hi), lab in zip(axs, [(0.0, 1.0), (0.5, 1.0)], ['a', 'b']):
    for c in SHOW:
        ps = curves[c]; m = ps.mean(0); sel = (grid >= lo)
        ax.plot(grid[sel], m[sel] * 100, color=C[c], lw=1.2, label=c)
        ax.fill_between(grid[sel], ps.min(0)[sel] * 100, ps.max(0)[sel] * 100, color=C[c], alpha=0.18, lw=0)
    ax.set_xlabel('Coverage (fraction retained)'); ax.set_ylabel('Selective risk (%)'); ax.set_xlim(lo, hi)
    ax.grid(lw=0.4, color='#DDDDDD'); panel(ax, lab)
axs[1].set_ylim(0, None)
axs[0].legend(frameon=False, loc='upper left')
fig.tight_layout(); save(fig, 'fig6_risk_coverage_5seeds')

# ---------------- Figure 7: confusion matrices, five-seed mean ± SD (saved FN/FP counts)
NN, NA = 242, 675
fig, axs = plt.subplots(1, 4, figsize=(6.5, 1.95))
for ax, c in zip(axs, SHOW):
    per = P[P.config == c].groupby('seed')[['FN', 'FP']].sum()
    fn, fp = per.FN.values, per.FP.values
    M = np.array([[NN - fp.mean(), fp.mean()], [fn.mean(), NA - fn.mean()]]); S = np.array([[fp.std(ddof=1)] * 2, [fn.std(ddof=1)] * 2])
    frac = M / M.sum(1, keepdims=True)
    ax.imshow(frac, cmap='Blues', vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{M[i, j]:.1f}\n± {S[i, j]:.1f}', ha='center', va='center', fontsize=7,
                    color='white' if frac[i, j] > 0.6 else 'black')
    ax.set_xticks([0, 1]); ax.set_xticklabels(['Normal', 'Abnormal']); ax.set_yticks([0, 1]); ax.set_yticklabels(['Normal', 'Abnormal'] if c == SHOW[0] else ['', ''])
    ax.set_title(c, color=C[c], fontweight='bold'); ax.set_xlabel('Predicted')
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0)
axs[0].set_ylabel('True')
fig.tight_layout(w_pad=0.6); save(fig, 'fig7_confusion_5seeds')

# ---------------- Figure 8: reliability diagrams (10 equal-mass bins per evaluation; mean over 25 evaluations)
def rel(y, p, nb=10):
    conf = np.maximum(p, 1 - p); cor = ((p >= 0.5).astype(int) == y).astype(float)
    g = [x for x in np.array_split(np.argsort(conf, kind='stable'), nb) if len(x)]
    return np.array([conf[x].mean() for x in g]), np.array([cor[x].mean() for x in g])
panels = [('Swin-Tiny', RAW['Swin-Tiny'], 'Swin-Tiny, uncalibrated'), ('TinyViT-5M', RAW['TinyViT-5M'], 'TinyViT-5M, uncalibrated'),
          ('H2-Uncal', COL['H2-Uncal'], 'H2-Uncal'),
          ('Swin-Tiny', COL['Swin-Tiny'], 'Swin-Tiny, calibrated'), ('TinyViT-5M', COL['TinyViT-5M'], 'TinyViT-5M, calibrated'),
          ('H2-CalFirst', COL['H2-CalFirst'], 'H2-CalFirst'), ('H2-CalAfter', COL['H2-CalAfter'], 'H2-CalAfter')]
fig, axs = plt.subplots(2, 4, figsize=(6.5, 3.6), sharex=True, sharey=True)
axs = axs.ravel(); axs[3].axis('off')
slots = [0, 1, 2, 4, 5, 6, 7]
for slot, (c, col, title) in zip(slots, panels):
    ax = axs[slot]; mc, ma = [], []
    for _, g in D.groupby(['train_seed', 'fold']):
        a, b = rel(g.label_idx.values, g[col].values); mc.append(a); ma.append(b)
    mc, ma = np.array(mc), np.array(ma)
    ax.plot([0.5, 1], [0.5, 1], ls='--', lw=0.7, color='#999999')
    ax.errorbar(mc.mean(0), ma.mean(0), yerr=ma.std(0, ddof=1), fmt='o-', ms=2.5, lw=0.9, elinewidth=0.6, capsize=1.2, color=C[c])
    ax.set_title(title, fontsize=7.5); ax.set_xlim(0.5, 1.0); ax.set_ylim(0.5, 1.02); ax.grid(lw=0.4, color='#EEEEEE')
for i in (0, 4): axs[i].set_ylabel('Accuracy')
for i in (4, 5, 6, 7): axs[i].set_xlabel('Mean confidence')
axs[3].text(0.02, 0.5, 'Points above the diagonal:\nunderconfident\nPoints below the diagonal:\noverconfident\n\nError bars: SD across\n25 fold-by-seed evaluations', fontsize=7, va='center', transform=axs[3].transAxes)
fig.tight_layout(); save(fig, 'fig8_reliability_5seeds')

# ---------------- Figure 9: APACC (saved per-evaluation metrics and smear-level bootstrap intervals)
A = pd.read_csv(f'{AD}/apacc_per_unit_metrics.csv')
CI = pd.read_csv(f'{AD}/apacc_bootstrap_ci.csv')
R = pd.read_csv(f'{AD}/apacc_referral_per_unit.csv')
H = pd.read_excel(f'{HD}/herlev_revision_results.xlsx', 'Referral_devThresholds')
fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.65))
for ax, met, lab, pl in [(axs[0], 'aurc', 'AURC (lower is better)', 'a'), (axs[1], 'ece15', 'ECE, 15 equal-width bins', 'b')]:
    for i, c in enumerate(ORDER):
        v = A[A.config == c][met].values
        ax.scatter(np.full(len(v), i) + np.linspace(-0.18, 0.18, len(v)), v, s=4, color=C[c], alpha=0.55, lw=0)
        r = CI[(CI.config == c) & (CI.metric == met)].iloc[0]
        ax.errorbar(i + 0.32, r.estimate, yerr=[[r.estimate - r.ci_lo], [r.ci_hi - r.estimate]], fmt='D', ms=3, color='black', elinewidth=0.8, capsize=1.5)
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
           ['APACC, individual evaluations (a, b)', 'Mean with smear-level bootstrap 95% CI (a, b)', 'Herlev, per seed (c)', 'APACC, per evaluation (c)'],
           frameon=False, loc='upper center', ncol=4, fontsize=6.6, handletextpad=0.3, columnspacing=1.0)
fig.tight_layout(rect=(0, 0, 1, 0.92)); save(fig, 'fig9_apacc_external_validation')
print('saved', sorted(os.listdir(OUT)))
