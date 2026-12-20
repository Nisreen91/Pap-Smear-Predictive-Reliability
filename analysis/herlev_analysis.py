# -*- coding: utf-8 -*-
"""
Herlev analysis (post hoc, no training)
=======================================
Reads saved calibration-subset and test logits for every (model, fold, seed) and produces
all Herlev tables, statistical tests and diagnostic figures. Works with 1 seed (seed 42 only) or with
all 5 seeds. Runs on CPU in about a minute; works locally or in Colab.

Aggregation strategies (all use the same two members and the same splits):
  H2-Uncal     : average the uncalibrated member probabilities (no temperature scaling)
  H2-CalFirst  : temperature-scale each member on the calibration subset, then average
  H2-CalAfter  : average uncalibrated member probabilities, then fit ONE temperature on the
                 log of the averaged calibration-subset probabilities, applied to test
Single models: Swin-Tiny and TinyViT-5M, each temperature-scaled on its calibration subset.

Every temperature and every referral threshold is fit on the calibration subset only.
Test partitions are used only for evaluation.
The paired tests written here (Nadeau-Bengio corrected resampled t, sheet Paired_tests) are the analysis of the original
submission and are kept as a sensitivity analysis; the reported paired inference is in analysis/statistics (Tables S8 and S13).
The output workbook keeps its v1.0 name, herlev_revision_results.xlsx, because the article cites it.

Usage:  python analysis/herlev_analysis.py --seed42_dir data/herlev_logits/seed42 \
            --multiseed_dir data/herlev_logits/additional_seeds --out outputs/herlev
"""
import argparse, glob, json, os, re
import numpy as np, pandas as pd
import torch
from scipy import stats
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODELS = {'swin_tiny_patch4_window7_224': 'Swin-Tiny', 'tiny_vit_5m_224': 'TinyViT-5M'}
CONFIGS = ['Swin-Tiny', 'TinyViT-5M', 'H2-Uncal', 'H2-CalFirst', 'H2-CalAfter']
N_FOLDS, T_BOUNDS = 5, (0.25, 5.0)
COVERAGE_TARGETS = [0.5, 0.6, 0.7, 0.8, 0.9]
F32 = np.float32

# ----------------------------------------------------------------------------- loading
def load_runs(seed42_dir, multiseed_dir):
    runs = {}
    for m in MODELS:
        for k in range(N_FOLDS):
            for part in ('calib', 'test'):
                p = f'{seed42_dir}/{m}__fold{k}__{part}_logits.json'
                if os.path.exists(p): runs[(42, m, k, part)] = json.load(open(p))
    if multiseed_dir:
        for p in glob.glob(f'{multiseed_dir}/*__seed*__*_logits.json'):
            mm = re.match(r'(.+)__fold(\d)__seed(\d+)__(calib|test)_logits\.json', os.path.basename(p))
            if mm: runs[(int(mm[3]), mm[1], int(mm[2]), mm[4])] = json.load(open(p))
    seeds = sorted({s for s, m, k, part in runs
                    if all((s, mm, kk, pp) in runs for mm in MODELS for kk in range(N_FOLDS) for pp in ('calib', 'test'))})
    return runs, seeds

# ----------------------------------------------------------------------------- calibration
def fit_T(z, y):
    """Identical to the original pipeline: torch float32 NLL, bounded Brent search."""
    zt = torch.tensor(np.asarray(z), dtype=torch.float32); yt = torch.tensor(np.asarray(y), dtype=torch.long)
    f = lambda T: torch.nn.functional.nll_loss(torch.log_softmax(zt / T, dim=1), yt).item()
    return float(minimize_scalar(f, bounds=T_BOUNDS, method='bounded').x)

def sm(z, T=1.0):
    """Identical to the original pipeline: numpy division, then torch float32 softmax."""
    return torch.softmax(torch.tensor(np.asarray(z) / T, dtype=torch.float32), dim=1).numpy().astype(np.float64)

def build_configs(R, s, k):
    """Return {config: (y_cal, p_cal, y_test, p_test, info)} for one seed and fold."""
    mem = {}
    for m, name in MODELS.items():
        zc, yc = np.array(R[(s, m, k, 'calib')]['y_logit']), np.array(R[(s, m, k, 'calib')]['y_true'])
        zt, yt = np.array(R[(s, m, k, 'test')]['y_logit']), np.array(R[(s, m, k, 'test')]['y_true'])
        T = fit_T(zc, yc)
        mem[name] = dict(zc=zc, yc=yc, zt=zt, yt=yt, T=T, pc_raw=sm(zc), pt_raw=sm(zt), pc=sm(zc, T), pt=sm(zt, T))
    a, b = mem['Swin-Tiny'], mem['TinyViT-5M']
    assert np.array_equal(a['yc'], b['yc']) and np.array_equal(a['yt'], b['yt']), 'members not aligned'
    yc, yt = a['yc'], a['yt']
    norm = lambda p: p / p.sum(1, keepdims=True)
    out = {
        'Swin-Tiny':  (yc, a['pc'], yt, a['pt'], {'T': a['T']}),
        'TinyViT-5M': (yc, b['pc'], yt, b['pt'], {'T': b['T']}),
        'H2-Uncal':   (yc, norm((a['pc_raw'] + b['pc_raw']) / 2), yt, norm((a['pt_raw'] + b['pt_raw']) / 2), {}),
        'H2-CalFirst': (yc, norm((a['pc'] + b['pc']) / 2), yt, norm((a['pt'] + b['pt']) / 2), {}),
    }
    lc = np.log(np.clip(out['H2-Uncal'][1], 1e-12, 1)); lt = np.log(np.clip(out['H2-Uncal'][3], 1e-12, 1))
    Te = fit_T(lc, yc)
    out['H2-CalAfter'] = (yc, sm(lc, Te), yt, sm(lt, Te), {'T': Te})
    raw = {'Swin-Tiny': a['pt_raw'], 'TinyViT-5M': b['pt_raw']}
    return out, raw

# ----------------------------------------------------------------------------- metrics
def ece(y, p, nb=15, scheme='width'):
    conf, cor, N = p.max(1), (p.argmax(1) == y).astype(float), len(y)
    if scheme == 'mass':
        groups = [g for g in np.array_split(np.argsort(conf, kind='stable'), nb) if len(g)]
    else:
        e = np.linspace(0, 1, nb + 1); groups = [np.where((conf > e[i]) & (conf <= e[i + 1]))[0] for i in range(nb)]
    return float(sum(len(g) / N * abs(cor[g].mean() - conf[g].mean()) for g in groups if len(g)))

def aurc_standard(y, p):
    """Standard empirical AURC with tie-aware thresholds: integrates selective risk over coverage
    in [0, 1], placing thresholds only at distinct confidence values (tied scores enter together)."""
    conf, err = p.max(1), (p.argmax(1) != y).astype(float)
    u = np.unique(conf)[::-1]; n = len(y)
    cov = np.array([(conf >= t).sum() for t in u]) / n
    risk = np.array([err[conf >= t].mean() for t in u])
    return float(np.sum(np.diff(np.concatenate([[0.0], cov])) * risk))

def aurc_original(y, p, npts=100):  # normalized AURC on a 100-point grid (sensitivity analysis)
    conf, cor = p.max(1), (p.argmax(1) == y).astype(int)
    sc, n = cor[np.argsort(-conf)], len(y); cov = np.linspace(1 / n, 1, npts)
    r = np.array([1 - sc[:max(1, int(round(c * n)))].mean() for c in cov])
    return float(np.sum((r[:-1] + r[1:]) / 2 * np.diff(cov)) / (cov[-1] - cov[0]))

def zero_error_coverage(y, p):
    """Largest fraction retained by a confidence threshold with no retained error (tie-aware)."""
    conf, err = p.max(1), p.argmax(1) != y
    return 1.0 if not err.any() else float((conf > conf[err].max()).mean())

def rc_curve(y, p, grid):
    conf, err = p.max(1), (p.argmax(1) != y).astype(float)
    o = np.argsort(-conf, kind='stable'); cr = np.cumsum(err[o]) / np.arange(1, len(y) + 1)
    k = np.clip(np.ceil(grid * len(y)).astype(int), 1, len(y)) - 1
    return cr[k]

def core(y, p):
    pred = p.argmax(1); tp = ((y == 1) & (pred == 1)).sum(); tn = ((y == 0) & (pred == 0)).sum()
    fp = ((y == 0) & (pred == 1)).sum(); fn = ((y == 1) & (pred == 0)).sum()
    from sklearn.metrics import f1_score, roc_auc_score
    return dict(accuracy=(pred == y).mean(), macro_f1=f1_score(y, pred, average='macro'),
                auroc=roc_auc_score(y, p[:, 1]), sensitivity=tp / (tp + fn), specificity=tn / (tn + fp),
                FN=int(fn), FP=int(fp), errors=int(fn + fp),
                ece15=ece(y, p, 15), ece10=ece(y, p, 10), ece20=ece(y, p, 20), ece15_mass=ece(y, p, 15, 'mass'),
                nll=float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()),
                brier=float(((p - np.eye(2)[y]) ** 2).sum(1).mean()),
                aurc=aurc_standard(y, p), aurc_original=aurc_original(y, p),
                zero_err_cov=zero_error_coverage(y, p), n_tied_conf=int(len(p) - len(np.unique(p.max(1)))))

def wilson(x, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    ph = x / n; d = 1 + z * z / n; c = (ph + z * z / (2 * n)) / d; h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))

def corrected_t(d, k=N_FOLDS, test_train_ratio=0.25):
    """Nadeau-Bengio / Bouckaert-Frank corrected resampled t-test for r x k-fold CV differences."""
    d = np.asarray(d, float); n = len(d)
    if n < 2 or np.var(d, ddof=1) == 0: return np.nan, np.nan
    t = d.mean() / np.sqrt((1 / n + test_train_ratio) * np.var(d, ddof=1))
    return float(t), float(2 * stats.t.sf(abs(t), n - 1))

def holm(pvals):
    p = np.asarray(pvals, float); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (len(p) - r) * p[i])); adj[i] = run
    return adj

# ----------------------------------------------------------------------------- main
def main(a):
    os.makedirs(a.out, exist_ok=True); fig_dir = f'{a.out}/figures'; os.makedirs(fig_dir, exist_ok=True)
    R, seeds = load_runs(a.seed42_dir, a.multiseed_dir)
    print('Complete seeds found:', seeds)
    rows, temps, refer, disagree, confstats, curves, store, rawstore = [], [], [], [], [], {}, {}, {}
    grid = np.linspace(0.01, 1.0, 100)
    for s in seeds:
        for k in range(N_FOLDS):
            cf, raw = build_configs(R, s, k); store[(s, k)] = cf; rawstore[(s, k)] = raw
            for c in CONFIGS:
                yc, pc, yt, pt, info = cf[c]
                r = dict(seed=s, fold=k, config=c, **core(yt, pt)); r['T'] = info.get('T', np.nan); rows.append(r)
                curves.setdefault((s, c), []).append(rc_curve(yt, pt, grid))
                # dev-selected coverage-target thresholds -> unchanged on test
                cc = pc.max(1)
                for tgt in COVERAGE_TARGETS:
                    thr = np.quantile(cc, 1 - tgt)
                    ct, pred = pt.max(1), pt.argmax(1); ret = ct >= thr
                    refer.append(dict(seed=s, fold=k, config=c, target_cov=tgt, threshold=thr, n=len(yt),
                                      retained=int(ret.sum()), retained_errors=int((ret & (pred != yt)).sum()),
                                      retained_FN=int((ret & (yt == 1) & (pred == 0)).sum()),
                                      retained_FP=int((ret & (yt == 0) & (pred == 1)).sum()),
                                      retained_pred_normal=int((ret & (pred == 0)).sum()),
                                      retained_pred_abnormal=int((ret & (pred == 1)).sum()),
                                      abnormal_total=int((yt == 1).sum()), abnormal_retained=int((ret & (yt == 1)).sum()),
                                      normal_total=int((yt == 0).sum()), normal_retained=int((ret & (yt == 0)).sum()),
                                      referred_errors=int((~ret & (pred != yt)).sum())))
                # confidence of correct vs incorrect
                ok = pt.argmax(1) == yt
                confstats.append(dict(seed=s, fold=k, config=c, mean_conf_correct=pt.max(1)[ok].mean(),
                                      mean_conf_incorrect=pt.max(1)[~ok].mean() if (~ok).any() else np.nan,
                                      n_incorrect=int((~ok).sum())))
            for name in ('Swin-Tiny', 'TinyViT-5M'):
                temps.append(dict(seed=s, fold=k, model=name, T=cf[name][4]['T']))
            temps.append(dict(seed=s, fold=k, model='H2-CalAfter (ensemble)', T=cf['H2-CalAfter'][4]['T']))
            # member disagreement
            yt = cf['Swin-Tiny'][2]; pa, pb = cf['Swin-Tiny'][3].argmax(1), cf['TinyViT-5M'][3].argmax(1)
            dis = pa != pb
            for c in ('H2-Uncal', 'H2-CalFirst', 'H2-CalAfter'):
                pe = cf[c][3]
                disagree.append(dict(seed=s, fold=k, config=c, n=len(yt), n_disagree=int(dis.sum()),
                                     both_wrong=int(((pa != yt) & (pb != yt)).sum()),
                                     ens_errors_agree=int(((pe.argmax(1) != yt) & ~dis).sum()),
                                     ens_errors_disagree=int(((pe.argmax(1) != yt) & dis).sum()),
                                     ens_correct_disagree=int(((pe.argmax(1) == yt) & dis).sum()),
                                     mean_conf_agree=pe.max(1)[~dis].mean(),
                                     mean_conf_disagree=pe.max(1)[dis].mean() if dis.any() else np.nan))

    df = pd.DataFrame(rows); T = pd.DataFrame(temps); RF = pd.DataFrame(refer)
    DG = pd.DataFrame(disagree); CS = pd.DataFrame(confstats)
    metrics = ['accuracy', 'macro_f1', 'auroc', 'sensitivity', 'specificity', 'FN', 'FP', 'ece15', 'ece10', 'ece20',
               'ece15_mass', 'nll', 'brier', 'aurc', 'aurc_original', 'zero_err_cov']

    # summary: mean and SD across all fold x seed units, plus SD of seed means
    def summarize(d):
        g = d.groupby('config', sort=False)[metrics]
        mean, sd = g.mean(), g.std(ddof=1)
        seedmean = d.groupby(['config', 'seed'], sort=False)[metrics].mean()
        sd_seed = seedmean.groupby(level=0, sort=False).std(ddof=1)
        out = pd.concat({'mean': mean, 'sd_fold_units': sd, 'sd_across_seed_means': sd_seed}, axis=1)
        return out.reindex(CONFIGS)
    summary = summarize(df)

    # within-fold paired differences and tests: each ensemble vs each single model
    comps = [(e, b) for e in ('H2-Uncal', 'H2-CalFirst', 'H2-CalAfter') for b in ('Swin-Tiny', 'TinyViT-5M')] + \
            [('H2-CalAfter', 'H2-CalFirst'), ('H2-Uncal', 'H2-CalFirst')]
    test_rows, diff_rows = [], []
    for e, b in comps:
        A = df[df.config == e].set_index(['seed', 'fold']); B = df[df.config == b].set_index(['seed', 'fold'])
        for m in ['accuracy', 'macro_f1', 'auroc', 'sensitivity', 'ece15', 'ece15_mass', 'nll', 'brier', 'aurc', 'zero_err_cov']:
            d = (A[m] - B[m]).values
            t_c, p_c = corrected_t(d)
            p_t = stats.ttest_rel(A[m], B[m]).pvalue if np.var(d) > 0 else np.nan
            # conservative primary test: average over training seeds within each fold (folds share test
            # partitions across seeds, so seed replicates are not independent resamples), n = 5 folds
            d5 = (A[m] - B[m]).groupby(level='fold').mean().values
            t5, p5 = corrected_t(d5)
            test_rows.append(dict(comparison=f'{e} - {b}', metric=m, n_units=len(d), mean_diff=d.mean(), sd_diff=d.std(ddof=1),
                                  n_units_ens_lower=int((d < 0).sum()), n_units_ens_higher=int((d > 0).sum()),
                                  paired_t_p_uncorrected=p_t, corrected_t=t_c, corrected_p=p_c,
                                  n_folds_seedavg_ens_lower=int((d5 < 0).sum()), corrected_t_seedavg=t5, corrected_p_seedavg=p5))
        for (s, k), v in (A['aurc'] - B['aurc']).items():
            diff_rows.append(dict(comparison=f'{e} - {b}', seed=s, fold=k, aurc_diff=v,
                                  ece15_diff=A.loc[(s, k), 'ece15'] - B.loc[(s, k), 'ece15'],
                                  nll_diff=A.loc[(s, k), 'nll'] - B.loc[(s, k), 'nll'],
                                  FN_diff=A.loc[(s, k), 'FN'] - B.loc[(s, k), 'FN']))
    TT = pd.DataFrame(test_rows)
    TT['holm_p_within_comparison'] = TT.groupby('comparison')['corrected_p'].transform(lambda x: holm(x.fillna(1).values))
    TT['holm_p_seedavg'] = TT.groupby('comparison')['corrected_p_seedavg'].transform(lambda x: holm(x.fillna(1).values))
    DIFF = pd.DataFrame(diff_rows)

    # non-test model selection: calibration-subset NLL after temperature scaling
    sel = []
    for s in seeds:
        for k in range(N_FOLDS):
            for name in ('Swin-Tiny', 'TinyViT-5M'):
                yc, pc = store[(s, k)][name][0], store[(s, k)][name][1]
                sel.append(dict(seed=s, fold=k, model=name, calib_nll=-np.log(np.clip(pc[np.arange(len(yc)), yc], 1e-12, 1)).mean(),
                                calib_acc=(pc.argmax(1) == yc).mean()))
    SEL = pd.DataFrame(sel)

    # referral summary: counts summed over folds (fold-specific thresholds), per seed, then averaged
    agg = RF.groupby(['config', 'target_cov', 'seed']).sum(numeric_only=True).reset_index()
    def ci_cols(r):
        out = {}
        for nm, x, n in [('coverage', r.retained, r.n), ('retained_risk', r.retained_errors, r.retained),
                         ('FN_rate_among_retained_pred_normal', r.retained_FN, r.retained_pred_normal),
                         ('FP_rate_among_retained_pred_abnormal', r.retained_FP, r.retained_pred_abnormal),
                         ('abnormal_retained_frac', r.abnormal_retained, r.abnormal_total),
                         ('normal_retained_frac', r.normal_retained, r.normal_total)]:
            lo, hi = wilson(x, n); out[nm] = x / n if n else np.nan; out[nm + '_lo95'] = lo; out[nm + '_hi95'] = hi
        if r.retained_errors == 0: out['rule_of_three_upper_risk'] = 3 / r.retained if r.retained else np.nan
        return pd.Series(out)
    REF = pd.concat([agg, agg.apply(ci_cols, axis=1)], axis=1)

    # zero-error coverage per fold
    ZC = df.pivot_table(index=['seed', 'fold'], columns='config', values='zero_err_cov')[CONFIGS]

    # ---------------------------------------------------------------- figures
    colors = {'Swin-Tiny': '#1f77b4', 'TinyViT-5M': '#2ca02c', 'H2-Uncal': '#7f7f7f', 'H2-CalFirst': '#d62728', 'H2-CalAfter': '#9467bd'}
    # Fig A: per-fold (and per-seed) AURC
    fig, ax = plt.subplots(figsize=(7.5, 4))
    piv = df.groupby(['config', 'fold'])['aurc'].agg(['mean', 'std']).reset_index()
    w = 0.16
    for i, c in enumerate(CONFIGS):
        d = piv[piv.config == c]
        ax.bar(d.fold + (i - 2) * w, d['mean'], w, label=c, color=colors[c], alpha=0.85 if len(seeds) > 1 else 1)
        if len(seeds) > 1:
            pts = df[df.config == c]
            ax.scatter(pts.fold + (i - 2) * w, pts.aurc, s=6, color='k', zorder=3, label='individual seeds' if i == 0 else None)
    ax.set_xlabel('Cross-validation fold'); ax.set_ylabel('AURC (lower is better)'); ax.set_xticks(range(5))
    ax.set_title(f'AURC per fold ({len(seeds)} training seed{"s" if len(seeds) > 1 else ""}' + ('; bars: mean, dots: individual seeds)' if len(seeds) > 1 else ')'))
    ax.legend(fontsize=7, ncol=3); fig.tight_layout(); fig.savefig(f'{fig_dir}/fig_aurc_per_fold.png', dpi=300); plt.close(fig)

    # Fig B: risk-coverage, fold-level curves averaged (with seed band if >1 seed)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for c in ['Swin-Tiny', 'TinyViT-5M', 'H2-CalFirst', 'H2-CalAfter']:
        per_seed = np.array([np.mean(curves[(s, c)], axis=0) for s in seeds])
        m = per_seed.mean(0); ax.plot(grid, m, color=colors[c], label=c)
        if len(seeds) > 1: ax.fill_between(grid, per_seed.min(0), per_seed.max(0), color=colors[c], alpha=0.15)
    ax.set_xlabel('Coverage (fraction retained)'); ax.set_ylabel('Selective risk (error rate among retained)')
    ax.set_title('Risk-coverage, averaged over folds' + (' (band: range across seeds)' if len(seeds) > 1 else ''))
    ax.legend(fontsize=8); ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(f'{fig_dir}/fig_risk_coverage_foldavg.png', dpi=300); plt.close(fig)

    # Fig C: reliability diagrams per fold (seed 42 if present, else first seed), 10 equal-mass bins
    s0 = 42 if 42 in seeds else seeds[0]
    show = ['Swin-Tiny', 'TinyViT-5M', 'H2-CalFirst', 'H2-CalAfter']
    fig, axes = plt.subplots(len(show), N_FOLDS, figsize=(13, 2.7 * len(show)), sharex=True, sharey=True)
    for i, c in enumerate(show):
        for k in range(N_FOLDS):
            ax = axes[i, k]; _, _, yt, pt, _ = store[(s0, k)][c]
            conf, cor = pt.max(1), (pt.argmax(1) == yt).astype(float)
            g = [x for x in np.array_split(np.argsort(conf, kind='stable'), 10) if len(x)]
            mc = [conf[x].mean() for x in g]; ma = [cor[x].mean() for x in g]
            ax.plot([0.5, 1], [0.5, 1], 'k--', lw=0.7); ax.plot(mc, ma, 'o-', ms=3, color=colors[c])
            ax.set_xlim(0.5, 1.01); ax.set_ylim(0.5, 1.01)
            if i == 0: ax.set_title(f'Fold {k}', fontsize=9)
            if k == 0: ax.set_ylabel(f'{c}\naccuracy', fontsize=8)
            if i == len(show) - 1: ax.set_xlabel('mean confidence', fontsize=8)
    fig.suptitle(f'Reliability diagrams on held-out test folds (seed {s0}; 10 equal-mass bins; points above the diagonal = underconfident)', fontsize=10)
    fig.tight_layout(); fig.savefig(f'{fig_dir}/fig_reliability_per_fold_seed{s0}.png', dpi=300); plt.close(fig)

    # Fig C2: reliability of RAW (uncalibrated) member outputs + signed gap table (C156)
    gap_rows = []
    fig, axes = plt.subplots(2, N_FOLDS, figsize=(13, 5.4), sharex=True, sharey=True)
    for i, name in enumerate(('Swin-Tiny', 'TinyViT-5M')):
        for k in range(N_FOLDS):
            ax = axes[i, k]
            for s in seeds:
                for kind in ('raw', 'cal'):
                    yt = store[(s, k)][name][2]
                    pt = rawstore[(s, k)][name] if kind == 'raw' else store[(s, k)][name][3]
                    conf, cor = pt.max(1), (pt.argmax(1) == yt).astype(float)
                    g = [x for x in np.array_split(np.argsort(conf, kind='stable'), 10) if len(x)]
                    mc = np.array([conf[x].mean() for x in g]); ma = np.array([cor[x].mean() for x in g])
                    gap_rows.append(dict(seed=s, fold=k, model=name, outputs=kind, overall_gap_acc_minus_conf=cor.mean() - conf.mean(),
                                         bins_underconfident=int((ma > mc).sum()), bins_overconfident=int((ma < mc).sum()), n_bins=len(g),
                                         lowest_bin_gap=ma[0] - mc[0], highest_bin_gap=ma[-1] - mc[-1]))
                    if kind == 'raw' and s == s0:
                        ax.plot([0.5, 1], [0.5, 1], 'k--', lw=0.7); ax.plot(mc, ma, 'o-', ms=3, color=colors[name])
            ax.set_xlim(0.5, 1.01); ax.set_ylim(0.5, 1.01)
            if i == 0: ax.set_title(f'Fold {k}', fontsize=9)
            if k == 0: ax.set_ylabel(f'{name} (raw)\naccuracy', fontsize=8)
            if i == 1: ax.set_xlabel('mean confidence', fontsize=8)
    fig.suptitle(f'Reliability of uncalibrated outputs (seed {s0}; 10 equal-mass bins; above diagonal = underconfident)', fontsize=10)
    fig.tight_layout(); fig.savefig(f'{fig_dir}/fig_reliability_raw_members_seed{s0}.png', dpi=300); plt.close(fig)
    GAP = pd.DataFrame(gap_rows)

    # Fig D: ECE binning sensitivity
    fig, ax = plt.subplots(figsize=(7, 3.8))
    sch = ['ece10', 'ece15', 'ece20', 'ece15_mass']; lab = ['10 equal-width', '15 equal-width', '20 equal-width', '15 equal-mass']
    for i, c in enumerate(CONFIGS):
        ax.bar(np.arange(4) + (i - 2) * w, summary.loc[c, 'mean'][sch].values, w, label=c, color=colors[c])
    ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=8); ax.set_ylabel('ECE (mean over folds)')
    ax.legend(fontsize=7, ncol=3); ax.set_title('ECE under alternative binning schemes'); fig.tight_layout()
    fig.savefig(f'{fig_dir}/fig_ece_binning_sensitivity.png', dpi=300); plt.close(fig)

    # ---------------------------------------------------------------- export
    xl = f'{a.out}/herlev_revision_results.xlsx'
    with pd.ExcelWriter(xl) as W:
        pd.DataFrame({'item': ['seeds_included', 'n_fold_units_per_config', 'primary_AURC', 'ECE_bins', 'tests',
                               'selection_note'],
                      'value': [str(seeds), len(seeds) * N_FOLDS,
                                'standard empirical AURC, tie-aware thresholds, integrated over coverage [0,1]',
                                '15 equal-width bins on (0,1], empty bins skipped; sensitivity: 10/20 width, 15 mass',
                                'two-sided; corrected resampled t-test (Nadeau-Bengio, test/train ratio 0.25); Holm within each comparison; alpha 0.05; exploratory',
                                'no comparison was documented as pre-specified; all tests are exploratory']}).to_excel(W, sheet_name='README', index=False)
        summary.to_excel(W, sheet_name='Summary_mean_SD'); df.to_excel(W, sheet_name='PerFold_PerSeed', index=False)
        TT.to_excel(W, sheet_name='Paired_tests', index=False); DIFF.to_excel(W, sheet_name='WithinFold_differences', index=False)
        T.to_excel(W, sheet_name='Temperatures', index=False)
        T.groupby('model')['T'].agg(['mean', 'std', 'min', 'max']).to_excel(W, sheet_name='Temperature_summary')
        ZC.to_excel(W, sheet_name='ZeroErrorCoverage_perFold')
        REF.to_excel(W, sheet_name='Referral_devThresholds', index=False); RF.to_excel(W, sheet_name='Referral_perFold', index=False)
        DG.to_excel(W, sheet_name='Disagreement', index=False); CS.to_excel(W, sheet_name='Conf_correct_incorrect', index=False)
        SEL.to_excel(W, sheet_name='Selection_calibSubset', index=False)
        GAP.to_excel(W, sheet_name='Reliability_signed_gaps', index=False)
        SEL.groupby('model')[['calib_nll', 'calib_acc']].mean().to_excel(W, sheet_name='Selection_summary')
    df.to_csv(f'{a.out}/per_fold_per_seed_metrics.csv', index=False)
    print('Saved', xl)
    return dict(df=df, summary=summary, TT=TT, T=T, REF=REF, ZC=ZC, DG=DG, CS=CS, SEL=SEL, DIFF=DIFF, seeds=seeds)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed42_dir', required=True); ap.add_argument('--multiseed_dir', default=None)
    ap.add_argument('--out', required=True)
    main(ap.parse_args())
