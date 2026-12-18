"""External validation on the APACC test split with the 50 frozen Herlev checkpoints.

Nothing is fitted on APACC. For every (fold, seed) unit, the member temperatures, the temperature after averaging,
and the referral thresholds are taken from that unit's Herlev calibration subset exactly as in
herlev_revision_analysis.py (build_configs), and then applied unchanged to the APACC logits.
Each of the 25 units evaluates the same 6,402 APACC images. Point estimates are means (and SDs) over the
25 units (training variability). Sampling uncertainty is a smear-level (patient-level) bootstrap: the 20 test
smears are resampled with replacement, and every unit is re-evaluated on the same resample.

Usage: python analysis/external_validation_apacc.py --seed42_dir data/herlev_logits/seed42 \
         --multiseed_dir data/herlev_logits/additional_seeds --logits_dir data/apacc_logits --out outputs/apacc [--B 1000]
"""
import argparse, glob, json, os, re, sys, time
from multiprocessing import Pool
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)   # shares the calibration and threshold code with herlev_revision_analysis.py
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import rankdata
import herlev_revision_analysis as H

CONFIGS = H.CONFIGS
BOOT_SEED = 20261129   # replicate b uses numpy.random.default_rng(BOOT_SEED + b)
TARGETS = [0.5, 0.6, 0.7, 0.8, 0.9]
COMPS = [(e, b) for e in ('H2-Uncal', 'H2-CalFirst', 'H2-CalAfter') for b in ('Swin-Tiny', 'TinyViT-5M')] + \
        [('H2-CalAfter', 'H2-CalFirst'), ('H2-Uncal', 'H2-CalFirst')]
norm = lambda p: p / p.sum(1, keepdims=True)


def apply_configs(cf, za, zb):
    """Apply the Herlev-fitted calibration of one unit (cf from H.build_configs) to external logits."""
    Ta, Tb, Te = cf['Swin-Tiny'][4]['T'], cf['TinyViT-5M'][4]['T'], cf['H2-CalAfter'][4]['T']
    pa_raw, pb_raw = H.sm(za), H.sm(zb)
    pa, pb = H.sm(za, Ta), H.sm(zb, Tb)
    unc = norm((pa_raw + pb_raw) / 2)
    return {'Swin-Tiny': pa, 'TinyViT-5M': pb, 'H2-Uncal': unc, 'H2-CalFirst': norm((pa + pb) / 2),
            'H2-CalAfter': H.sm(np.log(np.clip(unc, 1e-12, 1)), Te)}, dict(T_swin=Ta, T_tiny=Tb, T_after=Te)


def thresholds(cf, c):
    """Referral thresholds from the Herlev calibration subset (same rule as the Herlev analysis)."""
    cc = cf[c][1].max(1)
    return {t: float(np.quantile(cc, 1 - t)) for t in TARGETS}


def aurc_fast(y, p):
    """Tie-aware standard AURC, identical to H.aurc_standard (checked in main), O(n log n)."""
    conf, err = p.max(1), (p.argmax(1) != y).astype(float)
    o = np.argsort(-conf, kind='stable'); c, e = conf[o], err[o]; n = len(y)
    last = np.r_[np.nonzero(c[1:] != c[:-1])[0], n - 1]          # end of each tie group
    cnt = last + 1; ce = np.cumsum(e)[last]
    cov = cnt / n; risk = ce / cnt
    return float(np.sum(np.diff(np.r_[0.0, cov]) * risk))


def auc_fast(y, s):
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def lean(y, p, thr):
    pred = p.argmax(1); conf = p.max(1)
    tp = ((y == 1) & (pred == 1)).sum(); tn = ((y == 0) & (pred == 0)).sum()
    out = dict(accuracy=(pred == y).mean(), sensitivity=tp / max(1, (y == 1).sum()), specificity=tn / max(1, (y == 0).sum()),
               auroc=auc_fast(y, p[:, 1]), ece15=H.ece(y, p, 15), ece15_mass=H.ece(y, p, 15, 'mass'),
               nll=float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()),
               brier=float(((p - np.eye(2)[y]) ** 2).sum(1).mean()), aurc=aurc_fast(y, p))
    for t in (0.7, 0.9):
        ret = conf >= thr[t]; k = int(t * 100)
        out[f'cov{k}'] = ret.mean(); out[f'FNret{k}'] = int((ret & (y == 1) & (pred == 0)).sum())
        out[f'risk{k}'] = float((ret & (pred != y)).sum() / max(1, ret.sum()))
        out[f'abnret{k}'] = float((ret & (y == 1)).sum() / max(1, (y == 1).sum()))
        out[f'FNrate{k}'] = float((ret & (y == 1) & (pred == 0)).sum() / max(1, (ret & (pred == 0)).sum()))
    return out


_G = {}
def _init(units, y, groups, seedbase):
    _G.update(units=units, y=y, groups=groups, seedbase=seedbase)

def _boot(b):
    rng = np.random.default_rng(_G['seedbase'] + b)
    g = _G['groups']; pick = rng.integers(0, len(g), len(g))
    idx = np.concatenate([g[i] for i in pick]); y = _G['y'][idx]
    rows = []
    for u in _G['units']:
        for c in CONFIGS:
            rows.append(dict(seed=u['seed'], fold=u['fold'], config=c, **lean(y, u['P'][c][idx], u['thr'][c])))
    d = pd.DataFrame(rows).groupby('config').mean(numeric_only=True).drop(columns=['seed', 'fold'])
    return b, d, pick


def main(a):
    os.makedirs(a.out, exist_ok=True); fig_dir = f'{a.out}/figures'; os.makedirs(fig_dir, exist_ok=True)
    R, seeds = H.load_runs(a.seed42_dir, a.multiseed_dir)
    files = sorted(glob.glob(f'{a.logits_dir}/*__apacc_logits.json'))
    A = {}
    for f in files:
        m = re.match(r'(.+)__fold(\d)__seed(\d+)__apacc_logits\.json', os.path.basename(f))
        A[(m[1], int(m[2]), int(m[3]))] = json.load(open(f))
    assert len(A) == 50, f'{len(A)} APACC logit files found; 50 expected'
    ref = A[('swin_tiny_patch4_window7_224', 0, 42)]
    y = np.array(ref['y_true']); rel = ref['relpath']; smear = np.array(ref['smear_id'])
    for v in A.values(): assert v['relpath'] == rel and v['y_true'] == ref['y_true']
    print(f'APACC: {len(y)} images, {int(y.sum())} Abnormal, {len(set(smear))} smears; seeds {seeds}')

    units, rows, refer, temps, curves = [], [], [], [], {c: [] for c in CONFIGS}
    grid = np.linspace(0.01, 1.0, 100)
    for s in seeds:
        for k in range(5):
            cf, _ = H.build_configs(R, s, k)
            za = np.array(A[('swin_tiny_patch4_window7_224', k, s)]['y_logit'])
            zb = np.array(A[('tiny_vit_5m_224', k, s)]['y_logit'])
            P, T = apply_configs(cf, za, zb); temps.append(dict(seed=s, fold=k, **T))
            thr = {c: thresholds(cf, c) for c in CONFIGS}
            units.append(dict(seed=s, fold=k, P=P, thr=thr))
            for c in CONFIGS:
                p = P[c]; r = dict(seed=s, fold=k, config=c, **H.core(y, p)); rows.append(r)
                assert abs(aurc_fast(y, p) - r['aurc']) < 1e-12        # fast AURC equals the reference definition
                curves[c].append(H.rc_curve(y, p, grid))
                conf, pred = p.max(1), p.argmax(1)
                for t in TARGETS:
                    ret = conf >= thr[c][t]
                    refer.append(dict(seed=s, fold=k, config=c, target_cov=t, threshold=thr[c][t], n=len(y),
                                      coverage=ret.mean(), retained=int(ret.sum()), retained_errors=int((ret & (pred != y)).sum()),
                                      retained_FN=int((ret & (y == 1) & (pred == 0)).sum()), retained_FP=int((ret & (y == 0) & (pred == 1)).sum()),
                                      retained_pred_normal=int((ret & (pred == 0)).sum()),
                                      abnormal_retained_frac=float((ret & (y == 1)).sum() / (y == 1).sum()),
                                      normal_retained_frac=float((ret & (y == 0)).sum() / (y == 0).sum())))
    df = pd.DataFrame(rows); RF = pd.DataFrame(refer); TP = pd.DataFrame(temps)
    RF['retained_risk'] = RF.retained_errors / RF.retained.clip(lower=1)
    # FOR is undefined (NaN) when no predicted-Normal image is retained; pandas means skip NaN, so such
    # evaluations are excluded from averages (v1.1 correction; v1.0 reported 0 for these cases).
    RF['FN_rate_among_retained_pred_normal'] = RF.retained_FN / RF.retained_pred_normal.where(RF.retained_pred_normal > 0)
    metrics = ['accuracy', 'macro_f1', 'auroc', 'sensitivity', 'specificity', 'FN', 'FP', 'ece15', 'ece10', 'ece20', 'ece15_mass',
               'nll', 'brier', 'aurc', 'aurc_original', 'zero_err_cov']
    g = df.groupby('config', sort=False)[metrics]
    summary = pd.concat({'mean': g.mean(), 'sd_units': g.std(ddof=1)}, axis=1).reindex(CONFIGS)

    # unit-level and seed-level direction counts for ensemble-minus-member differences
    dirs = []
    for e, b in COMPS:
        Ae = df[df.config == e].set_index(['seed', 'fold']); Bb = df[df.config == b].set_index(['seed', 'fold'])
        for mtr in ['aurc', 'ece15', 'ece15_mass', 'nll', 'brier', 'auroc', 'sensitivity', 'specificity']:
            d = Ae[mtr] - Bb[mtr]; ds = d.groupby(level='seed').mean()
            dirs.append(dict(comparison=f'{e} - {b}', metric=mtr, mean_diff=d.mean(), units_lower=int((d < 0).sum()),
                             units_higher=int((d > 0).sum()), seeds_lower=int((ds < 0).sum()), n_units=len(d)))
    DIR = pd.DataFrame(dirs)

    # smear-level bootstrap of the 25-unit means
    groups = [np.nonzero(smear == sm_)[0] for sm_ in sorted(set(smear))]
    t0 = time.time()
    smear_names = sorted(set(smear))
    with Pool(processes=max(1, os.cpu_count() or 1), initializer=_init, initargs=(units, y, groups, BOOT_SEED)) as pool:
        res = pool.map(_boot, range(a.B))
    boots = {b: d for b, d, _ in res}; picks = {b: p for b, _, p in res}
    print(f'bootstrap B={a.B}: {time.time() - t0:.0f} s')
    point = pd.DataFrame([dict(seed=u['seed'], fold=u['fold'], config=c, **lean(y, u['P'][c], u['thr'][c]))
                          for u in units for c in CONFIGS]).groupby('config').mean(numeric_only=True).drop(columns=['seed', 'fold'])
    cols = list(point.columns)
    bs = np.stack([boots[b].reindex(CONFIGS)[cols].values for b in range(a.B)])      # B x configs x metrics
    lo, hi = np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0)
    CI = []
    for i, c in enumerate(CONFIGS):
        for j, mtr in enumerate(cols):
            CI.append(dict(config=c, metric=mtr, estimate=point.loc[c, mtr], ci_lo=lo[i, j], ci_hi=hi[i, j]))
    CI = pd.DataFrame(CI)
    ci_of = {c: i for i, c in enumerate(CONFIGS)}; DCI = []
    for e, b in COMPS:
        d = bs[:, ci_of[e], :] - bs[:, ci_of[b], :]; d0 = point.loc[e, cols].values - point.loc[b, cols].values
        for j, mtr in enumerate(cols):
            DCI.append(dict(comparison=f'{e} - {b}', metric=mtr, diff=d0[j], ci_lo=np.percentile(d[:, j], 2.5),
                            ci_hi=np.percentile(d[:, j], 97.5), boot_frac_below_0=float((d[:, j] < 0).mean())))
    DCI = pd.DataFrame(DCI)
    # full bootstrap provenance: resampled smears and the 25-unit means of every replicate
    pd.DataFrame([dict(replicate=b, rng=f'numpy.random.default_rng({BOOT_SEED}+{b})',
                       smears=';'.join(smear_names[i] for i in picks[b])) for b in range(a.B)]).to_csv(f'{a.out}/apacc_bootstrap_resamples.csv', index=False)
    pd.concat([boots[b].reindex(CONFIGS)[cols].assign(replicate=b) for b in range(a.B)]).reset_index().rename(columns={'index': 'config'}) \
        .to_csv(f'{a.out}/apacc_bootstrap_replicates.csv', index=False)
    json.dump(dict(B=a.B, boot_seed=BOOT_SEED, rng='numpy.random.default_rng(boot_seed + replicate)', unit='smear (20 smears, resampled with replacement)',
                   statistic='mean over 25 fold-by-seed units', interval='percentile 2.5 and 97.5', n_images=int(len(y)), n_abnormal=int(y.sum()),
                   smears=smear_names, numpy=np.__version__, pandas=pd.__version__),
              open(f'{a.out}/apacc_bootstrap_settings.json', 'w'), indent=1)

    # figures: risk-coverage (mean over units, band = range of seed means) and reliability (pooled over units, 10 equal-mass bins)
    colors = {'Swin-Tiny': '#1f77b4', 'TinyViT-5M': '#2ca02c', 'H2-Uncal': '#7f7f7f', 'H2-CalFirst': '#d62728', 'H2-CalAfter': '#9467bd'}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    for c in ['Swin-Tiny', 'TinyViT-5M', 'H2-CalFirst', 'H2-CalAfter']:
        cur = np.array(curves[c]).reshape(len(seeds), 5, -1).mean(1)
        ax.plot(grid, cur.mean(0), color=colors[c], label=c); ax.fill_between(grid, cur.min(0), cur.max(0), color=colors[c], alpha=0.15)
    ax.set_xlabel('Coverage (fraction retained)'); ax.set_ylabel('Selective risk'); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax.set_title('(a) Risk-coverage on APACC (band: range of seed means)', fontsize=10)
    ax = axes[1]; ax.plot([0.5, 1], [0.5, 1], 'k--', lw=0.8)
    for c in ['Swin-Tiny', 'TinyViT-5M', 'H2-Uncal', 'H2-CalFirst', 'H2-CalAfter']:
        pc = np.concatenate([u['P'][c] for u in units]); yy = np.tile(y, len(units))
        conf, cor = pc.max(1), (pc.argmax(1) == yy).astype(float)
        gg = np.array_split(np.argsort(conf, kind='stable'), 10)
        ax.plot([conf[x].mean() for x in gg], [cor[x].mean() for x in gg], 'o-', ms=3, color=colors[c], label=c)
    ax.set_xlabel('Mean confidence'); ax.set_ylabel('Accuracy'); ax.set_xlim(0.5, 1.01); ax.set_ylim(0.3, 1.01); ax.legend(fontsize=8)
    ax.set_title('(b) Reliability on APACC (pooled over 25 units; 10 equal-mass bins)', fontsize=10)
    fig.tight_layout(); fig.savefig(f'{fig_dir}/fig_apacc_external_validation.png', dpi=300); plt.close(fig)

    xl = f'{a.out}/apacc_external_validation_results.xlsx'
    with pd.ExcelWriter(xl) as W:
        pd.DataFrame({'item': ['data', 'models', 'calibration', 'thresholds', 'uncertainty', 'fitted_on_APACC'],
                      'value': [f'APACC official test split: {len(y)} images ({int(y.sum())} Unhealthy), {len(groups)} smears',
                                '50 frozen Herlev checkpoints (2 models x 5 folds x 5 seeds); 25 fold-by-seed units',
                                'member temperatures and the temperature after averaging from each unit\'s Herlev calibration subset',
                                'coverage-target thresholds from each unit\'s Herlev calibration subset, applied unchanged',
                                f'smear-level bootstrap of the 25-unit mean, B={a.B}, percentile 95% intervals', 'nothing']}).to_excel(W, sheet_name='README', index=False)
        pd.DataFrame({'item': ['n_images', 'n_abnormal', 'n_normal', 'n_smears', 'B', 'n_units'],
                      'value': [len(y), int(y.sum()), int((y == 0).sum()), len(groups), a.B, len(units)]}).to_excel(W, sheet_name='Counts', index=False)
        pd.DataFrame({'item': ['boot_seed'], 'value': [BOOT_SEED]}).to_excel(W, sheet_name='Bootstrap_seed', index=False)
        summary.to_excel(W, sheet_name='Summary_mean_SD'); df.to_excel(W, sheet_name='PerUnit', index=False)
        CI.to_excel(W, sheet_name='Bootstrap_CI', index=False); DCI.to_excel(W, sheet_name='Bootstrap_diff_CI', index=False)
        DIR.to_excel(W, sheet_name='Direction_counts', index=False)
        RF.to_excel(W, sheet_name='Referral_perUnit', index=False)
        RF.groupby(['config', 'target_cov']).agg(['mean', 'min', 'max'])[['coverage', 'retained_errors', 'retained_FN', 'retained_FP',
            'retained_risk', 'FN_rate_among_retained_pred_normal', 'abnormal_retained_frac', 'normal_retained_frac']].to_excel(W, sheet_name='Referral_summary')
        TP.to_excel(W, sheet_name='Temperatures_from_Herlev', index=False)
    df.to_csv(f'{a.out}/apacc_per_unit_metrics.csv', index=False); CI.to_csv(f'{a.out}/apacc_bootstrap_ci.csv', index=False)
    DCI.to_csv(f'{a.out}/apacc_bootstrap_diff_ci.csv', index=False); DIR.to_csv(f'{a.out}/apacc_direction_counts.csv', index=False)
    RF.to_csv(f'{a.out}/apacc_referral_per_unit.csv', index=False)
    print('Saved', xl)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=1000)
    ap.add_argument('--seed42_dir', required=True); ap.add_argument('--multiseed_dir', required=True)
    ap.add_argument('--logits_dir', required=True); ap.add_argument('--out', required=True)
    main(ap.parse_args())
