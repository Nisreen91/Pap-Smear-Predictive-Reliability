"""Shared data loaders and helper metrics for the analyses in analysis/statistics, analysis/herlev, analysis/apacc and figures/.

Imports the primary pipelines (analysis/herlev_analysis.py and analysis/apacc_external_validation.py), so every analysis uses
exactly the same temperatures, probabilities, thresholds and metric definitions as the primary results in results/herlev and
results/apacc. Nothing here retrains a model or refits anything on test data unless a function says so explicitly.

Paths: the repository root is located from this file. HERLEV_REPO and APACC_LOGITS override the repository root and the folder of
unpacked APACC logits (default: data/apacc_logits, written by analysis/unpack_apacc_logits.py).
"""
import glob, json, os, re, sys
import numpy as np, pandas as pd

REPO = os.environ.get('HERLEV_REPO', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
APACC_LOGITS = os.environ.get('APACC_LOGITS', os.path.join(REPO, 'data', 'apacc_logits'))
sys.path.insert(0, f'{REPO}/analysis')
import herlev_analysis as H                # noqa: E402  (primary Herlev pipeline)
import apacc_external_validation as E      # noqa: E402  (primary APACC pipeline)

CONFIGS = H.CONFIGS
ENS = ['H2-Uncal', 'H2-CalFirst', 'H2-CalAfter']
MEM = ['Swin-Tiny', 'TinyViT-5M']
COMPS = [(e, b) for e in ENS for b in MEM] + [('H2-CalAfter', 'H2-CalFirst'), ('H2-Uncal', 'H2-CalFirst')]
TARGETS = [0.5, 0.6, 0.7, 0.8, 0.9]


def herlev_store(seeds=None):
    """{(seed, fold): {config: (y_cal, p_cal, y_test, p_test, info)}}, plus raw member test probabilities."""
    R, all_seeds = H.load_runs(f'{REPO}/data/herlev_logits/seed42', f'{REPO}/data/herlev_logits/additional_seeds')
    seeds = all_seeds if seeds is None else seeds
    store, raw = {}, {}
    for s in seeds:
        for k in range(H.N_FOLDS):
            store[(s, k)], raw[(s, k)] = H.build_configs(R, s, k)
    return R, seeds, store, raw


def apacc_units(R=None, seeds=None):
    """APACC labels, smear ids and the 25 frozen units (probabilities and Herlev-fitted thresholds)."""
    if R is None:
        R, seeds = H.load_runs(f'{REPO}/data/herlev_logits/seed42', f'{REPO}/data/herlev_logits/additional_seeds')
    A = {}
    for f in sorted(glob.glob(f'{APACC_LOGITS}/*__apacc_logits.json')):
        m = re.match(r'(.+)__fold(\d)__seed(\d+)__apacc_logits\.json', os.path.basename(f))
        A[(m[1], int(m[2]), int(m[3]))] = json.load(open(f))
    assert len(A) == 50
    ref = A[('swin_tiny_patch4_window7_224', 0, 42)]
    y = np.array(ref['y_true']); smear = np.array(ref['smear_id'])
    units = []
    for s in seeds:
        for k in range(5):
            cf, _ = H.build_configs(R, s, k)
            za = np.array(A[('swin_tiny_patch4_window7_224', k, s)]['y_logit'])
            zb = np.array(A[('tiny_vit_5m_224', k, s)]['y_logit'])
            P, T = E.apply_configs(cf, za, zb)
            units.append(dict(seed=s, fold=k, P=P, T=T, za=za, zb=zb, cf=cf,
                              thr={c: E.thresholds(cf, c) for c in CONFIGS}))
    return y, smear, units


# ---------------------------------------------------------------- additional metrics (excess AURC) and the corrected-t interval
def oracle_aurc(n, m):
    """AURC of a perfect ranking with m errors among n predictions (errors ranked last), using the same
    discrete convention as H.aurc_standard (risk evaluated at every retained count k = 1..n, step 1/n)."""
    k = np.arange(1, n + 1)
    return float(np.sum(np.maximum(0, k - (n - m)) / k) / n)


def excess_aurc(y, p):
    a = H.aurc_standard(y, p); m = int((p.argmax(1) != y).sum())
    return a, oracle_aurc(len(y), m), a - oracle_aurc(len(y), m)


def corrected_ci(d, k=5, ratio=0.25, alpha=0.05):
    """Mean and 95% CI of the Nadeau-Bengio corrected resampled t (same variance correction as H.corrected_t)."""
    from scipy import stats
    d = np.asarray(d, float); n = len(d)
    se = np.sqrt((1 / n + ratio) * np.var(d, ddof=1))
    q = stats.t.ppf(1 - alpha / 2, n - 1)
    return d.mean(), d.mean() - q * se, d.mean() + q * se


def save_json(obj, path):
    with open(path, 'w') as f: json.dump(obj, f, indent=1, default=float)
