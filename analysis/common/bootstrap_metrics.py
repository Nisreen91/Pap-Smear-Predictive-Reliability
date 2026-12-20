"""Vectorised paired-bootstrap metric engine used by the bootstrap analyses (analysis/statistics, analysis/herlev, analysis/apacc).

A bootstrap resample is represented by integer multiplicities W (B x n): W[b, i] = number of times image i is drawn
in replicate b. Every metric below equals the original definition in herlev_analysis.py (H.core,
H.aurc_standard, H.ece, H.zero_error_coverage) evaluated on the resampled image list, with tied confidences ordered
by image index (checked against the reference functions in paired_bootstrap.py).
"""
import numpy as np
from scipy.special import digamma

FAMILY = ['accuracy', 'macro_f1', 'auroc', 'sensitivity', 'ece15', 'ece15_mass', 'nll', 'brier', 'aurc', 'zero_err_cov']
EXTRA = ['excess_aurc']
ALL = FAMILY + EXTRA


def _harm(x):
    return digamma(np.asarray(x, float) + 1.0) + np.euler_gamma


def metrics(y, p, W):
    """y (n,), p (n, 2), W (B, n) integer weights. Returns {metric: (B,) array}."""
    W = np.asarray(W, float); y = np.asarray(y).astype(int)
    pred = p.argmax(1); conf = p.max(1); cor = (pred == y).astype(float); err = 1.0 - cor
    N = W.sum(1)
    out = {}
    tp = W @ ((y == 1) & (pred == 1)).astype(float); tn = W @ ((y == 0) & (pred == 0)).astype(float)
    fp = W @ ((y == 0) & (pred == 1)).astype(float); fn = W @ ((y == 1) & (pred == 0)).astype(float)
    out['accuracy'] = (tp + tn) / N
    with np.errstate(invalid='ignore', divide='ignore'):
        f1_1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        f1_0 = np.where(2 * tn + fp + fn > 0, 2 * tn / (2 * tn + fp + fn), 0.0)
        out['macro_f1'] = (f1_0 + f1_1) / 2
        out['sensitivity'] = tp / (tp + fn)
    # AUROC (Mann-Whitney with half credit for ties)
    s = p[:, 1]; a = np.argsort(s, kind='stable'); sv = s[a]
    st = np.r_[0, np.nonzero(sv[1:] != sv[:-1])[0] + 1]
    Wa = W[:, a]
    posg = np.add.reduceat(Wa * y[a], st, axis=1); negg = np.add.reduceat(Wa * (1 - y[a]), st, axis=1)
    negb = np.cumsum(negg, 1) - negg
    out['auroc'] = (posg * (negb + 0.5 * negg)).sum(1) / (posg.sum(1) * negg.sum(1))
    # NLL and Brier (two-class sum)
    pt = np.clip(p[np.arange(len(y)), y], 1e-12, 1)
    out['nll'] = W @ (-np.log(pt)) / N
    out['brier'] = W @ ((p - np.eye(2)[y]) ** 2).sum(1) / N
    # ECE, 15 equal-width bins (conf in (e_j, e_j+1])
    e = np.linspace(0, 1, 16); bins = np.clip(np.searchsorted(e, conf, side='left') - 1, 0, 14)
    Bm = np.zeros((len(y), 15)); Bm[np.arange(len(y)), bins] = 1
    out['ece15'] = np.abs((W * cor) @ Bm - (W * conf) @ Bm).sum(1) / N
    # ECE, 15 equal-mass bins of the resampled list (np.array_split sizes), ascending confidence, ties by index
    o = np.argsort(conf, kind='stable'); Wo = W[:, o]
    cW = np.cumsum(Wo, 1); cC = np.cumsum(Wo * cor[o], 1); cF = np.cumsum(Wo * conf[o], 1)
    Bn, n = W.shape
    Ni = N.astype(int); q, r = Ni // 15, Ni % 15
    j = np.arange(1, 16)
    P = j[None, :] * q[:, None] + np.minimum(j[None, :], r[:, None])           # cumulative bin ends, B x 15
    off = (cW[:, -1].max() + 1.0)
    flat = (cW + off * np.arange(Bn)[:, None]).ravel()
    idx = np.searchsorted(flat, (P + off * np.arange(Bn)[:, None]).ravel(), side='left').reshape(Bn, 15) - n * np.arange(Bn)[:, None]
    idx = np.minimum(idx, n - 1)
    rows = np.arange(Bn)[:, None]
    def F(cum, val):
        return cum[rows, idx] - (cW[rows, idx] - P) * val[o][idx]
    FC, FF = F(cC, cor), F(cF, conf)
    FC = np.diff(np.c_[np.zeros(Bn), FC], axis=1); FF = np.diff(np.c_[np.zeros(Bn), FF], axis=1)
    out['ece15_mass'] = np.abs(FC - FF).sum(1) / N
    # AURC (tie-aware, distinct thresholds) and zero-error coverage
    d = np.argsort(-conf, kind='stable'); cd = conf[d]
    last = np.r_[np.nonzero(cd[1:] != cd[:-1])[0], n - 1]
    gstart = np.r_[0, last[:-1] + 1]
    Wd = W[:, d]; cWd = np.cumsum(Wd, 1); cEd = np.cumsum(Wd * err[d], 1)
    cnt = cWd[:, last]; ce = cEd[:, last]
    with np.errstate(invalid='ignore', divide='ignore'):
        risk = np.where(cnt > 0, ce / np.where(cnt > 0, cnt, 1), 0.0)
    dcov = np.diff(np.c_[np.zeros(Bn), cnt], axis=1) / N[:, None]
    out['aurc'] = (dcov * risk).sum(1)
    has_err = cEd[:, -1] > 0
    jfirst = np.argmax(cEd > 0, axis=1)                       # first sorted position holding a drawn error
    grp_of = np.repeat(np.arange(len(last)), np.diff(np.r_[-1, last]))
    gs = gstart[grp_of[jfirst]]
    before = np.where(gs > 0, cWd[np.arange(Bn), np.maximum(gs - 1, 0)], 0.0)
    out['zero_err_cov'] = np.where(has_err, before / N, 1.0)
    # excess AURC = AURC - oracle(n, m); oracle = (1/n) sum_{k=n-m+1..n} (k-(n-m))/k = (m - (n-m)(H_n - H_{n-m})) / n
    m = W @ err
    orc = (m - (N - m) * (_harm(N) - _harm(N - m))) / N
    out['excess_aurc'] = out['aurc'] - orc
    return out
