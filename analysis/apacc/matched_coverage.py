"""Matched-coverage curves (retrospective diagnostic; Figure 10 and Supplementary Table S17), Herlev and APACC.
For each fold-by-seed evaluation and each target coverage c on a 1% grid (0.01..1.00), the threshold is set on that
evaluation's own test confidences so that the round(c*n) most confident predictions are retained (tied confidences enter
together). Curves: % of truly Abnormal images retained as Normal (retained FN / all Abnormal) and % of truly Normal images
retained as Abnormal (retained FP / all Normal), averaged over the 25 evaluations.
Pointwise BCa 95% bands: paired cluster bootstrap (Herlev: images within folds default_rng(20261217) x seeds
default_rng(20261218); APACC: smears default_rng(20261219) x seeds default_rng(20261220); B = 10,000; jackknife acceleration
over images/smears and seeds). The matched threshold is recomputed on every resample. Descriptive only: no hypothesis tests.
Original operating points: Herlev-calibration thresholds at the 70% and 90% targets.
Outputs: OUTDIR/matched_coverage_curves.csv, OUTDIR/matched_coverage_operating_points.csv
Usage: python analysis/apacc/matched_coverage.py OUTDIR"""
import os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.stats import norm
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
import loaders as LD
H = LD.H
OUT = sys.argv[1]; B, CH = 10000, 1000; os.makedirs(OUT, exist_ok=True)
GRID = np.round(np.arange(1, 101) / 100, 2)
R, seeds, store, raw = LD.herlev_store()
CF = LD.CONFIGS; FOLDS = range(5)
yA, smear, units = LD.apacc_units(R, seeds)
sn = sorted(set(smear)); sidx = np.array([sn.index(v) for v in smear]); G = len(sn)
UA = {(u['seed'], u['fold'], c): u['P'][c] for u in units for c in CF}
THR_A = {(u['seed'], u['fold'], c): u['thr'][c] for u in units for c in CF}
n_k = {k: len(store[(seeds[0], k)][CF[0]][2]) for k in FOLDS}
rng = np.random.default_rng(20261217)
Wf = {k: rng.multinomial(n_k[k], np.full(n_k[k], 1 / n_k[k]), size=B) for k in FOLDS}          # = paired_bootstrap.py draws
S_h = np.random.default_rng(20261218).multinomial(5, np.full(5, 0.2), size=B)
Csm = np.random.default_rng(20261219).multinomial(G, np.full(G, 1 / G), size=B)                # = paired_bootstrap.py draws
S_a = np.random.default_rng(20261220).multinomial(5, np.full(5, 0.2), size=B)


def curves(y, p, W):
    """W: (b, n) weights. Returns cov, fnr, fpr arrays of shape (b, len(GRID))."""
    W = np.asarray(W, float); conf, pred = p.max(1), p.argmax(1)
    o = np.argsort(-conf, kind='stable'); cs = conf[o]
    last = np.r_[np.nonzero(cs[1:] != cs[:-1])[0], len(cs) - 1]
    gend = np.repeat(last, np.diff(np.r_[-1, last]))                    # end index of the tie group of each position
    Wo = W[:, o]; fn = ((y == 1) & (pred == 0))[o]; fp = ((y == 0) & (pred == 1))[o]
    cW = np.cumsum(Wo, 1); cFN = np.cumsum(Wo * fn, 1); cFP = np.cumsum(Wo * fp, 1)
    N = cW[:, -1]; AB = Wo @ (y[o] == 1); NOR = Wo @ (y[o] == 0)
    b, n = W.shape
    tgt = np.maximum(1, np.round(GRID[None, :] * N[:, None]))           # b x g
    off = N.max() + 1.0
    flat = (cW + off * np.arange(b)[:, None]).ravel()
    pos = np.searchsorted(flat, (tgt + off * np.arange(b)[:, None]).ravel(), side='left').reshape(b, -1) - n * np.arange(b)[:, None]
    pos = np.minimum(pos, n - 1); ge = gend[pos]; rows = np.arange(b)[:, None]
    with np.errstate(invalid='ignore', divide='ignore'):
        return cW[rows, ge] / N[:, None], cFN[rows, ge] / AB[:, None], cFP[rows, ge] / NOR[:, None]


def operating(y, p, thr):
    conf, pred = p.max(1), p.argmax(1); ret = conf >= thr
    return ret.mean(), (ret & (y == 1) & (pred == 0)).sum() / (y == 1).sum(), (ret & (y == 0) & (pred == 1)).sum() / (y == 0).sum()


def job(args):
    ds, s, k, c = args
    if ds == 'Herlev':
        _, _, y, p, _ = store[(s, k)][c]; n = len(y)
        boot = [curves(y, p, Wf[k][i:i + CH]) for i in range(0, B, CH)]
        loo = curves(y, p, np.ones((n, n)) - np.eye(n))
    else:
        y, p = yA, UA[(s, k, c)]
        boot = [curves(y, p, Csm[i:i + CH][:, sidx]) for i in range(0, B, CH)]
        loo = curves(y, p, (np.ones((G, G)) - np.eye(G))[:, sidx])
    pt = curves(y, p, np.ones((1, len(y))))
    bt = [np.concatenate([b_[j] for b_ in boot]).astype(np.float32) for j in range(3)]
    return (ds, s, k, c), [x[0] for x in pt], bt, loo


def accel(stages):
    num = den = 0.0
    for th in stages:
        th = np.asarray(th, float); m = len(th); u = (m - 1) * (th.mean() - th) / m
        num += np.sum(u ** 3); den += np.sum(u ** 2)
    return num / (6 * den ** 1.5) if den > 0 else 0.0


def bca(Db, D, a):
    if np.all(Db == Db[0]): return D, D, False
    z0 = norm.ppf(np.clip((np.sum(Db < D) + 0.5 * np.sum(Db == D)) / B, 1 / (B + 1), B / (B + 1)))
    q = lambda al: norm.cdf(z0 + (z0 + norm.ppf(al)) / (1 - a * (z0 + norm.ppf(al))))
    al, ah = q(.025), q(.975)
    if not (0 < al < ah < 1): return np.nan, np.nan, True
    lo, hi = np.quantile(Db, [al, ah])
    return lo, hi, bool(min(al, 1 - ah) < 0.001)


if __name__ == '__main__':
    t0 = time.time()
    jobs = [(ds, s, k, c) for ds in ['Herlev', 'APACC'] for s in seeds for k in FOLDS for c in CF]
    PT, SUMB, LOO = {}, {}, {}
    with Pool(2) as pool:
        for key, pt, bt, loo in pool.imap_unordered(job, jobs):
            ds, s, k, c = key; PT[key] = pt; LOO[key] = loo
            acc = SUMB.setdefault((ds, s, c), [np.zeros((B, len(GRID)), np.float32) for _ in range(3)])
            for j in range(3): acc[j] += bt[j] / 5.0                         # fold mean per seed
    print(f'bootstrap {time.time() - t0:.0f} s', flush=True)
    rows = []
    for ds in ['Herlev', 'APACC']:
        S = S_h if ds == 'Herlev' else S_a
        for c in CF:
            for j, name in enumerate(['coverage', 'abnormal_retained_as_normal', 'normal_retained_as_abnormal']):
                du = np.array([[PT[(ds, s, k, c)][j] for k in FOLDS] for s in seeds])        # 5 x 5 x g
                D = du.mean((0, 1))
                Db = np.einsum('bs,sbg->bg', S.astype(np.float32), np.stack([SUMB[(ds, s, c)][j] for s in seeds])) / 5
                for gi, cov in enumerate(GRID):
                    seed_stage = [np.delete(du[:, :, gi], i, 0).mean() for i in range(5)]
                    if ds == 'Herlev':
                        stages = []
                        for k in FOLDS:
                            lk = np.stack([LOO[(ds, s, k, c)][j][:, gi] for s in seeds])
                            stages.append(D[gi] + (lk - du[:, k, gi][:, None]).sum(0) / 25)
                    else:
                        stages = [np.mean([LOO[(ds, s, k, c)][j][:, gi] for s in seeds for k in FOLDS], axis=0)]
                    lo, hi, un = bca(Db[:, gi].astype(float), D[gi], accel(stages + [seed_stage]))
                    rows.append(dict(dataset=ds, config=c, target_coverage=cov, metric=name, estimate=D[gi], ci_lo=lo, ci_hi=hi, bca_unstable=un))
    T = pd.DataFrame(rows); T.to_csv(f'{OUT}/matched_coverage_curves.csv', index=False)
    # original operating points (Herlev-calibration thresholds)
    ops = []
    for c in CF:
        for t in [0.7, 0.9]:
            vals = [operating(store[(s, k)][c][2], store[(s, k)][c][3], float(np.quantile(store[(s, k)][c][1].max(1), 1 - t))) for s in seeds for k in FOLDS]
            ops.append(dict(dataset='Herlev', config=c, target=t, **dict(zip(['coverage', 'abnormal_retained_as_normal', 'normal_retained_as_abnormal'], np.mean(vals, 0)))))
            vals = [operating(yA, UA[(s, k, c)], THR_A[(s, k, c)][t]) for s in seeds for k in FOLDS]
            ops.append(dict(dataset='APACC', config=c, target=t, **dict(zip(['coverage', 'abnormal_retained_as_normal', 'normal_retained_as_abnormal'], np.mean(vals, 0)))))
    pd.DataFrame(ops).to_csv(f'{OUT}/matched_coverage_operating_points.csv', index=False)
    print(pd.DataFrame(ops).to_string(float_format=lambda v: f'{v:.4f}'))
    print('unstable cells:', int(T.bca_unstable.sum()), 'of', len(T))
