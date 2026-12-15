"""A4. What drives the external deterioration on APACC, and what could local re-estimation change?
Addresses Reviewer 1 comment 13 (calibration drift vs class-distribution differences vs changes in the
feature-label relationship) and Reviewer 2 main comment 5 (what local recalibration or threshold refitting might change).

Design (exploratory, diagnostic): repeated cross-smear splits of the 20 APACC test smears into two halves of 10.
Everything 'local' is fitted on half A only and evaluated on the disjoint half B; the roles of the halves never
mix within a split. Nothing here is a validated deployment procedure. For each frozen unit and configuration:
  frozen      : Herlev temperatures and thresholds (as in the manuscript), evaluated on half B
  prior_shift : log-odds of P(Abnormal) shifted by logit(pi_A) - logit(pi_Herlev), pi_A = Abnormal proportion of half A,
                pi_Herlev = Abnormal proportion of the unit's Herlev calibration subset (the data the frozen
                temperatures were fitted on; training used class-balanced sampling) - a label-shift correction
  local_T     : one temperature refitted on half A (same objective and bounds as the original pipeline)
  local_platt : logistic recalibration (slope and intercept on logit P(Abnormal)) fitted on half A
  For each recalibration, the 90%-target referral threshold is refitted on half A with the original quantile rule.
AUROC and PR-AUC on half B are unchanged by any of these monotone (order-preserving) maps, so a remaining loss of
discrimination cannot be repaired by recalibration or threshold refitting.
Usage: python a4_apacc_decomposition.py OUTDIR [n_splits]
"""
import os, sys
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score, average_precision_score
import rev_common as RC
H = RC.H
OUT = sys.argv[1]; S = int(sys.argv[2]) if len(sys.argv) > 2 else 100
os.makedirs(OUT, exist_ok=True)
SPLIT_SEED = 20261216

R, seeds, store, raw = RC.herlev_store()
y, smear, units = RC.apacc_units(R, seeds)
sm_names = sorted(set(smear)); groups = {g: np.nonzero(smear == g)[0] for g in sm_names}
fold_df = pd.read_csv(f'{RC.REPO}/data/herlev_fold_assignments_verified.csv')



def herlev_calib_prop(k):
    return float(fold_df.loc[fold_df[f'f{k}_role'] == 'calib', 'label_idx'].mean())


def fit_platt(z, yy):
    """Logistic recalibration P(Abnormal) = sigmoid(a * z + b), z = logit of the frozen P(Abnormal)."""
    f = lambda w: np.mean(np.logaddexp(0, w[0] * z + w[1]) - yy * (w[0] * z + w[1]))
    r = minimize(f, x0=[1.0, 0.0], method='L-BFGS-B'); return r.x


def to_p(q):
    q = np.clip(q, 1e-12, 1 - 1e-12); return np.stack([1 - q, q], 1)


def metrics(yy, p, thr90):
    conf, pred = p.max(1), p.argmax(1); ret = conf >= thr90; nab = (yy == 1).sum()
    return dict(nll=float(-np.log(np.clip(p[np.arange(len(yy)), yy], 1e-12, 1)).mean()),
                brier=float(((p - np.eye(2)[yy]) ** 2).sum(1).mean()), ece15=H.ece(yy, p, 15),
                mean_q=float(p[:, 1].mean()), obs=float(yy.mean()),
                sensitivity=float(((pred == 1) & (yy == 1)).sum() / nab), specificity=float(((pred == 0) & (yy == 0)).sum() / (yy == 0).sum()),
                auroc=roc_auc_score(yy, p[:, 1]), ap=average_precision_score(yy, p[:, 1]),
                cov90=float(ret.mean()), FNret90_over_abn=float((ret & (yy == 1) & (pred == 0)).sum() / nab))


def run_split(si):
    rng = np.random.default_rng(SPLIT_SEED + si)
    perm = rng.permutation(len(sm_names)); A_ = [sm_names[i] for i in perm[:10]]; B_ = [sm_names[i] for i in perm[10:]]
    ia = np.concatenate([groups[g] for g in A_]); ib = np.concatenate([groups[g] for g in B_])
    ya, yb = y[ia], y[ib]; pa_ = ya.mean()
    out = []
    for u in units:
        piH = herlev_calib_prop(u['fold'])
        for c in RC.CONFIGS:
            P = u['P'][c]; q = np.clip(P[:, 1], 1e-12, 1 - 1e-12); z = logit(q)
            variants = {}
            variants['frozen'] = (P[ib], u['thr'][c][0.9])
            # prior shift: add the log-odds difference between half-A and Herlev calibration Abnormal proportions
            zs = z + (logit(pa_) - logit(piH)); ps = to_p(expit(zs))
            variants['prior_shift'] = (ps[ib], float(np.quantile(ps[ia].max(1), 0.1)))
            # local temperature on the binary logit (equivalent to the 2-class softmax temperature)
            from scipy.optimize import minimize_scalar
            fT = lambda T: np.mean(np.logaddexp(0, z[ia] / T) - ya * (z[ia] / T))
            T = minimize_scalar(fT, bounds=H.T_BOUNDS, method='bounded').x; pt_ = to_p(expit(z / T))
            variants['local_T'] = (pt_[ib], float(np.quantile(pt_[ia].max(1), 0.1)))
            a, b = fit_platt(z[ia], ya); pp = to_p(expit(a * z + b))
            variants['local_platt'] = (pp[ib], float(np.quantile(pp[ia].max(1), 0.1)))
            # threshold-only: frozen probabilities, 90%-target threshold refitted on half A
            variants['local_threshold_only'] = (P[ib], float(np.quantile(P[ia].max(1), 0.1)))
            for v, (pb, thr) in variants.items():
                out.append(dict(split=si, seed=u['seed'], fold=u['fold'], config=c, variant=v,
                                platt_slope=a if v == 'local_platt' else np.nan, local_T=T if v == 'local_T' else np.nan,
                                **metrics(yb, pb, thr)))
    return out


if __name__ == '__main__':
    with Pool(2) as pool: res = pool.map(run_split, range(S))
    D = pd.DataFrame([r for rr in res for r in rr])
    D.to_csv(f'{OUT}/A4_perSplit_perUnit.csv.gz', index=False)
    summ = D.groupby(['config', 'variant']).mean(numeric_only=True).drop(columns=['split', 'seed', 'fold'])
    # uncertainty across splits of the 25-unit mean
    sm = D.groupby(['config', 'variant', 'split']).mean(numeric_only=True).reset_index()
    q = sm.groupby(['config', 'variant']).quantile([.025, .975]).drop(columns=['split', 'seed', 'fold'])
    with pd.ExcelWriter(f'{OUT}/A4_apacc_decomposition.xlsx') as W:
        pd.DataFrame({'item': ['design', 'fitting', 'evaluation', 'variants', 'prior_shift_reference', 'interval', 'status'],
                      'value': [f'{S} random splits of the 20 APACC test smears into two halves of 10 smears (seed {SPLIT_SEED} + split)',
                                'all local parameters (prior shift, temperature, Platt slope/intercept, 90%-target threshold) fitted on half A only',
                                'all metrics on the disjoint half B; mean over the 25 frozen fold-by-seed units',
                                'frozen; prior_shift; local_T; local_platt; local_threshold_only (frozen probabilities, threshold refitted)',
                                'Abnormal proportion of each unit\'s Herlev calibration subset',
                                '2.5th-97.5th percentile across splits of the 25-unit mean (split variability, not a formal CI)',
                                'exploratory diagnostic analysis using APACC labels under a cross-smear protocol; not a deployable procedure; not yet approved']}).to_excel(W, sheet_name='README', index=False)
        summ.to_excel(W, sheet_name='Summary_mean')
        q.to_excel(W, sheet_name='Split_percentiles')
    print('A4 done'); print(summ[['nll', 'ece15', 'brier', 'sensitivity', 'specificity', 'auroc', 'ap', 'cov90', 'FNret90_over_abn', 'mean_q']].round(4).to_string())
