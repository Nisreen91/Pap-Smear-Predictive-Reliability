"""Split-half analysis of local recalibration and threshold refitting on APACC (Supplementary Table S19; Sections 3.9 and 4).

Design (exploratory, diagnostic): repeated cross-smear splits of the 20 APACC test smears into two halves of 10.
Everything 'local' is fitted on half A only and evaluated on the disjoint half B; the roles of the halves never
mix within a split. Nothing here is a validated deployment procedure. For each frozen unit and configuration:
  frozen      : Herlev temperatures and thresholds (as in the article), evaluated on half B
  prior_shift : log-odds of P(Abnormal) shifted by logit(pi_A) - logit(pi_Herlev), pi_A = Abnormal proportion of half A,
                pi_Herlev = Abnormal proportion of the unit's Herlev calibration subset (the data the frozen
                temperatures were fitted on; training used class-balanced sampling) - a label-shift correction
  local_T     : one temperature refitted on half A (same objective and bounds as the original pipeline)
  local_platt : logistic recalibration (slope and intercept on logit P(Abnormal)) fitted on half A
  For each recalibration, the 90%-target referral threshold is refitted on half A with the original quantile rule.
Constant reference (no model output): every image of half B is assigned the Abnormal proportion of half A; its NLL and Brier
score on half B are compared, split by split, with those of each configuration and variant (Table S19, last row and note).
AUROC and PR-AUC on half B are unchanged by any of these monotone (order-preserving) maps, so a remaining loss of
discrimination cannot be repaired by recalibration or threshold refitting.
Outputs (OUTDIR): split_half_recalibration.xlsx, split_half_per_split_per_unit.csv.gz, split_half_constant_reference.csv
Usage: python analysis/apacc/split_half_recalibration.py OUTDIR [n_splits]
"""
import os, sys
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score, average_precision_score
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
import loaders as LD
H = LD.H
OUT = sys.argv[1]; S = int(sys.argv[2]) if len(sys.argv) > 2 else 100
os.makedirs(OUT, exist_ok=True)
SPLIT_SEED = 20261216

R, seeds, store, raw = LD.herlev_store()
y, smear, units = LD.apacc_units(R, seeds)
sm_names = sorted(set(smear)); groups = {g: np.nonzero(smear == g)[0] for g in sm_names}
fold_df = pd.read_csv(f'{LD.REPO}/data/herlev_fold_assignments_verified.csv')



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
        for c in LD.CONFIGS:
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


def constant_reference(si):
    """Constant probability equal to the Abnormal proportion of half A, evaluated on half B (same split as run_split)."""
    rng = np.random.default_rng(SPLIT_SEED + si)
    perm = rng.permutation(len(sm_names))
    ia = np.concatenate([groups[sm_names[i]] for i in perm[:10]]); ib = np.concatenate([groups[sm_names[i]] for i in perm[10:]])
    pa_, yb = y[ia].mean(), y[ib]
    return dict(split=si, pi_fit=pa_, pi_eval=yb.mean(), nll=float(-np.mean(yb * np.log(pa_) + (1 - yb) * np.log(1 - pa_))),
                brier=float(np.mean(2 * (pa_ - yb) ** 2)))


if __name__ == '__main__':
    with Pool(2) as pool: res = pool.map(run_split, range(S))
    D = pd.DataFrame([r for rr in res for r in rr])
    D.to_csv(f'{OUT}/split_half_per_split_per_unit.csv.gz', index=False)
    summ = D.groupby(['config', 'variant']).mean(numeric_only=True).drop(columns=['split', 'seed', 'fold'])
    # uncertainty across splits of the 25-unit mean
    sm = D.groupby(['config', 'variant', 'split']).mean(numeric_only=True).reset_index()
    q = sm.groupby(['config', 'variant']).quantile([.025, .975]).drop(columns=['split', 'seed', 'fold'])
    # constant reference, and the share of splits in which each configuration and variant had a lower NLL than it
    CR = pd.DataFrame([constant_reference(si) for si in range(S)]); CR.to_csv(f'{OUT}/split_half_constant_reference.csv', index=False)
    crs = CR.drop(columns='split').agg(['mean', lambda v: v.quantile(.025), lambda v: v.quantile(.975)]); crs.index = ['mean', 'p2.5', 'p97.5']
    vs = sm[['config', 'variant', 'split', 'nll', 'brier']].merge(CR[['split', 'nll', 'brier']], on='split', suffixes=('', '_const'))
    VC = vs.groupby(['config', 'variant']).apply(lambda g: pd.Series(dict(
        mean_nll=g.nll.mean(), mean_nll_const=g.nll_const.mean(), frac_splits_nll_below_const=float((g.nll < g.nll_const).mean()),
        mean_brier=g.brier.mean(), frac_splits_brier_below_const=float((g.brier < g.brier_const).mean()))), include_groups=False)
    with pd.ExcelWriter(f'{OUT}/split_half_recalibration.xlsx') as W:
        pd.DataFrame({'item': ['design', 'fitting', 'evaluation', 'variants', 'prior_shift_reference', 'interval', 'constant_reference', 'status'],
                      'value': [f'{S} random splits of the 20 APACC test smears into two halves of 10 smears (seed {SPLIT_SEED} + split)',
                                'all local parameters (prior shift, temperature, Platt slope/intercept, 90%-target threshold) fitted on half A only',
                                'all metrics on the disjoint half B; mean over the 25 frozen fold-by-seed units',
                                'frozen; prior_shift; local_T; local_platt; local_threshold_only (frozen probabilities, threshold refitted)',
                                'Abnormal proportion of each unit\'s Herlev calibration subset',
                                '2.5th-97.5th percentile across splits of the 25-unit mean (split variability, not a formal CI)',
                                'constant probability equal to the Abnormal proportion of half A, evaluated on half B (no model output)',
                                'exploratory diagnostic analysis using APACC labels under a cross-smear protocol; not a deployable procedure']}).to_excel(W, sheet_name='README', index=False)
        summ.to_excel(W, sheet_name='Summary_mean')
        q.to_excel(W, sheet_name='Split_percentiles')
        crs.to_excel(W, sheet_name='Constant_reference')
        VC.to_excel(W, sheet_name='Versus_constant_reference')
    print('split-half analysis done'); print(crs.round(4).to_string()); print(VC.round(3).to_string()); print(summ[['nll', 'ece15', 'brier', 'sensitivity', 'specificity', 'auroc', 'ap', 'cov90', 'FNret90_over_abn', 'mean_q']].round(4).to_string())
