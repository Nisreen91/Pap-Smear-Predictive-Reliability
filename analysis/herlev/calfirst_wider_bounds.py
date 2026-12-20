"""Wider temperature search interval (0.01-20) and H2-CalFirst (Supplementary Table S20; Section 4).
Effect of refitting the Swin-Tiny temperature at the lower bound (seed 789, fold index 3 = fold 4) on H2-CalFirst, which averages
the member-calibrated probabilities; also coverage at the 90% target and AURC for the Swin-Tiny member itself.
Calibration subsets only for fitting.
Outputs: OUTDIR/calfirst_wider_bounds_units.csv, OUTDIR/calfirst_wider_bounds_means.csv
Usage: python analysis/herlev/calfirst_wider_bounds.py OUTDIR"""
import os, sys
import numpy as np, pandas as pd, torch
from scipy.optimize import minimize_scalar
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
import loaders as LD
H = LD.H
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
R, seeds, store, raw = LD.herlev_store()
WIDE = (0.01, 20.0)
def fit(z, yv, b):
    zt = torch.tensor(np.asarray(z), dtype=torch.float32); yt = torch.tensor(np.asarray(yv), dtype=torch.long)
    f = lambda T: torch.nn.functional.nll_loss(torch.log_softmax(zt / T, dim=1), yt).item()
    return float(minimize_scalar(f, bounds=b, method='bounded').x)
norm = lambda p: p / p.sum(1, keepdims=True)
def mets(yc, pc, yt, pt):
    th = np.quantile(pc.max(1), 0.1); pred = pt.argmax(1)
    return dict(test_nll=float(-np.log(np.clip(pt[np.arange(len(yt)), yt], 1e-12, 1)).mean()),
                test_ece15=H.ece(yt, pt, 15), test_brier=float(((pt - np.eye(2)[yt]) ** 2).sum(1).mean()),
                accuracy=float((pred == yt).mean()), FN=int(((pred == 0) & (yt == 1)).sum()), FP=int(((pred == 1) & (yt == 0)).sum()),
                cov90=float((pt.max(1) >= th).mean()), aurc=H.aurc_standard(yt, pt))
rows = []; allc = {'original': [], 'wide': []}
for (s, k) in store:
    mem = {}
    for m, name in H.MODELS.items():
        zc = np.array(R[(s, m, k, 'calib')]['y_logit']); yc = np.array(R[(s, m, k, 'calib')]['y_true'])
        zt = np.array(R[(s, m, k, 'test')]['y_logit']); yt = np.array(R[(s, m, k, 'test')]['y_true'])
        T0 = fit(zc, yc, H.T_BOUNDS); T1 = fit(zc, yc, WIDE) if T0 < H.T_BOUNDS[0] + 1e-3 else T0
        assert abs(T0 - store[(s, k)][name][4]['T']) < 1e-12
        mem[name] = dict(zc=zc, zt=zt, yc=yc, yt=yt, T0=T0, T1=T1)
    a, b = mem['Swin-Tiny'], mem['TinyViT-5M']; yc, yt = a['yc'], a['yt']
    for tag, Ta, Tb in [('original', a['T0'], b['T0']), ('wide', a['T1'], b['T1'])]:
        pc = norm((H.sm(a['zc'], Ta) + H.sm(b['zc'], Tb)) / 2); pt = norm((H.sm(a['zt'], Ta) + H.sm(b['zt'], Tb)) / 2)
        if tag == 'original': assert np.allclose(pt, store[(s, k)]['H2-CalFirst'][3])
        mm = mets(yc, pc, yt, pt); allc[tag].append(mm)
        if a['T0'] != a['T1'] or b['T0'] != b['T1']:
            rows.append(dict(seed=s, fold=k + 1, config='H2-CalFirst', setting=tag, T_swin=Ta, T_tinyvit=Tb, **mm))
            ps_c, ps_t = H.sm(a['zc'], Ta), H.sm(a['zt'], Ta)
            rows.append(dict(seed=s, fold=k + 1, config='Swin-Tiny', setting=tag, T_swin=Ta, T_tinyvit=np.nan, **mets(yc, ps_c, yt, ps_t)))
U = pd.DataFrame(rows)
M = pd.DataFrame({t: pd.DataFrame(v).mean() for t, v in allc.items()}).T
U.to_csv(f'{OUT}/calfirst_wider_bounds_units.csv', index=False); M.to_csv(f'{OUT}/calfirst_wider_bounds_means.csv')
print(U.to_string(float_format=lambda v: f'{v:.4f}')); print(M.to_string(float_format=lambda v: f'{v:.4f}'))
