"""Ensemble error recovery per evaluation (Supplementary Table S21): errors made by one member only that each ensemble
corrected, and errors shared by both members, on Herlev and APACC.
Output: OUTDIR/ensemble_error_recovery_per_unit.csv
Usage: python analysis/herlev/ensemble_error_recovery.py OUTDIR"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
import loaders as LD
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
R, seeds, store, raw = LD.herlev_store(); y, smear, units = LD.apacc_units(R, seeds)
rows = []
for ds, it in [('Herlev', [(d['Swin-Tiny'][2], {c: d[c][3] for c in d}) for d in store.values()]),
               ('APACC', [(y, u['P']) for u in units])]:
    for yy, P in it:
        es = P['Swin-Tiny'].argmax(1) != yy; et = P['TinyViT-5M'].argmax(1) != yy
        r = dict(dataset=ds, single=int((es ^ et).sum()), shared=int((es & et).sum()))
        for c in ['H2-Uncal', 'H2-CalFirst', 'H2-CalAfter']:
            ee = P[c].argmax(1) != yy
            r[f'{c}_corrected_single'] = int((~ee & (es ^ et)).sum()); r[f'{c}_wrong_shared'] = int((ee & es & et).sum())
            r[f'{c}_new_errors'] = int((ee & ~es & ~et).sum())
        rows.append(r)
D = pd.DataFrame(rows); D.to_csv(f'{OUT}/ensemble_error_recovery_per_unit.csv', index=False)
print(D.groupby('dataset').agg(['mean', 'min', 'max']).T.to_string())
