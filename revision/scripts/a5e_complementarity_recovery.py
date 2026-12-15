"""A5(e). R1-C5: complementarity table data (from A5c per-unit results) plus ensemble error recovery per evaluation
(errors made by one member only that each ensemble corrected; errors shared by both members). Usage: python a5e... OUTDIR"""
import sys, numpy as np, pandas as pd, rev_common as RC
OUT = sys.argv[1]
R, seeds, store, raw = RC.herlev_store(); y, smear, units = RC.apacc_units(R, seeds)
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
D = pd.DataFrame(rows); D.to_csv(f'{OUT}/A5e_ensemble_error_recovery_perUnit.csv', index=False)
print(D.groupby('dataset').agg(['mean', 'min', 'max']).T.to_string())
