"""Per-image Herlev test-fold probabilities for every configuration and training seed.
Usage: python analysis/export_test_predictions.py --seed42_dir data/herlev_logits/seed42 \
         --multiseed_dir data/herlev_logits/additional_seeds --folds data/herlev_fold_assignments_verified.csv \
         --out outputs/herlev/herlev_test_predictions_with_ids_5seeds.csv
Probabilities are P(Abnormal). Temperatures are fitted on each run's calibration subset (herlev_revision_analysis.build_configs)."""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import herlev_revision_analysis as H

ap = argparse.ArgumentParser()
ap.add_argument('--seed42_dir', required=True); ap.add_argument('--multiseed_dir', required=True)
ap.add_argument('--folds', required=True); ap.add_argument('--out', required=True)
a = ap.parse_args()
folds = pd.read_csv(a.folds)
R, seeds = H.load_runs(a.seed42_dir, a.multiseed_dir)
rows = []
for s in seeds:
    for k in range(5):
        te = folds[folds[f'f{k}_role'] == 'test'].sort_values(f'f{k}_test_pos')
        cf, raw = H.build_configs(R, s, k)
        assert np.array_equal(cf['Swin-Tiny'][2], te.label_idx.values)
        for m in H.MODELS:   # sample IDs saved with the additional-seed runs must match the fold file
            if 'relpath' in R[(s, m, k, 'test')]: assert R[(s, m, k, 'test')]['relpath'] == te.relpath.tolist()
        out = te[['relpath', 'subtype', 'label', 'label_idx']].copy(); out.insert(0, 'fold', k); out.insert(1, 'train_seed', s)
        for key, arr in [('swin_raw', raw['Swin-Tiny']), ('swin_cal', cf['Swin-Tiny'][3]), ('tinyvit_raw', raw['TinyViT-5M']), ('tinyvit_cal', cf['TinyViT-5M'][3]),
                         ('H2_Uncal', cf['H2-Uncal'][3]), ('H2_CalFirst', cf['H2-CalFirst'][3]), ('H2_CalAfter', cf['H2-CalAfter'][3])]:
            out[f'p_abnormal_{key}'] = arr[:, 1]
        rows.append(out)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
P = pd.concat(rows); P.to_csv(a.out, index=False)
print('Saved', a.out, len(P), 'rows')
