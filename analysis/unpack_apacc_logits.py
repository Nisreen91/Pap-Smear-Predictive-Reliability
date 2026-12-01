"""Write the 50 APACC logit files (one per model, fold and training seed) from data/apacc_logits.npz.
The logits were saved from float32 model outputs, so the packed float32 array is lossless.
Usage: python analysis/unpack_apacc_logits.py data/apacc_logits.npz data/apacc_test_manifest.csv data/apacc_logits"""
import json, os, sys
import numpy as np, pandas as pd

npz, manifest, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
P = np.load(npz); man = pd.read_csv(manifest)
for z, name, ck in zip(P['logits'], P['files'], P['checkpoints']):
    with open(os.path.join(out, str(name)), 'w') as f:
        json.dump({'y_logit': z.astype(np.float64).tolist(), 'y_true': man.label_idx.tolist(), 'relpath': man.relpath.tolist(),
                   'smear_id': man.smear_id.astype(str).tolist(), 'checkpoint': str(ck)}, f)
print(f'wrote {len(P["files"])} files to {out}')
