"""Read-only check of the 50 APACC logit files against the archived image manifest.
Usage: python analysis/verify_apacc_logits.py data/apacc_logits data/apacc_test_manifest.csv
Checks: 50 expected files (2 models x 5 folds x 5 seeds); each has 6,402 finite 2-class logits; labels, image ids and
smear ids are identical across files and equal to the manifest; the recorded checkpoint is the expected Herlev checkpoint."""
import glob, json, os, re, sys
import numpy as np, pandas as pd

ldir, man_csv = sys.argv[1], sys.argv[2]
logs = sys.argv[3] if len(sys.argv) > 3 else None
man = pd.read_csv(man_csv)
problems, rows = [], []
for m in ['swin_tiny_patch4_window7_224', 'tiny_vit_5m_224']:
    for s in [42, 123, 456, 789, 2026]:
        for k in range(5):
            f = f'{ldir}/{m}__fold{k}__seed{s}__apacc_logits.json'
            if not os.path.exists(f): problems.append(f'MISSING {os.path.basename(f)}'); continue
            d = json.load(open(f)); z = np.asarray(d['y_logit'], float)
            exp_ck = f'{m}__fold{k}.pt' if s == 42 else f'{m}__fold{k}__seed{s}.pt'
            ok = dict(file=os.path.basename(f), bytes=os.path.getsize(f), n=len(z),
                      shape_ok=z.shape == (len(man), 2), finite=bool(np.isfinite(z).all()),
                      labels_ok=list(d['y_true']) == man.label_idx.tolist(), ids_ok=list(d['relpath']) == man.relpath.tolist(),
                      smears_ok=list(d['smear_id']) == man.smear_id.astype(str).tolist(),
                      ckpt_ok=os.path.basename(str(d.get('checkpoint', ''))) == exp_ck,
                      pred_abnormal_pct=round(100 * float((z.argmax(1) == 1).mean()), 2))
            for kk in ('shape_ok', 'finite', 'labels_ok', 'ids_ok', 'smears_ok', 'ckpt_ok'):
                if not ok[kk]: problems.append(f'{ok["file"]}: {kk} failed')
            rows.append(ok)
extra = sorted(set(os.listdir(ldir)) - {r['file'] for r in rows})
R = pd.DataFrame(rows)
print(f'manifest: {len(man)} images, {int(man.label_idx.sum())} Abnormal, {man.smear_id.nunique()} smears')
print(f'logit files verified: {len(R)} of 50; extra files: {extra}')
if logs: print('logs:', sorted(os.listdir(logs)))
print(R[['file', 'n', 'pred_abnormal_pct']].to_string(index=False))
print('PROBLEMS:' if problems else 'ALL CHECKS PASSED', *problems, sep='\n')
sys.exit(1 if problems else 0)
