# -*- coding: utf-8 -*-
"""
Herlev training, seed 42 (Google Colab)
=======================================
Trains Swin-Tiny and TinyViT-5M on Herlev (binary Normal vs. Abnormal) with stratified
5-fold cross-validation, training seed 42. For each fold, 15% of the training portion is held
out (stratified) as the calibration subset; the test fold is used only for evaluation.
Saves, per (model, fold), the checkpoint and the calibration-subset and test-fold logits.

These are the seed-42 runs used in the paper. Seeds 123, 456, 789 and 2026 were trained with
training/herlev_multiseed_training_colab_v6_FINAL.ipynb using the same folds, calibration
subsets and hyperparameters. All analysis is in analysis/.

Run as a sequence of Colab cells (each "# CELL N" block is one cell) on a GPU runtime.
Outputs are written to DRIVE_BASE on Google Drive.
"""

# =============================================================================
# CELL 1 — Setup, imports, Drive mount, config
# =============================================================================
get_ipython().system('pip install timm --quiet')

import os, json, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.amp import autocast, GradScaler
from torchvision import transforms
from PIL import Image
import timm
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from google.colab import drive
drive.mount('/content/drive')

DRIVE_BASE = '/content/drive/MyDrive/Pap-Smear-Predictive-Reliability/seed42_run'
os.makedirs(DRIVE_BASE, exist_ok=True)
CKPT_DIR   = f'{DRIVE_BASE}/checkpoints'
RESULT_DIR = f'{DRIVE_BASE}/results'
FIG_DIR    = f'{DRIVE_BASE}/figures'
for d in [CKPT_DIR, RESULT_DIR, FIG_DIR]:
    os.makedirs(d, exist_ok=True)

HERLEV_ROOT = f'{DRIVE_BASE}/herlev'

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
AMP_ENABLED = (DEVICE.type == 'cuda')
print("Device:", DEVICE, "| Mixed precision enabled:", AMP_ENABLED)

# True retrains and overwrites existing runs; False skips runs that are already complete.
FORCE_RETRAIN = True

CONFIG = {
    'batch_size': 32,
    'epochs': 15,
    'lr': 1e-4,
    'weight_decay': 1e-4,
    'label_smoothing': 0.1,
    'warmup_epochs': 2,
    'n_folds': 5,
    'cv_seed': 42,
    'img_size': 224,
    'calib_fraction': 0.15,
    'calib_seed': 123,
    'risk_coverage_points': 100,
}

# Small, focused candidate pool — 2 models (best single vs. Hybrid-2 only)
CANDIDATE_MODELS = ['swin_tiny_patch4_window7_224', 'tiny_vit_5m_224']
PRETTY_NAMES = {
    'swin_tiny_patch4_window7_224': 'Swin-Tiny',
    'tiny_vit_5m_224': 'TinyViT-5M',
}

CLASSES = ['Normal', 'Abnormal']
N_CLASSES = len(CLASSES)

HERLEV_CLASS_FOLDER_MAP = {
    'normal_superficiel':   'Normal',
    'normal_intermediate':  'Normal',
    'normal_columnar':      'Normal',
    'light_dysplastic':     'Abnormal',
    'moderate_dysplastic':  'Abnormal',
    'severe_dysplastic':    'Abnormal',
    'carcinoma_in_situ':    'Abnormal',
}

def is_image_file(fname):
    return fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

print("Setup complete. Config:", CONFIG, "| FORCE_RETRAIN =", FORCE_RETRAIN)

# =============================================================================
# CELL 2 — Download Herlev (idempotent — skips if already on Drive)
# =============================================================================

def download_herlev():
    if os.path.exists(HERLEV_ROOT) and any(
        os.path.isdir(os.path.join(HERLEV_ROOT, d)) for d in os.listdir(HERLEV_ROOT)
    ):
        print(f"Herlev already present at {HERLEV_ROOT} — skipping download.")
        return
    print(f"Downloading Herlev into Drive at {HERLEV_ROOT} ...")
    os.makedirs(HERLEV_ROOT, exist_ok=True)
    ret = os.system('kaggle datasets download -d yuvrajsinhachowdhury/herlev-dataset -p /content')
    zip_path = '/content/herlev-dataset.zip'
    if ret != 0 or not os.path.exists(zip_path):
        raise RuntimeError(
            "Kaggle download failed. Verify the dataset slug is still correct "
            "(search 'Herlev dataset' on kaggle.com)."
        )
    os.system(f'cd {HERLEV_ROOT} && unzip -oq {zip_path}')
    os.remove(zip_path)
    print(f"Herlev extracted to {HERLEV_ROOT}.")

download_herlev()

# =============================================================================
# CELL 3 — Load dataset from BOTH provided train/ and test/ splits, combine
# into ONE dataframe, and validate the combined total against the known
# Herlev size. The provided train/test split is NOT used as our evaluation
# split — we run our own stratified 5-fold CV on the combined data instead.
# =============================================================================

EXPECTED_HERLEV_TOTAL = 917  # known total across all 7 native subtypes
EXPECTED_TOTAL_TOLERANCE = 0.90  # flag if combined total is below 90% of this

def find_all_folder_occurrences(root, name):
    """Returns EVERY directory under root named `name`, not just the first
    match: each class folder exists under both train/ and test/, and both
    must be loaded."""
    matches = []
    for dirpath, dirnames, _ in os.walk(root):
        if name in dirnames:
            matches.append(os.path.join(dirpath, name))
    return matches

def infer_split_origin(path):
    """Labels a folder path as 'train', 'test', or 'unknown' based on
    whether a path component literally named train/Train or test/Test
    appears above the class folder. Used only for reporting counts by
    split — NOT for constructing an evaluation split."""
    parts = [p.lower() for p in path.split(os.sep)]
    if 'train' in parts:
        return 'train'
    if 'test' in parts:
        return 'test'
    return 'unknown'

def load_herlev_index():
    rows = []
    per_folder_occurrences = {}

    for folder_name in HERLEV_CLASS_FOLDER_MAP:
        occurrences = find_all_folder_occurrences(HERLEV_ROOT, folder_name)
        per_folder_occurrences[folder_name] = occurrences

    missing = [k for k, v in per_folder_occurrences.items() if len(v) == 0]
    if missing:
        print("Top-level structure under HERLEV_ROOT:")
        for dirpath, dirnames, filenames in os.walk(HERLEV_ROOT):
            depth = dirpath.replace(HERLEV_ROOT, '').count(os.sep)
            if depth <= 4:
                print('  ' * depth + os.path.basename(dirpath) + '/')
        raise ValueError(
            f"HERLEV_CLASS_FOLDER_MAP does not match any folders on disk for: {missing}. "
            "Inspect the printed structure above and update the map."
        )

    for folder_name, canonical_label in HERLEV_CLASS_FOLDER_MAP.items():
        for cls_dir in per_folder_occurrences[folder_name]:
            split_origin = infer_split_origin(cls_dir)
            for fname in sorted(os.listdir(cls_dir)):
                if is_image_file(fname):
                    rows.append({
                        'filepath': os.path.join(cls_dir, fname),
                        'label': canonical_label,
                        'subtype': folder_name,
                        'split_origin': split_origin,
                    })

    df = pd.DataFrame(rows)
    df['label_idx'] = df['label'].map({c: i for i, c in enumerate(CLASSES)})

    # Report counts separately for train, test, and combined, so it's
    # immediately visible whether both splits actually contributed data.
    print("=== Herlev loading report ===")
    for split_name in ['train', 'test', 'unknown']:
        n_split = (df['split_origin'] == split_name).sum()
        if n_split > 0:
            print(f"  {split_name}: {n_split} images")
    print(f"  COMBINED TOTAL: {len(df)} images")
    print("\nCombined class distribution:")
    print(df['label'].value_counts())
    print("\nCombined subtype distribution:")
    print(df['subtype'].value_counts())

    # Sanity check: fail loudly rather than silently proceeding with a
    # partial dataset.
    min_acceptable = int(EXPECTED_HERLEV_TOTAL * EXPECTED_TOTAL_TOLERANCE)
    if len(df) < min_acceptable:
        print(f"\nFull folder tree under {HERLEV_ROOT} (for diagnosis):")
        for dirpath, dirnames, filenames in os.walk(HERLEV_ROOT):
            depth = dirpath.replace(HERLEV_ROOT, '').count(os.sep)
            n_imgs = sum(1 for f in filenames if is_image_file(f))
            marker = f" ({n_imgs} images)" if n_imgs else ""
            print('  ' * depth + os.path.basename(dirpath) + '/' + marker)
        raise RuntimeError(
            f"Combined Herlev total ({len(df)}) is far below the expected size "
            f"(~{EXPECTED_HERLEV_TOTAL}, minimum acceptable {min_acceptable}). "
            "This usually means only one of the train/test splits was found, or "
            "some class folders were not located. See the folder tree printed "
            "above and check HERLEV_CLASS_FOLDER_MAP / HERLEV_ROOT."
        )

    print(f"\nCombined total ({len(df)}) is within expected range of ~{EXPECTED_HERLEV_TOTAL}. Proceeding.")
    return df

herlev_df = load_herlev_index()

# =============================================================================
# CELL 4 — Dataset class, transforms, WeightedRandomSampler construction
# =============================================================================

def build_train_transform(img_size=224):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

def build_eval_transform(img_size=224):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

class HerlevDataset(Dataset):
    def __init__(self, df, transform):
        self.paths = df['filepath'].tolist()
        self.labels = df['label_idx'].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        return self.transform(img), int(self.labels[idx])

def make_weighted_sampler(labels):
    """Inverse-frequency class weighting -> per-sample weight for
    WeightedRandomSampler. NOTE: this changes each sample's SAMPLING
    PROBABILITY during training (Herlev is skewed toward Abnormal, 675 vs.
    242); it does not alter the underlying dataset or its true class
    distribution. Reported as 'class distribution and sampling weights'."""
    labels = np.asarray(labels)
    class_counts = np.bincount(labels, minlength=N_CLASSES)
    class_weights = 1.0 / np.clip(class_counts, 1, None)
    sample_weights = class_weights[labels]
    return WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True,
    )

print("Dataset/transform utilities ready.")
print("Class counts (for reference):", np.bincount(herlev_df['label_idx'], minlength=N_CLASSES))

# =============================================================================
# CELL 5 — Training loop for a single model / fold (calibration-leakage-safe)
# =============================================================================

def train_one_fold(model_name, train_df, test_df, fold_idx, seed):
    set_seed(seed)
    ckpt_path        = f'{CKPT_DIR}/{model_name}__fold{fold_idx}.pt'
    calib_logit_path = f'{RESULT_DIR}/{model_name}__fold{fold_idx}__calib_logits.json'
    test_logit_path  = f'{RESULT_DIR}/{model_name}__fold{fold_idx}__test_logits.json'

    if (not FORCE_RETRAIN) and os.path.exists(ckpt_path) \
            and os.path.exists(calib_logit_path) and os.path.exists(test_logit_path):
        print(f"  [{model_name} fold{fold_idx}] already trained — skipping (FORCE_RETRAIN=False).")
        return

    train_sub_df, calib_sub_df = train_test_split(
        train_df,
        test_size=CONFIG['calib_fraction'],
        stratify=train_df['label_idx'],
        random_state=CONFIG['calib_seed'],
    )
    train_sub_df = train_sub_df.reset_index(drop=True)
    calib_sub_df = calib_sub_df.reset_index(drop=True)

    train_ds = HerlevDataset(train_sub_df, build_train_transform(CONFIG['img_size']))
    calib_ds = HerlevDataset(calib_sub_df, build_eval_transform(CONFIG['img_size']))
    test_ds  = HerlevDataset(test_df,      build_eval_transform(CONFIG['img_size']))

    sampler = make_weighted_sampler(train_sub_df['label_idx'].tolist())
    train_loader = DataLoader(train_ds, batch_size=CONFIG['batch_size'], sampler=sampler, num_workers=2)
    calib_loader = DataLoader(calib_ds, batch_size=CONFIG['batch_size'], shuffle=False, num_workers=2)
    test_loader  = DataLoader(test_ds,  batch_size=CONFIG['batch_size'], shuffle=False, num_workers=2)

    model = timm.create_model(model_name, pretrained=True, num_classes=N_CLASSES).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG['lr'], weight_decay=CONFIG['weight_decay'])
    criterion = nn.CrossEntropyLoss(label_smoothing=CONFIG['label_smoothing'])

    total_steps = CONFIG['epochs'] * len(train_loader)
    warmup_steps = CONFIG['warmup_epochs'] * len(train_loader)
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + np.cos(np.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = GradScaler(device=DEVICE.type, enabled=AMP_ENABLED)

    model.train()
    for epoch in range(CONFIG['epochs']):
        epoch_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            with autocast(device_type=DEVICE.type, enabled=AMP_ENABLED):
                logits = model(imgs)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            epoch_loss += loss.item()
        print(f"  [{model_name} fold{fold_idx}] epoch {epoch+1}/{CONFIG['epochs']} "
              f"loss={epoch_loss/len(train_loader):.4f}")

    def collect_logits(loader):
        model.eval()
        all_logits, all_labels = [], []
        with torch.no_grad():
            for imgs, labels in loader:
                imgs = imgs.to(DEVICE)
                with autocast(device_type=DEVICE.type, enabled=AMP_ENABLED):
                    logits = model(imgs)
                all_logits.append(logits.float().cpu().numpy())
                all_labels.append(labels.numpy())
        return np.concatenate(all_logits), np.concatenate(all_labels)

    calib_logits, calib_labels = collect_logits(calib_loader)
    test_logits, test_labels   = collect_logits(test_loader)

    torch.save(model.state_dict(), ckpt_path)
    with open(calib_logit_path, 'w') as f:
        json.dump({'y_logit': calib_logits.tolist(), 'y_true': calib_labels.tolist()}, f)
    with open(test_logit_path, 'w') as f:
        json.dump({'y_logit': test_logits.tolist(), 'y_true': test_labels.tolist()}, f)

    del model
    torch.cuda.empty_cache()
    print(f"  [{model_name} fold{fold_idx}] saved checkpoint + calibration logits "
          f"({len(calib_labels)} samples) + held-out test logits ({len(test_labels)} samples).")

print("Training function ready (calibration-leakage-safe).")

# =============================================================================
# CELL 6 — Run stratified 5-fold CV training for both candidate models
# =============================================================================

skf = StratifiedKFold(n_splits=CONFIG['n_folds'], shuffle=True, random_state=CONFIG['cv_seed'])
fold_indices = list(skf.split(herlev_df['filepath'], herlev_df['label_idx']))

print(f"Training {len(CANDIDATE_MODELS)} models x {CONFIG['n_folds']} folds "
      f"= {len(CANDIDATE_MODELS) * CONFIG['n_folds']} runs. FORCE_RETRAIN={FORCE_RETRAIN}")

for model_name in CANDIDATE_MODELS:
    for fold_idx, (train_idx, test_idx) in enumerate(fold_indices):
        train_df = herlev_df.iloc[train_idx].reset_index(drop=True)
        test_df  = herlev_df.iloc[test_idx].reset_index(drop=True)
        train_one_fold(model_name, train_df, test_df, fold_idx, seed=CONFIG['cv_seed'])

print("\nAll training runs complete (or already existed).")
