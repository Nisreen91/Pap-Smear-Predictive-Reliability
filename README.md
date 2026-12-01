# Pap-Smear-Predictive-Reliability

Code and data for the study **"Predictive Reliability in Pap Smear Cytology: Ensemble Calibration and Selective Prediction"** (Nisreen Albzour and Sarah S. Lam, Binghamton University).

The study compares two lightweight vision transformers (Swin-Tiny and TinyViT-5M) and three soft-voting ensembles. It covers binary Normal vs. Abnormal classification of single-cell Pap smear images on the Herlev dataset. The comparison looks at calibration (ECE, NLL, Brier score), selective prediction (risk-coverage curves, AURC), and confidence-based referral. The frozen Herlev models were then evaluated without any refitting on the independent APACC dataset.

## Repository structure

```
training/
  herlev_seed42_training.py                       Herlev training, seed 42 (Colab)
  herlev_multiseed_training_colab_v6_FINAL.ipynb  Herlev training, seeds 123, 456, 789, 2026 (Colab, T4 GPU)
  APACC_external_validation_inference.ipynb       Runs the 50 frozen checkpoints on the APACC test split (Colab)
analysis/
  herlev_revision_analysis.py      Temperature scaling, ensembles, metrics, referral, statistical tests (Herlev)
  export_test_predictions.py       Per-image Herlev test probabilities for all configurations and seeds
  unpack_apacc_logits.py           Writes the 50 APACC logit files from data/apacc_logits.npz
  verify_apacc_logits.py           Checks the APACC logit files against the image manifest
  external_validation_apacc.py     APACC metrics, referral at Herlev thresholds, smear-level bootstrap
figures/
  make_result_figures.py           Result figures (AURC per fold, risk-coverage, confusion matrices,
                                   reliability diagrams, APACC external validation)
data/
  herlev_fold_assignments_verified.csv   Role of every Herlev image in every fold (train / calibration / test)
  herlev_logits/seed42/                  Calibration-subset and test logits, seed 42 (20 files)
  herlev_logits/additional_seeds/        Calibration-subset and test logits, seeds 123-2026 (80 files)
  apacc_test_manifest.csv                APACC test images used (path, label, smear, MD5)
  apacc_logits.npz                       APACC logits of the 50 checkpoints (lossless float32)
results/
  herlev/   Reference outputs of the Herlev analysis
  apacc/    Reference outputs of the APACC analysis
  training_logs/   Per-run training logs of the additional-seed runs (loss, run settings, software environment)
requirements.txt            Analysis and figures (exact versions)
requirements-training.txt   Training and inference (Colab)
```

## Datasets

**Herlev.** This dataset has 917 single-cell images in seven subtypes (Jantzen et al., 2005). The three normal subtypes are mapped to Normal (242 images) and the four abnormal subtypes to Abnormal (675 images). The images are not redistributed here. `training/herlev_seed42_training.py` downloads a public copy from Kaggle (`yuvrajsinhachowdhury/herlev-dataset`). The additional-seed notebook checks that the images are byte-identical to the ones used in the study, using a per-file MD5 digest.

**APACC.** This dataset is described in Kupas et al., *Scientific Data* 11, 743 (2024), https://doi.org/10.1038/s41597-024-03596-3. It is hosted on OSF (project `fp2xe`) under CC BY 4.0. The official test split was used, with 5,826 healthy images (Normal) and 576 unhealthy images (Abnormal) from 20 smears, 6,402 images in total. The `rubbish` and `bothcells` images were excluded. The images are not redistributed here. The inference notebook downloads them from OSF and checks each file against the OSF MD5. `data/apacc_test_manifest.csv` lists every image that was used.

The shared files contain image file names, labels and model outputs only. Model checkpoints are not included because of their size.

## Methods in brief

- **Splits:** stratified 5-fold cross-validation (`random_state=42`). Within each fold, 15% of the training portion is held out as a calibration subset (stratified, `random_state=123`). The folds and calibration subsets are identical for all five training seeds (42, 123, 456, 789, 2026), which gives 25 fold-by-seed evaluations per configuration.
- **Training:** ImageNet-pretrained `swin_tiny_patch4_window7_224` and `tiny_vit_5m_224` (timm) are fine-tuned on Herlev for 15 epochs.
  - Batch 32; AdamW (lr 1e-4, weight decay 1e-4); label smoothing 0.1.
  - 2-epoch warmup followed by cosine decay.
  - Inverse-class-frequency `WeightedRandomSampler` computed within each fold's model-training subset.
- **Calibration:** temperature scaling fitted on the calibration subset by minimizing NLL (bounded search on [0.25, 5]).
- **Ensembles:**
  - H2-Uncal: average of the uncalibrated member probabilities.
  - H2-CalFirst: each member calibrated, then averaged.
  - H2-CalAfter: one temperature fitted after averaging.
- **Metrics:**
  - Discrimination: accuracy, macro-F1, AUROC, sensitivity, specificity.
  - Calibration: ECE (15 equal-width bins; also 10, 20 and 15 equal-mass bins), NLL, Brier score.
  - Selective prediction: standard empirical AURC and zero-error coverage, with confidence = maximum softmax probability.
- **Referral:** confidence thresholds are selected on the calibration subset for target coverages of 50% to 90% and applied unchanged to the test fold. Class-specific errors among retained predictions are reported with Wilson 95% intervals.
- **Statistics:** corrected resampled t-test (Nadeau and Bengio; test/train ratio 0.25) with Holm adjustment within each comparison. All comparisons are exploratory.
- **APACC:** nothing is fitted on APACC. Temperatures and referral thresholds come from each run's Herlev calibration subset. Sampling uncertainty is estimated with a smear-level bootstrap: 1,000 resamples of the 20 smears, `numpy.random.default_rng(20261129 + b)`.

## Reproducing the results

The analysis runs on a CPU from the shared logits. It needs no GPU, images or checkpoints.

```bash
pip install -r requirements.txt

# Herlev: tables, statistical tests and diagnostic figures (about 1 minute)
python analysis/herlev_revision_analysis.py --seed42_dir data/herlev_logits/seed42 \
    --multiseed_dir data/herlev_logits/additional_seeds --out outputs/herlev

# Herlev: per-image test probabilities
python analysis/export_test_predictions.py --seed42_dir data/herlev_logits/seed42 \
    --multiseed_dir data/herlev_logits/additional_seeds --folds data/herlev_fold_assignments_verified.csv \
    --out outputs/herlev/herlev_test_predictions_with_ids_5seeds.csv

# APACC: unpack and check the logits, then evaluate (about 3 minutes with 1,000 bootstrap resamples)
python analysis/unpack_apacc_logits.py data/apacc_logits.npz data/apacc_test_manifest.csv data/apacc_logits
python analysis/verify_apacc_logits.py data/apacc_logits data/apacc_test_manifest.csv
python analysis/external_validation_apacc.py --seed42_dir data/herlev_logits/seed42 \
    --multiseed_dir data/herlev_logits/additional_seeds --logits_dir data/apacc_logits --out outputs/apacc

# Figures (600-dpi PNG and PDF)
python figures/make_result_figures.py outputs/herlev outputs/apacc outputs/figures
```

With the versions in `requirements.txt`, the files in `outputs/` match the reference files in `results/`. The figures match the published figures.

The main output files are:
- `herlev_revision_results.xlsx`: per-fold metrics, paired tests, temperatures, referral and diagnostics.
- `per_fold_per_seed_metrics.csv`
- `apacc_external_validation_results.xlsx`, together with the APACC CSV files.

## Retraining from images (optional, GPU)

1. Copy this repository to Google Drive as `MyDrive/Pap-Smear-Predictive-Reliability`.
2. Run `training/herlev_seed42_training.py` in Colab, one `# CELL` block per cell. It downloads Herlev and writes `seed42_run/`, which holds the checkpoints and logits.
3. Run `training/herlev_multiseed_training_colab_v6_FINAL.ipynb` on a T4 GPU. Before training starts, it verifies:
   - the dataset digest;
   - the image order;
   - the folds and calibration subsets;
   - that the seed-42 checkpoints reproduce the saved seed-42 logits.
   It then writes `multiseed_runs/`.
4. Run `training/APACC_external_validation_inference.ipynb` to obtain the APACC logits.
5. Run the analysis above, with `--seed42_dir`, `--multiseed_dir` and `--logits_dir` pointing to the new logit folders.

GPU training is not bit-for-bit deterministic (`cudnn_deterministic` was off), so retrained models give close but not identical logits.

## Citation

If you use this code, please cite the associated article (Albzour and Lam, "Predictive Reliability in Pap Smear Cytology: Ensemble Calibration and Selective Prediction") and the Herlev and APACC dataset papers:

- Jantzen, J., Norup, J., Dounias, G., & Bjerregaard, B. (2005). Pap-smear benchmark data for pattern classification. *Nature Inspired Smart Information Systems (NiSIS)*, 1-9.
- Kupas, D., Hajdu, A., Kovacs, I., Hargitai, Z., Szombathy, Z., & Harangi, B. (2024). Annotated Pap cell images and smear slices for cell classification. *Scientific Data*, 11, 743. https://doi.org/10.1038/s41597-024-03596-3
