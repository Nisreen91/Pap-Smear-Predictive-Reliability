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
revision/
  scripts/   Analyses added during the Cancers minor revision (v1.1); see 'Revision analyses (v1.1)'
  results/   Reference outputs of those analyses (A1 to A8, A10 to A13)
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
- **Statistics (v1.0, original submission):** corrected resampled t-test (Nadeau and Bengio; test/train ratio 0.25) with Holm adjustment within each comparison. All comparisons are exploratory.
  In v1.1 (revision), the primary inference is a paired cluster bootstrap with BCa intervals; see [Revision analyses (v1.1)](#revision-analyses-v11).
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

## Revision analyses (v1.1)

Release **v1.0** is the version that accompanied the original submission. Release **v1.1** adds the analyses run for the minor revision requested by the reviewers of *Cancers*. Everything from v1.0 is unchanged: the training code, data, original analysis scripts and the reference results in `results/`. No model was retrained. The revision scripts import the original modules in `analysis/` without modifying them, and they reuse the same temperatures, probabilities, thresholds and metric definitions.

### Statistical inference

The revision replaced the corrected resampled t-test with a **paired cluster bootstrap** as the primary inference method. All configurations are compared on the same resamples.

- **Herlev:** the five training seeds are resampled, and the test images are resampled within each fold. The data partitions are held fixed. Image draws use `numpy.random.default_rng(20261217)` (one stream per fold, in fold order), and seed draws use `default_rng(20261218)`.
- **APACC:** the five training seeds and the 20 test smears are resampled. Smear draws use `default_rng(20261219)`, and seed draws use `default_rng(20261220)`.
- **Resamples and intervals:** B = 10,000. Intervals are bias-corrected and accelerated (BCa), with the acceleration estimated by the jackknife. P values are obtained by inverting the BCa interval and are floored at 2/(B+1). An interval is flagged as unstable when an adjusted quantile falls in the outer 0.1% of the replicates.
- **Multiplicity:** Holm adjustment across the ten metrics within each comparison. The hypotheses, comparison families and significance level (0.05) are those of v1.0.
- **Scope:** because the partitions are fixed, the inference reflects variability from test images (or smears) and training seeds, but not from drawing new training sets.
- **Original test kept as a sensitivity analysis:** the v1.0 test (`NB-5`) and other variants are recomputed in `a6_test_sensitivity.py`.
- **False omission rate (FOR):** undefined (NaN) when no predicted-Normal image is retained. Such evaluations are excluded from means (`a10b_apacc_referral_bca_FORnan.py`).

### Script map

All scripts are in `revision/scripts/`, and their reference outputs are in `revision/results/`. Labels such as `SN2` in script names and docstrings are working labels used during the revision. The final table and figure numbers are those of the published article.

| Script | What it computes | Reference outputs |
|---|---|---|
| `rev_common.py`, `boot_engine.py` | Shared loaders (original modules, unmodified), and the vectorised paired-bootstrap metric engine, checked against the original metric functions | (used by the scripts below) |
| `a1_selective_stats.py` | Excess AURC, paired AURC differences, effect sizes, seed-42 sensitivity | `A1/` |
| `a2_referral.py` | False negatives and denominators, target vs. realized coverage, threshold interpolation and ties, undefined FOR values | `A2/` |
| `a3_apacc_discrimination.py` | APACC sensitivity, specificity, AUROC, PR-AUC, all-Normal and constant-probability references, Abnormal-class calibration | `A3/` |
| `a4_apacc_decomposition.py` | APACC split-half analysis: local recalibration and threshold refitting (exploratory) | `A4/` |
| `a5_calibration_robustness.py` | Wider temperature search interval, ECE under nine binning schemes, reliability diagrams, member complementarity | `A5/` |
| `a5d_calfirst_wide_T.py` | Effect of the wider Swin-Tiny temperature interval on H2-CalFirst | `A5/A5d_*` |
| `a5e_complementarity_recovery.py` | Ensemble error recovery (single-member vs. shared errors) | `A5/A5e_*` |
| `a6_test_sensitivity.py`, `a6_postprocess.py`, `a6_bca.py`, `a6_report.py` | Paired cluster bootstrap for all comparisons (Herlev and APACC), BCa intervals and p values, Holm adjustment, comparison with the original test | `A6/A6_*`, `A6/A6b_*`, `A6_run.txt` |
| `a7_apacc_means_bca.py` | BCa intervals for the APACC per-configuration means | `A6/A7_*`, `A7_run.txt` |
| `a8_exclude_seed42.py` | Sensitivity analysis excluding seed 42 | `A6/A8_*`, `A8_run.txt` |
| `a10_apacc_referral_bca.py`, `a10b_apacc_referral_bca_FORnan.py` | APACC referral outcomes at the Herlev thresholds with BCa intervals (FOR as NaN in `a10b`, the reported version) | `A6/A10_*` |
| `a11_matched_coverage_curves.py` | Matched-coverage curves, Herlev and APACC | `A6/A11_*`, `A11_run.txt` |
| `a12_apacc_reference_bca.py` | APACC PR-AUC, Abnormal-class ECE and mean probability, and NLL relative to a constant-probability reference | `A6/A12_*` |
| `a13_herlev_referral_bca.py` | Herlev referral outcomes at calibration-derived thresholds with BCa intervals (reproduces the Herlev referral table) | `A6/A13_*` |
| `make_fig9_revision.py` | APACC external-validation figure with BCa intervals (revision copy of the Figure 9 code; the original script is unchanged) | `A6/fig9_*` |
| `make_figSN2_matched_coverage.py` | Matched-coverage figure | `A6/figSN2_matched_coverage_*` |
| `make_figSN2_apacc_pr_calibration.py` | APACC precision-recall and Abnormal-class calibration figure | `A6/figSN2_apacc_pr_calibration*` |
| `make_figSN3_herlev_abnormal_reliability.py` | Herlev Abnormal-class reliability diagram | `A5/figSN3_*` |

`revision/results/A7_fig/` holds an intermediate version of the APACC figure, kept for traceability. The bootstrap cache of `a3` (a pickle file) is not included, because the script recreates it.

### Running the revision analyses

Unpack the APACC logits first (see "Reproducing the results"). Then run the scripts from the repository root with these two environment variables, which tell the shared loader where the repository and the APACC logits are:

```bash
export HERLEV_REPO=$(pwd) APACC_LOGITS=$(pwd)/data/apacc_logits
S=revision/scripts; O=outputs/revision
python $S/a1_selective_stats.py $O/A1
python $S/a2_referral.py $O/A2 1000
python $S/a3_apacc_discrimination.py $O/A3 1000
python $S/a4_apacc_decomposition.py $O/A4 100
python $S/a5_calibration_robustness.py $O/A5
python $S/a5d_calfirst_wide_T.py $O/A5
python $S/a5e_complementarity_recovery.py $O/A5
python $S/make_figSN3_herlev_abnormal_reliability.py $O/A5
mkdir -p $O/A6
python $S/a6_test_sensitivity.py $O/A6 10000     # about 20 minutes on a CPU
python $S/a6_postprocess.py $O/A6
python $S/a6_bca.py $O/A6
python $S/a6_report.py $O/A6
python $S/a7_apacc_means_bca.py $O/A6           # about 7 minutes
python $S/a8_exclude_seed42.py $O/A6            # about 6 minutes
python $S/a10b_apacc_referral_bca_FORnan.py $O/A6
python $S/a11_matched_coverage_curves.py $O/A6
python $S/a12_apacc_reference_bca.py $O/A6
python $S/a13_herlev_referral_bca.py $O/A6
python $S/make_figSN2_matched_coverage.py $O/A6
python $S/make_figSN2_apacc_pr_calibration.py $O/A6
python $S/make_fig9_revision.py results/herlev results/apacc $O/A6 $O/A6/A7_apacc_means_bca.csv
```

The scripts use the package versions in `requirements.txt`. The bootstrap seeds are fixed, so the outputs should match the files in `revision/results/`.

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
