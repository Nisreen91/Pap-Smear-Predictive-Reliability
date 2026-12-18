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

**Herlev.** Version used: the public Kaggle copy `yuvrajsinhachowdhury/herlev-dataset`. This dataset has 917 single-cell images in seven subtypes (Jantzen et al., 2005). The three normal subtypes are mapped to Normal (242 images) and the four abnormal subtypes to Abnormal (675 images). The images are not redistributed here. `training/herlev_seed42_training.py` downloads this copy. The additional-seed notebook checks that the images are byte-identical to the ones used in the study, using a per-file MD5 digest.

**APACC.** This dataset is described in Kupas et al., *Scientific Data* 11, 743 (2024), https://doi.org/10.1038/s41597-024-03596-3. It is hosted on OSF (project `fp2xe`) under CC BY 4.0. Version used: the official test split defined by the dataset authors, which has 18,595 images from 20 smears. Its 5,826 healthy images (Normal) and 576 unhealthy images (Abnormal) were analyzed, 6,402 images in total. The 11,757 `rubbish` and 436 `bothcells` images were excluded because neither maps to a single binary label, and no predictions were generated for them. The images are not redistributed here. The inference notebook downloads them from OSF and checks each file against the OSF MD5. `data/apacc_test_manifest.csv` lists every image that was used.

The shared files contain image file names, labels and model outputs only. Model checkpoints are not included because of their size.

## Methods in brief

- **Splits:** stratified 5-fold cross-validation (`random_state=42`). Folds are indexed 0 to 4 in file names and CSV files and numbered 1 to 5 in the article (index 1 is fold 2). Within each fold, 15% of the training portion is held out as a calibration subset (stratified, `random_state=123`). The folds and calibration subsets are identical for all five training seeds (42, 123, 456, 789, 2026), which gives 25 fold-by-seed evaluations per configuration.
- **Training:** ImageNet-pretrained `swin_tiny_patch4_window7_224` and `tiny_vit_5m_224` (timm) are fine-tuned on Herlev for 15 epochs.
  - Batch 32; AdamW (lr 1e-4, weight decay 1e-4); label smoothing 0.1.
  - 2-epoch warmup followed by cosine decay.
  - Inverse-class-frequency `WeightedRandomSampler` computed within each fold's model-training subset.
  - A single fixed hyperparameter configuration was used for all runs. There was no hyperparameter search, no early stopping and no checkpoint selection; the final-epoch weights were saved and used.
- **Seed-42 runs (documentation limits):** the original seed-42 runs used the same training code, hyperparameters, data augmentation and timm pretrained initialization procedure as the other seeds. Their software versions, hardware, pretrained checkpoint identifiers and per-epoch logs were not recorded, so identical pretrained weights cannot be confirmed. Per-run training logs in `results/training_logs/` exist for the 40 additional-seed runs only. A sensitivity analysis excluding seed 42 is provided (`a8_exclude_seed42.py`, Supplementary Table SN2).
- **Calibration:** temperature scaling fitted on the calibration subset by minimizing NLL (bounded search on [0.25, 5]).
- **Ensembles:**
  - H2-Uncal: average of the uncalibrated member probabilities.
  - H2-CalFirst: each member calibrated, then averaged.
  - H2-CalAfter: one temperature fitted after averaging.
- **Metrics:**
  - Discrimination: accuracy, macro-F1, AUROC, sensitivity, specificity.
  - Calibration: ECE (15 equal-width bins; also 10, 20 and 15 equal-mass bins, and nine binning schemes in the revision), NLL, Brier score. The Brier score is summed over both classes (range 0 to 2), which is twice the binary Brier score of the Abnormal-class probability.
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

With the versions in `requirements.txt`, the files in `outputs/` match the reference files in `results/`; Excel workbooks differ only in their creation timestamp. The figures match the published figures.

The main output files are:
- `herlev_revision_results.xlsx`: per-fold metrics, paired tests, temperatures, referral and diagnostics.
- `per_fold_per_seed_metrics.csv`
- `apacc_external_validation_results.xlsx`, together with the APACC CSV files.

## Revision analyses (v1.1)

Release **v1.0** is the version that accompanied the original submission. Release **v1.1** adds the analyses run for the minor revision requested by the reviewers of *Cancers*. Everything from v1.0 is unchanged except the single correction described below: the training code, data, original analysis scripts and the reference results in `results/`. No model was retrained, and no new experiment was run. The v1.0 release keeps the files exactly as they accompanied the original submission. The revision scripts import the original modules in `analysis/` without modifying them, and they reuse the same temperatures, probabilities, thresholds and metric definitions.

### Statistical inference

The revision replaced the corrected resampled t-test with a **paired cluster bootstrap** as the primary inference method. All configurations are compared on the same resamples.

- **Herlev:** the five training seeds are resampled, and the test images are resampled within each fold. The data partitions are held fixed. Image draws use `numpy.random.default_rng(20261217)` (one stream per fold, in fold order), and seed draws use `default_rng(20261218)`.
- **APACC:** the five training seeds and the 20 test smears are resampled. Smear draws use `default_rng(20261219)`, and seed draws use `default_rng(20261220)`.
- **Resamples and intervals:** B = 10,000. Intervals are bias-corrected and accelerated (BCa), with the acceleration estimated by the jackknife. P values are obtained by inverting the BCa interval and are floored at 2/(B+1). An interval is flagged as unstable when an adjusted quantile falls in the outer 0.1% of the replicates.
- **Multiplicity:** Holm adjustment across the ten metrics within each comparison. The hypotheses, comparison families and significance level (0.05) are those of v1.0.
- **Scope:** because the partitions are fixed, the inference reflects variability from test images (or smears) and training seeds, but not from drawing new training sets.
- **Original test kept as a sensitivity analysis:** the v1.0 test (`NB-5`) and other variants are recomputed in `a6_test_sensitivity.py`.
- **False omission rate (FOR):** undefined (NaN) when no predicted-Normal image is retained. Such evaluations are excluded from means (see the correction below and `a10b_apacc_referral_bca_FORnan.py`).

### Correction in v1.1: undefined false omission rate

In v1.0, `analysis/external_validation_apacc.py` divided by `max(1, retained predicted-Normal count)`, so an evaluation that retained no predicted-Normal image received an FOR of 0. This happened once on APACC: H2-CalFirst at the 50% target, seed 42, fold 2 (fold index 1 in the files). In v1.1, FOR is stored as NaN (a blank cell in the CSV) in that case, and means skip it. The mean FOR of H2-CalFirst at the 50% target is therefore 4.22% over the 24 evaluations in which FOR is defined (v1.0: 4.05% over 25, counting the undefined value as 0); see Supplementary Table S12. No other value changed. No Herlev evaluation had an empty predicted-Normal group.

Files changed by this correction:
- `analysis/external_validation_apacc.py`: one line (FOR is NaN when the denominator is 0).
- `results/apacc/apacc_referral_per_unit.csv`: one cell (row seed 42, fold 1, H2-CalFirst, target 0.5) is now blank.
- `results/apacc/apacc_external_validation_results.xlsx`: the same cell in `Referral_perUnit`, and the corresponding mean in `Referral_summary`.
- `revision/scripts/a3_apacc_discrimination.py`: its comparison of the two conventions now recomputes the v1.0 convention explicitly, so its output is unchanged.

### Script map

All scripts are in `revision/scripts/`, and their reference outputs are in `revision/results/`. Labels such as `SN2` in script, file and sheet names are working labels used during the revision and do not always match the article numbering (for example, `figSN2_matched_coverage` is Figure N1, and the sheets `TableSN1_Herlev` and `TableSN2_APACC` correspond to Supplementary Tables S8 and SN1). The table under "Article tables and figures" gives the final correspondence.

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

`revision/results/A7_fig/` holds an intermediate version of the APACC figure, kept for traceability. In the final v1.1 check, `revision/results/A6/A7_apacc_unit_points.csv` was regenerated with the current script; the earlier copy had an extra `zero_err_cov` column, identical to the one in `results/apacc/apacc_per_unit_metrics.csv`. The bootstrap cache of `a3` (a pickle file) is not included, because the script recreates it.

### Article tables and figures

Outputs are written to the folders given on the command lines in this README; `results/` and `revision/results/` hold the reference copies.

| Article item | Script | Reference output |
|---|---|---|
| Figures 1, 2, 4 and Table 9 | Conceptual; not generated by code | n.a. |
| Tables 1 to 3, Figure 3 | Dataset description (counts in `data/herlev_fold_assignments_verified.csv` and `data/apacc_test_manifest.csv`; images are not redistributed) | n.a. |
| Tables 4, 5 and 7 | `analysis/herlev_revision_analysis.py` | `results/herlev/herlev_revision_results.xlsx` (`Summary_mean_SD`, `Temperature_summary`), `per_fold_per_seed_metrics.csv` |
| Table 6 | `analysis/herlev_revision_analysis.py` | `herlev_revision_results.xlsx` (`Referral_devThresholds`) |
| Figures 5 to 8 | `figures/make_result_figures.py` | figure files written to the output folder |
| Table 8 | `analysis/external_validation_apacc.py`; BCa intervals from `a7_apacc_means_bca.py` | `results/apacc/`, `revision/results/A6/A7_apacc_means_bca.csv` |
| Figure 9 | `make_fig9_revision.py` (writes `fig9_apacc_external_validation.*`) | `revision/results/A6/fig9_apacc_external_validation_revised.*` |
| Figure N1 | `a11_matched_coverage_curves.py`, `make_figSN2_matched_coverage.py` | `revision/results/A6/A11_*`, `figSN2_matched_coverage_curves.*` |
| Tables S1, S3, S4, S9 and S10 | `analysis/herlev_revision_analysis.py` | `herlev_revision_results.xlsx`, `per_fold_per_seed_metrics.csv` |
| Table S2 | `analysis/herlev_revision_analysis.py` (temperatures); subset sizes from `data/herlev_fold_assignments_verified.csv` | `herlev_revision_results.xlsx` (`Temperatures`) |
| Tables S5, S6 and S7 | `analysis/herlev_revision_analysis.py` | `herlev_revision_results.xlsx` (`Referral_perFold`, `Disagreement`, `Conf_correct_incorrect`, `Selection_*`) |
| Table S8 (Herlev paired comparisons) | `a6_test_sensitivity.py`, `a6_postprocess.py`, `a6_bca.py`, `a6_report.py` | `revision/results/A6/A6_herlev_methods.csv`, `A6_statistical_test_sensitivity.xlsx` (`TableSN1_Herlev`) |
| Table S11 | `analysis/external_validation_apacc.py`, `a7_apacc_means_bca.py` | `results/apacc/`, `revision/results/A6/A7_*` |
| Table S12 | `analysis/external_validation_apacc.py` (FOR corrected in v1.1) | `results/apacc/apacc_external_validation_results.xlsx` (`Referral_summary`), `apacc_referral_per_unit.csv` |
| Table SN1 (APACC paired comparisons) | the `a6_*` scripts | `revision/results/A6/A6_apacc_methods.csv`, `A6_statistical_test_sensitivity.xlsx` (`TableSN2_APACC`) |
| Table SN2 | `a8_exclude_seed42.py` | `revision/results/A6/A8_*` |
| Table SN3 and Figure SN1 | `a1_selective_stats.py`; BCa intervals of the excess-AURC differences from the `a6_*` scripts | `revision/results/A1/`, `A6/A6_herlev_methods.csv` |
| Table SN4 | `a10b_apacc_referral_bca_FORnan.py` | `revision/results/A6/A10_apacc_referral_bca_FORnan.csv` |
| Table SN5 | `a11_matched_coverage_curves.py` | `revision/results/A6/A11_*`, `A10_apacc_matched_coverage_FORnan.csv` |
| Table SN6 and Figure SN2 | `a12_apacc_reference_bca.py`, `a3_apacc_discrimination.py`, `make_figSN2_apacc_pr_calibration.py` | `revision/results/A6/A12_*`, `A3/`, `A6/figSN2_apacc_pr_calibration.*` |
| Table SN7 | `a4_apacc_decomposition.py` | `revision/results/A4/` |
| Table SN8 | `a5_calibration_robustness.py`, `a5d_calfirst_wide_T.py` | `revision/results/A5/` (`Temp_bound_summary`, `Temp_at_bound_units`, `A5d_*`) |
| Table SN9 | `a5_calibration_robustness.py`, `a5e_complementarity_recovery.py` | `revision/results/A5/` (`Complementarity_*`, `A5e_*`) |
| Table SN10 | `a5_calibration_robustness.py` | `revision/results/A5/` (`ECE_conf_by_scheme`, `Mean_ECE_order`) |
| Figure SN3 | `make_figSN3_herlev_abnormal_reliability.py` | `revision/results/A5/figSN3_*` |
| Table SN11 | `a13_herlev_referral_bca.py` | `revision/results/A6/A13_herlev_referral_bca.csv` |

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
