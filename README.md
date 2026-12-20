# Pap-Smear-Predictive-Reliability

Code and data for the study **"Predictive Reliability in Pap Smear Cytology: Ensemble Calibration and Selective Prediction"** (Nisreen Albzour and Sarah S. Lam, Binghamton University).

The study compares two lightweight vision transformers (Swin-Tiny and TinyViT-5M) and three soft-voting ensembles. It covers binary Normal vs. Abnormal classification of single-cell Pap smear images on the Herlev dataset. The comparison looks at calibration (ECE, NLL, Brier score), selective prediction (risk-coverage curves, AURC), and confidence-based referral. The frozen Herlev models were then evaluated without any refitting on the independent APACC dataset.

Release **v1.2** is the consolidated codebase of the published article. One command reproduces every reported table, figure and number from the saved model outputs (see [Reproducing the results](#reproducing-the-results)).

## Repository structure

```
run_all.sh                         Runs the complete analysis pipeline (CPU) and writes every output to outputs/
training/
  herlev_seed42_training.py                       Herlev training, seed 42 (Colab)
  herlev_multiseed_training_colab_v6_FINAL.ipynb  Herlev training, seeds 123, 456, 789, 2026 (Colab, T4 GPU)
  APACC_external_validation_inference.ipynb       Runs the 50 frozen checkpoints on the APACC test split (Colab)
analysis/
  herlev_analysis.py               Primary Herlev pipeline: temperature scaling, ensembles, metrics, referral thresholds
  apacc_external_validation.py     Primary APACC pipeline: frozen Herlev temperatures and thresholds applied to APACC
  export_test_predictions.py       Per-image Herlev test probabilities for all configurations and seeds
  unpack_apacc_logits.py           Writes the 50 APACC logit files from data/apacc_logits.npz
  verify_apacc_logits.py           Checks the APACC logit files against the image manifest
  common/
    loaders.py                     Shared loaders (imports the two primary pipelines) and helper metrics
    bootstrap_metrics.py           Vectorised paired-bootstrap metric engine (checked against the primary metric functions)
  statistics/
    paired_bootstrap.py            Paired cluster bootstrap for all comparisons, Herlev and APACC (and the v1.0 corrected t-test)
    bootstrap_pvalue_rules.py      Percentile-inversion p values (diagnostic)
    bca_inference.py               BCa intervals and BCa-inverted p values (reported inference)
    statistics_report.py           Supplementary Tables S8 and S13; inference-method comparison
    exclude_seed42.py              Sensitivity analysis without seed 42 (Table S14)
    selective_prediction.py        Excess AURC and paired AURC differences (Table S15, Figure S1)
  herlev/
    referral_diagnostics.py        False negatives, target vs. realized coverage, Kolmogorov-Smirnov tests, quantile rule
    referral_bca.py                Referral outcomes with BCa intervals (Table S23)
    calibration_robustness.py      Wider temperature interval, ECE binning schemes, member complementarity (Tables S20 to S22)
    calfirst_wider_bounds.py       Wider Swin-Tiny temperature interval and H2-CalFirst (Table S20)
    ensemble_error_recovery.py     Errors corrected by the ensembles (Table S21)
  apacc/
    discrimination_calibration.py  Sensitivity, specificity, PR-AUC, descriptive references, Abnormal-class calibration
    reference_bca.py               PR-AUC, Abnormal-class ECE and NLL vs. a constant reference, with BCa intervals (Table S18)
    configuration_means_bca.py     BCa intervals for the per-configuration means (Table 8, Table S11, Figure 9)
    referral_bca.py                Referral outcomes with BCa intervals and leave-one-smear-out analysis (Table S16)
    matched_coverage.py            Matched-coverage curves (Figure 10, Table S17)
    split_half_recalibration.py    Split-half local recalibration, threshold refitting and constant reference (Table S19)
figures/
  result_figures.py                Figures 5 to 8
  fig9_apacc_external_validation.py, fig10_matched_coverage.py, figS2_apacc_pr_calibration.py, figS3_herlev_abnormal_reliability.py
data/
  herlev_fold_assignments_verified.csv   Role of every Herlev image in every fold (train / calibration / test)
  herlev_logits/seed42/                  Calibration-subset and test logits, seed 42 (20 files)
  herlev_logits/additional_seeds/        Calibration-subset and test logits, seeds 123-2026 (80 files)
  apacc_test_manifest.csv                APACC test images used (path, label, smear, MD5)
  apacc_logits.npz                       APACC logits of the 50 checkpoints (lossless float32)
results/                           Reference copies of every output of run_all.sh, in the same layout as outputs/
  herlev/   apacc/                 Primary results, with one subfolder per additional analysis
  statistics/                      Paired comparisons, BCa inference, seed-42 sensitivity, excess AURC
  figures/                         Figures 5 to 10, S2 and S3
  training_logs/                   Per-run training logs of the additional-seed runs (loss, run settings, software environment)
requirements.txt            Analysis and figures (exact versions)
requirements-training.txt   Training and inference (Colab)
```

## Datasets

**Herlev.** Version used: the public Kaggle copy `yuvrajsinhachowdhury/herlev-dataset`. This dataset has 917 single-cell images in seven subtypes (Jantzen et al., 2005). The three normal subtypes are mapped to Normal (242 images) and the four abnormal subtypes to Abnormal (675 images). The images are not redistributed here. `training/herlev_seed42_training.py` downloads this copy. The additional-seed notebook checks that the images are byte-identical to the ones used in the study, using a per-file MD5 digest.

**APACC.** This dataset is described in Kupas et al., *Scientific Data* 11, 743 (2024), https://doi.org/10.1038/s41597-024-03596-3. It is hosted on OSF (project `fp2xe`) under CC BY 4.0. Version used: the official test split defined by the dataset authors, which has 18,595 images from 20 smears. Its 5,826 healthy images (Normal) and 576 unhealthy images (Abnormal) were analyzed, 6,402 images in total. The 11,757 `rubbish` and 436 `bothcells` images were excluded because neither maps to a single binary label; they were not downloaded, and no predictions were generated for them. The images are not redistributed here. The inference notebook downloads the 6,402 analyzed images from OSF and checks each file against its OSF MD5 checksum. `data/apacc_test_manifest.csv` lists every image that was used.

The shared files contain image file names, labels and model outputs only. Model checkpoints are not included because of their size.

## Methods in brief

- **Splits:** stratified 5-fold cross-validation (`random_state=42`). Folds are indexed 0 to 4 in file names and CSV files and numbered 1 to 5 in the article (index 1 is fold 2). Within each fold, 15% of the training portion is held out as a calibration subset (stratified, `random_state=123`). The folds and calibration subsets are identical for all five training seeds (42, 123, 456, 789, 2026), which gives 25 fold-by-seed evaluations per configuration.
- **Training:** ImageNet-pretrained `swin_tiny_patch4_window7_224` and `tiny_vit_5m_224` (timm) are fine-tuned on Herlev for 15 epochs.
  - Batch 32; AdamW (lr 1e-4, weight decay 1e-4); label smoothing 0.1.
  - 2-epoch warmup followed by cosine decay.
  - Inverse-class-frequency `WeightedRandomSampler` computed within each fold's model-training subset.
  - A single fixed hyperparameter configuration was used for all runs. There was no hyperparameter search, no early stopping and no checkpoint selection; the final-epoch weights were saved and used.
- **Seed-42 runs (documentation limits):** the original seed-42 runs used the same training code, hyperparameters, data augmentation and timm pretrained initialization procedure as the other seeds. Their software versions, hardware, pretrained checkpoint identifiers and per-epoch logs were not recorded, so identical pretrained weights cannot be confirmed. Per-run training logs in `results/training_logs/` exist for the 40 additional-seed runs only. A sensitivity analysis excluding seed 42 is provided (`analysis/statistics/exclude_seed42.py`, Table S14).
- **Calibration:** temperature scaling fitted on the calibration subset by minimizing NLL (bounded search on [0.25, 5]).
- **Ensembles:**
  - H2-Uncal: average of the uncalibrated member probabilities.
  - H2-CalFirst: each member calibrated, then averaged.
  - H2-CalAfter: one temperature fitted after averaging.
- **Metrics:**
  - Discrimination: accuracy, macro-F1, AUROC, sensitivity, specificity.
  - Calibration: ECE (15 equal-width bins; also 10, 20 and 15 equal-mass bins, and nine binning schemes in Table S22), NLL, Brier score. The Brier score is summed over both classes (range 0 to 2), which is twice the binary Brier score of the Abnormal-class probability.
  - Selective prediction: standard empirical AURC and zero-error coverage, with confidence = maximum softmax probability.
- **Referral:** confidence thresholds are selected on the calibration subset for target coverages of 50% to 90% (`numpy.quantile`, linear interpolation) and applied unchanged to the test fold and to APACC. The false omission rate (FOR) is undefined (NaN) when no predicted-Normal image is retained, and such evaluations are excluded from means.
- **Statistical inference (reported):** paired cluster bootstrap, B = 10,000.
  - Herlev: the five training seeds are resampled, and the test images are resampled within each fold, with the data partitions fixed. Image draws use `numpy.random.default_rng(20261217)` (one stream per fold, in fold order), and seed draws use `default_rng(20261218)`.
  - APACC: the five training seeds and the 20 test smears are resampled. Smear draws use `default_rng(20261219)`, and seed draws use `default_rng(20261220)`.
  - Bias-corrected and accelerated (BCa) intervals, with the acceleration estimated by the jackknife over every resampling stage. P values are obtained by inverting the BCa interval, so that each p value agrees with its interval, and are floored at 2/(B+1). An interval is flagged as unstable when an adjusted quantile falls in the outer 0.1% of the replicates.
  - Holm adjustment across the ten metrics within each comparison. The direct comparison of H2-CalAfter with H2-Uncal covers only the four calibration metrics (two ECE estimates, NLL, Brier score), with Holm adjustment across these four; their labels and confidence rankings are identical, so the other metrics do not differ.
  - Because the partitions are fixed, the inference reflects variability from test images (or smears) and training seeds, but not from drawing new training sets. All comparisons are exploratory.
  - Sensitivity to the inference method: the original corrected resampled t-test (Nadeau and Bengio; test/train ratio 0.25) on the five seed-averaged fold differences, and a centered bootstrap test on the same resamples, are reported in the notes to Tables S8 and S13 (`paired_comparisons_herlev.csv`, `paired_comparisons_apacc.csv`).
- **APACC:** nothing is fitted on APACC. Temperatures and referral thresholds come from each run's Herlev calibration subset. The primary pipeline also reports a smear-level bootstrap (1,000 resamples, `numpy.random.default_rng(20261129 + b)`); the reported intervals are the BCa intervals above.

## Reproducing the results

The analysis runs on a CPU from the shared logits. It needs no GPU, images or checkpoints.

```bash
pip install -r requirements.txt
bash run_all.sh            # writes everything to outputs/ (about 1 to 1.5 hours on 2 CPU cores)
```

`run_all.sh` runs, in order: the primary Herlev and APACC pipelines; the paired bootstrap, BCa inference and inference report; the seed-42 sensitivity and excess-AURC analyses; the Herlev and APACC analyses; and the figures. Each script can also be run on its own; its usage line is in its docstring. Scripts locate the repository from their own path; `HERLEV_REPO` and `APACC_LOGITS` override the repository root and the folder of unpacked APACC logits (default `data/apacc_logits`).

With the versions in `requirements.txt`, the files in `outputs/` match the reference copies in `results/`: CSV files and the data sheets of the Excel workbooks are identical, and the PNG figures are identical pixel for pixel. Excel files differ only in their creation timestamp. The bootstrap seeds are fixed.

## Article tables and figures

Paths are relative to `results/` (reference copies) or `outputs/` (after `run_all.sh`).

| Article item | Script | Output |
|---|---|---|
| Figures 1, 2, 4 and Table 9 | Conceptual; not generated by code | n.a. |
| Tables 1 to 3, Figure 3 | Dataset description (counts in `data/herlev_fold_assignments_verified.csv` and `data/apacc_test_manifest.csv`) | n.a. |
| Tables 4, 5 and 7 | `analysis/herlev_analysis.py` | `herlev/herlev_revision_results.xlsx` (`Summary_mean_SD`, `Temperature_summary`), `herlev/per_fold_per_seed_metrics.csv` |
| Table 6 | `analysis/herlev_analysis.py`; intervals `analysis/herlev/referral_bca.py` | `herlev/herlev_revision_results.xlsx` (`Referral_devThresholds`), `herlev/referral_bca/herlev_referral_bca.csv` |
| Figures 5 to 8 | `figures/result_figures.py` | `figures/fig5_*` to `figures/fig8_*` |
| Table 8 | `analysis/apacc_external_validation.py`; intervals `analysis/apacc/configuration_means_bca.py`; PR-AUC `analysis/apacc/discrimination_calibration.py` | `apacc/`, `apacc/configuration_means_bca/apacc_means_bca.csv` |
| Figure 9 | `figures/fig9_apacc_external_validation.py` | `figures/fig9_apacc_external_validation.*` |
| Figure 10 | `analysis/apacc/matched_coverage.py`, `figures/fig10_matched_coverage.py` | `apacc/matched_coverage/`, `figures/fig10_matched_coverage_curves.*` |
| Tables S1, S3, S4, S9 and S10 | `analysis/herlev_analysis.py` | `herlev/herlev_revision_results.xlsx`, `herlev/per_fold_per_seed_metrics.csv` |
| Table S2 | `analysis/herlev_analysis.py` (temperatures); subset sizes from `data/herlev_fold_assignments_verified.csv` | `herlev/herlev_revision_results.xlsx` (`Temperatures`) |
| Table S5 | `analysis/herlev_analysis.py`; diagnostics `analysis/herlev/referral_diagnostics.py` | `herlev/herlev_revision_results.xlsx` (`Referral_perFold`), `herlev/referral_diagnostics/` |
| Tables S6 and S7 | `analysis/herlev_analysis.py` | `herlev/herlev_revision_results.xlsx` (`Disagreement`, `Conf_correct_incorrect`, `Selection_*`) |
| Table S8 (Herlev paired comparisons, including H2-CalAfter vs. H2-Uncal) | `analysis/statistics/paired_bootstrap.py`, `bootstrap_pvalue_rules.py`, `bca_inference.py`, `statistics_report.py` | `statistics/paired_comparisons_tables.xlsx` (`Table_S8_Herlev`), `statistics/paired_comparisons_herlev.csv`, `statistics/direct_comparison_herlev.csv` |
| Table S11 | `analysis/apacc_external_validation.py`, `analysis/apacc/configuration_means_bca.py` | `apacc/`, `apacc/configuration_means_bca/` |
| Table S12 | `analysis/apacc_external_validation.py` | `apacc/apacc_external_validation_results.xlsx` (`Referral_summary`), `apacc/apacc_referral_per_unit.csv` |
| Table S13 (APACC paired comparisons) | the `analysis/statistics` scripts above | `statistics/paired_comparisons_tables.xlsx` (`Table_S13_APACC`), `statistics/paired_comparisons_apacc.csv` |
| Table S14 | `analysis/statistics/exclude_seed42.py` | `statistics/exclude_seed42.csv` |
| Table S15 and Figure S1 | `analysis/statistics/selective_prediction.py`; BCa intervals from `paired_comparisons_herlev.csv` | `statistics/selective_prediction.xlsx`, `statistics/figS1_paired_aurc_differences.*` |
| Table S16 (including the leave-one-smear-out note) | `analysis/apacc/referral_bca.py` | `apacc/referral_bca/apacc_referral_bca.csv`, `apacc/referral_bca/apacc_leave_one_smear_out.csv` |
| Table S17 | `analysis/apacc/matched_coverage.py`, `analysis/apacc/referral_bca.py` | `apacc/matched_coverage/`, `apacc/referral_bca/apacc_referral_matched_coverage.csv` |
| Table S18 and Figure S2 | `analysis/apacc/reference_bca.py`, `analysis/apacc/discrimination_calibration.py`, `figures/figS2_apacc_pr_calibration.py` | `apacc/reference_bca/`, `apacc/discrimination_calibration/`, `figures/figS2_*` |
| Table S19 (including the constant reference) | `analysis/apacc/split_half_recalibration.py` | `apacc/split_half_recalibration/` (`Summary_mean`, `Split_percentiles`, `Constant_reference`, `Versus_constant_reference`) |
| Table S20 | `analysis/herlev/calibration_robustness.py`, `analysis/herlev/calfirst_wider_bounds.py` | `herlev/calibration_robustness/` (`Temp_bound_summary`, `Temp_at_bound_units`, `calfirst_wider_bounds_*`) |
| Table S21 | `analysis/herlev/calibration_robustness.py`, `analysis/herlev/ensemble_error_recovery.py` | `herlev/calibration_robustness/` (`Complementarity_*`, `ensemble_error_recovery_per_unit.csv`) |
| Table S22 | `analysis/herlev/calibration_robustness.py` | `herlev/calibration_robustness/calibration_robustness.xlsx` (`ECE_conf_by_scheme`, `Mean_ECE_order`) |
| Table S23 | `analysis/herlev/referral_bca.py` | `herlev/referral_bca/herlev_referral_bca.csv` |
| Figure S3 | `figures/figS3_herlev_abnormal_reliability.py` | `figures/figS3_*` |
| Kolmogorov-Smirnov tests (Section 4) | `analysis/herlev/referral_diagnostics.py` | `herlev/referral_diagnostics/referral_diagnostics.xlsx` (`Gap90_summary`, `Gap90_perUnit`) |

## Release history

- **v1.0** accompanied the original submission (statistics: corrected resampled t-test with Holm adjustment).
- **v1.1** added the analyses of the minor revision in a separate `revision/` folder and corrected the APACC false omission rate when no predicted-Normal image is retained (stored as NaN and excluded from means; mean FOR of H2-CalFirst at the 50% target 4.22% over 24 evaluations instead of 4.05% over 25; no other value changed).
- **v1.2** (this release) consolidates the codebase into the structure above, adds the final analyses of the revision (direct H2-CalAfter vs. H2-Uncal comparison, leave-one-smear-out analysis, Holm-adjusted Kolmogorov-Smirnov tests, split-half constant reference), and generates Tables S8 and S13 in the article layout. No model was retrained and no previously reported value changed: every output shared with v1.1 is identical, except one cell in the `FOR_undefined_effect` sheet of `results/apacc/discrimination_calibration/apacc_discrimination_calibration.xlsx` (0.04053166213390882 instead of 0.04053166213390879, a difference in the 17th significant digit that the v1.1 code also gives when rerun now). Script and output files were renamed as follows.

| v1.1 | v1.2 |
|---|---|
| `analysis/herlev_revision_analysis.py`, `analysis/external_validation_apacc.py` | `analysis/herlev_analysis.py`, `analysis/apacc_external_validation.py` |
| `revision/scripts/rev_common.py`, `boot_engine.py` | `analysis/common/loaders.py`, `bootstrap_metrics.py` |
| `a6_test_sensitivity.py`, `a6_postprocess.py`, `a6_bca.py`, `a6_report.py` | `analysis/statistics/paired_bootstrap.py`, `bootstrap_pvalue_rules.py`, `bca_inference.py`, `statistics_report.py` |
| `a8_exclude_seed42.py`, `a1_selective_stats.py` | `analysis/statistics/exclude_seed42.py`, `selective_prediction.py` |
| `a2_referral.py`, `a13_herlev_referral_bca.py` | `analysis/herlev/referral_diagnostics.py`, `referral_bca.py` |
| `a5_calibration_robustness.py`, `a5d_calfirst_wide_T.py`, `a5e_complementarity_recovery.py` | `analysis/herlev/calibration_robustness.py`, `calfirst_wider_bounds.py`, `ensemble_error_recovery.py` |
| `a3_apacc_discrimination.py`, `a12_apacc_reference_bca.py`, `a7_apacc_means_bca.py` | `analysis/apacc/discrimination_calibration.py`, `reference_bca.py`, `configuration_means_bca.py` |
| `a10b_apacc_referral_bca_FORnan.py`, `a11_matched_coverage_curves.py`, `a4_apacc_decomposition.py` | `analysis/apacc/referral_bca.py`, `matched_coverage.py`, `split_half_recalibration.py` |
| `figures/make_result_figures.py` (Figures 5 to 9), `make_fig9_revision.py`, `make_figSN2_*`, `make_figSN3_*` | `figures/result_figures.py` (Figures 5 to 8), `fig9_*`, `fig10_matched_coverage.py`, `figS2_*`, `figS3_*` |
| `revision/results/A6/A6_herlev_methods.csv`, `A6_apacc_methods.csv`, `A6_statistical_test_sensitivity.xlsx` | `results/statistics/paired_comparisons_herlev.csv`, `paired_comparisons_apacc.csv`, `paired_comparisons_tables.xlsx` |
| other `revision/results/A1` to `A13` outputs | the corresponding folders under `results/herlev`, `results/apacc` and `results/statistics` (names without the `A` prefixes) |

The superseded v1.1 Figure 9 code (smear-level percentile intervals) and the duplicate workbook written by `a6_postprocess.py` were removed; the v1.0 smear-level bootstrap of the primary APACC pipeline is kept and reported in `results/apacc/`.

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
