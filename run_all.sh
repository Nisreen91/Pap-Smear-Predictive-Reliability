#!/usr/bin/env bash
# Reproduces every reported table, figure and number from the saved logits (CPU; about 1 to 1.5 hours with 2 cores).
# Usage: bash run_all.sh [OUTPUT_DIR]      (default: outputs; reference copies of all outputs are in results/)
set -euo pipefail
cd "$(dirname "$0")"
O=${1:-outputs}
LOGITS="--seed42_dir data/herlev_logits/seed42 --multiseed_dir data/herlev_logits/additional_seeds"
mkdir -p "$O"

echo "== 1. Primary Herlev analysis (Tables 4 to 7, S1 to S7, S9, S10)"
python analysis/herlev_analysis.py $LOGITS --out "$O/herlev"
python analysis/export_test_predictions.py $LOGITS --folds data/herlev_fold_assignments_verified.csv \
    --out "$O/herlev/herlev_test_predictions_with_ids_5seeds.csv"

echo "== 2. APACC logits and primary external validation (Tables 8, S11, S12)"
python analysis/unpack_apacc_logits.py data/apacc_logits.npz data/apacc_test_manifest.csv data/apacc_logits
python analysis/verify_apacc_logits.py data/apacc_logits data/apacc_test_manifest.csv
python analysis/apacc_external_validation.py $LOGITS --logits_dir data/apacc_logits --out "$O/apacc"

echo "== 3. Paired comparisons and inference (Tables S8, S13, S14, S15; Figure S1)"
S="$O/statistics"
python analysis/statistics/paired_bootstrap.py "$S" 10000
python analysis/statistics/bootstrap_pvalue_rules.py "$S"
python analysis/statistics/bca_inference.py "$S"
python analysis/statistics/statistics_report.py "$S"
python analysis/statistics/exclude_seed42.py "$S"
python analysis/statistics/selective_prediction.py "$S"

echo "== 4. Herlev: referral, calibration robustness and complementarity (Tables S5, S20 to S23; Section 4)"
python analysis/herlev/referral_diagnostics.py "$O/herlev/referral_diagnostics" 1000
python analysis/herlev/referral_bca.py "$O/herlev/referral_bca"
python analysis/herlev/calibration_robustness.py "$O/herlev/calibration_robustness"
python analysis/herlev/calfirst_wider_bounds.py "$O/herlev/calibration_robustness"
python analysis/herlev/ensemble_error_recovery.py "$O/herlev/calibration_robustness"

echo "== 5. APACC: discrimination, calibration, referral, matched coverage and local recalibration (Tables 8, S11, S16 to S19)"
python analysis/apacc/discrimination_calibration.py "$O/apacc/discrimination_calibration" 1000
python analysis/apacc/reference_bca.py "$O/apacc/reference_bca"
python analysis/apacc/configuration_means_bca.py "$O/apacc/configuration_means_bca" "$S"
python analysis/apacc/referral_bca.py "$O/apacc/referral_bca"
python analysis/apacc/matched_coverage.py "$O/apacc/matched_coverage"
python analysis/apacc/split_half_recalibration.py "$O/apacc/split_half_recalibration" 100

echo "== 6. Figures 5 to 10 and S2, S3 (Figure S1: step 3)"
F="$O/figures"
python figures/result_figures.py "$O/herlev" "$F"
python figures/fig9_apacc_external_validation.py "$O/herlev" "$O/apacc" "$F" "$O/apacc/configuration_means_bca/apacc_means_bca.csv"
python figures/fig10_matched_coverage.py "$O/apacc/matched_coverage" "$F"
python figures/figS2_apacc_pr_calibration.py "$O/apacc/reference_bca" "$F"
python figures/figS3_herlev_abnormal_reliability.py "$F"
echo "== done: outputs in $O"
