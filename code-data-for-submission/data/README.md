# Data Contents

This folder contains the processed inputs required for the external validation analyses.

## Included Files

- `train_features_new_only_tnbc.txt`
  - processed training expression matrix used for model fitting
- `train_labels_tnbc.txt`
  - binary training labels (`pCR` vs `RD`)
- `test_features_new_only_tnbc_GSE20271.txt`
- `test_labels_tnbc_20271.txt`
- `test_features_new_only_tnbc_GSE20194.txt`
- `test_labels_tnbc_20194.txt`
  - paired external-validation test matrices and labels for cohorts distributed separately
- `GSE*.txt`
  - processed external-validation datasets with embedded label columns for the remaining cohorts
- `final_ranked_features_top_30_genes_tnbc_samples_only_latest_rskf_scaled.txt`
  - archived ranked 30-gene feature list used for external validation
- `consensus_genes_all_three_single_cell_datasets.txt`
  - consensus single-cell gene list used upstream during feature selection

## Archived Prediction Objects

The `pickled_models/` subdirectory contains:

- trained model objects for the archived selected external-validation pipelines
- `y_test_*.pkl`
- `y_probs_*.pkl`

These objects allow direct reconstruction of the archived ROC curves and summary performance metrics without refitting the models.
