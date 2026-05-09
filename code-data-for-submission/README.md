## External Validation Reproducibility Package

### Study Summary

Triple-negative breast cancer (TNBC) is an aggressive subtype often resistant to neoadjuvant chemotherapy (NAC). Tumor-infiltrating lymphocytes (TILs) are promising predictors of response, but existing signatures lack resolution and cross-platform validation. Here, using single-cell RNA sequencing (scRNA-seq) datasets of pre-treatment TNBC tumors, we identified a robust 80-gene TIL-specific signature that captures immune activation and stratifies tumors by TIL abundance. Pathway analysis showed enrichment of immune-regulatory pathways, including allograft rejection, consistent with adaptive immune activity. Validation across single-cell and bulk datasets linked the signature to favorable response and relapse-free survival. Using a robust multi-stage feature selection pipeline, we refined the panel to 30 genes, achieving strong predictive performance for pathological complete response (pCR) versus residual disease (RD) across eleven microarray-based independent TNBC cohorts (N = 680; mean AUROC 0.77, accuracy 0.78, sensitivity 0.73, and specificity 0.8). Network analysis identified 10 consensus hub genes (e.g., CD8A, LCK, CTLA4) central to T cell signaling and enriched in responders. Regulatory analysis across three independent TNBC single-cell datasets further revealed a conserved set of TIL-associated transcription factors consisting of ZNF831, ZNF80, SP140L, IKZF3, and SCML4, that showed strong and reproducible activation in TIL-High (immune-inflamed) cells, confirming a stable upstream regulatory program driving the hub-gene module. This study highlights an immunologically active tumor subpopulation that predicts chemosensitivity and provides a validated biomarker panel for the stratification and therapeutic targeting of TNBC.

## Package Scope

This directory contains the code and processed input data required to reproduce the external validation analyses for the 30-gene TNBC marker panel. It is intended to satisfy publication-code requirements for the external-validation component of the study.

This package covers:
- external validation across 11 independent TNBC bulk-expression cohorts
- Table 2 summary metrics
- combined ROC curves for the archived external-validation predictions
- full model refitting and AUROC permutation testing for the selected top-30 pipelines

## Directory Layout

- `code/`
  - original notebooks used during manuscript preparation
  - standalone Python scripts for reproducible reruns
  - pinned Python dependency list
  - archived selected-model configuration manifest
- `data/`
  - processed training matrix and labels
  - processed internal test matrix and labels for feature-ranking reproducibility
  - processed external-validation cohort matrices and labels
  - 30-gene ranked feature list
  - consensus-gene list
  - archived pickled models, `y_test`, and `y_probs`

## Portability

The standalone Python scripts and bundled notebooks use package-relative paths only. All processed inputs required for the external-validation analyses included here are shipped locally in `data/`, so no machine-specific filesystem paths are required.

## Software Requirements

- Python `3.10` or `3.11`
- `pip`

Dependencies are pinned in [code/requirements.txt](./code/requirements.txt).

## Quick Start

From the repository root:

```bash
cd code-data-for-submission
python3 -m venv .venv
. .venv/bin/activate
pip install -r code/requirements.txt
```

## Recommended Reproduction Modes

### 1. Regenerate the archived manuscript reference outputs

This is the fastest and most stable route. It reconstructs the external-validation ROC curves and summary metrics from the archived `y_test` and `y_probs` objects stored in `data/pickled_models/`.

```bash
python code/run_external_validation_saved_reference.py --project-root .
```

Outputs will be written to a runtime-created `results/` directory:
- `Table2_external_validation_saved_reference.tsv`
- `top30_external_validation_saved_reference_metrics.tsv`
- `top30_external_validation_saved_vs_reported.tsv`
- `combined_ROC_external_validation_saved_reference.pdf`
- `combined_ROC_external_validation_saved_reference_500dpi.png`

### 2. Refit the archived selected models and recompute permutation AUROC

This rerun rebuilds the selected external-validation models from the bundled processed inputs, applies the archived top-30 feature set, and recomputes AUROC-based permutation testing.

```bash
python code/run_external_validation_top30.py --project-root . --permutations 100
```

This mode is substantially slower than the saved-reference reconstruction because it refits the selected classifier for each cohort and runs permutation testing. Runtime depends on CPU resources and may be on the order of tens of minutes.

Outputs will be written to a runtime-created `results/` directory:
- `Table2_external_validation_top30_reproduced.tsv`
- `top30_external_validation_rerun_metrics.tsv`
- `top30_external_validation_permutation_summary.tsv`
- `top30_external_validation_comparison.tsv`
- `combined_ROC_external_validation_reproduced.pdf`
- `combined_ROC_external_validation_reproduced_500dpi.png`
- `selected_pipeline_config.json`
- `run_metadata.json`

## Provenance Notes

- [code/external_validation_11_test_set.ipynb](./code/external_validation_11_test_set.ipynb) is the original manuscript-era external-validation notebook, now using portable relative paths within this package.
- [code/derive-features-cross-validation.ipynb](./code/derive-features-cross-validation.ipynb) contains the feature-selection workflow that produced the ranked 30-gene list and now uses bundled relative input paths.
- [code/selected_external_validation_models.json](./code/selected_external_validation_models.json) records the archived best-performing model type, sampling strategy, and hyperparameters used for the 11 external datasets.

## Expected Inputs

All required processed inputs for the external-validation analyses are bundled locally in this directory. No external downloads are required to run the standalone scripts.

No generated result files are versioned in this package. The `results/` directory is created only when one of the standalone scripts is executed.
