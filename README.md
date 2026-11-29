# TNBC-single-cell-markers

[![Paper](https://img.shields.io/badge/iScience-10.1016%2Fj.isci.2026.116295-2ea44f)](https://doi.org/10.1016/j.isci.2026.116295) [![Project page](https://img.shields.io/badge/Project_page-ramanlab.github.io-ee2128)](https://ramanlab.github.io/software/tnbc-single-cell-markers/)
Reproducible code for identifying TIL-based markers from single-cell RNA-seq data of TNBC patients

### Abstract

Triple-negative breast cancer (TNBC) is an aggressive subtype often resistant to neoadjuvant chemotherapy (NAC). Tumor-infiltrating lymphocytes (TILs) are promising predictors of response, but existing signatures lack resolution and cross-platform validation. Here, using a single-cell RNA sequencing (scRNA-seq) dataset of pre-treatment TNBC tumors, we identified a robust 80-gene TIL-specific signature that captures immune activation and stratifies tumors by TIL abundance. Pathway analysis showed enrichment of immune-regulatory pathways, including allograft rejection, consistent with adaptive immune activity. Validation across single-cell and bulk datasets linked the signature to favorable response and relapse-free survival. Using a robust multi-stage feature selection pipeline, we refined the panel to 30 genes, achieving strong predictive performance for pathological complete response (pCR) vs. residual disease (RD) across eleven microarray-based independent TNBC cohorts (N = 680; mean AUROC 0.77, accuracy 0.78, sensitivity 0.73, and specificity 0.8). Network analysis identified 10 consensus hub genes (e.g., CD8A, LCK, CTLA4) central to T cell signaling and enriched in responders. Regulatory analysis across three independent TNBC single-cell datasets further revealed a conserved set of TIL-associated transcription factors consisting of ZNF831, ZNF80, SP140L, IKZF3, and SCML4, that showed strong and reproducible activation in TIL-High (immune-inflamed) cells, confirming a stable upstream regulatory program driving the hub-gene module. This study highlights an immunologically active tumor subpopulation that is predictive of chemosensitivity and provides a validated biomarker panel for the stratification and therapeutic targeting of TNBC. 


### Datasets required to run the codes
All associated datasets required to run the R codes and the python notebooks have been deposited in Zenodo: https://doi.org/10.5281/zenodo.14789164

### Publication-ready external validation package

The repository also contains a self-contained external-validation reproducibility package in [code-data-for-submission](./code-data-for-submission). This directory bundles the processed inputs, archived prediction objects, original notebooks, standalone rerun scripts, and pinned Python dependencies for the 30-gene TNBC external-validation analysis.

Quick start:

```bash
cd code-data-for-submission
python3 -m venv .venv
. .venv/bin/activate
pip install -r code/requirements.txt
python code/run_external_validation_saved_reference.py --project-root .
```

For a full model refit with permutation testing, run:

```bash
python code/run_external_validation_top30.py --project-root . --permutations 100
```

## Citation

If you use TNBC TIL markers in your work, please cite:

> Shayantan Banerjee, Vijay K. Tiwari, Karthik Raman, Mohammad Inayatullah (2026). Tumor-Infiltrating Lymphocytes Display Prognostic Signatures Associated with Chemotherapy Response in TNBC Patients. *iScience* **29**:116295. [doi:10.1016/j.isci.2026.116295](https://doi.org/10.1016/j.isci.2026.116295)

```bibtex
@article{Banerjee2026TumorInfiltrating,
  author  = {Shayantan Banerjee and Vijay K. Tiwari and Karthik Raman and Mohammad Inayatullah},
  title   = {Tumor-Infiltrating Lymphocytes Display Prognostic Signatures Associated with Chemotherapy Response in TNBC Patients},
  journal = {iScience},
  year    = {2026},
  volume  = {29},
  pages   = {116295},
  doi     = {10.1016/j.isci.2026.116295}
}
```

## Learn more

- **Project page:** [ramanlab.github.io/software/tnbc-single-cell-markers](https://ramanlab.github.io/software/tnbc-single-cell-markers/): an overview, how others have used it, and related publications
- **Datasets (Zenodo):** https://doi.org/10.5281/zenodo.14789164
- **Lab:** [Computational Systems Biology Lab, IIT Madras](https://ramanlab.github.io/)
