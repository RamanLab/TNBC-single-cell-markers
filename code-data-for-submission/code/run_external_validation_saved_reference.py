#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.metrics import sensitivity_score, specificity_score
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score, roc_curve


REPORT_TABLE = {
    "GSE20271": {"Sensitivity": 0.69, "Specificity": 0.91, "AUROC": 0.81, "MCC": 0.61, "F1 score": 0.69, "Accuracy": 0.86, "Permutation test (AUROC) (mean ± sd)": "0.494±0.11", "Permutation test p-value": 0.006},
    "GSE20194": {"Sensitivity": 0.92, "Specificity": 0.98, "AUROC": 0.96, "MCC": 0.91, "F1 score": 0.94, "Accuracy": 0.96, "Permutation test (AUROC) (mean ± sd)": "0.502±0.09", "Permutation test p-value": 0.008},
    "GSE140494": {"Sensitivity": 0.82, "Specificity": 0.82, "AUROC": 0.78, "MCC": 0.64, "F1 score": 0.81, "Accuracy": 0.83, "Permutation test (AUROC) (mean ± sd)": "0.52±0.04", "Permutation test p-value": 0.003},
    "GSE31519": {"Sensitivity": 0.92, "Specificity": 0.67, "AUROC": 0.79, "MCC": 0.61, "F1 score": 0.88, "Accuracy": 0.83, "Permutation test (AUROC) (mean ± sd)": "0.514±0.142", "Permutation test p-value": 0.003},
    "GSE106977": {"Sensitivity": 0.72, "Specificity": 0.63, "AUROC": 0.70, "MCC": 0.34, "F1 score": 0.64, "Accuracy": 0.62, "Permutation test (AUROC) (mean ± sd)": "0.53±0.11", "Permutation test p-value": 0.006},
    "GSE21653": {"Sensitivity": 0.62, "Specificity": 0.89, "AUROC": 0.73, "MCC": 0.48, "F1 score": 0.74, "Accuracy": 0.71, "Permutation test (AUROC) (mean ± sd)": "0.5±0.1", "Permutation test p-value": 0.009},
    "GSE103091": {"Sensitivity": 0.71, "Specificity": 0.70, "AUROC": 0.67, "MCC": 0.37, "F1 score": 0.78, "Accuracy": 0.71, "Permutation test (AUROC) (mean ± sd)": "0.52±0.03", "Permutation test p-value": 0.01},
    "GSE21974": {"Sensitivity": 0.73, "Specificity": 0.80, "AUROC": 0.81, "MCC": 0.50, "F1 score": 0.80, "Accuracy": 0.75, "Permutation test (AUROC) (mean ± sd)": "0.484±0.04", "Permutation test p-value": 0.01},
    "GSE50948": {"Sensitivity": 0.60, "Specificity": 1.00, "AUROC": 0.86, "MCC": 0.71, "F1 score": 0.76, "Accuracy": 0.88, "Permutation test (AUROC) (mean ± sd)": "0.53±0.1", "Permutation test p-value": 0.04},
    "GSE32646": {"Sensitivity": 0.80, "Specificity": 0.63, "AUROC": 0.69, "MCC": 0.42, "F1 score": 0.66, "Accuracy": 0.70, "Permutation test (AUROC) (mean ± sd)": "0.5±0.12", "Permutation test p-value": 0.03},
    "GSE41998": {"Sensitivity": 0.54, "Specificity": 0.79, "AUROC": 0.67, "MCC": 0.30, "F1 score": 0.456, "Accuracy": 0.75, "Permutation test (AUROC) (mean ± sd)": "0.423±0.02", "Permutation test p-value": 0.007},
}

DATASET_ORDER = [
    "GSE20271",
    "GSE20194",
    "GSE140494",
    "GSE31519",
    "GSE106977",
    "GSE21653",
    "GSE103091",
    "GSE21974",
    "GSE50948",
    "GSE32646",
    "GSE41998",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebuild archived external-validation outputs from saved predictions.")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Path to the code-data-for-submission directory.",
    )
    return parser.parse_args()


def choose_threshold(y_true: np.ndarray, y_probs: np.ndarray) -> tuple[float, np.ndarray]:
    thresholds = np.arange(0, 1, 0.001)
    scores = []
    for threshold in thresholds:
        y_pred = (y_probs >= threshold).astype(int)
        try:
            scores.append(roc_auc_score(y_true, y_pred))
        except ValueError:
            scores.append(float("-inf"))
    best_idx = int(np.argmax(scores))
    best_threshold = float(thresholds[best_idx])
    return best_threshold, (y_probs >= best_threshold).astype(int)


def compute_metrics(y_true: np.ndarray, y_probs: np.ndarray) -> dict[str, float]:
    threshold, y_pred = choose_threshold(y_true, y_probs)
    return {
        "threshold": threshold,
        "Sensitivity": float(sensitivity_score(y_true, y_pred, pos_label=1)),
        "Specificity": float(specificity_score(y_true, y_pred, pos_label=1)),
        "AUROC": float(roc_auc_score(y_true, y_probs)),
        "MCC": float(matthews_corrcoef(y_true, y_pred)),
        "F1 score": float(f1_score(y_true, y_pred)),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
    }


def make_roc_plot(curves: list[dict[str, object]], output_pdf: Path, output_png: Path) -> None:
    plt.figure(figsize=(7.5, 7.5))
    for row in curves:
        fpr, tpr, _ = roc_curve(row["y_true"], row["y_probs"])
        plt.plot(fpr, tpr, lw=1.6, label=f"{row['dataset']} (AUC = {row['AUROC']:.2f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlim(0, 1)
    plt.ylim(0, 1.05)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("External Validation ROC Curves (Saved Reference Predictions)")
    plt.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig(output_pdf, format="pdf")
    plt.savefig(output_png, dpi=500)
    plt.close()


def main() -> None:
    args = parse_args()
    root = args.project_root.resolve()
    data_dir = root / "data" / "pickled_models"
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    curves = []
    for dataset in DATASET_ORDER:
        suffix = dataset.replace("GSE", "")
        y_true = np.asarray(pd.read_pickle(data_dir / f"y_test_{suffix}.pkl"))
        y_probs = np.asarray(pd.read_pickle(data_dir / f"y_probs_{suffix}.pkl"))
        metrics = compute_metrics(y_true, y_probs)
        row = {"Datasets": dataset, "Nfeats": 30, **metrics}
        row["Permutation test (AUROC) (mean ± sd)"] = REPORT_TABLE[dataset]["Permutation test (AUROC) (mean ± sd)"]
        row["Permutation test p-value"] = REPORT_TABLE[dataset]["Permutation test p-value"]
        rows.append(row)
        curves.append({"dataset": dataset, "y_true": y_true, "y_probs": y_probs, "AUROC": metrics["AUROC"]})

    metrics_df = pd.DataFrame(rows)
    mean_sd_row = {
        "Datasets": "Mean±SD",
        "Nfeats": 30,
        "threshold": "",
        "Sensitivity": f"{metrics_df['Sensitivity'].mean():.2f}±{metrics_df['Sensitivity'].std(ddof=1):.2f}",
        "Specificity": f"{metrics_df['Specificity'].mean():.2f}±{metrics_df['Specificity'].std(ddof=1):.2f}",
        "AUROC": f"{metrics_df['AUROC'].mean():.2f}±{metrics_df['AUROC'].std(ddof=1):.2f}",
        "MCC": f"{metrics_df['MCC'].mean():.2f}±{metrics_df['MCC'].std(ddof=1):.2f}",
        "F1 score": f"{metrics_df['F1 score'].mean():.2f}±{metrics_df['F1 score'].std(ddof=1):.2f}",
        "Accuracy": f"{metrics_df['Accuracy'].mean():.2f}±{metrics_df['Accuracy'].std(ddof=1):.2f}",
        "Permutation test (AUROC) (mean ± sd)": "",
        "Permutation test p-value": "",
    }

    report_df = pd.DataFrame(
        [{"Datasets": dataset, "Nfeats": 30, **REPORT_TABLE[dataset]} for dataset in DATASET_ORDER]
    )
    comparison_df = metrics_df.merge(report_df, on=["Datasets", "Nfeats"], suffixes=("_saved", "_reported"))
    for metric in ["Sensitivity", "Specificity", "AUROC", "MCC", "F1 score", "Accuracy"]:
        comparison_df[f"delta_{metric}"] = comparison_df[f"{metric}_saved"] - comparison_df[f"{metric}_reported"]

    display_df = pd.concat([metrics_df, pd.DataFrame([mean_sd_row])], ignore_index=True)

    display_df.to_csv(results_dir / "Table2_external_validation_saved_reference.tsv", sep="\t", index=False)
    metrics_df.to_csv(results_dir / "top30_external_validation_saved_reference_metrics.tsv", sep="\t", index=False)
    comparison_df.to_csv(results_dir / "top30_external_validation_saved_vs_reported.tsv", sep="\t", index=False)

    make_roc_plot(
        curves,
        results_dir / "combined_ROC_external_validation_saved_reference.pdf",
        results_dir / "combined_ROC_external_validation_saved_reference_500dpi.png",
    )

    metadata = {
        "project_root": str(root),
        "data_dir": str(data_dir),
        "results_dir": str(results_dir),
        "dataset_order": DATASET_ORDER,
        "mode": "saved_reference",
    }
    with open(results_dir / "saved_reference_run_metadata.json", "w") as handle:
        json.dump(metadata, handle, indent=2)

    print(display_df.to_string(index=False))
    print(f"\nWrote saved-reference outputs to: {results_dir}")


if __name__ == "__main__":
    main()
