#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.ensemble import BalancedRandomForestClassifier
from imblearn.metrics import sensitivity_score, specificity_score
from imblearn.over_sampling import ADASYN, SMOTE, SVMSMOTE
from imblearn.under_sampling import (
    ClusterCentroids,
    EditedNearestNeighbours,
    InstanceHardnessThreshold,
    RandomUnderSampler,
    RepeatedEditedNearestNeighbours,
)
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils import shuffle
from xgboost import XGBClassifier


REPORT_TABLE = {
    "GSE20271": {"sensitivity": 0.69, "specificity": 0.91, "auroc": 0.81, "mcc": 0.61, "f1": 0.69, "accuracy": 0.86, "perm_mean": 0.494, "perm_sd": 0.11, "perm_pvalue": 0.006},
    "GSE20194": {"sensitivity": 0.92, "specificity": 0.98, "auroc": 0.96, "mcc": 0.91, "f1": 0.94, "accuracy": 0.96, "perm_mean": 0.502, "perm_sd": 0.09, "perm_pvalue": 0.008},
    "GSE140494": {"sensitivity": 0.82, "specificity": 0.82, "auroc": 0.78, "mcc": 0.64, "f1": 0.81, "accuracy": 0.83, "perm_mean": 0.52, "perm_sd": 0.04, "perm_pvalue": 0.003},
    "GSE31519": {"sensitivity": 0.92, "specificity": 0.67, "auroc": 0.79, "mcc": 0.61, "f1": 0.88, "accuracy": 0.83, "perm_mean": 0.514, "perm_sd": 0.142, "perm_pvalue": 0.003},
    "GSE106977": {"sensitivity": 0.72, "specificity": 0.63, "auroc": 0.70, "mcc": 0.34, "f1": 0.64, "accuracy": 0.62, "perm_mean": 0.53, "perm_sd": 0.11, "perm_pvalue": 0.006},
    "GSE21653": {"sensitivity": 0.62, "specificity": 0.89, "auroc": 0.73, "mcc": 0.48, "f1": 0.74, "accuracy": 0.71, "perm_mean": 0.50, "perm_sd": 0.10, "perm_pvalue": 0.009},
    "GSE103091": {"sensitivity": 0.71, "specificity": 0.70, "auroc": 0.67, "mcc": 0.37, "f1": 0.78, "accuracy": 0.71, "perm_mean": 0.52, "perm_sd": 0.03, "perm_pvalue": 0.01},
    "GSE21974": {"sensitivity": 0.73, "specificity": 0.80, "auroc": 0.81, "mcc": 0.50, "f1": 0.80, "accuracy": 0.75, "perm_mean": 0.484, "perm_sd": 0.04, "perm_pvalue": 0.01},
    "GSE50948": {"sensitivity": 0.60, "specificity": 1.00, "auroc": 0.86, "mcc": 0.71, "f1": 0.76, "accuracy": 0.88, "perm_mean": 0.53, "perm_sd": 0.10, "perm_pvalue": 0.04},
    "GSE32646": {"sensitivity": 0.80, "specificity": 0.63, "auroc": 0.69, "mcc": 0.42, "f1": 0.66, "accuracy": 0.70, "perm_mean": 0.50, "perm_sd": 0.12, "perm_pvalue": 0.03},
    "GSE41998": {"sensitivity": 0.54, "specificity": 0.79, "auroc": 0.67, "mcc": 0.30, "f1": 0.456, "accuracy": 0.75, "perm_mean": 0.423, "perm_sd": 0.02, "perm_pvalue": 0.007}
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

PIPELINES = {
    "GSE20271": {"sampling": "adasyn", "model_name": "BRF", "model_type": "BRF", "params": {"n_estimators": 500, "max_depth": 13, "max_features": "log2", "min_samples_leaf": 1, "min_samples_split": 2, "class_weight": "balanced", "random_state": 42}},
    "GSE20194": {"sampling": "adasyn", "model_name": "ET", "model_type": "ET", "params": {"n_estimators": 50, "max_depth": 15, "max_features": "sqrt", "min_samples_leaf": 1, "min_samples_split": 2, "class_weight": "balanced", "random_state": 42}},
    "GSE140494": {"sampling": "rus", "model_name": "XGB", "model_type": "XGB", "params": {"n_estimators": 150, "max_depth": 3, "learning_rate": 0.1, "subsample": 0.6, "colsample_bytree": 1.0, "objective": "binary:logistic", "eval_metric": "auc", "scale_pos_weight": 1, "random_state": 42}},
    "GSE31519": {"sampling": "rus", "model_name": "SVM", "model_type": "SVM", "params": {"C": 1000, "kernel": "linear", "gamma": "scale", "class_weight": "balanced", "probability": True, "random_state": 42}},
    "GSE106977": {"sampling": "rus", "model_name": "RF", "model_type": "RF", "params": {"n_estimators": 21, "max_depth": 2, "max_features": "log2", "min_samples_leaf": 1, "min_samples_split": 2, "class_weight": "balanced", "random_state": 42}},
    "GSE21653": {"sampling": "enn", "model_name": "RF", "model_type": "RF", "params": {"n_estimators": 21, "max_depth": 5, "max_features": "sqrt", "min_samples_leaf": 3, "min_samples_split": 2, "class_weight": "balanced", "random_state": 42}},
    "GSE103091": {"sampling": "ccn", "model_name": "RF", "model_type": "RF", "params": {"n_estimators": 21, "max_depth": 9, "max_features": "sqrt", "min_samples_leaf": 1, "min_samples_split": 5, "class_weight": "balanced", "random_state": 42}},
    "GSE21974": {"sampling": "ccn", "model_name": "SVM", "model_type": "SVM", "params": {"C": 1000, "kernel": "rbf", "gamma": 0.0001, "class_weight": "balanced", "probability": True, "random_state": 42}},
    "GSE50948": {"sampling": "iht", "model_name": "RF", "model_type": "RF", "params": {"n_estimators": 500, "max_depth": 7, "max_features": "log2", "min_samples_leaf": 3, "min_samples_split": 10, "class_weight": "balanced", "random_state": 42}},
    "GSE32646": {"sampling": "ccn", "model_name": "RF", "model_type": "RF", "params": {"n_estimators": 21, "max_depth": 9, "max_features": "sqrt", "min_samples_leaf": 1, "min_samples_split": 5, "class_weight": "balanced", "random_state": 42}},
    "GSE41998": {"sampling": "renn", "model_name": "RF", "model_type": "RF", "params": {"n_estimators": 21, "max_depth": 5, "max_features": "sqrt", "min_samples_leaf": 3, "min_samples_split": 2, "class_weight": "balanced", "random_state": 42}}
}

DATASET_SPECS = {
    "GSE20271": {"kind": "paired", "features": "test_features_new_only_tnbc_GSE20271.txt", "labels": "test_labels_tnbc_20271.txt", "label_map": {"pCR": 1, "RD": 0}},
    "GSE20194": {"kind": "paired", "features": "test_features_new_only_tnbc_GSE20194.txt", "labels": "test_labels_tnbc_20194.txt", "label_map": {"pCR": 1, "RD": 0}},
    "GSE140494": {"kind": "embedded", "features": "GSE140494_processed_log2.txt", "label_column": "Labels", "label_map": {"pCR": 1, "RD": 0}},
    "GSE31519": {"kind": "embedded", "features": "GSE31519_processed_log2.txt", "label_column": "Labels", "label_map": {"pCR": 1, "RD": 0}},
    "GSE106977": {"kind": "embedded", "features": "GSE106977_cleaned_use_this.txt", "label_column": "Labels", "label_map": {0: 1, 1: 0}},
    "GSE21653": {"kind": "embedded", "features": "GSE21653_processed_log2_using_dfs_0or1_label.txt", "label_column": "Labels", "label_map": {0: 1, 1: 0}},
    "GSE103091": {"kind": "embedded", "features": "GSE103091_processed_log2_using_death_0or1_label.txt", "label_column": "Labels", "label_map": {0: 1, 1: 0}},
    "GSE21974": {"kind": "embedded", "features": "GSE21974_processed_before_treatment_log2_using_response_label.txt", "label_column": "Labels", "label_map": {0: 1, 1: 0}},
    "GSE50948": {"kind": "embedded", "features": "GSE50948_processed_log2.txt", "label_column": "Labels", "label_map": {0: 1, 1: 0}},
    "GSE32646": {"kind": "embedded", "features": "GSE32646_processed_log2.txt", "label_column": "Labels", "label_map": {0: 1, 1: 0}},
    "GSE41998": {"kind": "embedded", "features": "GSE41998_processed_log2_using_ac_response_label.txt", "label_column": "Labels", "label_map": {0: 1, 1: 0}}
}

ROC_PKL_SUFFIX = {dataset: dataset.replace("GSE", "") for dataset in DATASET_ORDER}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Refit the selected top-30 external-validation pipelines.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1], help="Path to the code-data-for-submission directory.")
    parser.add_argument("--permutations", type=int, default=100, help="Number of AUROC permutations per dataset.")
    return parser.parse_args()


def load_ranked_features(data_dir: Path) -> list[str]:
    ranked = pd.read_table(data_dir / "final_ranked_features_top_30_genes_tnbc_samples_only_latest_rskf_scaled.txt")
    return ranked["Gene"].tolist()


def load_training_data(data_dir: Path) -> tuple[pd.DataFrame, pd.Series]:
    x_train = pd.read_csv(data_dir / "train_features_new_only_tnbc.txt", sep="\t", index_col=0)
    y_train = pd.read_csv(data_dir / "train_labels_tnbc.txt", sep="\t").squeeze("columns").map({"pCR": 1, "RD": 0})
    return x_train, y_train


def load_dataset(data_dir: Path, name: str) -> tuple[pd.DataFrame, pd.Series]:
    spec = DATASET_SPECS[name]
    df = pd.read_table(data_dir / spec["features"], index_col=0)
    if spec["kind"] == "paired":
        y = pd.read_csv(data_dir / spec["labels"], sep="\t").squeeze("columns").map(spec["label_map"])
        return df, y
    y = df[spec["label_column"]].map(spec["label_map"])
    x = df.drop(columns=[spec["label_column"]])
    return x, y


def load_consensus_genes(data_dir: Path) -> list[str]:
    with open(data_dir / "consensus_genes_all_three_single_cell_datasets.txt") as handle:
        return [line.strip() for line in handle if line.strip()]


def apply_resampling(x: pd.DataFrame, y: pd.Series, method: str) -> tuple[pd.DataFrame, np.ndarray]:
    samplers = {
        "smote": SMOTE(random_state=42),
        "adasyn": ADASYN(random_state=42),
        "svmsmote": SVMSMOTE(random_state=42),
        "ccn": ClusterCentroids(random_state=42),
        "enn": EditedNearestNeighbours(),
        "renn": RepeatedEditedNearestNeighbours(),
        "iht": InstanceHardnessThreshold(random_state=42),
        "rus": RandomUnderSampler(random_state=42),
    }
    sampler = samplers[method]
    x_res, y_res = sampler.fit_resample(x, y)
    return pd.DataFrame(x_res, columns=x.columns), np.asarray(y_res)


def make_estimator(model_type: str, params: dict) -> object:
    if model_type == "BRF":
        return BalancedRandomForestClassifier(**params)
    if model_type == "ET":
        return ExtraTreesClassifier(**params)
    if model_type == "RF":
        return RandomForestClassifier(**params)
    if model_type == "SVM":
        return SVC(**params)
    if model_type == "XGB":
        return XGBClassifier(**params)
    raise ValueError(f"Unsupported model type: {model_type}")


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


def compute_metrics(y_true: np.ndarray, y_probs: np.ndarray) -> dict[str, float | np.ndarray]:
    threshold, y_pred = choose_threshold(y_true, y_probs)
    return {
        "threshold": threshold,
        "auroc": float(roc_auc_score(y_true, y_probs)),
        "sensitivity": float(sensitivity_score(y_true, y_pred, pos_label=1)),
        "specificity": float(specificity_score(y_true, y_pred, pos_label=1)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
        "y_pred": y_pred,
    }


def fit_selected_pipeline(dataset_name: str, x_train_subset: pd.DataFrame, y_train: pd.Series, x_test: pd.DataFrame, y_test: pd.Series, top_features: list[str]) -> dict:
    config = PIPELINES[dataset_name]
    x_train_final = x_train_subset[top_features]
    x_test_final = x_test[top_features]
    x_resampled, y_resampled = apply_resampling(x_train_final, y_train, config["sampling"])
    scaler = StandardScaler()
    x_train_scaled = pd.DataFrame(scaler.fit_transform(x_resampled), columns=x_train_final.columns, index=x_resampled.index)
    x_test_scaled = pd.DataFrame(scaler.transform(x_test_final), columns=x_test_final.columns, index=x_test_final.index)
    estimator = make_estimator(config["model_type"], config["params"])
    estimator.fit(x_train_scaled, y_resampled)
    y_probs = estimator.predict_proba(x_test_scaled)[:, 1]
    metrics = compute_metrics(y_test.to_numpy(), y_probs)
    return {
        "dataset": dataset_name,
        "sampling": config["sampling"],
        "model_name": config["model_name"],
        "model_type": config["model_type"],
        "params": config["params"],
        "top_features": top_features,
        "x_train_scaled": x_train_scaled,
        "x_test_scaled": x_test_scaled,
        "y_train_resampled": y_resampled,
        "y_test": y_test.to_numpy(),
        "y_probs": y_probs,
        "metrics": metrics,
    }


def permutation_test_from_scaled(result: dict, n_permutations: int) -> dict:
    y_true = result["y_test"]
    y_train_resampled = result["y_train_resampled"]
    x_train_scaled = result["x_train_scaled"]
    x_test_scaled = result["x_test_scaled"]
    config = PIPELINES[result["dataset"]]
    real_metric = result["metrics"]["auroc"]
    rng = np.random.default_rng(42)
    perm_metrics = []
    for i in range(n_permutations):
        y_perm = shuffle(y_train_resampled, random_state=int(rng.integers(1_000_000_000)))
        estimator = make_estimator(config["model_type"], config["params"])
        estimator.fit(x_train_scaled, y_perm)
        perm_probs = estimator.predict_proba(x_test_scaled)[:, 1]
        perm_metrics.append(float(roc_auc_score(y_true, perm_probs)))
        if (i + 1) % 25 == 0:
            print(f"[{result['dataset']}] permutation {i + 1}/{n_permutations}", flush=True)
    perm_metrics = np.asarray(perm_metrics)
    p_value = float((1 + np.sum(perm_metrics >= real_metric)) / (1 + n_permutations))
    return {
        "real_metric": real_metric,
        "mean_perm": float(perm_metrics.mean()),
        "sd_perm": float(perm_metrics.std(ddof=1)),
        "ci_lower": float(np.quantile(perm_metrics, 0.025)),
        "ci_upper": float(np.quantile(perm_metrics, 0.975)),
        "count_extreme": int(np.sum(perm_metrics >= real_metric)),
        "p_value": p_value,
    }


def compute_saved_reference_metrics(data_dir: Path) -> pd.DataFrame:
    rows = []
    pkl_dir = data_dir / "pickled_models"
    for dataset in DATASET_ORDER:
        suffix = ROC_PKL_SUFFIX[dataset]
        y_test = np.asarray(pd.read_pickle(pkl_dir / f"y_test_{suffix}.pkl"))
        y_probs = np.asarray(pd.read_pickle(pkl_dir / f"y_probs_{suffix}.pkl"))
        metrics = compute_metrics(y_test, y_probs)
        rows.append({
            "dataset": dataset,
            "saved_auroc": metrics["auroc"],
            "saved_sensitivity": metrics["sensitivity"],
            "saved_specificity": metrics["specificity"],
            "saved_accuracy": metrics["accuracy"],
            "saved_mcc": metrics["mcc"],
            "saved_f1": metrics["f1"],
            "saved_threshold": metrics["threshold"],
        })
    return pd.DataFrame(rows)


def make_roc_plot(results: list[dict], output_pdf: Path, output_png: Path) -> None:
    plt.figure(figsize=(7.5, 7.5))
    for result in results:
        fpr, tpr, _ = roc_curve(result["y_test"], result["y_probs"])
        plt.plot(fpr, tpr, lw=1.6, label=f"{result['dataset']} (AUC = {result['metrics']['auroc']:.2f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlim(0, 1)
    plt.ylim(0, 1.05)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("External Validation ROC Curves (Top 30 Features)")
    plt.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig(output_pdf, format="pdf")
    plt.savefig(output_png, dpi=500)
    plt.close()


def format_mean_sd(mean_value: float, sd_value: float) -> str:
    return f"{mean_value:.3f}\u00b1{sd_value:.3f}"


def main() -> None:
    args = parse_args()
    root = args.project_root.resolve()
    data_dir = root / "data"
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    x_train, y_train = load_training_data(data_dir)
    ranked_features = load_ranked_features(data_dir)
    consensus_genes = set(load_consensus_genes(data_dir))
    external_sets = {name: load_dataset(data_dir, name) for name in DATASET_ORDER}
    common_genes = [gene for gene in x_train.columns if gene in consensus_genes and gene in external_sets["GSE20271"][0].columns]
    x_train_subset = x_train[common_genes]
    top_features = ranked_features[:30]

    rerun_results = []
    perm_rows = []
    for dataset in DATASET_ORDER:
        x_test, y_test = external_sets[dataset]
        result = fit_selected_pipeline(dataset, x_train_subset, y_train, x_test, y_test, top_features)
        rerun_results.append(result)
        perm_summary = permutation_test_from_scaled(result, args.permutations)
        perm_rows.append({
            "dataset": dataset,
            "perm_real_auroc": perm_summary["real_metric"],
            "perm_mean": perm_summary["mean_perm"],
            "perm_sd": perm_summary["sd_perm"],
            "perm_ci_lower": perm_summary["ci_lower"],
            "perm_ci_upper": perm_summary["ci_upper"],
            "perm_pvalue": perm_summary["p_value"],
            "count_extreme": perm_summary["count_extreme"],
            "n_permutations": args.permutations,
        })

    rerun_df = pd.DataFrame([{
        "dataset": result["dataset"],
        "n_features": len(result["top_features"]),
        "sampling": result["sampling"],
        "model_name": result["model_name"],
        "threshold": result["metrics"]["threshold"],
        "sensitivity": result["metrics"]["sensitivity"],
        "specificity": result["metrics"]["specificity"],
        "auroc": result["metrics"]["auroc"],
        "mcc": result["metrics"]["mcc"],
        "f1": result["metrics"]["f1"],
        "accuracy": result["metrics"]["accuracy"],
    } for result in rerun_results])
    perm_df = pd.DataFrame(perm_rows)
    saved_df = compute_saved_reference_metrics(data_dir)
    manuscript_df = pd.DataFrame([{"dataset": dataset, **REPORT_TABLE[dataset]} for dataset in DATASET_ORDER])

    comparison_df = rerun_df.merge(perm_df, on="dataset", how="left").merge(saved_df, on="dataset", how="left").merge(manuscript_df, on="dataset", how="left", suffixes=("", "_reported"))
    for col in ["sensitivity", "specificity", "auroc", "mcc", "f1", "accuracy", "perm_mean", "perm_sd", "perm_pvalue"]:
        comparison_df[f"delta_vs_reported_{col}"] = comparison_df[col] - comparison_df[f"{col}_reported"]

    comparison_df["perm_mean_sd_display"] = comparison_df.apply(lambda row: format_mean_sd(row["perm_mean"], row["perm_sd"]), axis=1)

    display_table = comparison_df[["dataset", "n_features", "sensitivity", "specificity", "auroc", "mcc", "f1", "accuracy", "perm_mean_sd_display", "perm_pvalue"]].rename(columns={
        "dataset": "Datasets",
        "n_features": "Nfeats",
        "sensitivity": "Sensitivity",
        "specificity": "Specificity",
        "auroc": "AUROC",
        "mcc": "MCC",
        "f1": "F1 score",
        "accuracy": "Accuracy",
        "perm_mean_sd_display": "Permutation test (AUROC) (mean ± sd)",
        "perm_pvalue": "Permutation test p-value",
    })
    mean_sd_row = {
        "Datasets": "Mean±SD",
        "Nfeats": 30,
        "Sensitivity": f"{comparison_df['sensitivity'].mean():.2f}±{comparison_df['sensitivity'].std(ddof=1):.2f}",
        "Specificity": f"{comparison_df['specificity'].mean():.2f}±{comparison_df['specificity'].std(ddof=1):.2f}",
        "AUROC": f"{comparison_df['auroc'].mean():.2f}±{comparison_df['auroc'].std(ddof=1):.2f}",
        "MCC": f"{comparison_df['mcc'].mean():.2f}±{comparison_df['mcc'].std(ddof=1):.2f}",
        "F1 score": f"{comparison_df['f1'].mean():.2f}±{comparison_df['f1'].std(ddof=1):.2f}",
        "Accuracy": f"{comparison_df['accuracy'].mean():.2f}±{comparison_df['accuracy'].std(ddof=1):.2f}",
        "Permutation test (AUROC) (mean ± sd)": "",
        "Permutation test p-value": "",
    }
    display_table = pd.concat([display_table, pd.DataFrame([mean_sd_row])], ignore_index=True)

    make_roc_plot(
        rerun_results,
        results_dir / "combined_ROC_external_validation_reproduced.pdf",
        results_dir / "combined_ROC_external_validation_reproduced_500dpi.png",
    )

    rerun_df.to_csv(results_dir / "top30_external_validation_rerun_metrics.tsv", sep="\t", index=False)
    perm_df.to_csv(results_dir / "top30_external_validation_permutation_summary.tsv", sep="\t", index=False)
    comparison_df.to_csv(results_dir / "top30_external_validation_comparison.tsv", sep="\t", index=False)
    display_table.to_csv(results_dir / "Table2_external_validation_top30_reproduced.tsv", sep="\t", index=False)

    with open(results_dir / "selected_pipeline_config.json", "w") as handle:
        json.dump(PIPELINES, handle, indent=2)

    summary = {
        "project_root": str(root),
        "inputs_dir": str(data_dir),
        "results_dir": str(results_dir),
        "permutations": args.permutations,
        "top_feature_count": len(top_features),
        "top_features": top_features,
        "dataset_order": DATASET_ORDER,
    }
    with open(results_dir / "run_metadata.json", "w") as handle:
        json.dump(summary, handle, indent=2)

    print("\nReproduced Table 2:")
    print(display_table.to_string(index=False))
    print(f"\nWrote results to: {results_dir}")


if __name__ == "__main__":
    main()
