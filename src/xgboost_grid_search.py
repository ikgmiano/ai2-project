from pathlib import Path
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# Project Paths & Constants
# ---------------------------------------------------------------------------
DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")
PERF_DIR = Path("performances")

TUNED_MODEL_PATH = MODEL_DIR / "xgboost_tuned.joblib"
TUNED_LOGLOSS_PLOT = PERF_DIR / "xgboost_tuned_logloss.png"
TUNED_ERROR_PLOT = PERF_DIR / "xgboost_tuned_error.png"
TUNED_HISTORY_CSV = PERF_DIR / "xgboost_tuned_training_history.csv"
TUNED_RESULTS_CSV = PERF_DIR / "xgboost_tuned_results.csv"
COMPARISON_CSV = PERF_DIR / "wp3_model_comparison.csv"

WP2_RESULTS_CSV = PERF_DIR / "xgboost_baseline_results.csv"
LR_RESULTS_CSV = PERF_DIR / "logistic_regression_baseline_results.csv"

RANDOM_STATE = 8
EVAL_METRICS = ["error", "logloss"]
SCORING = {
    "neg_log_loss": "neg_log_loss",
    "accuracy": "accuracy",
    "roc_auc": "roc_auc",
}

# ---------------------------------------------------------------------------
# All 8 Tuning Experiments (1 = Worst Log Loss -> 8 = Best Logged Log Loss)
# ---------------------------------------------------------------------------
EXPERIMENTS = [
    {
        "exp_num": 1,
        "note": "Validation Log Loss: 0.358943 (Accuracy: 83.74%)",
        "stage1": {
            "max_depth": [1, 2, 3, 4],
            "n_estimators": [50, 100, 150, 200, 300],
        },
        "stage2": {
            "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.08],
            "n_estimators": [1500, 2500, 3500, 4000],
        },
        "stage3": {
            "subsample": [0.2, 0.3, 0.4, 0.5, 0.7],
            "colsample_bytree": [0.3, 0.4, 0.5, 0.6, 0.7],
            "colsample_bylevel": [0.5, 0.6, 0.7, 0.85],
        },
        "stage4": {
            "max_depth": [1, 2],
            "n_estimators": [1100, 1500],
            "learning_rate": [0.05, 0.08],
            "subsample": [0.4, 0.5],
            "colsample_bytree": [0.3, 0.4],
            "colsample_bylevel": [0.7, 0.8],
        },
    },
    {
        "exp_num": 2,
        "note": "Validation Log Loss: 0.358843 (Accuracy: 83.73%)",
        "stage1": {
            "max_depth": [1],
            "n_estimators": [200, 300],
        },
        "stage2": {
            "learning_rate": [0.02, 0.028, 0.035],
            "n_estimators": [2500, 3000, 3500],
        },
        "stage3": {
            "subsample": [0.25, 0.3, 0.35],
            "colsample_bytree": [0.45, 0.5, 0.55],
            "colsample_bylevel": [0.5, 0.6, 0.7],
        },
        "stage4": {
            "max_depth": [1, 2],
            "n_estimators": [2600, 3500],
            "learning_rate": [0.01, 0.035],
            "subsample": [0.35, 0.45],
            "colsample_bytree": [0.45, 0.55],
            "colsample_bylevel": [0.5, 0.6],
        },
    },
    {
        "exp_num": 3,
        "note": "Validation Log Loss: 0.358836 (Accuracy: 83.66%)",
        "stage1": {
            "max_depth": [1],
            "n_estimators": [200, 250, 300],
        },
        "stage2": {
            "learning_rate": [0.025, 0.03, 0.04],
            "n_estimators": [2000, 2500, 3000],
        },
        "stage3": {
            "subsample": [0.25, 0.3, 0.4],
            "colsample_bytree": [0.4, 0.5],
            "colsample_bylevel": [0.5, 0.65, 0.75],
        },
        "stage4": {
            "max_depth": [1, 2],
            "n_estimators": [2250, 3000],
            "learning_rate": [0.01, 0.04],
            "subsample": [0.4, 0.5],
            "colsample_bytree": [0.5, 0.6],
            "colsample_bylevel": [0.5, 0.6],
        },
    },
    {
        "exp_num": 4,
        "note": "Validation Log Loss: 0.358834 (Accuracy: 83.74%)",
        "stage1": {
            "max_depth": [1],
            "n_estimators": [200],
        },
        "stage2": {
            "learning_rate": [0.015, 0.02, 0.025],
            "n_estimators": [2500, 3500, 4500],
        },
        "stage3": {
            "subsample": [0.25, 0.3, 0.35],
            "colsample_bytree": [0.4, 0.5, 0.6],
            "colsample_bylevel": [0.6, 0.7, 0.8],
        },
        "stage4": {
            "max_depth": [1, 2],
            "n_estimators": [3400, 4500],
            "learning_rate": [0.01, 0.025],
            "subsample": [0.35, 0.45],
            "colsample_bytree": [0.5, 0.6],
            "colsample_bylevel": [0.7, 0.8],
        },
    },
    {
        "exp_num": 5,
        "note": "Validation Log Loss: 0.358775 (Accuracy: 83.69%)",
        "stage1": {
            "max_depth": [1],
            "n_estimators": [250, 300, 400],
        },
        "stage2": {
            "learning_rate": [0.015, 0.02, 0.03],
            "n_estimators": [3000, 4000],
        },
        "stage3": {
            "subsample": [0.2, 0.3, 0.35],
            "colsample_bytree": [0.4, 0.5],
            "colsample_bylevel": [0.5, 0.7],
        },
        "stage4": {
            "max_depth": [1, 2],
            "n_estimators": [3000, 4000],
            "learning_rate": [0.01, 0.03],
            "subsample": [0.3, 0.4],
            "colsample_bytree": [0.5, 0.6],
            "colsample_bylevel": [0.7, 0.8],
        },
    },
    {
        "exp_num": 6,
        "note": "Validation Log Loss: 0.358754 (Accuracy: 83.76%) — Recorded across two identical-grid runs",
        "stage1": {
            "max_depth": [1, 2],
            "n_estimators": [150, 200, 300],
        },
        "stage2": {
            "learning_rate": [0.025, 0.03, 0.035],
            "n_estimators": [2500, 3000, 3500],
        },
        "stage3": {
            "subsample": [0.25, 0.3],
            "colsample_bytree": [0.4, 0.5, 0.6],
            "colsample_bylevel": [0.4, 0.5, 0.6],
        },
        "stage4": {
            "max_depth": [1, 2],
            "n_estimators": [2600, 3500],
            "learning_rate": [0.01, 0.035],
            "subsample": [0.3, 0.4],
            "colsample_bytree": [0.5, 0.6],
            "colsample_bylevel": [0.4, 0.5],
        },
    },
    {
        "exp_num": 7,
        "note": "Validation Log Loss: 0.358666 (Accuracy: 83.80%)",
        "stage1": {
            "max_depth": [1, 2],
            "n_estimators": [300, 400],
        },
        "stage2": {
            "learning_rate": [0.015, 0.025, 0.03],
            "n_estimators": [2500, 3000, 3500],
        },
        "stage3": {
            "subsample": [0.25, 0.3, 0.4],
            "colsample_bytree": [0.5, 0.6],
            "colsample_bylevel": [0.7, 0.8],
        },
        "stage4": {
            "max_depth": [1, 2],
            "n_estimators": [2600, 3500],
            "learning_rate": [0.01, 0.03],
            "subsample": [0.25, 0.35],
            "colsample_bytree": [0.5, 0.6],
            "colsample_bylevel": [0.7, 0.8],
        },
    },
    {
        "exp_num": 8,
        "note": "Validation Log Loss: 0.358642 (Accuracy: 83.78%) — Best Logged Log Loss",
        "stage1": {
            "max_depth": [1, 2, 3, 5],
            "n_estimators": [50, 100, 150, 200],
        },
        "stage2": {
            "learning_rate": [0.01, 0.03, 0.05, 0.1],
            "n_estimators": [500, 1000, 1500, 2500],
        },
        "stage3": {
            "subsample": [0.3, 0.5, 0.7, 1.0],
            "colsample_bytree": [0.5, 0.7, 0.85, 1.0],
            "colsample_bylevel": [0.6, 0.85, 1.0],
        },
        "stage4": {
            "max_depth": [1, 2],
            "n_estimators": [1900, 2500],
            "learning_rate": [0.03, 0.05],
            "subsample": [0.3, 0.4],
            "colsample_bytree": [0.5, 0.6],
            "colsample_bylevel": [0.6, 0.7],
        },
    },
]


def with_exp_suffix(path: Path, exp_num: int) -> Path:
    """Append _exp<n> before the file extension (e.g., foo.png -> foo_exp1.png)."""
    return path.with_name(f"{path.stem}_exp{exp_num}{path.suffix}")


# ===========================================================================
# STEP 1: Load Data & Construct PredefinedSplit
# ===========================================================================
def load_data_and_predefined_split() -> (
    tuple[
        pd.DataFrame,
        pd.Series,
        pd.DataFrame,
        pd.Series,
        pd.DataFrame,
        pd.Series,
        PredefinedSplit,
    ]
):
    """
    Load WP1 training/validation CSVs and build a leak-free PredefinedSplit.

    - test_fold = -1 marks rows strictly used for training (64,000 rows).
    - test_fold =  0 marks rows strictly used for validation (16,000 rows).
    The 20% testing split (20,000 rows) is never loaded or referenced in WP3.
    """
    X_train = pd.read_csv(DATA_DIR / "X_train_encoded.csv")
    y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze("columns")
    X_val = pd.read_csv(DATA_DIR / "X_val_encoded.csv")
    y_val = pd.read_csv(DATA_DIR / "y_val.csv").squeeze("columns")

    X_train_val = pd.concat([X_train, X_val], axis=0, ignore_index=True)
    y_train_val = pd.concat([y_train, y_val], axis=0, ignore_index=True) # type: ignore

    test_fold = np.concatenate(
        [
            np.full(len(X_train), -1, dtype=int),
            np.zeros(len(X_val), dtype=int),
        ]
    )
    predefined_split = PredefinedSplit(test_fold=test_fold)

    print("=== Step 1: Load WP1 Partitions & Build PredefinedSplit ===")
    print(f"Training split:      {X_train.shape}")
    print(f"Validation split:    {X_val.shape}")
    print(f"Combined search set: {X_train_val.shape}")
    print(f"PredefinedSplit folds: {predefined_split.get_n_splits()}")

    return (
        X_train,
        y_train,
        X_val,
        y_val,
        X_train_val,
        y_train_val,
        predefined_split,
    ) # type: ignore


# ===========================================================================
# Helper: Run GridSearchCV with Multithreading (Brownlee Ch. 11)
# ===========================================================================
def run_grid_stage(
    stage_name: str,
    base_params: dict,
    param_grid: dict,
    X_train_val: pd.DataFrame,
    y_train_val: pd.Series,
    cv: PredefinedSplit,
    output_csv: Path,
) -> tuple[dict, pd.DataFrame, float]:
    """Execute an exhaustive GridSearchCV stage against the fixed WP1 validation set."""
    n_candidates = int(np.prod([len(v) for v in param_grid.values()]))
    print(f"\n=== {stage_name} ({n_candidates} combinations) ===")
    print(f"Fixed params: {base_params}")
    print(f"Search grid:  {param_grid}")

    estimator = XGBClassifier(
        random_state=RANDOM_STATE,
        n_jobs=1,
        tree_method="hist",
        eval_metric="logloss",
        **base_params,
    )

    grid = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        scoring=SCORING,
        cv=cv,
        n_jobs=-1,
        refit=False,
        verbose=1,
        return_train_score=True,
    )

    t0 = time.perf_counter()
    grid.fit(X_train_val, y_train_val)
    elapsed = time.perf_counter() - t0

    results_df = pd.DataFrame(grid.cv_results_).copy()
    results_df["val_logloss"] = -results_df["mean_test_neg_log_loss"]
    results_df["train_logloss"] = -results_df["mean_train_neg_log_loss"]
    results_df["val_accuracy"] = results_df["mean_test_accuracy"]
    results_df["val_roc_auc"] = results_df["mean_test_roc_auc"]
    results_df = results_df.sort_values("val_logloss", ascending=True).reset_index(
        drop=True
    )

    results_df.to_csv(output_csv, index=False)

    best_row = results_df.iloc[0]
    best_params = best_row["params"]
    print(f"Completed in {elapsed:.1f}s -> saved to {output_csv}")
    print(f"Best stage params:   {best_params}")
    print(
        f"Best val log loss:   {best_row['val_logloss']:.6f} "
        f"| accuracy: {best_row['val_accuracy'] * 100.0:.2f}% "
        f"| ROC-AUC: {best_row['val_roc_auc']:.4f}"
    )

    return best_params, results_df, elapsed


# ===========================================================================
# Plotting Helpers (Brownlee Ch. 10, 14, 15, 16)
# ===========================================================================
def plot_two_param_curve(
    results_df: pd.DataFrame,
    x_param: str,
    series_param: str,
    xlabel: str,
    series_label: str,
    title: str,
    output_path: Path,
) -> None:
    """Plot validation log loss across a 2D hyperparameter grid."""
    fig, ax = plt.subplots(figsize=(8, 5))
    x_col = f"param_{x_param}"
    s_col = f"param_{series_param}"

    for val, group in results_df.groupby(s_col):
        g = group.sort_values(x_col)
        ax.plot(
            g[x_col],
            g["val_logloss"],
            marker="o",
            linewidth=2,
            label=f"{series_label}={val}",
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Validation Log Loss")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved tuning plot to: {output_path}")


def plot_subsampling_summary(results_df: pd.DataFrame, output_path: Path) -> None:
    """Plot marginal mean validation log loss for row and column subsampling."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    specs = [
        ("param_subsample", "subsample (Row Sampling)"),
        ("param_colsample_bytree", "colsample_bytree (Tree Columns)"),
        ("param_colsample_bylevel", "colsample_bylevel (Level Columns)"),
    ]

    for ax, (col, label) in zip(axes, specs):
        agg = results_df.groupby(col)["val_logloss"].agg(["mean", "min"]).reset_index()
        ax.plot(agg[col], agg["mean"], marker="o", linewidth=2, label="Mean Log Loss")
        ax.plot(
            agg[col],
            agg["min"],
            marker="s",
            linestyle="--",
            linewidth=1.8,
            label="Best Log Loss",
        )
        ax.set_xlabel(label)
        ax.grid(True, alpha=0.3)
        ax.legend()

    axes[0].set_ylabel("Validation Log Loss")
    fig.suptitle("Stage 3: Stochastic Gradient Boosting Subsampling (Ch. 16)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved subsampling plot to: {output_path}")


def save_learning_curve(
    x_axis: range,
    train_scores: list[float],
    val_scores: list[float],
    ylabel: str,
    title: str,
    output_path: Path,
) -> None:
    """Plot Train vs. Validation learning curve for the final tuned XGBoost model."""
    best_iter = int(np.argmin(val_scores))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x_axis, train_scores, label="Train", linewidth=2)
    ax.plot(x_axis, val_scores, label="Validation", linewidth=2)
    ax.axvline(
        best_iter,
        color="gray",
        linestyle="--",
        linewidth=1.2,
        label=f"Min Validation ({best_iter})",
    )
    ax.scatter([best_iter], [val_scores[best_iter]], color="red", zorder=5)
    ax.legend()
    ax.set_xlabel("Boosting Iteration")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved learning curve to: {output_path}")


def _format_params(params: dict) -> str:
    if not params:
        return "None"
    return ", ".join(f"{k}={v}" for k, v in params.items())


def save_experiment_comparison_plot(
    exp_num: int,
    stage1_best: dict,
    stage2_best: dict,
    stage3_best: dict,
    stage4_best: dict,
    tuned_summary: dict,
    comp_df: pd.DataFrame,
) -> Path:
    """Save xgboost_tuning_experiment_exp<n>.png from selected stage params & metrics."""
    out_path = with_exp_suffix(PERF_DIR / "xgboost_tuning_experiment.png", exp_num)

    xgb_base = {
        "label": "Untuned XGBoost",
        "accuracy": np.nan,
        "logloss": np.nan,
        "roc_auc": np.nan,
        "f1": np.nan,
    }
    lr_base = {
        "label": "Logistic Baseline",
        "accuracy": np.nan,
        "logloss": np.nan,
        "roc_auc": np.nan,
        "f1": np.nan,
    }

    xgb_rows = comp_df[
        comp_df["model"].str.contains("Baseline XGBoost", case=False, na=False)
    ]
    if not xgb_rows.empty:
        r = xgb_rows.iloc[0]
        xgb_base.update(
            {
                "accuracy": float(r["validation_accuracy"]),
                "logloss": float(r["validation_logloss"]),
                "roc_auc": (
                    float(r["validation_roc_auc"])
                    if pd.notna(r["validation_roc_auc"])
                    else np.nan
                ),
                "f1": (
                    float(r["validation_f1"])
                    if pd.notna(r["validation_f1"])
                    else np.nan
                ),
            }
        )

    lr_rows = comp_df[
        comp_df["model"].str.contains("Logistic Regression", case=False, na=False)
    ]
    if not lr_rows.empty:
        r = lr_rows.iloc[0]
        lr_base.update(
            {
                "accuracy": float(r["validation_accuracy"]),
                "logloss": float(r["validation_logloss"]),
                "roc_auc": (
                    float(r["validation_roc_auc"])
                    if pd.notna(r["validation_roc_auc"])
                    else np.nan
                ),
                "f1": (
                    float(r["validation_f1"])
                    if pd.notna(r["validation_f1"])
                    else np.nan
                ),
            }
        )

    tuned_label = f"Tuned XGBoost (Exp {exp_num})"
    tuned_acc = float(tuned_summary["validation_accuracy"])
    tuned_ll = float(tuned_summary["validation_logloss"])
    tuned_auc = float(tuned_summary["validation_roc_auc"])
    tuned_f1 = float(tuned_summary["validation_f1"])

    models = [xgb_base["label"], lr_base["label"], tuned_label]
    colors = ["#9AA5B1", "#2B6CB0", "#2F855A"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2))
    fig.subplots_adjust(top=0.73, bottom=0.26, wspace=0.28)

    ax_ll = axes[0]
    ll_vals = [xgb_base["logloss"], lr_base["logloss"], tuned_ll]
    bars_ll = ax_ll.bar(
        models,
        ll_vals,
        color=colors,
        width=0.52,
        edgecolor="#1A202C",
        linewidth=0.6,
    )
    ax_ll.set_title(
        "Validation Log Loss (Lower is Better)",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax_ll.set_ylabel("Log Loss")
    finite_ll = [v for v in ll_vals if np.isfinite(v)]
    if finite_ll:
        ax_ll.set_ylim(min(finite_ll) - 0.004, max(finite_ll) + 0.004)
    ax_ll.grid(axis="y", linestyle="--", alpha=0.45)
    ax_ll.set_axisbelow(True)

    for bar in bars_ll:
        h = bar.get_height()
        if np.isfinite(h):
            ax_ll.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.00025,
                f"{h:.6f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    if np.isfinite(lr_base["logloss"]):
        ax_ll.axhline(
            lr_base["logloss"],
            color="#2B6CB0",
            linestyle=":",
            linewidth=1.2,
            label=f"LogReg Ref ({lr_base['logloss']:.6f})",
        )
        ax_ll.legend(loc="upper right", fontsize=8.5, frameon=True)

    ax_m = axes[1]
    metric_names = ["Accuracy", "ROC-AUC", "F1 Score"]
    x = np.arange(len(metric_names))
    width = 0.25

    groups = [
        (
            xgb_base["label"],
            colors[0],
            [xgb_base["accuracy"], xgb_base["roc_auc"], xgb_base["f1"]],
        ),
        (
            lr_base["label"],
            colors[1],
            [lr_base["accuracy"], lr_base["roc_auc"], lr_base["f1"]],
        ),
        (tuned_label, colors[2], [tuned_acc, tuned_auc, tuned_f1]),
    ]

    for idx, (lbl, col, vals) in enumerate(groups):
        offset = (idx - 1) * width
        bars = ax_m.bar(
            x + offset,
            vals,
            width=width,
            label=lbl,
            color=col,
            edgecolor="#1A202C",
            linewidth=0.6,
        )
        for bar in bars:
            h = bar.get_height()
            if np.isfinite(h):
                ax_m.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 0.003,
                    f"{h:.4f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold",
                )
            else:
                ax_m.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    0.69,
                    "N/A",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color="#666666",
                    style="italic",
                )

    ax_m.set_title(
        "Classification Metrics Comparison (Higher is Better)",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax_m.set_ylabel("Score")
    ax_m.set_xticks(x)
    ax_m.set_xticklabels(metric_names)
    ax_m.set_ylim(0.68, 0.94)
    ax_m.grid(axis="y", linestyle="--", alpha=0.45)
    ax_m.set_axisbelow(True)
    ax_m.legend(loc="lower right", fontsize=8.5, frameon=True)

    delta_xgb = (
        (xgb_base["logloss"] - tuned_ll) if np.isfinite(xgb_base["logloss"]) else np.nan
    )
    delta_lr = (
        (tuned_ll - lr_base["logloss"]) if np.isfinite(lr_base["logloss"]) else np.nan
    )

    subtitle_parts = []
    if np.isfinite(delta_xgb):
        subtitle_parts.append(f"vs. Untuned XGB Log Loss: {-delta_xgb:+.6f}")
    if np.isfinite(delta_lr):
        subtitle_parts.append(f"vs. Logistic Log Loss: {delta_lr:+.6f}")
    subtitle = " | ".join(subtitle_parts)

    fig.suptitle(
        f"XGBoost Tuning Experiment {exp_num} — Model Benchmark Comparison\n{subtitle}",
        fontsize=12.5,
        fontweight="bold",
        y=0.95,
    )

    fig.text(
        0.5,
        0.79,
        f"Final Selected Params: {_format_params(stage4_best)}",
        ha="center",
        va="center",
        fontsize=9,
        fontweight="bold",
        color="#1A365D",
        bbox=dict(
            boxstyle="round,pad=0.35", facecolor="#EDF2F7", edgecolor="#CBD5E0"
        ),
    )

    stage_breakdown = (
        f"Stage 1 Best: {_format_params(stage1_best)}  |  "
        f"Stage 2 Best: {_format_params(stage2_best)}\n"
        f"Stage 3 Best: {_format_params(stage3_best)}  |  "
        f"Stage 4 Best: {_format_params(stage4_best)}"
    )
    fig.text(
        0.5,
        0.07,
        stage_breakdown,
        ha="center",
        va="center",
        fontsize=8.5,
        color="#2D3748",
    )

    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved experiment comparison plot to: {out_path}")
    return out_path


# ===========================================================================
# STEP 6: Fit Final Tuned Model on X_train Only, Evaluate, Plot, Serialize
# ===========================================================================
def train_evaluate_and_save_final_model(
    exp_num: int,
    best_params: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    total_search_seconds: float,
) -> dict:
    """Fit optimal XGBClassifier on X_train, evaluate on X_val, save plots/model."""
    print(f"\n=== [Exp {exp_num}] Final Step: Fit Optimal XGBoost Model & Evaluate ===")
    print(f"Optimal hyperparameters: {best_params}")

    final_model = XGBClassifier(
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist",
        eval_metric=EVAL_METRICS,
        **best_params,
    )

    final_model.fit(
        X_train,
        y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        verbose=False,
    )

    y_pred = final_model.predict(X_val)
    y_prob = final_model.predict_proba(X_val)[:, 1]

    acc = accuracy_score(y_val, y_pred)
    ll = log_loss(y_val, y_prob)
    auc = roc_auc_score(y_val, y_prob)
    prec = precision_score(y_val, y_pred)
    rec = recall_score(y_val, y_pred)
    f1 = f1_score(y_val, y_pred)

    print("Tuned XGBoost Results (Validation Set)")
    print(f"Accuracy:                 {acc * 100.0:.2f}%")
    print(f"Validation Log Loss:      {ll:.6f}")
    print(f"ROC-AUC:                  {auc:.4f}")
    print(f"Precision / Recall / F1:  {prec:.4f} / {rec:.4f} / {f1:.4f}")
    print("\nConfusion Matrix:\n", confusion_matrix(y_val, y_pred))
    print(
        "\nClassification Report:\n",
        classification_report(y_val, y_pred, digits=4),
    )

    eval_results = final_model.evals_result()
    epochs = len(eval_results["validation_0"]["logloss"])
    x_axis = range(epochs)

    save_learning_curve(
        x_axis=x_axis,
        train_scores=eval_results["validation_0"]["logloss"],
        val_scores=eval_results["validation_1"]["logloss"],
        ylabel="Log Loss",
        title=f"Tuned XGBoost Log Loss (Exp {exp_num})",
        output_path=with_exp_suffix(TUNED_LOGLOSS_PLOT, exp_num),
    )
    save_learning_curve(
        x_axis=x_axis,
        train_scores=eval_results["validation_0"]["error"],
        val_scores=eval_results["validation_1"]["error"],
        ylabel="Classification Error",
        title=f"Tuned XGBoost Classification Error (Exp {exp_num})",
        output_path=with_exp_suffix(TUNED_ERROR_PLOT, exp_num),
    )

    pd.DataFrame(
        {
            "iteration": list(x_axis),
            "training_error": eval_results["validation_0"]["error"],
            "validation_error": eval_results["validation_1"]["error"],
            "training_logloss": eval_results["validation_0"]["logloss"],
            "validation_logloss": eval_results["validation_1"]["logloss"],
        }
    ).to_csv(with_exp_suffix(TUNED_HISTORY_CSV, exp_num), index=False)

    exp_model_path = with_exp_suffix(TUNED_MODEL_PATH, exp_num)
    joblib.dump(final_model, exp_model_path)
    joblib.dump(final_model, TUNED_MODEL_PATH)

    loaded = joblib.load(exp_model_path)
    loaded_preds = loaded.predict(X_val)
    loaded_probs = loaded.predict_proba(X_val)[:, 1]
    loaded_acc = accuracy_score(y_val, loaded_preds)

    assert np.array_equal(y_pred, loaded_preds)
    assert np.allclose(y_prob, loaded_probs)

    summary = {
        "experiment": exp_num,
        "model": f"Tuned XGBoost (Exp {exp_num})",
        "training_records": len(X_train),
        "validation_records": len(X_val),
        "number_of_features": X_train.shape[1],
        "validation_accuracy": acc,
        "validation_logloss": ll,
        "validation_roc_auc": auc,
        "validation_precision": prec,
        "validation_recall": rec,
        "validation_f1": f1,
        "loaded_model_accuracy": loaded_acc,
        "total_grid_search_seconds": round(total_search_seconds, 2),
        **best_params,
    }
    pd.DataFrame([summary]).to_csv(
        with_exp_suffix(TUNED_RESULTS_CSV, exp_num), index=False
    )
    pd.DataFrame([summary]).to_csv(TUNED_RESULTS_CSV, index=False)
    return summary


def export_model_comparison(exp_num: int, tuned_summary: dict) -> pd.DataFrame:
    """Consolidate WP2 Baseline XGBoost, WP3 Logistic Regression, and Tuned XGBoost."""
    rows = []

    if WP2_RESULTS_CSV.exists():
        wp2 = pd.read_csv(WP2_RESULTS_CSV).iloc[0]
        rows.append(
            {
                "model": wp2["model"],
                "validation_accuracy": wp2["validation_accuracy"],
                "validation_logloss": wp2["best_validation_logloss"],
                "validation_roc_auc": np.nan,
                "validation_f1": np.nan,
            }
        )

    if LR_RESULTS_CSV.exists():
        lr = pd.read_csv(LR_RESULTS_CSV).iloc[0]
        rows.append(
            {
                "model": lr["model"],
                "validation_accuracy": lr["validation_accuracy"],
                "validation_logloss": lr["validation_logloss"],
                "validation_roc_auc": lr["validation_roc_auc"],
                "validation_f1": lr["validation_f1"],
            }
        )

    rows.append(
        {
            "model": tuned_summary["model"],
            "validation_accuracy": tuned_summary["validation_accuracy"],
            "validation_logloss": tuned_summary["validation_logloss"],
            "validation_roc_auc": tuned_summary["validation_roc_auc"],
            "validation_f1": tuned_summary["validation_f1"],
        }
    )

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(with_exp_suffix(COMPARISON_CSV, exp_num), index=False)
    comp_df.to_csv(COMPARISON_CSV, index=False)
    print(f"\n=== [Exp {exp_num}] WP3 Validation Benchmark Comparison ===")
    print(comp_df.to_string(index=False))
    return comp_df


# ===========================================================================
# Single Experiment Runner
# ===========================================================================
def run_single_experiment(
    exp_cfg: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_train_val: pd.DataFrame,
    y_train_val: pd.Series,
    ps: PredefinedSplit,
) -> dict:
    exp_num = exp_cfg["exp_num"]
    print(f"\n#######################################################################")
    print(f"# RUNNING EXPERIMENT {exp_num}: {exp_cfg['note']}")
    print(f"#######################################################################")

    total_time = 0.0

    # Stage 1
    stage1_best, stage1_df, t1 = run_grid_stage(
        stage_name=f"Exp {exp_num} - Stage 1 (Ch. 14): max_depth x n_estimators",
        base_params={},
        param_grid=exp_cfg["stage1"],
        X_train_val=X_train_val,
        y_train_val=y_train_val,
        cv=ps,
        output_csv=with_exp_suffix(
            PERF_DIR / "xgboost_gridsearch_stage1_trees.csv", exp_num
        ),
    )
    total_time += t1
    plot_two_param_curve(
        results_df=stage1_df,
        x_param="n_estimators",
        series_param="max_depth",
        xlabel="n_estimators (Number of Trees)",
        series_label="max_depth",
        title=f"Exp {exp_num} - Stage 1 (Ch. 14): n_estimators vs. max_depth Log Loss",
        output_path=with_exp_suffix(
            PERF_DIR / "wp3_stage1_depth_trees.png", exp_num
        ),
    )

    # Stage 2
    stage2_best, stage2_df, t2 = run_grid_stage(
        stage_name=f"Exp {exp_num} - Stage 2 (Ch. 15): learning_rate x n_estimators",
        base_params={"max_depth": stage1_best["max_depth"]},
        param_grid=exp_cfg["stage2"],
        X_train_val=X_train_val,
        y_train_val=y_train_val,
        cv=ps,
        output_csv=with_exp_suffix(
            PERF_DIR / "xgboost_gridsearch_stage2_lr.csv", exp_num
        ),
    )
    total_time += t2
    plot_two_param_curve(
        results_df=stage2_df,
        x_param="n_estimators",
        series_param="learning_rate",
        xlabel="n_estimators (Number of Trees)",
        series_label="learning_rate",
        title=f"Exp {exp_num} - Stage 2 (Ch. 15): learning_rate vs. n_estimators Log Loss",
        output_path=with_exp_suffix(
            PERF_DIR / "wp3_stage2_lr_trees.png", exp_num
        ),
    )

    # Stage 3
    stage3_best, stage3_df, t3 = run_grid_stage(
        stage_name=f"Exp {exp_num} - Stage 3 (Ch. 16): Row & Column Subsampling",
        base_params={
            "max_depth": stage1_best["max_depth"],
            "learning_rate": stage2_best["learning_rate"],
            "n_estimators": stage2_best["n_estimators"],
        },
        param_grid=exp_cfg["stage3"],
        X_train_val=X_train_val,
        y_train_val=y_train_val,
        cv=ps,
        output_csv=with_exp_suffix(
            PERF_DIR / "xgboost_gridsearch_stage3_subsampling.csv", exp_num
        ),
    )
    total_time += t3
    plot_subsampling_summary(
        results_df=stage3_df,
        output_path=with_exp_suffix(
            PERF_DIR / "wp3_stage3_subsampling.png", exp_num
        ),
    )

    # Stage 4
    stage4_best, _, t4 = run_grid_stage(
        stage_name=f"Exp {exp_num} - Stage 4: Joint Exhaustive Refinement (All 6 Hyperparameters)",
        base_params={},
        param_grid=exp_cfg["stage4"],
        X_train_val=X_train_val,
        y_train_val=y_train_val,
        cv=ps,
        output_csv=with_exp_suffix(
            PERF_DIR / "xgboost_gridsearch_stage4_joint.csv", exp_num
        ),
    )
    total_time += t4

    # Final Fit & Comparison Plot
    tuned_summary = train_evaluate_and_save_final_model(
        exp_num=exp_num,
        best_params=stage4_best,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        total_search_seconds=total_time,
    )
    comp_df = export_model_comparison(exp_num, tuned_summary)
    save_experiment_comparison_plot(
        exp_num=exp_num,
        stage1_best=stage1_best,
        stage2_best=stage2_best,
        stage3_best=stage3_best,
        stage4_best=stage4_best,
        tuned_summary=tuned_summary,
        comp_df=comp_df,
    )
    return tuned_summary


# ===========================================================================
# Main Execution Flow
# ===========================================================================
def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PERF_DIR.mkdir(parents=True, exist_ok=True)

    (
        X_train,
        y_train,
        X_val,
        y_val,
        X_train_val,
        y_train_val,
        ps,
    ) = load_data_and_predefined_split()

    all_summaries = []
    for exp_cfg in EXPERIMENTS:
        summary = run_single_experiment(
            exp_cfg=exp_cfg,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_train_val=X_train_val,
            y_train_val=y_train_val,
            ps=ps,
        )
        all_summaries.append(summary)

    ranked_df = (
        pd.DataFrame(all_summaries)
        .sort_values("validation_logloss", ascending=True)
        .reset_index(drop=True)
    )
    ranked_csv = PERF_DIR / "xgboost_all_8_experiments_ranked.csv"
    ranked_df.to_csv(ranked_csv, index=False)
    print(f"\n=== All 8 Experiments Ranked (Best Log Loss First) ===")
    print(
        ranked_df[
            [
                "experiment",
                "validation_logloss",
                "validation_accuracy",
                "validation_roc_auc",
                "validation_f1",
            ]
        ].to_string(index=False)
    )
    print(f"\nSaved ranked summary to: {ranked_csv}")


if __name__ == "__main__":
    main()