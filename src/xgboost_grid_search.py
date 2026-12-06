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
    y_train_val = pd.concat([y_train, y_val], axis=0, ignore_index=True)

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
    )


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
    """
    Execute an exhaustive GridSearchCV stage against the fixed WP1 validation set.

    Book Reference:
        Brownlee (2018), Chapter 11 ("Tune Multithreading Support for XGBoost"):
        Set n_jobs=1 inside XGBClassifier when GridSearchCV runs with n_jobs=-1
        to avoid nested OpenMP thread contention across CPU cores.
    Design Note:
        refit=False prevents GridSearchCV from refitting on X_train + X_val combined
        before validation metrics are computed. Optimal hyperparameters are extracted
        directly from cv_results_ ranked by lowest validation log loss.
    """
    n_candidates = int(np.prod([len(v) for v in param_grid.values()]))
    print(f"\n=== {stage_name} ({n_candidates} combinations) ===")
    print(f"Fixed params: {base_params}")
    print(f"Search grid:  {param_grid}")

    estimator = XGBClassifier(
        random_state=RANDOM_STATE,
        n_jobs=1,  # Single-threaded estimator; GridSearchCV handles parallelism
        tree_method="hist",
        eval_metric="logloss",
        **base_params,
    )

    grid = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        scoring=SCORING,
        cv=cv,
        n_jobs=-1,  # Utilize all available CPU cores across grid candidates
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
    """Plot validation log loss across a 2D hyperparameter grid (Brownlee Ch. 14/15)."""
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
    """Plot marginal mean validation log loss for row and column subsampling (Ch. 16)."""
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


# ===========================================================================
# Helper: Build Stage 4 Joint Refinement Grid Around Stage 1-3 Winners
# ===========================================================================
def build_joint_refinement_grid(
    best_depth: int,
    best_n_estimators: int,
    best_lr: float,
    best_subsample: float,
    best_colsample_bytree: float,
    best_colsample_bylevel: float,
) -> dict:
    """
    Construct a compact simultaneous exhaustive grid across all 6 hyperparameters
    centered around the Stage 1–3 winners to capture cross-parameter interactions.
    """
    depths = sorted({max(2, best_depth - 1), best_depth, best_depth + 1})

    n_est_candidates = sorted(
        {
            max(50, int(round(best_n_estimators * 0.75 / 50) * 50)),
            best_n_estimators,
            int(round(best_n_estimators * 1.25 / 50) * 50),
        }
    )

    lr_grid_ladder = [0.01, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3]
    closest_idx = min(
        range(len(lr_grid_ladder)), key=lambda i: abs(lr_grid_ladder[i] - best_lr)
    )
    lr_candidates = sorted(
        {
            lr_grid_ladder[max(0, closest_idx - 1)],
            best_lr,
            lr_grid_ladder[min(len(lr_grid_ladder) - 1, closest_idx + 1)],
        }
    )

    def _pair_around(val: float, step: float = 0.1) -> list[float]:
        low = round(max(0.5, val - step), 2)
        high = round(min(1.0, val + step), 2)
        # Keep 2 values around winner so total joint combinations stay tractable
        if val == 1.0:
            return [low, 1.0]
        return sorted({val, high})

    return {
        "max_depth": depths,
        "n_estimators": n_est_candidates[:2] if len(n_est_candidates) > 2 else n_est_candidates,
        "learning_rate": lr_candidates[:2] if len(lr_candidates) > 2 else lr_candidates,
        "subsample": _pair_around(best_subsample),
        "colsample_bytree": _pair_around(best_colsample_bytree),
        "colsample_bylevel": _pair_around(best_colsample_bylevel),
    }


# ===========================================================================
# STEP 6: Fit Final Tuned Model on X_train Only, Evaluate, Plot, Serialize
# ===========================================================================
def train_evaluate_and_save_final_model(
    best_params: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    total_search_seconds: float,
) -> dict:
    """
    Fit the GridSearchCV-optimal XGBClassifier strictly on X_train (64,000 rows),
    evaluate on X_val (16,000 rows), export learning curves, and serialize via Joblib.
    """
    print("\n=== Final Step: Fit Optimal XGBoost Model on X_train & Evaluate ===")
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

    # Export learning curves & per-iteration history
    eval_results = final_model.evals_result()
    epochs = len(eval_results["validation_0"]["logloss"])
    x_axis = range(epochs)

    save_learning_curve(
        x_axis=x_axis,
        train_scores=eval_results["validation_0"]["logloss"],
        val_scores=eval_results["validation_1"]["logloss"],
        ylabel="Log Loss",
        title="Tuned XGBoost Log Loss",
        output_path=TUNED_LOGLOSS_PLOT,
    )
    save_learning_curve(
        x_axis=x_axis,
        train_scores=eval_results["validation_0"]["error"],
        val_scores=eval_results["validation_1"]["error"],
        ylabel="Classification Error",
        title="Tuned XGBoost Classification Error",
        output_path=TUNED_ERROR_PLOT,
    )

    pd.DataFrame(
        {
            "iteration": list(x_axis),
            "training_error": eval_results["validation_0"]["error"],
            "validation_error": eval_results["validation_1"]["error"],
            "training_logloss": eval_results["validation_0"]["logloss"],
            "validation_logloss": eval_results["validation_1"]["logloss"],
        }
    ).to_csv(TUNED_HISTORY_CSV, index=False)

    # Serialize with Joblib and verify exact fidelity
    joblib.dump(final_model, TUNED_MODEL_PATH)
    loaded = joblib.load(TUNED_MODEL_PATH)
    loaded_preds = loaded.predict(X_val)
    loaded_probs = loaded.predict_proba(X_val)[:, 1]
    loaded_acc = accuracy_score(y_val, loaded_preds)

    assert np.array_equal(
        y_pred, loaded_preds
    ), "Loaded tuned XGBoost predictions do not match original model."
    assert np.allclose(
        y_prob, loaded_probs
    ), "Loaded tuned XGBoost probabilities do not match original model."

    print(f"\nSaved tuned model to:    {TUNED_MODEL_PATH}")
    print(f"Loaded Model Accuracy:   {loaded_acc * 100.0:.2f}%")
    print("Serialization check passed: predictions and probabilities are identical.")

    summary = {
        "model": "Tuned XGBoost (GridSearchCV)",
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
    pd.DataFrame([summary]).to_csv(TUNED_RESULTS_CSV, index=False)
    print(f"Saved tuned summary to:  {TUNED_RESULTS_CSV}")
    return summary


def export_model_comparison(tuned_summary: dict) -> None:
    """Consolidate WP2 Baseline XGBoost, WP3 Logistic Regression, and WP3 Tuned XGBoost."""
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
    comp_df.to_csv(COMPARISON_CSV, index=False)
    print("\n=== WP3 Validation Benchmark Comparison ===")
    print(comp_df.to_string(index=False))
    print(f"\nSaved comparison table to: {COMPARISON_CSV}")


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

    total_time = 0.0

    # -----------------------------------------------------------------------
    # Stage 1 (Brownlee Ch. 14): Tune max_depth and n_estimators
    # -----------------------------------------------------------------------
    stage1_best, stage1_df, t1 = run_grid_stage(
        stage_name="Stage 1 (Ch. 14): max_depth x n_estimators",
        base_params={},
        param_grid={
            "max_depth": [3, 5, 7, 9],
            "n_estimators": [50, 100, 150, 200],
        },
        X_train_val=X_train_val,
        y_train_val=y_train_val,
        cv=ps,
        output_csv=PERF_DIR / "xgboost_gridsearch_stage1_trees.csv",
    )
    total_time += t1
    plot_two_param_curve(
        results_df=stage1_df,
        x_param="n_estimators",
        series_param="max_depth",
        xlabel="n_estimators (Number of Trees)",
        series_label="max_depth",
        title="Stage 1 (Ch. 14): n_estimators vs. max_depth Log Loss",
        output_path=PERF_DIR / "wp3_stage1_depth_trees.png",
    )

    # -----------------------------------------------------------------------
    # Stage 2 (Brownlee Ch. 15): Tune learning_rate and n_estimators
    # -----------------------------------------------------------------------
    stage2_best, stage2_df, t2 = run_grid_stage(
        stage_name="Stage 2 (Ch. 15): learning_rate x n_estimators",
        base_params={"max_depth": stage1_best["max_depth"]},
        param_grid={
            "learning_rate": [0.01, 0.05, 0.1, 0.2, 0.3],
            "n_estimators": [100, 200, 300, 400, 500],
        },
        X_train_val=X_train_val,
        y_train_val=y_train_val,
        cv=ps,
        output_csv=PERF_DIR / "xgboost_gridsearch_stage2_lr.csv",
    )
    total_time += t2
    plot_two_param_curve(
        results_df=stage2_df,
        x_param="n_estimators",
        series_param="learning_rate",
        xlabel="n_estimators (Number of Trees)",
        series_label="learning_rate",
        title="Stage 2 (Ch. 15): learning_rate vs. n_estimators Log Loss",
        output_path=PERF_DIR / "wp3_stage2_lr_trees.png",
    )

    # -----------------------------------------------------------------------
    # Stage 3 (Brownlee Ch. 16): Tune subsample, colsample_bytree, colsample_bylevel
    # -----------------------------------------------------------------------
    stage3_best, stage3_df, t3 = run_grid_stage(
        stage_name="Stage 3 (Ch. 16): Row & Column Subsampling",
        base_params={
            "max_depth": stage1_best["max_depth"],
            "learning_rate": stage2_best["learning_rate"],
            "n_estimators": stage2_best["n_estimators"],
        },
        param_grid={
            "subsample": [0.6, 0.8, 1.0],
            "colsample_bytree": [0.6, 0.8, 1.0],
            "colsample_bylevel": [0.6, 0.8, 1.0],
        },
        X_train_val=X_train_val,
        y_train_val=y_train_val,
        cv=ps,
        output_csv=PERF_DIR / "xgboost_gridsearch_stage3_subsampling.csv",
    )
    total_time += t3
    plot_subsampling_summary(
        results_df=stage3_df,
        output_path=PERF_DIR / "wp3_stage3_subsampling.png",
    )

    # -----------------------------------------------------------------------
    # Stage 4: Joint Exhaustive Refinement Across All 6 Hyperparameters
    # -----------------------------------------------------------------------
    joint_grid = build_joint_refinement_grid(
        best_depth=stage1_best["max_depth"],
        best_n_estimators=stage2_best["n_estimators"],
        best_lr=stage2_best["learning_rate"],
        best_subsample=stage3_best["subsample"],
        best_colsample_bytree=stage3_best["colsample_bytree"],
        best_colsample_bylevel=stage3_best["colsample_bylevel"],
    )
    stage4_best, _, t4 = run_grid_stage(
        stage_name="Stage 4: Joint Exhaustive Refinement (All 6 Hyperparameters)",
        base_params={},
        param_grid=joint_grid,
        X_train_val=X_train_val,
        y_train_val=y_train_val,
        cv=ps,
        output_csv=PERF_DIR / "xgboost_gridsearch_stage4_joint.csv",
    )
    total_time += t4

    # -----------------------------------------------------------------------
    # Final Fit, Evaluation, Curves, Serialization & Comparison Table
    # -----------------------------------------------------------------------
    tuned_summary = train_evaluate_and_save_final_model(
        best_params=stage4_best,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        total_search_seconds=total_time,
    )
    export_model_comparison(tuned_summary)


if __name__ == "__main__":
    main()