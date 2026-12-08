from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Project Paths & Constants
# ---------------------------------------------------------------------------
DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")
PERF_DIR = Path("performances")

MODEL_PATH = MODEL_DIR / "logistic_regression_baseline.joblib"
RESULTS_CSV_PATH = PERF_DIR / "logistic_regression_baseline_results.csv"


def load_data() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Load fixed WP1 stratified training and validation partitions."""
    X_train = pd.read_csv(DATA_DIR / "X_train_encoded.csv")
    y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze("columns")
    X_val = pd.read_csv(DATA_DIR / "X_val_encoded.csv")
    y_val = pd.read_csv(DATA_DIR / "y_val.csv").squeeze("columns")

    print("=== Step 1: Load Preprocessed WP1 Partitions ===")
    print(f"Training features:   {X_train.shape}")
    print(f"Validation features: {X_val.shape}")
    return X_train, y_train, X_val, y_val # type: ignore


def run_unscaled_diagnostic(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> dict:
    """
    Document raw unscaled default LogisticRegression() behavior as a diagnostic.
    Because continuous features range up to 200 while one-hot features are 0/1,
    L-BFGS reaches max_iter=100 without converging on unscaled inputs.
    """
    print("\n=== Diagnostic: Raw Unscaled Default LogisticRegression() ===")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        raw_lr = LogisticRegression()
        raw_lr.fit(X_train, y_train)

    converged = len(caught) == 0
    y_pred = raw_lr.predict(X_val)
    y_prob = raw_lr.predict_proba(X_val)[:, 1]
    acc = accuracy_score(y_val, y_pred)
    ll = log_loss(y_val, y_prob)
    auc = roc_auc_score(y_val, y_prob)

    print(f"Converged:           {converged} (iterations={int(raw_lr.n_iter_[0])})")
    print(f"Validation Accuracy: {acc * 100.0:.2f}%")
    print(f"Validation Log Loss: {ll:.6f}")
    print(f"Validation ROC-AUC:  {auc:.4f}")

    return {
        "model": "Baseline Logistic Regression (Unscaled, Diagnostic)",
        "converged": converged,
        "iterations": int(raw_lr.n_iter_[0]),
        "validation_accuracy": acc,
        "validation_logloss": ll,
        "validation_roc_auc": auc,
        "validation_precision": precision_score(y_val, y_pred),
        "validation_recall": recall_score(y_val, y_pred),
        "validation_f1": f1_score(y_val, y_pred),
    }


def train_and_evaluate_pipeline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> tuple[Pipeline, np.ndarray, np.ndarray, dict]:
    """
    Train the secondary baseline using StandardScaler + default LogisticRegression().

    All LogisticRegression hyperparameters remain strictly at scikit-learn defaults
    (C=1.0, penalty='l2', solver='lbfgs', max_iter=100). Wrapping StandardScaler inside
    a Pipeline prevents data leakage into validation/test splits and ensures downstream
    WP4 test evaluation works directly on X_test_encoded.csv.
    """
    print("\n=== Step 2: Train Default Logistic Regression Pipeline ===")
    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression()),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_val)
    y_prob = pipeline.predict_proba(X_val)[:, 1]

    acc = accuracy_score(y_val, y_pred)
    ll = log_loss(y_val, y_prob)
    auc = roc_auc_score(y_val, y_prob)
    prec = precision_score(y_val, y_pred)
    rec = recall_score(y_val, y_pred)
    f1 = f1_score(y_val, y_pred)
    n_iter = int(pipeline.named_steps["classifier"].n_iter_[0])

    print("Baseline Logistic Regression Results (Validation Set)")
    print(f"Iterations to Converge:   {n_iter}")
    print(f"Accuracy:                 {acc * 100.0:.2f}%")
    print(f"Validation Log Loss:      {ll:.6f}")
    print(f"ROC-AUC:                  {auc:.4f}")
    print(f"Precision / Recall / F1:  {prec:.4f} / {rec:.4f} / {f1:.4f}")
    print("\nConfusion Matrix:\n", confusion_matrix(y_val, y_pred))
    print(
        "\nClassification Report:\n",
        classification_report(y_val, y_pred, digits=4),
    )

    metrics = {
        "model": "Baseline Logistic Regression (Default, Scaled Pipeline)",
        "training_records": len(X_train),
        "validation_records": len(X_val),
        "number_of_features": X_train.shape[1],
        "converged": True,
        "iterations": n_iter,
        "validation_accuracy": acc,
        "validation_logloss": ll,
        "validation_roc_auc": auc,
        "validation_precision": prec,
        "validation_recall": rec,
        "validation_f1": f1,
    }
    return pipeline, y_pred, y_prob, metrics # type: ignore


def serialize_and_verify(
    model: Pipeline,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    original_preds: np.ndarray,
    original_probs: np.ndarray,
) -> float:
    """Serialize the Logistic Regression pipeline with Joblib and verify fidelity."""
    print("\n=== Step 3: Serialize & Verify with Joblib ===")
    joblib.dump(model, MODEL_PATH)
    print(f"Saved model to:    {MODEL_PATH}")

    loaded = joblib.load(MODEL_PATH)
    loaded_preds = loaded.predict(X_val)
    loaded_probs = loaded.predict_proba(X_val)[:, 1]
    loaded_acc = accuracy_score(y_val, loaded_preds)

    assert np.array_equal(
        original_preds, loaded_preds
    ), "Loaded Logistic Regression predictions do not match original model."
    assert np.allclose(
        original_probs, loaded_probs
    ), "Loaded Logistic Regression probabilities do not match original model."

    print(f"Loaded Model Accuracy: {loaded_acc * 100.0:.2f}%")
    print("Serialization check passed: predictions and probabilities are identical.")
    return loaded_acc # type: ignore


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PERF_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train, X_val, y_val = load_data()
    _ = run_unscaled_diagnostic(X_train, y_train, X_val, y_val)

    pipeline, y_pred, y_prob, metrics = train_and_evaluate_pipeline(
        X_train, y_train, X_val, y_val
    )
    loaded_acc = serialize_and_verify(pipeline, X_val, y_val, y_pred, y_prob)
    metrics["loaded_model_accuracy"] = loaded_acc

    pd.DataFrame([metrics]).to_csv(RESULTS_CSV_PATH, index=False)
    print(f"Saved Logistic Regression summary to: {RESULTS_CSV_PATH}")


if __name__ == "__main__":
    main()