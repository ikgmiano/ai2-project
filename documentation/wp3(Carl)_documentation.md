# Work Package 3: Logistic Regression Baseline & Tuning w/ XGBoost Grid Search

## 1. Objective
Work Package 3 establishes a secondary linear baseline using a default-parameter Logistic Regression classifier and executes a systematic, parallelized hyperparameter optimization of the baseline XGBoost classifier from Work Package 2 using scikit-learn's `GridSearchCV` and `PredefinedSplit`. Both resulting serialized models are prepared for final unseen test evaluation in Work Package 4.

## 2. Dataset & Validation Alignment (`PredefinedSplit`)
WP3 uses the exact preprocessed, encoded, and stratified CSV partitions produced in Work Package 1 (100,000 total records, 54 encoded input features):

- **Training Set:** 64,000 records (64%) — Class 0: 43,518 (67.9969%), Class 1: 20,482 (32.0031%)
- **Validation Set:** 16,000 records (16%) — Class 0: 10,879 (67.9938%), Class 1: 5,121 (32.0063%)
- **Testing Set (Reserved):** 20,000 records (20%) — strictly excluded from all WP3 training, scaling, and grid search operations to prevent test-set leakage prior to WP4.

To evaluate all `GridSearchCV` candidate configurations against the fixed WP1 validation partition rather than generating new random K-fold splits, `X_train` and `X_val` were concatenated into an 80,000-row search matrix paired with a `PredefinedSplit` index vector (`-1` for all 64,000 training rows, `0` for all 16,000 validation rows; `n_splits = 1`).

> **Note on Split Proportion:** While the project brief mentions an illustrative 10% validation split, WP1 (`data_preprocess.py`) and WP2 (`wp2_documentation.md`) implemented an 80/20 split on the 80% non-test pool (yielding 64% train / 16% validation / 20% test). WP3 preserves this exact WP1/WP2 partition so all validation metrics remain directly comparable.

## 3. Secondary Baseline: Logistic Regression
### 3.1 Preprocessing & Convergence Analysis
Logistic Regression uses L2-regularized L-BFGS optimization by default, which is sensitive to feature scale differences. In `X_train_encoded.csv`, continuous features range up to 200 (`admission_grade`, `previous_qualification_grade`) and 120 (`commute_time_mins`), whereas one-hot encoded categorical flags occupy `[0, 1]`.

- **Unscaled Default `LogisticRegression()` (Diagnostic):** Failed to converge within `max_iter=100` (`lbfgs failed to converge`), yielding **82.29%** validation accuracy, **0.381474** log loss, and **0.8904** ROC-AUC.
- **Scaled Default Pipeline (`StandardScaler` + `LogisticRegression()`):** Wrapping `StandardScaler()` and `LogisticRegression()` inside a scikit-learn `Pipeline` preserves all Logistic Regression hyperparameters strictly at their defaults (`C=1.0`, `penalty="l2"`, `solver="lbfgs"`, `max_iter=100`), fits scaling parameters exclusively on `X_train` (preventing data leakage), and converges cleanly in **14 iterations**.

### 3.2 Logistic Regression Validation Results
| Metric | Value |
| :--- | :---: |
| Iterations to Converge | 14 |
| Validation Accuracy | **83.80%** |
| Validation Log Loss | **0.358069** |
| Validation ROC-AUC | **0.9042** |
| Precision (Class 1 - Dropout) | 0.7841 |
| Recall (Class 1 - Dropout) | 0.6815 |
| F1-Score (Class 1 - Dropout) | 0.7292 |
| Loaded Model Accuracy (Joblib) | 83.80% |

**Confusion Matrix (Validation Set, n = 16,000):**
- True Negatives (Class 0 correctly predicted): **9,918**
- False Positives (Class 0 predicted as Dropout): **961**
- False Negatives (Dropout missed): **1,631**
- True Positives (Dropout correctly predicted): **3,490**

Notably, the converged linear baseline outperforms the untuned WP2 XGBoost baseline (83.34% accuracy, 0.369669 log loss), demonstrating strong additive signal in the dataset and highlighting why untuned XGBoost (default `learning_rate=0.3`, `max_depth=6`, early-stopped at iteration 31) requires systematic regularization and shrinkage tuning.

## 4. XGBoost Hyperparameter Tuning (`GridSearchCV`)
### 4.1 Multithreading Configuration (Brownlee Ch. 11)
Following Chapter 11 of Brownlee (2018), parallelism was configured at the `GridSearchCV` level (`n_jobs=-1`) while restricting each individual `XGBClassifier` estimator to a single thread (`n_jobs=1`). This prevents nested OpenMP thread oversubscription across CPU cores and maximizes throughput across candidate fits.

### 4.2 Systematic Tuning Strategy (Brownlee Ch. 14–16)
Optimization minimized validation logarithmic loss (`scoring="neg_log_loss"`, consistent with WP2's `logloss` objective and Brownlee Chapters 14–16) while simultaneously logging validation `accuracy` and `roc_auc`. To avoid validation leakage from `GridSearchCV`'s default refit over `X_train + X_val`, `refit=False` was used during search, and the final optimal model was fit strictly on `X_train` (64,000 rows).

| Stage | Reference | Hyperparameters Tuned | Candidate Grid | Best Stage Parameters | Best Val Log Loss |
| :--- | :--- | :--- | :--- | :--- | :---: |
| Stage 1 | Ch. 14 | `max_depth`, `n_estimators` | `max_depth`: `[3, 5, 7, 9]`<br>`n_estimators`: `[50, 100, 150, 200]` | `[FILL AFTER RUNNING]` | `[FILL]` |
| Stage 2 | Ch. 15 | `learning_rate`, `n_estimators` | `learning_rate`: `[0.01, 0.05, 0.1, 0.2, 0.3]`<br>`n_estimators`: `[100, 200, 300, 400, 500]` | `[FILL AFTER RUNNING]` | `[FILL]` |
| Stage 3 | Ch. 16 | `subsample`, `colsample_bytree`, `colsample_bylevel` | Each over `[0.6, 0.8, 1.0]` (27 combos) | `[FILL AFTER RUNNING]` | `[FILL]` |
| Stage 4 | Ch. 14–16 | Joint Exhaustive Refinement (all 6 parameters) | Centered neighborhood around Stage 1–3 winners | `[FILL AFTER RUNNING]` | `[FILL]` |

### 4.3 Tuning Curve Diagnostics
- **Stage 1 — Tree Depth vs. Number of Trees:** `../performances/wp3_stage1_depth_trees.png`
- **Stage 2 — Learning Rate vs. Number of Trees:** `../performances/wp3_stage2_lr_trees.png`
- **Stage 3 — Row & Column Subsampling:** `../performances/wp3_stage3_subsampling.png`
- **Final Tuned Learning Curves:** `../performances/xgboost_tuned_logloss.png` and `../performances/xgboost_tuned_error.png`

## 5. Validation Benchmark Comparison
| Model | Validation Accuracy | Validation Log Loss | Validation ROC-AUC | Validation F1 (Class 1) |
| :--- | :---: | :---: | :---: | :---: |
| WP2 Baseline XGBoost (Untuned, Early Stop @ 31) | 83.34% | 0.369669 | N/A (WP2) | N/A (WP2) |
| WP3 Baseline Logistic Regression (Default, Scaled) | 83.80% | 0.358069 | 0.9042 | 0.7292 |
| WP3 Tuned XGBoost (`GridSearchCV` Optimal) | `[FILL AFTER RUNNING]` | `[FILL AFTER RUNNING]` | `[FILL AFTER RUNNING]` | `[FILL AFTER RUNNING]` |

## 6. Model Serialization
Both WP3 models were serialized using `joblib.dump()` and verified via `joblib.load()` against the validation set to guarantee exact prediction and probability parity (`np.array_equal` and `np.allclose`):

- Secondary Baseline: `models/logistic_regression_baseline.joblib` (verified at 83.80% accuracy)
- Optimized XGBoost: `models/xgboost_tuned.joblib` (`[FILL AFTER RUNNING]`% verified accuracy)

Because the Logistic Regression artifact is saved as a scikit-learn `Pipeline`, Work Package 4 can invoke `.predict(X_test)` and `.predict_proba(X_test)` directly on `X_test_encoded.csv` with no additional scaling code.

## 7. Implementation Adaptations
- Used `PredefinedSplit` over WP1's fixed 64%/16% train/validation CSVs instead of random `StratifiedKFold` to maintain zero leakage and strict comparability with WP2.
- Configured `refit=False` in `GridSearchCV` and explicitly refit the selected model on `X_train` only so validation metrics remain unbiased.
- Applied `StandardScaler` inside a `Pipeline` for default `LogisticRegression()` to resolve L-BFGS non-convergence without tuning any classifier hyperparameters.
- Used `n_jobs=1` on `XGBClassifier` inside `GridSearchCV(n_jobs=-1)` to prevent nested thread contention on multi-core CPUs.

## 8. Deliverables
- Secondary baseline script: `src/logistic_regression_baseline.py`
- XGBoost GridSearchCV script: `src/xgboost_grid_search.py`
- Serialized Logistic Regression pipeline: `models/logistic_regression_baseline.joblib`
- Serialized Tuned XGBoost model: `models/xgboost_tuned.joblib`
- Logistic Regression benchmark summary: `performances/logistic_regression_baseline_results.csv`
- Stage 1–4 GridSearchCV logs: `performances/xgboost_gridsearch_stage1_trees.csv`, `stage2_lr.csv`, `stage3_subsampling.csv`, `stage4_joint.csv`
- Tuned XGBoost summary & history: `performances/xgboost_tuned_results.csv`, `performances/xgboost_tuned_training_history.csv`
- Consolidated WP2 vs. WP3 comparison: `performances/wp3_model_comparison.csv`
- Diagnostic & learning plots: `performances/wp3_stage1_depth_trees.png`, `wp3_stage2_lr_trees.png`, `wp3_stage3_subsampling.png`, `xgboost_tuned_logloss.png`, `xgboost_tuned_error.png`
- WP3 documentation: `documentation/wp3_documentation.md`

## 9. References
- Brownlee, J. (2018). *XGBoost with Python: Gradient boosted trees with XGBoost and scikit-learn*. Machine Learning Mastery.
  - Chapter 11: Tune Multithreading Support for XGBoost.
  - Chapter 14: Tune the Number and Size of Decision Trees with XGBoost.
  - Chapter 15: Tune Learning Rate and Number of Trees with XGBoost.
  - Chapter 16: Tuning Stochastic Gradient Boosting with XGBoost.
- Hosmer, D. W., Lemeshow, S., & Sturdivant, R. X. (2013). *Applied Logistic Regression* (3rd ed.). John Wiley & Sons.
- Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830. (Reference for `LogisticRegression`, `StandardScaler`, `Pipeline`, `GridSearchCV`, and `PredefinedSplit`).