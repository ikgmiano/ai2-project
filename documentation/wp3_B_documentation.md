# WP3 Part B: XGBoost Hyperparameter Tuning Experiments Report

This report covers all **8 hyperparameter tuning experiments** for XGBoost on the validation set (`16,000` validation samples out of `80,000` training and validation samples with `54` features). Each experiment ran a 4-stage grid search to lower **validation log loss** and get closer to or beat the **Logistic Regression baseline** (`0.358069` log loss, `83.80%` accuracy, `0.904187` ROC-AUC, `0.729210` F1 score), while improving over the **Untuned XGBoost baseline** (`0.369669` log loss, `83.3438%` accuracy).

Experiments are ordered from **Experiment 1 (worst validation log loss)** to **Experiment 8 (best validation log loss)**.

---

## Why Stage 1–3 Hyperparameter Ranges Changed Across Experiments

As we ran experiments and checked the plots, we changed the search ranges in Stages 1 to 3 for clear, practical reasons:

* **Stage 1 (`max_depth` and `n_estimators`):** We started with a wide check (`max_depth: [1, 2, 3, 4]`, `n_estimators: [50, 100, 150, 200, 300]`) in Experiment 1. Shallow trees (`max_depth=1`) worked best because deeper trees on this dataset fit training noise more easily and raised log loss. In Experiments 2–5, we focused mostly on `max_depth=[1]` and tested higher tree counts (`200` to `400`) to see if more small trees helped early learning. In Experiments 6 and 7, we brought `max_depth=[1, 2]` back into smaller tests to double-check depth `2` against depth `1`, before returning to the wider `[1, 2, 3, 5]` grid in Experiment 8.
* **Stage 2 (`learning_rate` and `n_estimators`):** When `learning_rate` is smaller, the model takes smaller steps and needs more trees (`n_estimators`) to reach a good solution without jumping past the best point. Experiment 1 used a broad range (`learning_rate: [0.01, 0.02, 0.03, 0.05, 0.08]`, `n_estimators: [1500, 2500, 3500, 4000]`). In later experiments, we narrowed `learning_rate` around `0.015` to `0.04` and adjusted `n_estimators` between `2000` and `4500` so the learning rate and tree count matched well and kept runtimes reasonable.
* **Stage 3 (`subsample`, `colsample_bytree`, and `colsample_bylevel`):** Random sampling of rows (`subsample`) and features (`colsample_bytree` per tree, `colsample_bylevel` per tree level) reduces **overfitting** and makes predicted probabilities smoother. Experiment 1 tested wide ranges (`subsample` up to `0.7`, `colsample_bytree` up to `0.7`, `colsample_bylevel` up to `0.85`). Because lower row sampling (`0.25–0.4`) and moderate column sampling (`0.4–0.65`) gave better log loss in earlier runs, Experiments 2–7 zoomed in on those tighter ranges, while Experiment 8 kept wider values (`0.3–1.0` and `0.5–1.0`) to check broader sampling options.

---

## Experiment-by-Experiment Breakdown & Plot References

### Experiment 1 (Validation Log Loss: `0.358943` | Accuracy: `83.74%`)

* **Selected Stage 4 / Final Hyperparameters:** `max_depth=1`, `learning_rate=0.05`, `n_estimators=1500`, `subsample=0.5`, `colsample_bytree=0.4`, `colsample_bylevel=0.8`
* **Search Grids:**
* Stage 1: `max_depth: [1, 2, 3, 4]`, `n_estimators: [50, 100, 150, 200, 300]`
* Stage 2: `learning_rate: [0.01, 0.02, 0.03, 0.05, 0.08]`, `n_estimators: [1500, 2500, 3500, 4000]`
* Stage 3: `subsample: [0.2, 0.3, 0.4, 0.5, 0.7]`, `colsample_bytree: [0.3, 0.4, 0.5, 0.6, 0.7]`, `colsample_bylevel: [0.5, 0.6, 0.7, 0.85]`
* Stage 4: `max_depth: [1, 2]`, `n_estimators: [1100, 1500]`, `learning_rate: [0.05, 0.08]`, `subsample: [0.4, 0.5]`, `colsample_bytree: [0.3, 0.4]`, `colsample_bylevel: [0.7, 0.8]`


* **Plots Generated:**
* `performances/wp3_stage1_depth_trees_exp1.png` — Shows Stage 1 log loss across `max_depth` and `n_estimators`.
* `performances/wp3_stage2_lr_trees_exp1.png` — Shows Stage 2 log loss across `learning_rate` and `n_estimators`.
* `performances/wp3_stage3_subsampling_exp1.png` — Shows Stage 3 mean and best log loss across `subsample`, `colsample_bytree`, and `colsample_bylevel`.
* `performances/xgboost_tuned_logloss_exp1.png` — Shows training vs. validation log loss across boosting iterations for the final model.
* `performances/xgboost_tuned_error_exp1.png` — Shows training vs. validation classification error across boosting iterations for the final model.
* `performances/xgboost_tuning_experiment_exp1.png` — Compares Untuned XGBoost, Logistic Baseline, and Tuned XGBoost (Exp 1) on validation log loss, accuracy, ROC-AUC, and F1 score.



---

### Experiment 2 (Validation Log Loss: `0.358843` | Accuracy: `83.73%`)

* **Selected Stage 4 / Final Hyperparameters:** `max_depth=1`, `learning_rate=0.035`, `n_estimators=2600`, `subsample=0.35`, `colsample_bytree=0.55`, `colsample_bylevel=0.6`
* **Search Grids:**
* Stage 1: `max_depth: [1]`, `n_estimators: [200, 300]`
* Stage 2: `learning_rate: [0.02, 0.028, 0.035]`, `n_estimators: [2500, 3000, 3500]`
* Stage 3: `subsample: [0.25, 0.3, 0.35]`, `colsample_bytree: [0.45, 0.5, 0.55]`, `colsample_bylevel: [0.5, 0.6, 0.7]`
* Stage 4: `max_depth: [1, 2]`, `n_estimators: [2600, 3500]`, `learning_rate: [0.01, 0.035]`, `subsample: [0.35, 0.45]`, `colsample_bytree: [0.45, 0.55]`, `colsample_bylevel: [0.5, 0.6]`


* **Plots Generated:**
* `performances/wp3_stage1_depth_trees_exp2.png` — Stage 1 log loss curves for `max_depth=1` across `200` and `300` estimators.
* `performances/wp3_stage2_lr_trees_exp2.png` — Stage 2 log loss curves for learning rates `0.02`, `0.028`, and `0.035`.
* `performances/wp3_stage3_subsampling_exp2.png` — Stage 3 subsampling summary for row and column sampling rates.
* `performances/xgboost_tuned_logloss_exp2.png` — Final model training and validation log loss curve.
* `performances/xgboost_tuned_error_exp2.png` — Final model training and validation classification error curve.
* `performances/xgboost_tuning_experiment_exp2.png` — Benchmark comparison across Untuned XGBoost, Logistic Baseline, and Tuned XGBoost (Exp 2).



---

### Experiment 3 (Validation Log Loss: `0.358836` | Accuracy: `83.66%`)

* **Selected Stage 4 / Final Hyperparameters:** `max_depth=1`, `learning_rate=0.04`, `n_estimators=2250`, `subsample=0.4`, `colsample_bytree=0.5`, `colsample_bylevel=0.5`
* **Search Grids:**
* Stage 1: `max_depth: [1]`, `n_estimators: [200, 250, 300]`
* Stage 2: `learning_rate: [0.025, 0.03, 0.04]`, `n_estimators: [2000, 2500, 3000]`
* Stage 3: `subsample: [0.25, 0.3, 0.4]`, `colsample_bytree: [0.4, 0.5]`, `colsample_bylevel: [0.5, 0.65, 0.75]`
* Stage 4: `max_depth: [1, 2]`, `n_estimators: [2250, 3000]`, `learning_rate: [0.01, 0.04]`, `subsample: [0.4, 0.5]`, `colsample_bytree: [0.5, 0.6]`, `colsample_bylevel: [0.5, 0.6]`


* **Plots Generated:**
* `performances/wp3_stage1_depth_trees_exp3.png` — Stage 1 log loss plot across `200`, `250`, and `300` trees at `max_depth=1`.
* `performances/wp3_stage2_lr_trees_exp3.png` — Stage 2 log loss plot across `learning_rate` (`0.025`, `0.03`, `0.04`) and `n_estimators`.
* `performances/wp3_stage3_subsampling_exp3.png` — Stage 3 subsampling summary plot for row and level/tree feature ratios.
* `performances/xgboost_tuned_logloss_exp3.png` — Final model training vs. validation log loss learning curve.
* `performances/xgboost_tuned_error_exp3.png` — Final model training vs. validation classification error curve.
* `performances/xgboost_tuning_experiment_exp3.png` — Model comparison chart for Experiment 3 against both baselines.



---

### Experiment 4 (Validation Log Loss: `0.358834` | Accuracy: `83.74%`)

* **Selected Stage 4 / Final Hyperparameters:** `max_depth=2`, `learning_rate=0.01`, `n_estimators=3400`, `subsample=0.35`, `colsample_bytree=0.6`, `colsample_bylevel=0.8`
* **Search Grids:**
* Stage 1: `max_depth: [1]`, `n_estimators: [200]`
* Stage 2: `learning_rate: [0.015, 0.02, 0.025]`, `n_estimators: [2500, 3500, 4500]`
* Stage 3: `subsample: [0.25, 0.3, 0.35]`, `colsample_bytree: [0.4, 0.5, 0.6]`, `colsample_bylevel: [0.6, 0.7, 0.8]`
* Stage 4: `max_depth: [1, 2]`, `n_estimators: [3400, 4500]`, `learning_rate: [0.01, 0.025]`, `subsample: [0.35, 0.45]`, `colsample_bytree: [0.5, 0.6]`, `colsample_bylevel: [0.7, 0.8]`


* **Plots Generated:**
* `performances/wp3_stage1_depth_trees_exp4.png` — Stage 1 log loss plot for the single-point `max_depth=1, n_estimators=200` setup.
* `performances/wp3_stage2_lr_trees_exp4.png` — Stage 2 log loss plot across lower learning rates (`0.015–0.025`) and higher tree counts (`2500–4500`).
* `performances/wp3_stage3_subsampling_exp4.png` — Stage 3 subsampling summary plot for `subsample`, `colsample_bytree`, and `colsample_bylevel`.
* `performances/xgboost_tuned_logloss_exp4.png` — Final model log loss curve across boosting iterations.
* `performances/xgboost_tuned_error_exp4.png` — Final model classification error curve across boosting iterations.
* `performances/xgboost_tuning_experiment_exp4.png` — Model comparison chart for Experiment 4 against Untuned XGBoost and Logistic Baseline.



---

### Experiment 5 (Validation Log Loss: `0.358775` | Accuracy: `83.69%`)

* **Selected Stage 4 / Final Hyperparameters:** `max_depth=2`, `learning_rate=0.01`, `n_estimators=3000`, `subsample=0.3`, `colsample_bytree=0.6`, `colsample_bylevel=0.8`
* **Search Grids:**
* Stage 1: `max_depth: [1]`, `n_estimators: [250, 300, 400]`
* Stage 2: `learning_rate: [0.015, 0.02, 0.03]`, `n_estimators: [3000, 4000]`
* Stage 3: `subsample: [0.2, 0.3, 0.35]`, `colsample_bytree: [0.4, 0.5]`, `colsample_bylevel: [0.5, 0.7]`
* Stage 4: `max_depth: [1, 2]`, `n_estimators: [3000, 4000]`, `learning_rate: [0.01, 0.03]`, `subsample: [0.3, 0.4]`, `colsample_bytree: [0.5, 0.6]`, `colsample_bylevel: [0.7, 0.8]`


* **Plots Generated:**
* `performances/wp3_stage1_depth_trees_exp5.png` — Stage 1 log loss curves for `250`, `300`, and `400` trees at `max_depth=1`.
* `performances/wp3_stage2_lr_trees_exp5.png` — Stage 2 log loss curves for `learning_rate` (`0.015`, `0.02`, `0.03`) with `3000` and `4000` trees.
* `performances/wp3_stage3_subsampling_exp5.png` — Stage 3 subsampling plot testing `subsample` down to `0.2`.
* `performances/xgboost_tuned_logloss_exp5.png` — Final model training and validation log loss learning curve.
* `performances/xgboost_tuned_error_exp5.png` — Final model training and validation classification error curve.
* `performances/xgboost_tuning_experiment_exp5.png` — Model comparison chart for Experiment 5 against both baselines.



---

### Experiment 6 (Validation Log Loss: `0.358754` | Accuracy: `83.76%`)

* **Note:** Recorded across two identical-grid runs.
* **Selected Stage 4 / Final Hyperparameters:** `max_depth=1`, `learning_rate=0.035`, `n_estimators=2600`, `subsample=0.4`, `colsample_bytree=0.5`, `colsample_bylevel=0.5`
* **Search Grids:**
* Stage 1: `max_depth: [1, 2]`, `n_estimators: [150, 200, 300]`
* Stage 2: `learning_rate: [0.025, 0.03, 0.035]`, `n_estimators: [2500, 3000, 3500]`
* Stage 3: `subsample: [0.25, 0.3]`, `colsample_bytree: [0.4, 0.5, 0.6]`, `colsample_bylevel: [0.4, 0.5, 0.6]`
* Stage 4: `max_depth: [1, 2]`, `n_estimators: [2600, 3500]`, `learning_rate: [0.01, 0.035]`, `subsample: [0.3, 0.4]`, `colsample_bytree: [0.5, 0.6]`, `colsample_bylevel: [0.4, 0.5]`


* **Plots Generated:**
* `performances/wp3_stage1_depth_trees_exp6.png` — Stage 1 log loss curves comparing `max_depth` `1` and `2` across `150`, `200`, and `300` trees.
* `performances/wp3_stage2_lr_trees_exp6.png` — Stage 2 log loss curves across `learning_rate` (`0.025`, `0.03`, `0.035`) and `n_estimators`.
* `performances/wp3_stage3_subsampling_exp6.png` — Stage 3 subsampling summary across lower `colsample_bylevel` values (`0.4–0.6`).
* `performances/xgboost_tuned_logloss_exp6.png` — Final model log loss curve across iterations.
* `performances/xgboost_tuned_error_exp6.png` — Final model classification error curve across iterations.
* `performances/xgboost_tuning_experiment_exp6.png` — Model comparison chart for Experiment 6 against both baselines.



---

### Experiment 7 (Validation Log Loss: `0.358666` | Accuracy: `83.80%`)

* **Selected Stage 4 / Final Hyperparameters:** `max_depth=1`, `learning_rate=0.03`, `n_estimators=2600`, `subsample=0.35`, `colsample_bytree=0.6`, `colsample_bylevel=0.8`
* **Search Grids:**
* Stage 1: `max_depth: [1, 2]`, `n_estimators: [300, 400]`
* Stage 2: `learning_rate: [0.015, 0.025, 0.03]`, `n_estimators: [2500, 3000, 3500]`
* Stage 3: `subsample: [0.25, 0.3, 0.4]`, `colsample_bytree: [0.5, 0.6]`, `colsample_bylevel: [0.7, 0.8]`
* Stage 4: `max_depth: [1, 2]`, `n_estimators: [2600, 3500]`, `learning_rate: [0.01, 0.03]`, `subsample: [0.25, 0.35]`, `colsample_bytree: [0.5, 0.6]`, `colsample_bylevel: [0.7, 0.8]`


* **Plots Generated:**
* `performances/wp3_stage1_depth_trees_exp7.png` — Stage 1 log loss plot across `max_depth` `[1, 2]` and `n_estimators` `[300, 400]`.
* `performances/wp3_stage2_lr_trees_exp7.png` — Stage 2 log loss plot across `learning_rate` `[0.015, 0.025, 0.03]` and `n_estimators`.
* `performances/wp3_stage3_subsampling_exp7.png` — Stage 3 subsampling summary for higher column sampling ratios (`colsample_bytree` `0.5–0.6`, `colsample_bylevel` `0.7–0.8`).
* `performances/xgboost_tuned_logloss_exp7.png` — Final model training vs. validation log loss learning curve.
* `performances/xgboost_tuned_error_exp7.png` — Final model training vs. validation classification error curve.
* `performances/xgboost_tuning_experiment_exp7.png` — Model comparison chart showing Experiment 7 matching the Logistic Baseline accuracy (`83.80%`) and coming within `0.000597` of its log loss.



---

### Experiment 8 (Validation Log Loss: `0.358642` | Accuracy: `83.78%` — Best Logged Log Loss)

* **Selected Stage 4 / Final Hyperparameters:** `max_depth=1`, `learning_rate=0.03`, `n_estimators=2500`, `subsample=0.3`, `colsample_bytree=0.5`, `colsample_bylevel=0.7`
* **Search Grids:**
* Stage 1: `max_depth: [1, 2, 3, 5]`, `n_estimators: [50, 100, 150, 200]`
* Stage 2: `learning_rate: [0.01, 0.03, 0.05, 0.1]`, `n_estimators: [500, 1000, 1500, 2500]`
* Stage 3: `subsample: [0.3, 0.5, 0.7, 1.0]`, `colsample_bytree: [0.5, 0.7, 0.85, 1.0]`, `colsample_bylevel: [0.6, 0.85, 1.0]`
* Stage 4: `max_depth: [1, 2]`, `n_estimators: [1900, 2500]`, `learning_rate: [0.03, 0.05]`, `subsample: [0.3, 0.4]`, `colsample_bytree: [0.5, 0.6]`, `colsample_bylevel: [0.6, 0.7]`


* **Plots Generated:**
* `performances/wp3_stage1_depth_trees_exp8.png` — Stage 1 log loss curves across `max_depth` `[1, 2, 3, 5]` and `n_estimators` `[50, 100, 150, 200]`.
* `performances/wp3_stage2_lr_trees_exp8.png` — Stage 2 log loss curves across learning rates `[0.01, 0.03, 0.05, 0.1]` and tree counts up to `2500`.
* `performances/wp3_stage3_subsampling_exp8.png` — Stage 3 subsampling summary across broad row (`0.3–1.0`) and column (`0.5–1.0` / `0.6–1.0`) sampling ratios.
* `performances/xgboost_tuned_logloss_exp8.png` — Final model log loss curve across boosting iterations for the best log loss run.
* `performances/xgboost_tuned_error_exp8.png` — Final model classification error curve across boosting iterations for the best log loss run.
* `performances/xgboost_tuning_experiment_exp8.png` — Benchmark comparison chart for Experiment 8 (`0.358642` log loss, `83.78%` accuracy, `0.903823` ROC-AUC, `0.728679` F1 score) against Untuned XGBoost and Logistic Baseline.



---

## Summary Takeaway for WP3 Part B

Across all 8 experiments (`48` total plots: `8` Stage 1 plots, `8` Stage 2 plots, `8` Stage 3 plots, `8` final log loss learning curves, `8` final error learning curves, and `8` experiment benchmark comparison plots), tuning XGBoost reduced validation log loss from `0.369669` (Untuned XGBoost) down to `0.358642` (Experiment 8), a gain of `0.011027`. While Logistic Regression (`0.358069`) kept a tiny log loss edge of `0.000573`, the tuned XGBoost models closed nearly all of the gap and matched or nearly matched Logistic Regression on accuracy, ROC-AUC, and F1 score.