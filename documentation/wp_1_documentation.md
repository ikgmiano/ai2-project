# Work Package 1: Dataset Preprocessing, Encoding & Segmentation

## 1. Objective
Work Package 1 aims to load, clean, encode, and segment the raw 100,000-record student dropout risk dataset into 100% numeric, leak-free training, validation, and testing partitions. These standardized datasets serve as the foundational input for baseline modeling in Work Package 2, hyperparameter tuning and secondary benchmarking in Work Package 3, and final unseen test evaluation in Work Package 4.

## 2. Dataset Description
The raw dataset (`data/raw/student_dropout_risk_2026.csv`) contains 100,000 student records across 34 columns:

- **Identifier Column (Dropped):** `person_id` was removed prior to segmentation because it is a unique row identifier with no predictive value.
- **Target Variable (`dropout`):** Binary numeric (`0` = Non-dropout, `1` = Dropout). Because the target is already numerically encoded as `0` and `1`, no `LabelEncoder` transformation was required on $y$.
- **Input Features ($X$):** 32 raw input features comprising 27 continuous/numeric attributes and 5 string-based categorical attributes (`family_income_level`, `gender`, `nationality`, `course_type`, and `study_mode`).
- **Missing / Sparse Values:** Inspection confirmed 0 null (`NaN`) values and no placeholder strings (e.g., `?`) across all 100,000 records; therefore, no imputation was required.

## 3. Data Segmentation
Following Chapter 6 of Brownlee (2018) and the approved project proposal, the dataset was segmented **prior to feature encoding** to prevent data leakage. A two-stage stratified holdout split (`random_state=8`) was executed using `train_test_split(..., stratify=...)`:

1. **Stage 1 (Final Test Holdout):** Reserved 20% (20,000 records) of the original dataset exclusively for final model evaluation, stratified on `dropout`.
2. **Stage 2 (Training / Validation Split):** Divided the remaining 80% pool (80,000 records) using an 80/20 stratified split into training (64% of total) and validation (16% of total) subsets.

> **Note on Split Proportion:** While the illustrative task brief mentioned an example 80/10/10 breakdown, the approved proposal specifies reserving 20% for final testing and splitting the remaining 80% into an 80/20 train/validation ratio. WP1 implemented this exact 64% / 16% / 20% partition, which is preserved across WP2 and WP3.

### Partition Summary & Class Distribution

| Partition | Records | % of Total | Class 0 Count (%) | Class 1 Count (%) | Purpose |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Training** | 64,000 | 64% | 43,518 (67.9969%) | 20,482 (32.0031%) | Model training (WP2, WP3) |
| **Validation** | 16,000 | 16% | 10,879 (67.9938%) | 5,121 (32.0063%) | Early stopping & `PredefinedSplit` tuning (WP2, WP3) |
| **Testing** | 20,000 | 20% | 13,599 (67.9950%) | 6,401 (32.0050%) | Locked final unbiased evaluation (WP4) |

Stratification successfully maintained the ~32.00% minority class (`dropout = 1`) distribution across all three partitions.

## 4. Feature Encoding & Data Preparation
Following Chapter 5 of Brownlee (2018), all string-based categorical input features were converted into numeric representations required by XGBoost while preserving interpretable column headers for downstream analysis.

### 4.1 Ordinal Feature Encoding
- **Feature:** `family_income_level` (`Low`, `Middle`, `High`)
- **Method:** Applied an explicit ordered dictionary mapping (`{'Low': 0, 'Middle': 1, 'High': 2}`) independently to the training, validation, and testing splits.
- **Rationale:** Standard `LabelEncoder` sorts unique strings alphabetically (`High=0`, `Low=1`, `Middle=2`), which scrambles the true ordinal hierarchy. Explicit mapping preserves the mathematical rank `Low < Middle < High`.

### 4.2 Nominal Feature Encoding (One-Hot Encoding)
- **Features:** `gender` (3 categories), `nationality` (15 categories), `course_type` (5 categories), and `study_mode` (3 categories).
- **Method:** Applied `pd.get_dummies(..., dtype=int)` to expand the 4 nominal string columns into 26 binary (`0`/`1`) indicator columns, preventing XGBoost from assuming false ordinal relationships between unordered categories.
- **Schema Alignment (Leakage Prevention):** After encoding `X_train`, both `X_val` and `X_test` were aligned to `X_train`'s exact column schema using:
  ```python
  .reindex(columns=X_train_encoded.columns, fill_value=0)
  ```
  This enforces identical column ordering and guarantees zero shape mismatches if any category is absent from a partition.

## 5. Verification & Data Integrity Results
The exported CSV files in `data/processed/` were verified against the following integrity checks before handoff to WP2 and WP3:

- **Feature Dimensions:** `X_train`: `(64000, 54)`, `X_val`: `(16000, 54)`, `X_test`: `(20000, 54)` (32 original features − 4 nominal columns + 26 one-hot columns = 54 numeric features).
- **Target Dimensions:** `y_train`: `(64000,)`, `y_val`: `(16000,)`, `y_test`: `(20000,)`.
- **Row Count Integrity:** $64,000 + 16,000 + 20,000 = 100,000$ total records.
- **Schema Parity:** Exact column name and order match across `X_train.csv`, `X_val.csv`, and `X_test.csv`.
- **Data Types & Completeness:** 0 remaining `object`/string columns, 0 `NaN` values, and no stray index column (`index=False` enforced during CSV export).

## 6. Implementation Adaptations
The implementation was adapted from Brownlee (2018) to modernize the preprocessing pipeline and align with the project repository structure:

- Used `pandas.read_csv()` instead of `numpy.loadtxt()` to load mixed numeric and string columns while retaining original CSV column headers.
- Replaced the legacy Chapter 5 `LabelEncoder` + `.reshape()` + `OneHotEncoder` loop with `pd.get_dummies(..., dtype=int)` paired with `.reindex(columns=X_train_encoded.columns, fill_value=0)` to preserve readable feature names and enforce training-set schema parity.
- Used an explicit ordinal mapping for `family_income_level` rather than alphabetical `LabelEncoder` to preserve rank order.
- Performed stratified train/validation/test segmentation **before** encoding rather than encoding the full dataset prior to splitting, preventing data leakage.
- Exported all six partitions with `index=False` to prevent Pandas from writing an unintended `Unnamed: 0` feature column.

## 7. Deliverables
- Preprocessing and segmentation script: `src/data_preprocess.py`
- Processed training datasets: `data/processed/X_train.csv`, `data/processed/y_train.csv`
- Processed validation datasets: `data/processed/X_val.csv`, `data/processed/y_val.csv`
- Processed testing datasets: `data/processed/X_test.csv`, `data/processed/y_test.csv`
- WP1 methodology and results: `documentation/wp1_documentation.md`

## 8. Conclusion
Work Package 1 successfully transformed the raw 100,000-record student dropout dataset into 54 fully numeric, schema-aligned features segmented into stratified training (64,000), validation (16,000), and locked testing (20,000) partitions. All splits preserve the ~32.00% dropout minority class ratio with zero missing values or data leakage, providing a verified foundation for Work Packages 2, 3, and 4.

## References
- Brownlee, J. (2018). *XGBoost with Python: Gradient boosted trees with XGBoost and scikit-learn*. Machine Learning Mastery.
  - Chapter 4: Develop Your First XGBoost Model in Python with scikit-learn, pp. 18–22.
  - Chapter 5: Data Preparation for Gradient Boosting, pp. 23–31.
  - Chapter 6: How to Evaluate XGBoost Models, pp. 32–35.
- Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830. (Reference for `train_test_split` and stratified sampling).