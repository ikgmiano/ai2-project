import numpy as np
import pandas as pd

df = pd.read_csv("data/raw/student_dropout_risk_2026.csv")

# 1. Nulls & duplicates
assert df.isnull().sum().sum() == 0, "Found null values!"
assert df.duplicated().sum() == 0, "Found duplicate rows!"
assert df["person_id"].is_unique, "Found duplicate person_id!"

# 2. String hygiene (placeholders, whitespace, unexpected categories)
expected_obj_cols = {"gender", "nationality", "family_income_level", "course_type", "study_mode"}
actual_obj_cols = set(df.select_dtypes(include="object").columns)
assert actual_obj_cols == expected_obj_cols, f"Unexpected object cols: {actual_obj_cols ^ expected_obj_cols}"

bad_tokens = {"", "?", "N/A", "NA", "null", "None", "-", "nan"}
for col in expected_obj_cols:
    assert (df[col] == df[col].str.strip()).all(), f"Leading/trailing whitespace in {col}"
    assert (~df[col].isin(bad_tokens)).all(), f"Placeholder string found in {col}"

# 3. Numeric infinities, negatives, and binary bounds
num_cols = df.select_dtypes(include=[np.number]).columns
assert not np.isinf(df[num_cols]).any().any(), "Found infinite values!"
assert (df[num_cols] >= 0).all().all(), "Found unexpected negative values!"

binary_cols = [
    "first_generation", "disability_status", "scholarship_holder",
    "tuition_up_to_date", "part_time_job", "international_student",
    "extracurricular_activities", "mental_health_support", "dropout",
]
for col in binary_cols:
    assert set(df[col].unique()).issubset({0, 1}), f"Non-binary value in {col}"

# 4. Cross-column logical consistency
assert (df["units_passed"] + df["units_failed"] == df["units_enrolled"]).all(), "Unit sum mismatch!"
assert ((df["part_time_job"] == 0) == (df["weekly_work_hours"] == 0)).all(), "Work hours mismatch!"

print("All 4 data validity audit layers passed across 100,000 records.")