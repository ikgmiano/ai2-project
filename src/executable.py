"""
Work Package 5: Execution and Correctness — Live Dropout Risk Demo Runtime

Loads the serialized Baseline Logistic Regression Pipeline and Tuned XGBoost
model, applies the exact WP1 54-feature encoding pipeline to raw 32-feature
student inputs, and outputs side-by-side dropout risk predictions.

Usage:
    Interactive menu:   python src/executable.py
    Preset one-liner:   python src/executable.py --preset high
    Dataset lookup:     python src/executable.py --person-id 34712
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import joblib
import pandas as pd


# ---------------------------------------------------------------------------
# WP1 Schema Constants (aligned with data_preprocess.py & validator.py)
# ---------------------------------------------------------------------------
INCOME_MAP: dict[str, int] = {"Low": 0, "Middle": 1, "High": 2}
NOMINAL_COLS: list[str] = ["gender", "nationality", "course_type", "study_mode"]

GENDERS: list[str] = ["Female", "Male", "Other"]
NATIONALITIES: list[str] = [
    "Australia", "Brazil", "Canada", "China", "Egypt",
    "Germany", "India", "Indonesia", "Mexico", "Nigeria",
    "Pakistan", "Philippines", "South Korea", "UK", "USA",
]
INCOME_LEVELS: list[str] = ["Low", "Middle", "High"]
COURSE_TYPES: list[str] = [
    "Arts & Humanities",
    "Business",
    "Health Sciences",
    "Law & Social Sciences",
    "STEM",
]
STUDY_MODES: list[str] = ["Full-time", "Online", "Part-time"]

FEATURE_COLUMNS: list[str] = [
    "age", "first_generation", "disability_status", "family_income_level",
    "scholarship_holder", "tuition_up_to_date", "part_time_job", "weekly_work_hours",
    "semester", "international_student", "admission_grade", "previous_qualification_grade",
    "units_enrolled", "units_passed", "units_failed", "gpa_semester_1", "gpa_semester_2",
    "attendance_rate", "assignments_submitted_rate", "library_visits_per_month",
    "lms_logins_per_week", "extracurricular_activities", "missed_deadlines",
    "stress_level", "mental_health_support", "satisfaction_score",
    "commute_time_mins", "sleep_hours",
    "gender_Female", "gender_Male", "gender_Other",
    "nationality_Australia", "nationality_Brazil", "nationality_Canada",
    "nationality_China", "nationality_Egypt", "nationality_Germany",
    "nationality_India", "nationality_Indonesia", "nationality_Mexico",
    "nationality_Nigeria", "nationality_Pakistan", "nationality_Philippines",
    "nationality_South Korea", "nationality_UK", "nationality_USA",
    "course_type_Arts & Humanities", "course_type_Business",
    "course_type_Health Sciences", "course_type_Law & Social Sciences",
    "course_type_STEM",
    "study_mode_Full-time", "study_mode_Online", "study_mode_Part-time",
]

RAW_FEATURE_COLUMNS: list[str] = [
    "age", "gender", "nationality", "first_generation", "disability_status",
    "family_income_level", "scholarship_holder", "tuition_up_to_date",
    "part_time_job", "weekly_work_hours", "course_type", "study_mode",
    "semester", "international_student", "admission_grade",
    "previous_qualification_grade", "units_enrolled", "units_passed",
    "units_failed", "gpa_semester_1", "gpa_semester_2", "attendance_rate",
    "assignments_submitted_rate", "library_visits_per_month",
    "lms_logins_per_week", "extracurricular_activities", "missed_deadlines",
    "stress_level", "mental_health_support", "satisfaction_score",
    "commute_time_mins", "sleep_hours",
]


# ---------------------------------------------------------------------------
# Built-in Demo Presets (All 32 Features, validator.py Compliant)
# ---------------------------------------------------------------------------
PRESETS: dict[str, dict[str, Any]] = {
    "low": {
        "name": "Low-Risk Student (Strong Academics & Engagement)",
        "data": {
            "age": 20, "gender": "Female", "nationality": "Philippines",
            "first_generation": 0, "disability_status": 0,
            "family_income_level": "High", "scholarship_holder": 1,
            "tuition_up_to_date": 1, "part_time_job": 0, "weekly_work_hours": 0,
            "course_type": "STEM", "study_mode": "Full-time", "semester": 4,
            "international_student": 0, "admission_grade": 165.0,
            "previous_qualification_grade": 160.0, "units_enrolled": 18,
            "units_passed": 18, "units_failed": 0, "gpa_semester_1": 3.75,
            "gpa_semester_2": 3.80, "attendance_rate": 95.0,
            "assignments_submitted_rate": 98.0, "library_visits_per_month": 14,
            "lms_logins_per_week": 18.0, "extracurricular_activities": 1,
            "missed_deadlines": 0, "stress_level": 3, "mental_health_support": 1,
            "satisfaction_score": 9, "commute_time_mins": 25, "sleep_hours": 7.5,
        },
    },
    "moderate": {
        "name": "Moderate / Borderline Student (Mixed Academics & Part-Time Job)",
        "data": {
            "age": 22, "gender": "Male", "nationality": "Philippines",
            "first_generation": 1, "disability_status": 0,
            "family_income_level": "Middle", "scholarship_holder": 0,
            "tuition_up_to_date": 1, "part_time_job": 1, "weekly_work_hours": 20,
            "course_type": "Business", "study_mode": "Part-time", "semester": 3,
            "international_student": 0, "admission_grade": 128.0,
            "previous_qualification_grade": 124.0, "units_enrolled": 15,
            "units_passed": 12, "units_failed": 3, "gpa_semester_1": 2.35,
            "gpa_semester_2": 2.20, "attendance_rate": 75.0,
            "assignments_submitted_rate": 76.0, "library_visits_per_month": 5,
            "lms_logins_per_week": 8.5, "extracurricular_activities": 0,
            "missed_deadlines": 3, "stress_level": 7, "mental_health_support": 0,
            "satisfaction_score": 5, "commute_time_mins": 60, "sleep_hours": 6.0,
        },
    },
    "high": {
        "name": "High-Risk Student (Low GPA, Overdue Tuition, Poor Attendance)",
        "data": {
            "age": 25, "gender": "Male", "nationality": "Philippines",
            "first_generation": 1, "disability_status": 0,
            "family_income_level": "Low", "scholarship_holder": 0,
            "tuition_up_to_date": 0, "part_time_job": 1, "weekly_work_hours": 35,
            "course_type": "STEM", "study_mode": "Online", "semester": 2,
            "international_student": 0, "admission_grade": 98.0,
            "previous_qualification_grade": 95.0, "units_enrolled": 18,
            "units_passed": 9, "units_failed": 9, "gpa_semester_1": 1.35,
            "gpa_semester_2": 1.10, "attendance_rate": 42.0,
            "assignments_submitted_rate": 45.0, "library_visits_per_month": 1,
            "lms_logins_per_week": 2.0, "extracurricular_activities": 0,
            "missed_deadlines": 10, "stress_level": 9, "mental_health_support": 0,
            "satisfaction_score": 2, "commute_time_mins": 95, "sleep_hours": 4.8,
        },
    },
}


# ---------------------------------------------------------------------------
# Path Resolution & Artifact Loading
# ---------------------------------------------------------------------------
def resolve_project_root() -> Path:
    """Locate repository root regardless of whether script runs from root or src/."""
    script_dir = Path(__file__).resolve().parent
    for candidate in (Path.cwd(), script_dir, script_dir.parent):
        if (candidate / "models").is_dir():
            return candidate
    return Path.cwd()


def load_models(root: Path) -> tuple[Any, Any, list[str]]:
    """Load both serialized WP3 models via joblib and verify feature alignment."""
    lr_path = root / "models" / "logistic_regression_baseline.joblib"
    xgb_path = root / "models" / "xgboost_tuned.joblib"

    for path in (lr_path, xgb_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Required model artifact not found: {path}\n"
                "Verify you are running inside the repository containing /models/."
            )

    lr_model = joblib.load(lr_path)
    xgb_model = joblib.load(xgb_path)

    lr_cols = list(getattr(lr_model, "feature_names_in_", FEATURE_COLUMNS))
    xgb_cols = list(getattr(xgb_model, "feature_names_in_", FEATURE_COLUMNS))

    if lr_cols != xgb_cols:
        raise ValueError("Feature schema mismatch between Logistic Regression and XGBoost models.")
    if lr_cols != FEATURE_COLUMNS:
        raise ValueError("Loaded model schema does not match the WP1 54-column encoding contract.")

    return lr_model, xgb_model, lr_cols


# ---------------------------------------------------------------------------
# WP1 Preprocessing Pipeline (Single-Record Inference)
# ---------------------------------------------------------------------------
def preprocess_record(raw_features: dict[str, Any], expected_columns: list[str]) -> pd.DataFrame:
    """Transform a 32-feature raw student dict into the exact 54-column WP1 DataFrame."""
    missing = set(RAW_FEATURE_COLUMNS) - set(raw_features.keys())
    if missing:
        raise ValueError(f"Missing required predictive features: {sorted(missing)}")

    df_row = pd.DataFrame([{col: raw_features[col] for col in RAW_FEATURE_COLUMNS}])

    # 1. Ordinal mapping for family_income_level
    df_row["family_income_level"] = df_row["family_income_level"].map(INCOME_MAP)
    if df_row["family_income_level"].isna().any():
        raise ValueError(
            f"Invalid family_income_level '{raw_features['family_income_level']}'. "
            f"Expected one of {INCOME_LEVELS}."
        )

    # 2. One-hot encode nominal features and reindex to training schema
    encoded = pd.get_dummies(df_row, columns=NOMINAL_COLS, dtype=int)
    encoded = encoded.reindex(columns=expected_columns, fill_value=0)
    return encoded


# ---------------------------------------------------------------------------
# Prediction & Output Formatting
# ---------------------------------------------------------------------------
def risk_tier(prob: float) -> str:
    if prob < 0.30:
        return "LOW RISK"
    if prob < 0.60:
        return "MODERATE RISK"
    return "HIGH RISK"


def ascii_bar(prob: float, width: int = 20) -> str:
    filled = int(round(prob * width))
    return f"[{'#' * filled}{'-' * (width - filled)}]"


def predict_and_display(
    raw_features: dict[str, Any],
    lr_model: Any,
    xgb_model: Any,
    expected_columns: list[str],
    title: str,
    actual_label: int | None = None,
) -> None:
    """Run both models on a single student record and print a side-by-side comparison."""
    X_encoded = preprocess_record(raw_features, expected_columns)

    lr_pred = int(lr_model.predict(X_encoded)[0])
    lr_prob = float(lr_model.predict_proba(X_encoded)[0, 1])

    xgb_pred = int(xgb_model.predict(X_encoded)[0])
    xgb_prob = float(xgb_model.predict_proba(X_encoded)[0, 1])

    label_text = {0: "NON-DROPOUT (0)", 1: "DROPOUT (1)"}

    print("\n" + "=" * 78)
    print(f" LIVE PREDICTION REPORT — {title}")
    print("=" * 78)

    # Key profile snapshot (highlighting WP4 top dropout drivers)
    print(
        f" Profile Snapshot: Age {raw_features['age']} | {raw_features['gender']} | "
        f"{raw_features['nationality']} | {raw_features['course_type']} ({raw_features['study_mode']})"
    )
    print(
        f" Key Drivers:      GPA S1={raw_features['gpa_semester_1']:.2f}, "
        f"S2={raw_features['gpa_semester_2']:.2f} | "
        f"Units {raw_features['units_passed']}/{raw_features['units_enrolled']} passed "
        f"({raw_features['units_failed']} failed) | "
        f"Attendance={raw_features['attendance_rate']:.1f}%"
    )
    print(
        f"                   Tuition Up-to-Date={'Yes' if raw_features['tuition_up_to_date'] else 'No'} | "
        f"Income={raw_features['family_income_level']} | "
        f"Work={raw_features['weekly_work_hours']} hrs/wk | "
        f"Missed Deadlines={raw_features['missed_deadlines']}"
    )
    print("-" * 78)
    print(f" {'Model':<32} {'Prediction':<17} {'P(Dropout)':<12} {'Risk Bar & Tier'}")
    print("-" * 78)
    print(
        f" {'Baseline Logistic Reg. (Scaled)':<32} {label_text[lr_pred]:<17} "
        f"{lr_prob * 100:6.2f}%     {ascii_bar(lr_prob)} {risk_tier(lr_prob)}"
    )
    print(
        f" {'Tuned XGBoost (Exp 8)':<32} {label_text[xgb_pred]:<17} "
        f"{xgb_prob * 100:6.2f}%     {ascii_bar(xgb_prob)} {risk_tier(xgb_prob)}"
    )
    print("-" * 78)

    agreement = "AGREE" if lr_pred == xgb_pred else "DISAGREE"
    prob_diff = abs(lr_prob - xgb_prob) * 100
    print(f" Model Consensus:  {agreement} (Probability Delta: {prob_diff:.2f} percentage points)")

    if actual_label is not None:
        lr_ok = "CORRECT" if lr_pred == actual_label else "INCORRECT"
        xgb_ok = "CORRECT" if xgb_pred == actual_label else "INCORRECT"
        print(
            f" Ground Truth:     {label_text[actual_label]}  |  "
            f"LogReg: {lr_ok}  |  Tuned XGBoost: {xgb_ok}"
        )

    print(f" Encoded Tensor:   shape={X_encoded.shape} (54 numeric WP1 features verified)")
    print("=" * 78)


# ---------------------------------------------------------------------------
# Interactive Input Helpers (Mode 1: All 32 Predictive Features)
# ---------------------------------------------------------------------------
def prompt_int(label: str, min_val: int, max_val: int) -> int:
    while True:
        raw = input(f"  {label} [{min_val}..{max_val}]: ").strip()
        try:
            val = int(raw)
            if min_val <= val <= max_val:
                return val
            print(f"    -> Enter an integer between {min_val} and {max_val}.")
        except ValueError:
            print("    -> Invalid integer. Please try again.")


def prompt_float(label: str, min_val: float, max_val: float) -> float:
    while True:
        raw = input(f"  {label} [{min_val}..{max_val}]: ").strip()
        try:
            val = float(raw)
            if min_val <= val <= max_val:
                return val
            print(f"    -> Enter a number between {min_val} and {max_val}.")
        except ValueError:
            print("    -> Invalid number. Please try again.")


def prompt_binary(label: str) -> int:
    while True:
        raw = input(f"  {label} [0=No, 1=Yes]: ").strip().lower()
        if raw in {"0", "n", "no"}:
            return 0
        if raw in {"1", "y", "yes"}:
            return 1
        print("    -> Enter 0 (No) or 1 (Yes).")


def prompt_choice(label: str, options: list[str]) -> str:
    lookup = {opt.lower(): opt for opt in options}
    print(f"  {label}:")
    for idx, opt in enumerate(options, start=1):
        print(f"    [{idx}] {opt}")
    while True:
        raw = input(f"  Select 1..{len(options)} or type exact name: ").strip()
        if raw.isdigit():
            idx = int(raw)
            if 1 <= idx <= len(options):
                return options[idx - 1]
        if raw.lower() in lookup:
            return lookup[raw.lower()]
        print(f"    -> Invalid choice. Pick 1..{len(options)} or a listed option.")


def collect_manual_features() -> dict[str, Any]:
    """Prompt the user for all 32 predictive features with WP1 constraint enforcement."""
    print("\n--- Manual Student Input (All 32 Predictive Features) ---")
    data: dict[str, Any] = {}

    print("\n[1/4] Demographics & Background")
    data["age"] = prompt_int("Age", 15, 30)
    data["gender"] = prompt_choice("Gender", GENDERS)
    data["nationality"] = prompt_choice("Nationality", NATIONALITIES)
    data["first_generation"] = prompt_binary("First-generation college student?")
    data["disability_status"] = prompt_binary("Has disability status?")
    data["international_student"] = prompt_binary("International student?")

    print("\n[2/4] Financial & Employment Profile")
    data["family_income_level"] = prompt_choice("Family income level", INCOME_LEVELS)
    data["scholarship_holder"] = prompt_binary("Scholarship holder?")
    data["tuition_up_to_date"] = prompt_binary("Tuition up to date?")
    data["part_time_job"] = prompt_binary("Has part-time job?")
    if data["part_time_job"] == 0:
        data["weekly_work_hours"] = 0
        print("  Weekly work hours -> auto-set to 0 (no part-time job; WP1 invariant).")
    else:
        data["weekly_work_hours"] = prompt_int("Weekly work hours", 1, 40)

    print("\n[3/4] Academic Standing & Performance")
    data["course_type"] = prompt_choice("Course type", COURSE_TYPES)
    data["study_mode"] = prompt_choice("Study mode", STUDY_MODES)
    data["semester"] = prompt_int("Current semester", 1, 8)
    data["admission_grade"] = prompt_float("Admission grade", 5.5, 200.0)
    data["previous_qualification_grade"] = prompt_float("Previous qualification grade", 30.2, 200.0)
    data["units_enrolled"] = prompt_int("Units enrolled", 1, 24)
    data["units_passed"] = prompt_int("Units passed", 1, data["units_enrolled"])
    data["units_failed"] = data["units_enrolled"] - data["units_passed"]
    print(f"  Units failed -> auto-computed as {data['units_failed']} (enrolled - passed; WP1 invariant).")
    data["gpa_semester_1"] = prompt_float("GPA Semester 1", 0.0, 4.0)
    data["gpa_semester_2"] = prompt_float("GPA Semester 2", 0.0, 4.0)

    print("\n[4/4] Engagement, Habits & Wellbeing")
    data["attendance_rate"] = prompt_float("Attendance rate (%)", 0.0, 100.0)
    data["assignments_submitted_rate"] = prompt_float("Assignments submitted rate (%)", 0.0, 100.0)
    data["library_visits_per_month"] = prompt_int("Library visits per month", 0, 30)
    data["lms_logins_per_week"] = prompt_float("LMS logins per week", 0.0, 30.0)
    data["extracurricular_activities"] = prompt_binary("Participates in extracurriculars?")
    data["missed_deadlines"] = prompt_int("Missed deadlines", 0, 20)
    data["stress_level"] = prompt_int("Stress level", 1, 10)
    data["mental_health_support"] = prompt_binary("Uses mental health support?")
    data["satisfaction_score"] = prompt_int("Satisfaction score", 1, 10)
    data["commute_time_mins"] = prompt_int("Commute time (minutes)", 0, 120)
    data["sleep_hours"] = prompt_float("Average sleep hours", 4.0, 10.0)

    return data


# ---------------------------------------------------------------------------
# Mode 3: Dataset Record Lookup (person_id)
# ---------------------------------------------------------------------------
def lookup_person_id(
    person_id: int,
    root: Path,
    cached_df: pd.DataFrame | None = None,
) -> tuple[dict[str, Any], int, pd.DataFrame]:
    """Fetch a raw student record and its ground-truth dropout label by person_id."""
    if cached_df is None:
        raw_path = root / "data" / "raw" / "student_dropout_risk_2026.csv"
        if not raw_path.is_file():
            # Fallback if CSV sits beside the script
            fallback = root / "student_dropout_risk_2026.csv"
            if fallback.is_file():
                raw_path = fallback
            else:
                raise FileNotFoundError(f"Raw dataset not found at: {raw_path}")
        cached_df = pd.read_csv(raw_path)

    match = cached_df.loc[cached_df["person_id"] == person_id]
    if match.empty:
        raise ValueError(f"person_id={person_id} not found (valid range: 1..{len(cached_df)}).")

    row = match.iloc[0]
    raw_features = {col: row[col].item() if hasattr(row[col], "item") else row[col] for col in RAW_FEATURE_COLUMNS}
    actual_label = int(row["dropout"])
    return raw_features, actual_label, cached_df


# ---------------------------------------------------------------------------
# Interactive Menu & CLI Entrypoint
# ---------------------------------------------------------------------------
def run_interactive_menu(root: Path, lr_model: Any, xgb_model: Any, expected_cols: list[str]) -> None:
    cached_df: pd.DataFrame | None = None

    while True:
        print("\n" + "=" * 78)
        print(" STUDENT DROPOUT RISK PREDICTOR — WP5 LIVE DEMO RUNTIME")
        print("=" * 78)
        print("  [1] Manual Input       — Enter all 32 predictive features live")
        print("  [2] Demo Presets       — Run Low, Moderate, or High-Risk student profiles")
        print("  [3] Dataset Lookup     — Verify by person_id against ground-truth label")
        print("  [0] Exit")
        print("-" * 78)

        choice = input(" Select mode [0-3]: ").strip()

        if choice == "0":
            print("Exiting WP5 live demo runtime.")
            break

        elif choice == "1":
            try:
                raw_features = collect_manual_features()
                predict_and_display(
                    raw_features, lr_model, xgb_model, expected_cols,
                    title="Manual Student Input",
                )
            except KeyboardInterrupt:
                print("\nCancelled manual input. Returning to main menu.")

        elif choice == "2":
            print("\n  Select a Preset Profile:")
            print("    [1] Low-Risk Student")
            print("    [2] Moderate / Borderline Student")
            print("    [3] High-Risk Student")
            print("    [4] Run ALL 3 Presets")
            p_choice = input("  Choice [1-4]: ").strip()
            preset_map = {"1": ["low"], "2": ["moderate"], "3": ["high"], "4": ["low", "moderate", "high"]}
            keys = preset_map.get(p_choice)
            if not keys:
                print("  -> Invalid preset choice.")
                continue
            for key in keys:
                preset = PRESETS[key]
                predict_and_display(
                    preset["data"], lr_model, xgb_model, expected_cols,
                    title=preset["name"],
                )

        elif choice == "3":
            print("\n  Suggested unseen 20% test-set IDs: 15921 (Low), 789 (Borderline), 34712 (High)")
            pid_raw = input("  Enter person_id [1..100000]: ").strip()
            if not pid_raw.isdigit():
                print("  -> Please enter a valid numeric person_id.")
                continue
            try:
                raw_features, actual_label, cached_df = lookup_person_id(
                    int(pid_raw), root, cached_df
                )
                predict_and_display(
                    raw_features, lr_model, xgb_model, expected_cols,
                    title=f"Dataset Record person_id={pid_raw}",
                    actual_label=actual_label,
                )
            except (FileNotFoundError, ValueError) as exc:
                print(f"  -> Error: {exc}")

        else:
            print("  -> Invalid selection. Choose 0, 1, 2, or 3.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="WP5 Live Demo Runtime for Student Dropout Risk Prediction."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--preset",
        choices=["low", "moderate", "high", "all"],
        help="Run a built-in 32-feature demo preset without opening the interactive menu.",
    )
    group.add_argument(
        "--person-id",
        type=int,
        help="Look up a person_id from student_dropout_risk_2026.csv and verify against ground truth.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = resolve_project_root()

    try:
        lr_model, xgb_model, expected_cols = load_models(root)
    except Exception as exc:
        print(f"[STARTUP ERROR] {exc}", file=sys.stderr)
        return 1

    print(f"[OK] Loaded models from {root / 'models'} (54-feature WP1 schema verified).")

    if args.preset:
        keys = ["low", "moderate", "high"] if args.preset == "all" else [args.preset]
        for key in keys:
            preset = PRESETS[key]
            predict_and_display(
                preset["data"], lr_model, xgb_model, expected_cols,
                title=preset["name"],
            )
        return 0

    if args.person_id is not None:
        try:
            raw_features, actual_label, _ = lookup_person_id(args.person_id, root)
        except Exception as exc:
            print(f"[LOOKUP ERROR] {exc}", file=sys.stderr)
            return 1
        predict_and_display(
            raw_features, lr_model, xgb_model, expected_cols,
            title=f"Dataset Record person_id={args.person_id}",
            actual_label=actual_label,
        )
        return 0

    try:
        run_interactive_menu(root, lr_model, xgb_model, expected_cols)
    except KeyboardInterrupt:
        print("\nInterrupted. Exiting cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())