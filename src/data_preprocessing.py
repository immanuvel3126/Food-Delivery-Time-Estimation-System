"""
Data Loading, Inspection, Cleaning, Preprocessing & Validation Module
=====================================================================

Beginner-friendly notes:
- This module is the single source of truth for loading the CSV dataset,
  inspecting its actual column names, preventing data leakage, building
  scikit-learn preprocessing pipelines, and validating prediction inputs.
- It does NOT assume hardcoded feature column names. Instead, it inspects
  the actual CSV file placed at `data/raw/06_food_delivery_time.csv`.
- Preprocessing transformers (imputers, scalers, encoders) are ALWAYS fitted
  only on the training split inside a scikit-learn Pipeline to prevent leakage.
"""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Project Directory & File Constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_DATASET_FILENAME = "06_food_delivery_time.csv"
DEFAULT_DATASET_PATH = DATA_RAW_DIR / DEFAULT_DATASET_FILENAME
TARGET_COLUMN = "delivery_time_min"

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODEL_RESULTS_DIR = REPORTS_DIR / "model_results"

# Patterns used to detect non-predictive identifiers or post-delivery leakage.
# Matching columns are flagged and excluded by default so the model only uses
# information available when the initial delivery estimate is made.
ID_EXACT_NAMES = {
    "id",
    "order_id",
    "delivery_id",
    "customer_id",
    "driver_id",
    "rider_id",
    "courier_id",
    "restaurant_id",
    "user_id",
    "uuid",
    "index",
    "unnamed: 0",
}

# Note: underscore (_) is a regex word character (\w), so we use
# `(?:^|[^a-z0-9])` instead of `\b` to match snake_case column names reliably.
LEAKAGE_PATTERNS = [
    r"(?:^|[^a-z0-9])actual(?:$|[^a-z0-9])",
    r"delivered_at",
    r"delivered_time",
    r"arrival_time",
    r"dropoff_time",
    r"completed_at",
    r"completion_time",
    r"finish_time",
    r"delivery_status",
    r"final_status",
    r"(?:^|[^a-z0-9])is_late(?:$|[^a-z0-9])",
    r"(?:^|[^a-z0-9])late_by(?:$|[^a-z0-9])",
    r"is_delayed",
    r"(?:^|[^a-z0-9])delay",
    r"eta_error",
    r"prediction_error",
    r"customer_rating",
    r"driver_rating",
    r"order_rating",
    r"(?:^|[^a-z0-9])rating(?:s)?(?:$|[^a-z0-9])",
    r"feedback",
    r"(?:^|[^a-z0-9])review(?:s)?(?:$|[^a-z0-9])",
    r"(?:^|[^a-z0-9])tip(?:s|_amount)?(?:$|[^a-z0-9])",
    r"cancel",
    r"actual_duration",
    r"actual_delivery",
    r"elapsed_time",
]

# Semantic role keyword rules used strictly for EDA chart selection & friendly UI
# labels. These never invent columns—they only match columns that actually exist.
SEMANTIC_ROLE_PATTERNS: Dict[str, List[str]] = {
    "distance": ["distance", "dist_km", "dist", "miles", "mileage"],
    "prep_time": ["prep_time", "preparation_time", "prep", "preparation", "cook_time"],
    "traffic": ["traffic", "congestion"],
    "weather": ["weather", "climate", "rain", "storm"],
    "order_load": [
        "nearby_order",
        "order_load",
        "load",
        "nearby",
        "active_orders",
        "queue",
        "demand",
        "concurrent",
    ],
    "order_hour": ["order_hour", "hour_of_day", "hour", "hr"],
    "order_timestamp": [
        "order_time",
        "order_timestamp",
        "created_at",
        "placed_at",
        "timestamp",
        "order_date",
    ],
}

# Logger setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Dataset Loading & Target Resolution
# ---------------------------------------------------------------------------
def dataset_exists(csv_path: Optional[Path | str] = None) -> bool:
    """Return True if the target CSV file exists on disk."""
    path = Path(csv_path) if csv_path is not None else DEFAULT_DATASET_PATH
    return path.is_file()


def load_dataset(csv_path: Optional[Path | str] = None) -> pd.DataFrame:
    """
    Load the food delivery CSV dataset safely and strip whitespace from column names.

    Raises
    ------
    FileNotFoundError
        If the CSV file does not exist yet.
    ValueError
        If the loaded file is empty or cannot be parsed as a valid table.
    """
    path = Path(csv_path) if csv_path is not None else DEFAULT_DATASET_PATH

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found at: {path}\n"
            f"Please place the internship dataset '{DEFAULT_DATASET_FILENAME}' "
            f"inside '{DATA_RAW_DIR}'."
        )

    if not path.is_file():
        raise ValueError(f"Expected a CSV file, but got a directory/other path: {path}")

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"The CSV file '{path}' is empty.") from exc
    except Exception as exc:
        raise ValueError(f"Failed to read CSV file '{path}': {exc}") from exc

    if df.empty or len(df.columns) == 0:
        raise ValueError(f"The CSV file '{path}' contains no rows or columns.")

    # Normalize column header whitespace without altering original semantic names
    df.columns = [str(col).strip() for col in df.columns]

    logger.info("Loaded dataset from %s | shape=%s", path, df.shape)
    return df


def resolve_target_column(df: pd.DataFrame, target_col: str = TARGET_COLUMN) -> str:
    """
    Locate the target column in the DataFrame (exact match, then case-insensitive).

    Raises ValueError listing actual columns if the target column is missing.
    """
    if target_col in df.columns:
        return target_col

    lower_map = {col.lower().strip(): col for col in df.columns}
    if target_col.lower().strip() in lower_map:
        matched = lower_map[target_col.lower().strip()]
        logger.info("Matched target column '%s' (requested '%s').", matched, target_col)
        return matched

    raise ValueError(
        f"Target column '{target_col}' was not found in the dataset.\n"
        f"Actual columns found ({len(df.columns)}): {list(df.columns)}"
    )


# ---------------------------------------------------------------------------
# 2. Schema Inspection, Leakage Detection & Role Matching
# ---------------------------------------------------------------------------
def infer_feature_roles(columns: List[str]) -> Dict[str, Optional[str]]:
    """
    Map semantic roles (distance, prep_time, traffic, weather, order_load,
    order_hour, order_timestamp) to ACTUAL column names present in the dataset.

    Returns a dictionary mapping role -> matched column name (or None if absent).
    """
    roles: Dict[str, Optional[str]] = {role: None for role in SEMANTIC_ROLE_PATTERNS}
    used_cols: set[str] = set()

    for role, keywords in SEMANTIC_ROLE_PATTERNS.items():
        for kw in keywords:
            for col in columns:
                if col in used_cols:
                    continue
                col_lower = col.lower()
                if kw == col_lower or kw in col_lower:
                    roles[role] = col
                    used_cols.add(col)
                    break
            if roles[role] is not None:
                break

    return roles


def detect_suspicious_columns(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
) -> Dict[str, List[str]]:
    """
    Identify columns that should generally be excluded from model features:
    - id_columns: unique record identifiers with no predictive meaning
    - leakage_columns: post-delivery / future information unavailable at estimate time
    - constant_columns: columns with <= 1 unique non-null value
    """
    id_columns: List[str] = []
    leakage_columns: List[str] = []
    constant_columns: List[str] = []

    n_rows = len(df)

    for col in df.columns:
        if target_col and col == target_col:
            continue

        col_lower = col.lower().strip()
        n_unique = df[col].nunique(dropna=True)

        # Constant column check
        if n_unique <= 1:
            constant_columns.append(col)
            continue

        # Explicit ID column name or high-uniqueness string ID pattern
        if col_lower in ID_EXACT_NAMES or col_lower.endswith("_id") or col_lower.startswith("id_"):
            id_columns.append(col)
            continue

        if (
            n_rows >= 20
            and n_unique == n_rows
            and (df[col].dtype == "object" or str(df[col].dtype) == "string")
            and re.search(r"(id|code|ref|uuid|key|num|no)$", col_lower)
        ):
            id_columns.append(col)
            continue

        # Post-delivery leakage pattern check
        for pattern in LEAKAGE_PATTERNS:
            if re.search(pattern, col_lower):
                leakage_columns.append(col)
                break

    return {
        "id_columns": id_columns,
        "leakage_columns": leakage_columns,
        "constant_columns": constant_columns,
    }


def detect_iqr_outliers(df: pd.DataFrame, columns: Optional[List[str]] = None) -> Dict[str, Dict[str, Any]]:
    """
    Inspect potential outliers in numerical columns using the IQR (1.5x) rule.

    Note: Outliers are REPORTED for inspection—not blindly deleted—because
    extreme delivery times (e.g., storm + heavy traffic + long distance) can be
    genuine real-world scenarios.
    """
    numeric_cols = columns if columns is not None else df.select_dtypes(include=[np.number]).columns.tolist()
    outlier_summary: Dict[str, Dict[str, Any]] = {}

    for col in numeric_cols:
        series = df[col].dropna()
        if len(series) < 4:
            continue
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        outlier_mask = (series < lower_bound) | (series > upper_bound)
        count = int(outlier_mask.sum())
        outlier_summary[col] = {
            "q1": round(q1, 3),
            "q3": round(q3, 3),
            "iqr": round(iqr, 3),
            "lower_bound": round(lower_bound, 3),
            "upper_bound": round(upper_bound, 3),
            "outlier_count": count,
            "outlier_pct": round((count / len(series)) * 100, 2) if len(series) > 0 else 0.0,
        }

    return outlier_summary


def inspect_dataset(df: pd.DataFrame, target_col: Optional[str] = None) -> Dict[str, Any]:
    """
    Generate a thorough, JSON-serializable inspection summary of the actual dataset.
    """
    n_rows, n_cols = df.shape
    missing_counts = df.isna().sum()
    missing_info = {
        col: {
            "count": int(missing_counts[col]),
            "pct": round((int(missing_counts[col]) / n_rows) * 100, 2) if n_rows > 0 else 0.0,
        }
        for col in df.columns
    }

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [col for col in df.columns if col not in numeric_cols]

    numeric_summary: Dict[str, Dict[str, float]] = {}
    for col in numeric_cols:
        desc = df[col].describe()
        numeric_summary[col] = {
            k: round(float(v), 3) if pd.notna(v) else float("nan")
            for k, v in desc.items()
        }

    categorical_summary: Dict[str, Dict[str, int]] = {}
    for col in categorical_cols:
        vc = df[col].astype("string").value_counts(dropna=True).head(15)
        categorical_summary[col] = {str(k): int(v) for k, v in vc.items()}

    resolved_target = None
    if target_col:
        try:
            resolved_target = resolve_target_column(df, target_col)
        except ValueError:
            resolved_target = None

    suspicious = detect_suspicious_columns(df, target_col=resolved_target)
    outliers = detect_iqr_outliers(df, columns=numeric_cols)
    feature_roles = infer_feature_roles(
        [col for col in df.columns if col != resolved_target]
    )

    return {
        "n_rows": int(n_rows),
        "n_cols": int(n_cols),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "target_column": resolved_target,
        "missing_values": missing_info,
        "total_missing_cells": int(missing_counts.sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "unique_counts": {col: int(df[col].nunique(dropna=True)) for col in df.columns},
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "numeric_summary": numeric_summary,
        "categorical_summary": categorical_summary,
        "suspicious_columns": suspicious,
        "outliers": outliers,
        "inferred_feature_roles": feature_roles,
    }


def format_inspection_report(report: Dict[str, Any]) -> str:
    """Format the dataset inspection dictionary into readable plain text."""
    lines = [
        "=" * 70,
        "DATASET INSPECTION REPORT",
        "=" * 70,
        f"Rows: {report['n_rows']:,} | Columns: {report['n_cols']}",
        f"Detected Target Column: {report['target_column'] or 'NOT FOUND'}",
        f"Total Missing Cells: {report['total_missing_cells']:,}",
        f"Duplicate Rows: {report['duplicate_rows']:,}",
        "",
        "Columns & Types:",
    ]

    for col in report["columns"]:
        miss = report["missing_values"][col]
        uniq = report["unique_counts"][col]
        lines.append(
            f"  - {col:<28} dtype={report['dtypes'][col]:<12} "
            f"unique={uniq:<6} missing={miss['count']} ({miss['pct']}%)"
        )

    suspicious = report["suspicious_columns"]
    if any(suspicious.values()):
        lines.append("")
        lines.append("Flagged Columns (Review for Leakage / Non-Predictive IDs):")
        for group, cols in suspicious.items():
            if cols:
                lines.append(f"  - {group}: {cols}")

    roles = {k: v for k, v in report["inferred_feature_roles"].items() if v is not None}
    if roles:
        lines.append("")
        lines.append("Matched Semantic Feature Roles:")
        for role, col in roles.items():
            lines.append(f"  - {role:<18} -> {col}")

    outliers_nonzero = {
        k: v for k, v in report["outliers"].items() if v["outlier_count"] > 0
    }
    if outliers_nonzero:
        lines.append("")
        lines.append("IQR Outlier Inspection (flagged for review, not auto-dropped):")
        for col, info in outliers_nonzero.items():
            lines.append(
                f"  - {col:<28} count={info['outlier_count']} ({info['outlier_pct']}%) "
                f"bounds=[{info['lower_bound']}, {info['upper_bound']}]"
            )

    lines.append("=" * 70)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 3. Data Cleaning, Type Correction & Feature Splitting
# ---------------------------------------------------------------------------
def _looks_like_datetime_series(col_name: str, series: pd.Series) -> bool:
    """Heuristically check if an object column represents timestamps."""
    non_null = series.dropna()
    if non_null.empty:
        return False

    name_hint = any(
        token in col_name.lower()
        for token in ["time", "date", "timestamp", "created_at", "placed_at"]
    )
    if not name_hint:
        return False

    sample = non_null.astype(str).head(50)
    # Avoid treating pure numbers like "14" (order_hour) as datetimes
    if sample.str.fullmatch(r"\d+(\.\d+)?").mean() > 0.8:
        return False

    parsed = pd.to_datetime(sample, errors="coerce")
    return parsed.notna().mean() >= 0.8


def clean_and_correct_types(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    drop_duplicates: bool = True,
    drop_suspicious: bool = True,
    drop_columns: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, str, List[str], List[str], List[str]]:
    """
    Clean raw dataset and determine final modeling feature columns.

    Steps performed:
    1. Copy the DataFrame so original data is never mutated.
    2. Resolve and verify the target column (`delivery_time_min`).
    3. Trim whitespace in text columns and turn blank strings into NaN.
    4. Convert genuine numeric strings to numeric dtype.
    5. Convert boolean columns cleanly to integers (0/1) or strings.
    6. Extract `order_hour` safely from order-placed timestamps if needed.
    7. Coerce target column to numeric and drop rows with missing/invalid target.
    8. Remove exact duplicate rows (when enabled).
    9. Exclude ID, post-delivery leakage, and constant columns to prevent leakage.

    Returns
    -------
    cleaned_df : pd.DataFrame
        Cleaned dataset containing only validated features + target column.
    resolved_target : str
        Actual name of the target column.
    numerical_cols : list[str]
        Numerical feature column names.
    categorical_cols : list[str]
        Categorical feature column names.
    cleaning_log : list[str]
        Step-by-step plain-English log of actions performed.
    """
    cleaned = df.copy()
    cleaning_log: List[str] = []

    resolved_target = resolve_target_column(cleaned, target_col)
    cleaning_log.append(f"Resolved target column: '{resolved_target}'.")

    # Standardize text columns: strip whitespace and replace empty strings with NaN
    for col in cleaned.columns:
        if cleaned[col].dtype == "object" or str(cleaned[col].dtype) == "string":
            stripped = cleaned[col].apply(lambda x: x.strip() if isinstance(x, str) else x)
            cleaned[col] = stripped.replace(
                {"": np.nan, "NA": np.nan, "N/A": np.nan, "null": np.nan, "None": np.nan, "nan": np.nan}
            )

    # Convert object columns that are actually numeric strings
    for col in list(cleaned.columns):
        if col == resolved_target:
            continue
        if cleaned[col].dtype == "object" or str(cleaned[col].dtype) == "string":
            non_null = cleaned[col].dropna()
            if not non_null.empty:
                coerced = pd.to_numeric(non_null, errors="coerce")
                if coerced.notna().mean() >= 0.9:
                    cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
                    cleaning_log.append(f"Converted column '{col}' from text to numeric.")

    # Convert boolean columns to consistent string labels or 0/1 ints
    for col in list(cleaned.columns):
        if col == resolved_target:
            continue
        if pd.api.types.is_bool_dtype(cleaned[col]):
            cleaned[col] = cleaned[col].astype("Int64")
            cleaning_log.append(f"Converted boolean column '{col}' to integer (0/1).")

    # Coerce target column to numeric and remove invalid target rows
    cleaned[resolved_target] = pd.to_numeric(cleaned[resolved_target], errors="coerce")
    invalid_target_count = int(
        (cleaned[resolved_target].isna() | (cleaned[resolved_target] <= 0)).sum()
    )
    if invalid_target_count > 0:
        cleaned = cleaned.loc[
            cleaned[resolved_target].notna() & (cleaned[resolved_target] > 0)
        ].copy()
        cleaning_log.append(
            f"Dropped {invalid_target_count} row(s) with missing or non-positive '{resolved_target}'."
        )

    # Drop exact duplicate rows
    if drop_duplicates:
        dup_count = int(cleaned.duplicated().sum())
        if dup_count > 0:
            cleaned = cleaned.drop_duplicates().copy()
            cleaning_log.append(f"Removed {dup_count} exact duplicate row(s).")
        else:
            cleaning_log.append("No exact duplicate rows found.")

    # Safely extract hour from order timestamp columns (pre-delivery info only)
    existing_roles = infer_feature_roles([c for c in cleaned.columns if c != resolved_target])
    for col in list(cleaned.columns):
        if col == resolved_target:
            continue
        if cleaned[col].dtype == "object" or str(cleaned[col].dtype) == "string":
            if _looks_like_datetime_series(col, cleaned[col]):
                parsed_dt = pd.to_datetime(cleaned[col], errors="coerce")
                # Only extract hour if no explicit order_hour column already exists
                if existing_roles.get("order_hour") is None:
                    new_hour_col = "order_hour_extracted"
                    cleaned[new_hour_col] = parsed_dt.dt.hour
                    existing_roles["order_hour"] = new_hour_col
                    cleaning_log.append(
                        f"Extracted pre-delivery hour feature '{new_hour_col}' from '{col}'."
                    )
                cleaned = cleaned.drop(columns=[col])
                cleaning_log.append(f"Dropped raw timestamp column '{col}' after processing.")

    # Drop suspicious (ID / post-delivery leakage / constant) columns
    cols_to_drop: set[str] = set(drop_columns or [])
    if drop_suspicious:
        suspicious = detect_suspicious_columns(cleaned, target_col=resolved_target)
        for group, cols in suspicious.items():
            for col in cols:
                cols_to_drop.add(col)
                cleaning_log.append(f"Excluded '{col}' ({group.replace('_', ' ')}).")

    cols_to_drop.discard(resolved_target)
    existing_drops = sorted([c for c in cols_to_drop if c in cleaned.columns])
    if existing_drops:
        cleaned = cleaned.drop(columns=existing_drops).copy()

    # Reset index cleanly
    cleaned = cleaned.reset_index(drop=True)

    feature_cols = [c for c in cleaned.columns if c != resolved_target]
    if not feature_cols:
        raise ValueError(
            "No usable feature columns remained after cleaning and leakage checks. "
            "Please inspect the dataset columns."
        )

    numerical_cols = cleaned[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in feature_cols if c not in numerical_cols]

    # Convert pandas nullable integer dtypes to float64 so sklearn handles NaN cleanly
    for col in numerical_cols:
        cleaned[col] = cleaned[col].astype("float64")
    for col in categorical_cols:
        cleaned[col] = cleaned[col].where(cleaned[col].notna(), np.nan)

    cleaning_log.append(
        f"Final modeling features ({len(feature_cols)}): "
        f"{len(numerical_cols)} numerical {numerical_cols}, "
        f"{len(categorical_cols)} categorical {categorical_cols}."
    )

    return cleaned, resolved_target, numerical_cols, categorical_cols, cleaning_log


# ---------------------------------------------------------------------------
# 4. Scikit-learn Preprocessing Pipeline Builder
# ---------------------------------------------------------------------------
def build_preprocessor(
    numerical_cols: List[str],
    categorical_cols: List[str],
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """
    Create an unfitted scikit-learn ColumnTransformer for preprocessing.

    - Numerical columns: Median imputation + optional StandardScaler.
      (Scaling is essential for Linear Regression & KNN, optional for Trees.)
    - Categorical columns: Most-frequent imputation + OneHotEncoder(handle_unknown="ignore").

    This transformer must be fitted ONLY on training data inside a Pipeline.
    """
    transformers = []

    if numerical_cols:
        num_steps: List[Tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy="median")),
        ]
        if scale_numeric:
            num_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(steps=num_steps), numerical_cols))

    if categorical_cols:
        cat_steps: List[Tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
        transformers.append(("cat", Pipeline(steps=cat_steps), categorical_cols))

    if not transformers:
        raise ValueError("Cannot build preprocessor: no numerical or categorical columns provided.")

    return ColumnTransformer(transformers=transformers, remainder="drop")


# ---------------------------------------------------------------------------
# 5. Feature Schema Extraction & Prediction Input Validation
# ---------------------------------------------------------------------------
def make_friendly_label(col_name: str) -> str:
    """Turn a snake_case column name into a clean UI label."""
    label = col_name.replace("_", " ").replace("-", " ").strip().title()
    replacements = {
        " Min": " (min)",
        " Km": " (km)",
        " Mi": " (mi)",
        " Hr": " (hour)",
        " Pct": " (%)",
    }
    for old, new in replacements.items():
        if label.endswith(old):
            label = label[: -len(old)] + new
    return label


def extract_feature_schema(
    df: pd.DataFrame,
    numerical_cols: List[str],
    categorical_cols: List[str],
    target_col: str,
) -> Dict[str, Any]:
    """
    Extract JSON-serializable metadata describing the actual feature schema
    used during training. Saved alongside models to power dynamic Streamlit
    inputs and strict validation during inference.
    """
    feature_order = [c for c in df.columns if c != target_col]
    roles = infer_feature_roles(feature_order)
    reverse_roles = {col: role for role, col in roles.items() if col is not None}

    features: Dict[str, Dict[str, Any]] = {}
    for col in feature_order:
        role = reverse_roles.get(col)
        if col in numerical_cols:
            series = df[col].dropna()
            is_integer_like = bool(
                not series.empty and np.allclose(series, np.round(series), equal_nan=True)
            )
            features[col] = {
                "name": col,
                "label": make_friendly_label(col),
                "type": "numerical",
                "role": role,
                "is_integer_like": is_integer_like,
                "min": round(float(series.min()), 4) if not series.empty else 0.0,
                "max": round(float(series.max()), 4) if not series.empty else 100.0,
                "median": round(float(series.median()), 4) if not series.empty else 0.0,
                "mean": round(float(series.mean()), 4) if not series.empty else 0.0,
                "std": round(float(series.std(ddof=0)), 4) if not series.empty else 0.0,
            }
        else:
            series = df[col].dropna().astype(str)
            categories = sorted(series.unique().tolist())
            mode_val = series.mode().iloc[0] if not series.empty else (categories[0] if categories else "")
            features[col] = {
                "name": col,
                "label": make_friendly_label(col),
                "type": "categorical",
                "role": role,
                "categories": categories,
                "default": str(mode_val),
            }

    target_series = df[target_col].dropna()
    return {
        "target_column": target_col,
        "target_stats": {
            "min": round(float(target_series.min()), 2),
            "max": round(float(target_series.max()), 2),
            "mean": round(float(target_series.mean()), 2),
            "median": round(float(target_series.median()), 2),
            "std": round(float(target_series.std(ddof=0)), 2),
        },
        "feature_order": feature_order,
        "numerical_columns": numerical_cols,
        "categorical_columns": categorical_cols,
        "inferred_roles": roles,
        "features": features,
    }


def validate_prediction_input(
    input_data: Dict[str, Any],
    feature_schema: Dict[str, Any],
    allow_out_of_range: bool = True,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Validate a single prediction input dictionary against the trained feature schema.

    Raises
    ------
    ValueError
        If input is not a dict, required features are missing, numeric values are
        invalid/NaN/infinite, or physically impossible negative/hour values are given.

    Returns
    -------
    input_df : pd.DataFrame
        Validated 1-row DataFrame with columns ordered to match model training.
    warnings : list[str]
        Non-blocking warnings (e.g., value outside training range or unseen category).
    """
    if not isinstance(input_data, dict):
        raise ValueError("Prediction input must be a dictionary of feature_name -> value.")

    features_meta: Dict[str, Dict[str, Any]] = feature_schema["features"]
    feature_order: List[str] = feature_schema["feature_order"]

    missing = [col for col in feature_order if col not in input_data or input_data[col] is None]
    if missing:
        raise ValueError(f"Missing required input feature(s): {missing}")

    validated_row: Dict[str, Any] = {}
    warnings_list: List[str] = []

    for col in feature_order:
        meta = features_meta[col]
        raw_val = input_data[col]
        role = meta.get("role")

        if meta["type"] == "numerical":
            # Reject booleans masquerading as numbers
            if isinstance(raw_val, bool):
                raise ValueError(
                    f"Feature '{col}' expects a numeric value, got boolean '{raw_val}'."
                )
            try:
                num_val = float(raw_val)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Feature '{col}' expects a numeric value, got '{raw_val}'."
                ) from exc

            if math.isnan(num_val) or math.isinf(num_val):
                raise ValueError(f"Feature '{col}' must be a finite number, got '{raw_val}'.")

            # Basic domain sanity checks based on inferred role or non-negative training data
            if role == "order_hour" and not (0 <= num_val <= 23):
                raise ValueError(f"Feature '{col}' (hour of day) must be between 0 and 23, got {num_val}.")

            if role in {"distance", "prep_time", "order_load"} and num_val < 0:
                raise ValueError(f"Feature '{col}' cannot be negative, got {num_val}.")

            if meta["min"] >= 0 and num_val < 0:
                raise ValueError(f"Feature '{col}' cannot be negative, got {num_val}.")

            # Warn or reject if outside observed training range
            if num_val < meta["min"] or num_val > meta["max"]:
                msg = (
                    f"'{meta['label']}' ({num_val}) is outside the training range "
                    f"[{meta['min']}, {meta['max']}]. Prediction may be less reliable."
                )
                if not allow_out_of_range:
                    raise ValueError(msg)
                warnings_list.append(msg)

            validated_row[col] = num_val

        else:
            if not isinstance(raw_val, (str, int, float)) or isinstance(raw_val, bool):
                raise ValueError(
                    f"Feature '{col}' expects a text/category value, got '{raw_val}'."
                )
            str_val = str(raw_val).strip()
            if not str_val:
                raise ValueError(f"Feature '{col}' cannot be an empty string.")

            known_categories = meta.get("categories", [])
            lower_map = {c.lower(): c for c in known_categories}
            if str_val in known_categories:
                validated_row[col] = str_val
            elif str_val.lower() in lower_map:
                # Gracefully match case differences (e.g., "high" -> "High")
                validated_row[col] = lower_map[str_val.lower()]
            else:
                validated_row[col] = str_val
                warnings_list.append(
                    f"'{str_val}' is an unseen category for '{meta['label']}' "
                    f"(known: {known_categories}). Encoder will handle it safely."
                )

    input_df = pd.DataFrame([validated_row], columns=feature_order)
    return input_df, warnings_list


# ---------------------------------------------------------------------------
# 6. End-to-End Modeling Data Preparation Helper
# ---------------------------------------------------------------------------
def prepare_data_for_modeling(
    csv_path: Optional[Path | str] = None,
    target_col: str = TARGET_COLUMN,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Load, inspect, clean, and split the dataset into train/test sets.

    Note: The train/test split happens BEFORE fitting any imputers, scalers,
    or encoders, ensuring strict prevention of data leakage.
    """
    raw_df = load_dataset(csv_path)
    inspection = inspect_dataset(raw_df, target_col=target_col)

    cleaned_df, resolved_target, numerical_cols, categorical_cols, cleaning_log = (
        clean_and_correct_types(raw_df, target_col=target_col)
    )

    feature_cols = [c for c in cleaned_df.columns if c != resolved_target]
    X = cleaned_df[feature_cols]
    y = cleaned_df[resolved_target]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    feature_schema = extract_feature_schema(
        cleaned_df,
        numerical_cols=numerical_cols,
        categorical_cols=categorical_cols,
        target_col=resolved_target,
    )

    logger.info(
        "Prepared modeling splits | train=%s | test=%s | features=%d",
        X_train.shape,
        X_test.shape,
        len(feature_cols),
    )

    return {
        "raw_df": raw_df,
        "cleaned_df": cleaned_df,
        "inspection": inspection,
        "cleaning_log": cleaning_log,
        "target_column": resolved_target,
        "feature_columns": feature_cols,
        "numerical_columns": numerical_cols,
        "categorical_columns": categorical_cols,
        "feature_schema": feature_schema,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "test_size": test_size,
        "random_state": random_state,
    }


if __name__ == "__main__":
    print("Inspecting dataset at:", DEFAULT_DATASET_PATH)
    if not dataset_exists():
        print(
            f"\n[INFO] Dataset not found yet at '{DEFAULT_DATASET_PATH}'.\n"
            f"Place '{DEFAULT_DATASET_FILENAME}' in '{DATA_RAW_DIR}' and re-run:\n"
            "  python -m src.data_preprocessing"
        )
    else:
        raw = load_dataset()
        report = inspect_dataset(raw, target_col=TARGET_COLUMN)
        print(format_inspection_report(report))
        _, tgt, num_cols, cat_cols, log_lines = clean_and_correct_types(raw)
        print("\nCLEANING SUMMARY:")
        for line in log_lines:
            print(f"  * {line}")
