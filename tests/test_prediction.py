"""
Automated Tests for Food Delivery Time Estimation System
========================================================

Covers:
1. Dataset loading & error handling
2. Leakage detection & preprocessing behavior
3. End-to-end temporary training & Joblib model loading
4. Prediction functionality & output contract
5. Invalid input validation
6. Missing model & metadata handling

Note: Tests that need tabular input write tiny temporary CSV fixtures strictly
inside pytest's `tmp_path` directory (deleted automatically by pytest) so the
project's `data/raw/`, `models/`, and `reports/` folders are NEVER polluted with
fake data or fake results.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import pytest

from src.data_preprocessing import (
    TARGET_COLUMN,
    clean_and_correct_types,
    inspect_dataset,
    load_dataset,
    resolve_target_column,
    validate_prediction_input,
)
from src.prediction import (
    DISCLAIMER_TEXT,
    is_model_available,
    load_metadata,
    load_model,
    load_model_and_metadata,
    predict_delivery_time,
)
from src.train_models import BEST_MODEL_FILENAME, METADATA_FILENAME, train_and_compare_models


def _create_temp_fixture_csv(tmp_path: Path, n_rows: int = 40) -> Path:
    """
    Create a small temporary CSV ONLY inside pytest's isolated tmp_path to test
    pipeline mechanics (never saved into data/raw/ or used for reported metrics).
    """
    rng = np.random.default_rng(123)
    traffic_levels = ["Low", "Medium", "High"]
    weather_types = ["Clear", "Rainy", "Cloudy"]

    distance = rng.uniform(1.0, 12.0, size=n_rows).round(2)
    prep_time = rng.uniform(5.0, 25.0, size=n_rows).round(1)
    traffic = rng.choice(traffic_levels, size=n_rows)
    weather = rng.choice(weather_types, size=n_rows)
    nearby_load = rng.integers(0, 15, size=n_rows)
    order_hour = rng.integers(8, 23, size=n_rows)

    traffic_add = np.array([{"Low": 0.0, "Medium": 6.0, "High": 12.0}[t] for t in traffic])
    weather_add = np.array([{"Clear": 0.0, "Cloudy": 2.0, "Rainy": 8.0}[w] for w in weather])
    delivery_time = (
        prep_time + distance * 2.5 + traffic_add + weather_add + nearby_load * 0.6 + rng.normal(0, 1.5, n_rows)
    ).clip(min=5.0).round(2)

    df = pd.DataFrame(
        {
            "order_id": [f"ORD-{i:04d}" for i in range(n_rows)],
            "prep_time_min": prep_time,
            "distance_km": distance,
            "traffic_level": traffic,
            "weather": weather,
            "nearby_order_load": nearby_load,
            "order_hour": order_hour,
            # Simulated post-delivery leakage column that MUST be dropped automatically
            "actual_arrival_delay": rng.normal(0, 2, size=n_rows).round(2),
            TARGET_COLUMN: delivery_time,
        }
    )

    # Inject a small missing value and a duplicate row to verify cleaning logic
    df.loc[0, "distance_km"] = np.nan
    df = pd.concat([df, df.iloc[[1]]], ignore_index=True)

    csv_path = tmp_path / "fixture_delivery.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


def _sample_valid_input() -> Dict[str, object]:
    return {
        "prep_time_min": 15.0,
        "distance_km": 4.5,
        "traffic_level": "Medium",
        "weather": "Clear",
        "nearby_order_load": 5,
        "order_hour": 19,
    }


@pytest.fixture()
def trained_artifacts(tmp_path: Path):
    """Train temporary models inside tmp_path for isolated unit tests."""
    csv_path = _create_temp_fixture_csv(tmp_path)
    models_dir = tmp_path / "models"
    results_dir = tmp_path / "results"
    figures_dir = tmp_path / "figures"

    summary = train_and_compare_models(
        csv_path=csv_path,
        models_dir=models_dir,
        results_dir=results_dir,
        figures_dir=figures_dir,
        test_size=0.25,
        random_state=42,
    )
    return {
        "csv_path": csv_path,
        "models_dir": models_dir,
        "model_path": models_dir / BEST_MODEL_FILENAME,
        "metadata_path": models_dir / METADATA_FILENAME,
        "results_dir": results_dir,
        "figures_dir": figures_dir,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# 1. Dataset Loading Tests
# ---------------------------------------------------------------------------
def test_load_dataset_missing_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "does_not_exist.csv")


def test_load_dataset_empty_file_raises(tmp_path: Path):
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_dataset(empty_csv)


def test_load_dataset_valid_csv_strips_headers(tmp_path: Path):
    csv_path = tmp_path / "spaced.csv"
    csv_path.write_text(" prep_time_min , delivery_time_min \n10,25\n12,30\n", encoding="utf-8")
    df = load_dataset(csv_path)
    assert list(df.columns) == ["prep_time_min", "delivery_time_min"]
    assert len(df) == 2


def test_resolve_target_column_missing_raises():
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    with pytest.raises(ValueError, match="delivery_time_min"):
        resolve_target_column(df, TARGET_COLUMN)


# ---------------------------------------------------------------------------
# 2. Preprocessing & Leakage Prevention Tests
# ---------------------------------------------------------------------------
def test_cleaning_excludes_id_and_leakage_columns(tmp_path: Path):
    csv_path = _create_temp_fixture_csv(tmp_path)
    raw = load_dataset(csv_path)
    report = inspect_dataset(raw, target_col=TARGET_COLUMN)

    assert "order_id" in report["suspicious_columns"]["id_columns"]
    assert "actual_arrival_delay" in report["suspicious_columns"]["leakage_columns"]
    assert report["duplicate_rows"] == 1
    assert report["total_missing_cells"] == 1

    cleaned, target_col, num_cols, cat_cols, _ = clean_and_correct_types(raw)
    assert target_col == TARGET_COLUMN
    assert "order_id" not in cleaned.columns
    assert "actual_arrival_delay" not in cleaned.columns
    assert len(cleaned) == len(raw) - 1  # duplicate removed
    assert "distance_km" in num_cols
    assert "traffic_level" in cat_cols


# ---------------------------------------------------------------------------
# 3. Model Loading & Missing Model Handling Tests
# ---------------------------------------------------------------------------
def test_missing_model_handling(tmp_path: Path):
    missing_model = tmp_path / "missing.joblib"
    missing_meta = tmp_path / "missing.json"

    assert is_model_available(missing_model, missing_meta) is False

    with pytest.raises(FileNotFoundError):
        load_model(missing_model)

    with pytest.raises(FileNotFoundError):
        load_metadata(missing_meta)

    with pytest.raises(FileNotFoundError):
        predict_delivery_time(
            _sample_valid_input(),
            model_path=missing_model,
            metadata_path=missing_meta,
        )


def test_corrupted_metadata_raises(tmp_path: Path):
    bad_meta = tmp_path / "bad.json"
    bad_meta.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="corrupted"):
        load_metadata(bad_meta)


def test_model_training_and_loading_roundtrip(trained_artifacts):
    model_path = trained_artifacts["model_path"]
    meta_path = trained_artifacts["metadata_path"]

    assert is_model_available(model_path, meta_path) is True
    assert (trained_artifacts["results_dir"] / "model_comparison.csv").is_file()
    assert (trained_artifacts["results_dir"] / "model_comparison.json").is_file()
    assert (trained_artifacts["figures_dir"] / "model_comparison_metrics.png").is_file()
    assert (trained_artifacts["figures_dir"] / "best_model_actual_vs_predicted.png").is_file()

    model, metadata = load_model_and_metadata(model_path, meta_path)
    assert model is not None
    assert metadata["target_column"] == TARGET_COLUMN
    assert len(metadata["metrics_table"]) == 4

    # Verify excluded leakage & ID columns are NOT in trained feature order
    feature_order = metadata["feature_schema"]["feature_order"]
    assert "order_id" not in feature_order
    assert "actual_arrival_delay" not in feature_order


# ---------------------------------------------------------------------------
# 4. Prediction Functionality Tests
# ---------------------------------------------------------------------------
def test_prediction_returns_valid_structure(trained_artifacts):
    result = predict_delivery_time(
        _sample_valid_input(),
        model_path=trained_artifacts["model_path"],
        metadata_path=trained_artifacts["metadata_path"],
    )

    assert isinstance(result["predicted_minutes"], float)
    assert result["predicted_minutes"] > 0
    assert isinstance(result["rounded_minutes"], int)
    assert result["target_column"] == TARGET_COLUMN
    assert result["disclaimer"] == DISCLAIMER_TEXT
    assert result["estimated_range"] is not None
    assert result["estimated_range"]["low"] <= result["predicted_minutes"] <= result["estimated_range"]["high"]


def test_prediction_handles_unseen_category_and_out_of_range_with_warning(trained_artifacts):
    payload = _sample_valid_input()
    payload["weather"] = "Tornado"
    payload["distance_km"] = 40.0  # above fixture max

    result = predict_delivery_time(
        payload,
        model_path=trained_artifacts["model_path"],
        metadata_path=trained_artifacts["metadata_path"],
    )
    assert result["predicted_minutes"] >= 0
    assert len(result["warnings"]) >= 2


def test_prediction_case_insensitive_category_matching(trained_artifacts):
    payload = _sample_valid_input()
    payload["traffic_level"] = "high"  # lowercase vs "High"
    metadata = load_metadata(trained_artifacts["metadata_path"])
    df, warnings = validate_prediction_input(payload, metadata["feature_schema"])
    assert df.loc[0, "traffic_level"] == "High"
    assert warnings == []


# ---------------------------------------------------------------------------
# 5. Invalid Input Validation Tests
# ---------------------------------------------------------------------------
def test_invalid_input_non_dict_raises(trained_artifacts):
    metadata = load_metadata(trained_artifacts["metadata_path"])
    with pytest.raises(ValueError, match="dictionary"):
        validate_prediction_input(["not", "a", "dict"], metadata["feature_schema"])  # type: ignore[arg-type]


def test_invalid_input_missing_required_feature_raises(trained_artifacts):
    metadata = load_metadata(trained_artifacts["metadata_path"])
    payload = _sample_valid_input()
    del payload["distance_km"]
    with pytest.raises(ValueError, match="Missing required input"):
        validate_prediction_input(payload, metadata["feature_schema"])


def test_invalid_input_non_numeric_raises(trained_artifacts):
    metadata = load_metadata(trained_artifacts["metadata_path"])
    payload = _sample_valid_input()
    payload["prep_time_min"] = "twenty"
    with pytest.raises(ValueError, match="numeric"):
        validate_prediction_input(payload, metadata["feature_schema"])


@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf, True])
def test_invalid_input_nan_inf_bool_raises(trained_artifacts, bad_value):
    metadata = load_metadata(trained_artifacts["metadata_path"])
    payload = _sample_valid_input()
    payload["distance_km"] = bad_value
    with pytest.raises(ValueError):
        validate_prediction_input(payload, metadata["feature_schema"])


def test_invalid_input_negative_distance_raises(trained_artifacts):
    metadata = load_metadata(trained_artifacts["metadata_path"])
    payload = _sample_valid_input()
    payload["distance_km"] = -3.0
    with pytest.raises(ValueError, match="negative"):
        validate_prediction_input(payload, metadata["feature_schema"])


@pytest.mark.parametrize("bad_hour", [-1, 24, 99])
def test_invalid_input_order_hour_out_of_bounds_raises(trained_artifacts, bad_hour):
    metadata = load_metadata(trained_artifacts["metadata_path"])
    payload = _sample_valid_input()
    payload["order_hour"] = bad_hour
    with pytest.raises(ValueError, match="between 0 and 23"):
        validate_prediction_input(payload, metadata["feature_schema"])


def test_invalid_input_empty_category_raises(trained_artifacts):
    metadata = load_metadata(trained_artifacts["metadata_path"])
    payload = _sample_valid_input()
    payload["weather"] = "   "
    with pytest.raises(ValueError, match="empty"):
        validate_prediction_input(payload, metadata["feature_schema"])
