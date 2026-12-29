"""
Prediction & Inference Module
=============================

Loads a trained scikit-learn Pipeline (with its exact training preprocessing)
and metadata JSON, validates user inputs, and predicts estimated food delivery
duration in minutes.

Used by both the Streamlit web application and automated unit tests.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib

from src.data_preprocessing import MODELS_DIR, validate_prediction_input
from src.train_models import BEST_MODEL_FILENAME, METADATA_FILENAME

logger = logging.getLogger(__name__)

DISCLAIMER_TEXT = (
    "Estimated delivery times are Machine Learning predictions based on historical "
    "data patterns, not guaranteed arrival times. Actual delivery duration may vary "
    "due to unexpected road incidents, restaurant delays, weather shifts, or rider availability."
)


def get_default_model_path(models_dir: Optional[Path | str] = None) -> Path:
    """Return the default path to the best saved Joblib model pipeline."""
    base = Path(models_dir) if models_dir is not None else MODELS_DIR
    return base / BEST_MODEL_FILENAME


def get_default_metadata_path(models_dir: Optional[Path | str] = None) -> Path:
    """Return the default path to the saved model metadata JSON."""
    base = Path(models_dir) if models_dir is not None else MODELS_DIR
    return base / METADATA_FILENAME


def is_model_available(
    model_path: Optional[Path | str] = None,
    metadata_path: Optional[Path | str] = None,
) -> bool:
    """Return True if both a trained model file and its metadata JSON exist."""
    m_path = Path(model_path) if model_path is not None else get_default_model_path()
    meta_path = Path(metadata_path) if metadata_path is not None else get_default_metadata_path()
    return m_path.is_file() and meta_path.is_file()


def load_metadata(metadata_path: Optional[Path | str] = None) -> Dict[str, Any]:
    """Load the saved model metadata JSON file."""
    path = Path(metadata_path) if metadata_path is not None else get_default_metadata_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"Model metadata file not found at '{path}'. "
            "Train models first by running: python -m src.train_models"
        )
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Model metadata file '{path}' is corrupted or invalid JSON: {exc}") from exc


def load_model(model_path: Optional[Path | str] = None) -> Any:
    """Load a trained scikit-learn Pipeline from disk using Joblib."""
    path = Path(model_path) if model_path is not None else get_default_model_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"Trained model file not found at '{path}'. "
            "Place '06_food_delivery_time.csv' in 'data/raw/' and run: python -m src.train_models"
        )
    try:
        return joblib.load(path)
    except Exception as exc:
        raise RuntimeError(f"Failed to load model from '{path}': {exc}") from exc


def load_model_and_metadata(
    model_path: Optional[Path | str] = None,
    metadata_path: Optional[Path | str] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Convenience loader returning (trained_pipeline, metadata_dict)."""
    metadata = load_metadata(metadata_path)
    model = load_model(model_path)
    return model, metadata


def list_available_models(models_dir: Optional[Path | str] = None) -> Dict[str, Path]:
    """
    Return a mapping of display model names -> saved `.joblib` paths using metadata.
    Falls back to scanning the directory for `.joblib` files if metadata is absent.
    """
    base = Path(models_dir) if models_dir is not None else MODELS_DIR
    available: Dict[str, Path] = {}

    meta_path = base / METADATA_FILENAME
    if meta_path.is_file():
        metadata = load_metadata(meta_path)
        best_name = metadata.get("best_model_name", "Best Model")
        best_file = base / metadata.get("best_model_file", BEST_MODEL_FILENAME)
        if best_file.is_file():
            available[f"{best_name} (Best)"] = best_file
        for model_name, filename in metadata.get("saved_models", {}).items():
            candidate = base / filename
            if candidate.is_file() and model_name != best_name:
                available[model_name] = candidate
        return available

    if base.is_dir():
        for file in sorted(base.glob("*.joblib")):
            available[file.stem.replace("_", " ").title()] = file
    return available


def predict_delivery_time(
    input_data: Dict[str, Any],
    model: Optional[Any] = None,
    metadata: Optional[Dict[str, Any]] = None,
    model_path: Optional[Path | str] = None,
    metadata_path: Optional[Path | str] = None,
    selected_model_name: Optional[str] = None,
    allow_out_of_range: bool = True,
) -> Dict[str, Any]:
    """
    Predict estimated food delivery duration in minutes for a single order.

    Steps:
    1. Load model and metadata from disk (unless already provided).
    2. Validate and align input dictionary against the exact training feature schema.
    3. Run inference using the full scikit-learn Pipeline (preprocessing + estimator).
    4. Compute an approximate uncertainty band using the selected/best model's test MAE.
    """
    if metadata is None:
        metadata = load_metadata(metadata_path)
    if model is None:
        model = load_model(model_path)

    feature_schema = metadata.get("feature_schema")
    if not feature_schema:
        raise ValueError("Model metadata is missing 'feature_schema'. Please retrain the models.")

    input_df, warnings_list = validate_prediction_input(
        input_data=input_data,
        feature_schema=feature_schema,
        allow_out_of_range=allow_out_of_range,
    )

    raw_prediction = float(model.predict(input_df)[0])
    predicted_minutes = raw_prediction
    if predicted_minutes < 0:
        warnings_list.append(
            f"Raw model output was negative ({raw_prediction:.2f} min) due to extrapolation; "
            "clipped to 0.0 minutes."
        )
        predicted_minutes = 0.0

    # Determine the display model name and matching held-out Test MAE (if recorded)
    display_name = selected_model_name or metadata.get("best_model_name", "Trained Model")
    mae = None
    for row in metadata.get("metrics_table", []):
        if row.get("Model") == display_name:
            mae = float(row["Test_MAE"])
            break
    if mae is None and metadata.get("best_model_metrics"):
        mae = float(metadata["best_model_metrics"]["MAE"])

    estimated_range = None
    if mae is not None:
        estimated_range = {
            "low": round(max(0.0, predicted_minutes - mae), 1),
            "high": round(predicted_minutes + mae, 1),
            "margin_mae": round(mae, 2),
        }

    return {
        "predicted_minutes": round(predicted_minutes, 2),
        "rounded_minutes": int(round(predicted_minutes)),
        "model_name": display_name,
        "target_column": metadata.get("target_column", "delivery_time_min"),
        "estimated_range": estimated_range,
        "warnings": warnings_list,
        "disclaimer": DISCLAIMER_TEXT,
    }
