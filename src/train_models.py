"""
Machine Learning Model Training Pipeline
========================================

Trains and compares four regression algorithms using identical train/test splits:
1. Linear Regression
2. K-Nearest Neighbors Regressor
3. Decision Tree Regressor
4. Random Forest Regressor

Key engineering practices:
- Reproducible `random_state` everywhere.
- Scikit-learn Pipelines wrap preprocessing + estimator so imputers, scalers,
  and one-hot encoders are fitted ONLY on the training split (zero data leakage).
- Saves all trained models and the winning `best_model.joblib` using Joblib.
- Saves exact feature schema & real metrics to `models/model_metadata.json`.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.data_preprocessing import (
    DEFAULT_DATASET_FILENAME,
    DEFAULT_DATASET_PATH,
    FIGURES_DIR,
    MODEL_RESULTS_DIR,
    MODELS_DIR,
    TARGET_COLUMN,
    build_preprocessor,
    dataset_exists,
    format_inspection_report,
    prepare_data_for_modeling,
)
from src.evaluate_models import evaluate_models, save_evaluation_artifacts

logger = logging.getLogger(__name__)

DEFAULT_RANDOM_STATE = 42
DEFAULT_TEST_SIZE = 0.2
BEST_MODEL_FILENAME = "best_model.joblib"
METADATA_FILENAME = "model_metadata.json"


def _slugify(name: str) -> str:
    """Convert a display model name into a safe filename slug."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def build_candidate_models(
    n_train_samples: int,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> Dict[str, tuple[Any, bool]]:
    """
    Define the four candidate regression models.

    Returns dict mapping display_name -> (estimator, scale_numeric).
    Linear Regression and KNN benefit strongly from StandardScaler;
    tree-based models do not require scaling (though they still get imputation
    and one-hot encoding).
    """
    # Safely cap KNN neighbors for very small datasets (e.g., unit tests)
    n_neighbors = min(5, max(1, n_train_samples - 1))

    return {
        "Linear Regression": (LinearRegression(), True),
        "K-Nearest Neighbors Regressor": (
            KNeighborsRegressor(n_neighbors=n_neighbors, weights="distance"),
            True,
        ),
        "Decision Tree Regressor": (
            DecisionTreeRegressor(
                max_depth=10,
                min_samples_leaf=max(1, min(4, n_train_samples // 10)),
                random_state=random_state,
            ),
            False,
        ),
        "Random Forest Regressor": (
            RandomForestRegressor(
                n_estimators=200,
                min_samples_leaf=max(1, min(2, n_train_samples // 20)),
                random_state=random_state,
                n_jobs=-1,
            ),
            False,
        ),
    }


def train_and_compare_models(
    csv_path: Optional[Path | str] = None,
    target_col: str = TARGET_COLUMN,
    models_dir: Optional[Path | str] = None,
    results_dir: Optional[Path | str] = None,
    figures_dir: Optional[Path | str] = None,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> Dict[str, Any]:
    """
    Execute the full training, evaluation, and artifact-saving pipeline.

    Raises
    ------
    FileNotFoundError
        If the actual CSV dataset has not been placed in `data/raw/` yet.
    """
    out_models_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
    out_results_dir = Path(results_dir) if results_dir is not None else MODEL_RESULTS_DIR
    out_figures_dir = Path(figures_dir) if figures_dir is not None else FIGURES_DIR

    out_models_dir.mkdir(parents=True, exist_ok=True)
    out_results_dir.mkdir(parents=True, exist_ok=True)
    out_figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load, inspect, clean, and split data (split BEFORE fitting preprocessors)
    data = prepare_data_for_modeling(
        csv_path=csv_path,
        target_col=target_col,
        test_size=test_size,
        random_state=random_state,
    )

    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train"]
    y_test = data["y_test"]
    num_cols = data["numerical_columns"]
    cat_cols = data["categorical_columns"]

    # 2. Build and fit each model pipeline strictly on the training set
    candidates = build_candidate_models(len(X_train), random_state=random_state)
    trained_pipelines: Dict[str, Pipeline] = {}
    saved_model_files: Dict[str, str] = {}

    for model_name, (estimator, scale_numeric) in candidates.items():
        preprocessor = build_preprocessor(
            numerical_cols=num_cols,
            categorical_cols=cat_cols,
            scale_numeric=scale_numeric,
        )
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )

        logger.info("Training %s ...", model_name)
        pipeline.fit(X_train, y_train)
        trained_pipelines[model_name] = pipeline

        filename = f"{_slugify(model_name)}.joblib"
        model_path = out_models_dir / filename
        joblib.dump(pipeline, model_path)
        saved_model_files[model_name] = filename
        logger.info("Saved %s to %s", model_name, model_path)

    # 3. Fairly evaluate all models on the exact same held-out test split
    results_df, test_predictions, best_model_name = evaluate_models(
        trained_pipelines=trained_pipelines,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
    )

    best_pipeline = trained_pipelines[best_model_name]
    best_model_path = out_models_dir / BEST_MODEL_FILENAME
    joblib.dump(best_pipeline, best_model_path)
    logger.info("Saved best model (%s) to %s", best_model_name, best_model_path)

    # 4. Save evaluation tables (CSV + JSON) and charts
    eval_artifacts = save_evaluation_artifacts(
        results_df=results_df,
        best_model_name=best_model_name,
        y_test=y_test,
        test_predictions=test_predictions,
        best_pipeline=best_pipeline,
        results_dir=out_results_dir,
        figures_dir=out_figures_dir,
    )

    # 5. Save complete metadata alongside trained models for Streamlit & inference
    best_row = results_df.loc[results_df["Model"] == best_model_name].iloc[0]
    dataset_path_used = Path(csv_path) if csv_path is not None else DEFAULT_DATASET_PATH

    metadata: Dict[str, Any] = {
        "project": "Food Delivery Time Estimation System",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_filename": dataset_path_used.name,
        "dataset_note": (
            "The starter internship dataset (06_food_delivery_time.csv) is synthetic "
            "and intended for educational/portfolio demonstration."
        ),
        "raw_shape": {
            "rows": data["inspection"]["n_rows"],
            "cols": data["inspection"]["n_cols"],
        },
        "cleaned_shape": {
            "rows": int(len(data["cleaned_df"])),
            "cols": int(data["cleaned_df"].shape[1]),
        },
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "test_size": test_size,
        "random_state": random_state,
        "target_column": data["target_column"],
        "best_model_name": best_model_name,
        "best_model_file": BEST_MODEL_FILENAME,
        "best_model_metrics": {
            "MAE": float(best_row["Test_MAE"]),
            "RMSE": float(best_row["Test_RMSE"]),
            "R2": float(best_row["Test_R2"]),
        },
        "saved_models": saved_model_files,
        "feature_schema": data["feature_schema"],
        "cleaning_log": data["cleaning_log"],
        "missing_values_summary": data["inspection"]["missing_values"],
        "duplicate_rows_detected": data["inspection"]["duplicate_rows"],
        "flagged_columns": data["inspection"]["suspicious_columns"],
        "outlier_inspection": data["inspection"]["outliers"],
        "metrics_table": results_df.to_dict(orient="records"),
    }

    metadata_path = out_models_dir / METADATA_FILENAME
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("Saved model metadata to %s", metadata_path)

    return {
        "inspection": data["inspection"],
        "cleaning_log": data["cleaning_log"],
        "results_df": results_df,
        "best_model_name": best_model_name,
        "best_model_path": str(best_model_path),
        "metadata_path": str(metadata_path),
        "metadata": metadata,
        "evaluation_artifacts": eval_artifacts,
    }


if __name__ == "__main__":
    print("=" * 70)
    print("FOOD DELIVERY TIME ESTIMATION — MODEL TRAINING PIPELINE")
    print("=" * 70)
    if not dataset_exists():
        print(
            f"\n[INFO] Dataset not found at: {DEFAULT_DATASET_PATH}\n"
            f"Please place '{DEFAULT_DATASET_FILENAME}' in 'data/raw/' and re-run:\n"
            "  python -m src.train_models\n"
            "\nNote: This project will NOT fabricate data or fake model results."
        )
    else:
        output = train_and_compare_models()
        print("\n" + format_inspection_report(output["inspection"]))
        print("\nCLEANING LOG:")
        for line in output["cleaning_log"]:
            print(f"  * {line}")
        print("\nMODEL COMPARISON (HELD-OUT TEST SET):")
        print(output["results_df"].to_string(index=False))
        print(f"\nWINNER: {output['best_model_name']}")
        print(f"Saved best model : {output['best_model_path']}")
        print(f"Saved metadata   : {output['metadata_path']}")
        print("Saved evaluation artifacts:")
        for k, v in output["evaluation_artifacts"].items():
            print(f"  - {k}: {v}")
