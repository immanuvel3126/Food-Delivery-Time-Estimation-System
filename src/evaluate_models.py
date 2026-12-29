"""
Model Evaluation & Comparison Module
====================================

Calculates honest held-out test metrics for regression models:
1. MAE  – Mean Absolute Error (average error in minutes; lower is better)
2. RMSE – Root Mean Squared Error (penalizes large errors; lower is better)
3. R²   – Coefficient of Determination (variance explained; higher is better)

Saves comparison tables inside `reports/model_results/` and evaluation plots
inside `reports/figures/`. No metrics are ever fabricated or manually altered.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data_preprocessing import FIGURES_DIR, MODEL_RESULTS_DIR

logger = logging.getLogger(__name__)

BEST_COLOR = "#0F766E"
OTHER_COLOR = "#64748B"
ACCENT_COLOR = "#F97316"


def compute_regression_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """Compute MAE, RMSE, and R² score from actual and predicted values."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    rmse = float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr)))
    r2 = float(r2_score(y_true_arr, y_pred_arr))

    return {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
    }


def evaluate_models(
    trained_pipelines: Dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray], str]:
    """
    Evaluate all trained model pipelines fairly on the exact same held-out test set.

    Returns
    -------
    results_df : pd.DataFrame
        Sorted comparison table (best model first, ordered by lowest Test RMSE).
    test_predictions : dict[str, np.ndarray]
        Actual held-out test predictions for each model.
    best_model_name : str
        Name of the winning model selected strictly by held-out test performance
        (lowest RMSE, tie-broken by lowest MAE then highest R²).
    """
    rows: List[Dict[str, Any]] = []
    test_predictions: Dict[str, np.ndarray] = {}

    for model_name, pipeline in trained_pipelines.items():
        y_pred_train = pipeline.predict(X_train)
        y_pred_test = pipeline.predict(X_test)
        test_predictions[model_name] = np.asarray(y_pred_test, dtype=float)

        train_metrics = compute_regression_metrics(y_train, y_pred_train)
        test_metrics = compute_regression_metrics(y_test, y_pred_test)

        rows.append(
            {
                "Model": model_name,
                "Test_MAE": test_metrics["MAE"],
                "Test_RMSE": test_metrics["RMSE"],
                "Test_R2": test_metrics["R2"],
                "Train_MAE": train_metrics["MAE"],
                "Train_RMSE": train_metrics["RMSE"],
                "Train_R2": train_metrics["R2"],
            }
        )

    results_df = pd.DataFrame(rows).sort_values(
        by=["Test_RMSE", "Test_MAE", "Test_R2"],
        ascending=[True, True, False],
    ).reset_index(drop=True)

    best_model_name = str(results_df.loc[0, "Model"])
    results_df["Is_Best"] = results_df["Model"] == best_model_name

    logger.info(
        "Evaluated %d models | Best model on test set: %s (MAE=%.3f, RMSE=%.3f, R2=%.3f)",
        len(results_df),
        best_model_name,
        results_df.loc[0, "Test_MAE"],
        results_df.loc[0, "Test_RMSE"],
        results_df.loc[0, "Test_R2"],
    )
    return results_df, test_predictions, best_model_name


def plot_model_comparison(
    results_df: pd.DataFrame,
    best_model_name: str,
    output_dir: Path = FIGURES_DIR,
) -> Path:
    """Create a 3-panel bar chart comparing MAE, RMSE, and R² across all models."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))

    colors = [BEST_COLOR if m == best_model_name else OTHER_COLOR for m in results_df["Model"]]
    metric_specs = [
        ("Test_MAE", "Test MAE (minutes) — Lower is Better", "{:.2f}"),
        ("Test_RMSE", "Test RMSE (minutes) — Lower is Better", "{:.2f}"),
        ("Test_R2", "Test R² Score — Higher is Better", "{:.3f}"),
    ]

    for ax, (col, title, fmt) in zip(axes, metric_specs):
        bars = ax.bar(results_df["Model"], results_df[col], color=colors, edgecolor="white", linewidth=0.8)
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.tick_params(axis="x", rotation=22)

        vals = results_df[col].values
        val_span = max(abs(vals.max() - vals.min()), abs(vals.max()) * 0.15, 0.05)
        for bar, val in zip(bars, vals):
            y_pos = val + val_span * 0.04 if val >= 0 else val - val_span * 0.08
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                y_pos,
                fmt.format(val),
                ha="center",
                va="bottom" if val >= 0 else "top",
                fontsize=9.5,
                fontweight="bold",
            )
        if col == "Test_R2":
            lower = min(0.0, float(vals.min()) - val_span * 0.25)
            upper = max(1.0, float(vals.max()) + val_span * 0.22)
            ax.set_ylim(lower, upper)
        else:
            ax.set_ylim(0, float(vals.max()) + val_span * 0.35)

    fig.suptitle(
        f"Model Performance Comparison (Best: {best_model_name})",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "model_comparison_metrics.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved model comparison chart: %s", out_path)
    return out_path


def plot_actual_vs_predicted(
    y_test: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    output_dir: Path = FIGURES_DIR,
) -> Path:
    """Plot Actual vs Predicted values and Residuals distribution for the best model."""
    sns.set_theme(style="whitegrid", context="notebook")
    y_true_arr = np.asarray(y_test, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    residuals = y_true_arr - y_pred_arr

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # Left: Actual vs Predicted
    axes[0].scatter(y_true_arr, y_pred_arr, alpha=0.5, s=36, color=BEST_COLOR, edgecolor="none")
    min_val = min(float(y_true_arr.min()), float(y_pred_arr.min()))
    max_val = max(float(y_true_arr.max()), float(y_pred_arr.max()))
    axes[0].plot([min_val, max_val], [min_val, max_val], color=ACCENT_COLOR, linestyle="--", linewidth=2, label="Perfect Prediction (y = x)")
    axes[0].set_title(f"Actual vs Predicted — {model_name}", fontweight="bold")
    axes[0].set_xlabel("Actual Delivery Time (min)")
    axes[0].set_ylabel("Predicted Delivery Time (min)")
    axes[0].legend()

    # Right: Residual Error Distribution
    sns.histplot(residuals, kde=True, bins=25, color="#2563EB", edgecolor="white", ax=axes[1])
    axes[1].axvline(0, color=ACCENT_COLOR, linestyle="--", linewidth=2, label="Zero Error")
    axes[1].set_title(f"Prediction Error Distribution (Residuals) — {model_name}", fontweight="bold")
    axes[1].set_xlabel("Actual − Predicted (minutes)")
    axes[1].set_ylabel("Count")
    axes[1].legend()

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "best_model_actual_vs_predicted.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved actual vs predicted chart: %s", out_path)
    return out_path


def plot_feature_importance(
    pipeline: Any,
    model_name: str,
    output_dir: Path = FIGURES_DIR,
    top_n: int = 15,
) -> Optional[Path]:
    """
    Plot feature importances (for tree models) or absolute standardized
    coefficients (for Linear Regression) from the fitted best pipeline.
    """
    try:
        preprocessor = pipeline.named_steps["preprocessor"]
        model = pipeline.named_steps["model"]
        feature_names = preprocessor.get_feature_names_out()
    except Exception:
        return None

    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float)
        metric_label = "Feature Importance"
    elif hasattr(model, "coef_"):
        importances = np.abs(np.asarray(model.coef_, dtype=float).ravel())
        metric_label = "Absolute Coefficient Magnitude"
    else:
        return None

    if len(feature_names) != len(importances) or len(importances) == 0:
        return None

    # Clean scikit-learn transformer prefixes (e.g., "num__", "cat__")
    clean_names = [
        str(name).replace("num__", "").replace("cat__", "").replace("_", " ")
        for name in feature_names
    ]
    imp_df = (
        pd.DataFrame({"Feature": clean_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(top_n)
        .sort_values("Importance", ascending=True)
    )

    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(9.5, max(4.5, len(imp_df) * 0.38)))
    ax.barh(imp_df["Feature"], imp_df["Importance"], color=BEST_COLOR, edgecolor="white")
    ax.set_title(f"Top {len(imp_df)} Feature Drivers — {model_name}", fontweight="bold")
    ax.set_xlabel(metric_label)
    ax.set_ylabel("")

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "best_model_feature_importance.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved feature importance chart: %s", out_path)
    return out_path


def save_evaluation_artifacts(
    results_df: pd.DataFrame,
    best_model_name: str,
    y_test: pd.Series | np.ndarray,
    test_predictions: Dict[str, np.ndarray],
    best_pipeline: Any,
    results_dir: Path = MODEL_RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> Dict[str, str]:
    """Save comparison tables (CSV + JSON) and evaluation figures to disk."""
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    csv_path = results_dir / "model_comparison.csv"
    json_path = results_dir / "model_comparison.json"

    results_df.to_csv(csv_path, index=False)

    payload = {
        "best_model": best_model_name,
        "selection_criterion": "Lowest held-out Test RMSE (tie-broken by lowest Test MAE, then highest Test R2)",
        "metrics_note": "All metrics are computed strictly on the held-out test split with no manual alteration.",
        "models": results_df.to_dict(orient="records"),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    artifacts: Dict[str, str] = {
        "comparison_csv": str(csv_path),
        "comparison_json": str(json_path),
        "comparison_chart": str(plot_model_comparison(results_df, best_model_name, figures_dir)),
        "actual_vs_predicted_chart": str(
            plot_actual_vs_predicted(y_test, test_predictions[best_model_name], best_model_name, figures_dir)
        ),
    }

    fi_path = plot_feature_importance(best_pipeline, best_model_name, figures_dir)
    if fi_path is not None:
        artifacts["feature_importance_chart"] = str(fi_path)

    return artifacts


def load_saved_evaluation_results(
    results_dir: Path = MODEL_RESULTS_DIR,
) -> Optional[pd.DataFrame]:
    """Load saved model comparison CSV if available, else return None."""
    csv_path = Path(results_dir) / "model_comparison.csv"
    if not csv_path.is_file():
        return None
    return pd.read_csv(csv_path)


if __name__ == "__main__":
    df = load_saved_evaluation_results()
    if df is None:
        print(
            "[INFO] No saved model evaluation results found yet.\n"
            "Place '06_food_delivery_time.csv' in data/raw/ and run:\n"
            "  python -m src.train_models"
        )
    else:
        print("\nSAVED MODEL COMPARISON RESULTS:")
        print(df.to_string(index=False))
