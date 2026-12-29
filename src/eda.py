"""
Exploratory Data Analysis (EDA) Visualization Module
====================================================

Generates clean, publication-ready charts using Matplotlib and Seaborn,
adapting dynamically to the ACTUAL column names found in `06_food_delivery_time.csv`.

All figures are saved to `reports/figures/`.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

# Use non-interactive backend so charts can be generated safely from CLI scripts
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data_preprocessing import (
    DEFAULT_DATASET_PATH,
    FIGURES_DIR,
    TARGET_COLUMN,
    clean_and_correct_types,
    dataset_exists,
    infer_feature_roles,
    load_dataset,
    make_friendly_label,
)

logger = logging.getLogger(__name__)

# Visual theme palette (modern slate-teal-coral scheme)
PRIMARY_COLOR = "#0F766E"
ACCENT_COLOR = "#F97316"
SECONDARY_COLOR = "#2563EB"
PALETTE = "teal"


def _apply_style() -> None:
    """Apply consistent, clean styling to all EDA plots."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
        }
    )


def _save_fig(fig: plt.Figure, output_path: Path) -> Path:
    """Save a Matplotlib figure cleanly and close it to free memory."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved EDA figure: %s", output_path)
    return output_path


def _target_axis_label(target_col: str) -> str:
    """Build a clean y/x axis label without duplicating '(min) (minutes)'."""
    label = make_friendly_label(target_col)
    if label.endswith("(min)"):
        return label[:-5].strip() + " (minutes)"
    if "(min" in label.lower():
        return label
    return f"{label} (minutes)"


def plot_target_distribution(
    df: pd.DataFrame, target_col: str, output_dir: Path
) -> Path:
    """Plot histogram + KDE and boxplot for the delivery time target."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    series = df[target_col].dropna()
    mean_val = series.mean()
    median_val = series.median()

    sns.histplot(series, kde=True, bins=30, color=PRIMARY_COLOR, ax=axes[0], edgecolor="white")
    axes[0].axvline(mean_val, color=ACCENT_COLOR, linestyle="--", linewidth=2, label=f"Mean: {mean_val:.1f} min")
    axes[0].axvline(median_val, color=SECONDARY_COLOR, linestyle=":", linewidth=2, label=f"Median: {median_val:.1f} min")
    axes[0].set_title(f"Distribution of {make_friendly_label(target_col)}")
    axes[0].set_xlabel(_target_axis_label(target_col))
    axes[0].set_ylabel("Order Count")
    axes[0].legend()

    sns.boxplot(x=series, color="#5EEAD4", ax=axes[1], flierprops={"markerfacecolor": ACCENT_COLOR, "alpha": 0.6})
    axes[1].set_title(f"Spread & Outliers of {make_friendly_label(target_col)}")
    axes[1].set_xlabel(_target_axis_label(target_col))

    return _save_fig(fig, output_dir / "01_delivery_time_distribution.png")


def _plot_numeric_vs_target(
    df: pd.DataFrame,
    x_col: str,
    target_col: str,
    title: str,
    filename: str,
    output_dir: Path,
    color: str = PRIMARY_COLOR,
) -> Path:
    """Create a scatter plot with trend line for a numeric feature vs target."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(8.5, 5.2))

    plot_df = df[[x_col, target_col]].dropna()
    # Downsample visually only if huge (> 3,000 points) to keep plots legible
    sample_df = plot_df.sample(n=min(len(plot_df), 3000), random_state=42)

    sns.scatterplot(
        data=sample_df,
        x=x_col,
        y=target_col,
        alpha=0.45,
        s=35,
        color=color,
        edgecolor="none",
        ax=ax,
    )
    if sample_df[x_col].nunique() > 1:
        sns.regplot(
            data=plot_df,
            x=x_col,
            y=target_col,
            scatter=False,
            color=ACCENT_COLOR,
            line_kws={"linewidth": 2.2, "label": "Linear Trend"},
            ax=ax,
        )
        corr = plot_df[x_col].corr(plot_df[target_col])
        from matplotlib.lines import Line2D
        legend_handle = Line2D([0], [0], color=ACCENT_COLOR, linewidth=2.2, label="Linear Trend")
        ax.legend(handles=[legend_handle], title=f"Pearson r = {corr:.3f}", loc="upper left")

    ax.set_title(title)
    ax.set_xlabel(make_friendly_label(x_col))
    ax.set_ylabel(_target_axis_label(target_col))

    return _save_fig(fig, output_dir / filename)


def _plot_feature_vs_target_grouped(
    df: pd.DataFrame,
    feature_col: str,
    target_col: str,
    title: str,
    filename: str,
    output_dir: Path,
) -> Path:
    """
    Plot a categorical or low-cardinality feature against delivery time
    using a boxplot ordered by median delivery time (or natural numeric order).
    """
    _apply_style()
    plot_df = df[[feature_col, target_col]].dropna().copy()

    if pd.api.types.is_numeric_dtype(plot_df[feature_col]):
        order = sorted(plot_df[feature_col].unique().tolist())
    else:
        order = (
            plot_df.groupby(feature_col)[target_col]
            .median()
            .sort_values()
            .index.tolist()
        )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.boxplot(
        data=plot_df,
        x=feature_col,
        y=target_col,
        order=order,
        palette="YlGnBu",
        hue=feature_col,
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title(f"{title} (Distribution)")
    axes[0].set_xlabel(make_friendly_label(feature_col))
    axes[0].set_ylabel(_target_axis_label(target_col))
    axes[0].tick_params(axis="x", rotation=25)

    means = plot_df.groupby(feature_col)[target_col].mean().reindex(order)
    sns.barplot(
        x=means.index.astype(str),
        y=means.values,
        palette="YlGnBu",
        hue=means.index.astype(str),
        legend=False,
        ax=axes[1],
    )
    for idx, val in enumerate(means.values):
        axes[1].text(idx, val + (means.max() * 0.015), f"{val:.1f}", ha="center", va="bottom", fontsize=9)
    axes[1].set_title(f"{title} (Average Minutes)")
    axes[1].set_xlabel(make_friendly_label(feature_col))
    axes[1].set_ylabel("Mean Delivery Time (min)")
    axes[1].tick_params(axis="x", rotation=25)

    return _save_fig(fig, output_dir / filename)


def plot_correlation_heatmap(
    df: pd.DataFrame, target_col: str, output_dir: Path
) -> Optional[Path]:
    """Plot Pearson correlation heatmap across all numerical columns including target."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) < 2:
        logger.warning("Skipping correlation heatmap: fewer than 2 numerical columns.")
        return None

    _apply_style()
    corr_matrix = df[numeric_cols].corr(numeric_only=True)

    size = max(7, min(14, len(numeric_cols) * 1.15))
    fig, ax = plt.subplots(figsize=(size, size * 0.8))

    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Correlation Heatmap (Numerical Features & Target)")
    ax.tick_params(axis="x", rotation=30)
    ax.tick_params(axis="y", rotation=0)

    return _save_fig(fig, output_dir / "06_correlation_heatmap.png")


def plot_feature_distributions(
    df: pd.DataFrame,
    numerical_cols: List[str],
    categorical_cols: List[str],
    output_dir: Path,
) -> List[Path]:
    """Create overview grid charts showing distributions of numerical & categorical features."""
    saved: List[Path] = []
    _apply_style()

    # Numerical feature distributions grid
    if numerical_cols:
        n = len(numerical_cols)
        cols = min(3, n)
        rows = math.ceil(n / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.8 * rows))
        axes_flat = np.atleast_1d(axes).flatten()

        for i, col in enumerate(numerical_cols):
            sns.histplot(df[col].dropna(), kde=True, bins=25, color=SECONDARY_COLOR, edgecolor="white", ax=axes_flat[i])
            axes_flat[i].set_title(make_friendly_label(col))
            axes_flat[i].set_xlabel(col)
            axes_flat[i].set_ylabel("Count")

        for j in range(len(numerical_cols), len(axes_flat)):
            axes_flat[j].set_visible(False)

        fig.suptitle("Numerical Feature Distributions", fontsize=15, fontweight="bold", y=1.01)
        saved.append(_save_fig(fig, output_dir / "07_numerical_feature_distributions.png"))

    # Categorical feature distributions grid
    if categorical_cols:
        n = len(categorical_cols)
        cols = min(3, n)
        rows = math.ceil(n / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.0 * rows))
        axes_flat = np.atleast_1d(axes).flatten()

        for i, col in enumerate(categorical_cols):
            order = df[col].dropna().astype(str).value_counts().head(12).index.tolist()
            sns.countplot(
                x=df[col].dropna().astype(str),
                order=order,
                palette="viridis",
                hue=df[col].dropna().astype(str),
                legend=False,
                ax=axes_flat[i],
            )
            axes_flat[i].set_title(make_friendly_label(col))
            axes_flat[i].set_xlabel(col)
            axes_flat[i].set_ylabel("Count")
            axes_flat[i].tick_params(axis="x", rotation=25)

        for j in range(len(categorical_cols), len(axes_flat)):
            axes_flat[j].set_visible(False)

        fig.suptitle("Categorical Feature Distributions", fontsize=15, fontweight="bold", y=1.01)
        saved.append(_save_fig(fig, output_dir / "08_categorical_feature_distributions.png"))

    return saved


def generate_eda_charts(
    csv_path: Optional[Path | str] = None,
    output_dir: Optional[Path | str] = None,
    target_col: str = TARGET_COLUMN,
) -> Dict[str, str]:
    """
    Run the complete EDA visualization suite on the actual CSV dataset.

    Returns a dictionary mapping chart_key -> saved PNG file path.
    """
    out_dir = Path(output_dir) if output_dir is not None else FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_dataset(csv_path)
    cleaned_df, resolved_target, numerical_cols, categorical_cols, _ = clean_and_correct_types(
        raw_df, target_col=target_col
    )

    roles = infer_feature_roles([c for c in cleaned_df.columns if c != resolved_target])
    saved_charts: Dict[str, str] = {}

    # 1. Target distribution
    path = plot_target_distribution(cleaned_df, resolved_target, out_dir)
    saved_charts["delivery_time_distribution"] = str(path)

    # 2. Distance vs delivery time
    dist_col = roles.get("distance")
    if dist_col and dist_col in numerical_cols:
        path = _plot_numeric_vs_target(
            cleaned_df,
            dist_col,
            resolved_target,
            f"{make_friendly_label(dist_col)} vs Delivery Time",
            "02_distance_vs_delivery_time.png",
            out_dir,
            color=PRIMARY_COLOR,
        )
        saved_charts["distance_vs_delivery_time"] = str(path)

    # 3. Preparation time vs delivery time
    prep_col = roles.get("prep_time")
    if prep_col and prep_col in numerical_cols:
        path = _plot_numeric_vs_target(
            cleaned_df,
            prep_col,
            resolved_target,
            f"{make_friendly_label(prep_col)} vs Delivery Time",
            "03_prep_time_vs_delivery_time.png",
            out_dir,
            color=SECONDARY_COLOR,
        )
        saved_charts["prep_time_vs_delivery_time"] = str(path)

    # 4. Traffic vs delivery time
    traffic_col = roles.get("traffic")
    if traffic_col and traffic_col in cleaned_df.columns:
        path = _plot_feature_vs_target_grouped(
            cleaned_df,
            traffic_col,
            resolved_target,
            f"{make_friendly_label(traffic_col)} vs Delivery Time",
            "04_traffic_vs_delivery_time.png",
            out_dir,
        )
        saved_charts["traffic_vs_delivery_time"] = str(path)

    # 5. Weather vs delivery time
    weather_col = roles.get("weather")
    if weather_col and weather_col in cleaned_df.columns:
        path = _plot_feature_vs_target_grouped(
            cleaned_df,
            weather_col,
            resolved_target,
            f"{make_friendly_label(weather_col)} vs Delivery Time",
            "05_weather_vs_delivery_time.png",
            out_dir,
        )
        saved_charts["weather_vs_delivery_time"] = str(path)

    # Optional bonus: Order load & order hour if present
    load_col = roles.get("order_load")
    if load_col and load_col in numerical_cols:
        path = _plot_numeric_vs_target(
            cleaned_df,
            load_col,
            resolved_target,
            f"{make_friendly_label(load_col)} vs Delivery Time",
            "09_order_load_vs_delivery_time.png",
            out_dir,
            color="#7C3AED",
        )
        saved_charts["order_load_vs_delivery_time"] = str(path)

    hour_col = roles.get("order_hour")
    if hour_col and hour_col in cleaned_df.columns and cleaned_df[hour_col].nunique() <= 24:
        path = _plot_feature_vs_target_grouped(
            cleaned_df,
            hour_col,
            resolved_target,
            f"{make_friendly_label(hour_col)} vs Delivery Time",
            "10_order_hour_vs_delivery_time.png",
            out_dir,
        )
        saved_charts["order_hour_vs_delivery_time"] = str(path)

    # 6. Correlation heatmap
    corr_path = plot_correlation_heatmap(cleaned_df, resolved_target, out_dir)
    if corr_path:
        saved_charts["correlation_heatmap"] = str(corr_path)

    # 7 & 8. Feature distributions
    dist_paths = plot_feature_distributions(
        cleaned_df, numerical_cols, categorical_cols, out_dir
    )
    for p in dist_paths:
        saved_charts[p.stem] = str(p)

    logger.info("Generated %d EDA figure(s) in %s", len(saved_charts), out_dir)
    return saved_charts


if __name__ == "__main__":
    if not dataset_exists():
        print(
            f"[INFO] Dataset not found at '{DEFAULT_DATASET_PATH}'.\n"
            "Place '06_food_delivery_time.csv' in data/raw/ and re-run:\n"
            "  python -m src.eda"
        )
    else:
        charts = generate_eda_charts()
        print(f"Generated {len(charts)} EDA charts:")
        for key, path in charts.items():
            print(f"  - {key}: {path}")
