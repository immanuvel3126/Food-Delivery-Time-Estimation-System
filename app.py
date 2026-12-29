"""
Food Delivery Time Estimation System — Streamlit Web Application
================================================================

A modern, beginner-friendly Machine Learning dashboard built for predicting
food delivery duration in minutes using pre-delivery order information.

Pages:
1. Home Dashboard
2. Delivery Time Prediction
3. Model Performance
4. Data Analysis
5. About Project

Run with:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from src.data_preprocessing import (
    DEFAULT_DATASET_FILENAME,
    DEFAULT_DATASET_PATH,
    DATA_RAW_DIR,
    FIGURES_DIR,
    MODEL_RESULTS_DIR,
    TARGET_COLUMN,
    dataset_exists,
    inspect_dataset,
    load_dataset,
)
from src.eda import generate_eda_charts
from src.evaluate_models import load_saved_evaluation_results
from src.prediction import (
    DISCLAIMER_TEXT,
    is_model_available,
    list_available_models,
    load_metadata,
    load_model,
    predict_delivery_time,
)
from src.train_models import train_and_compare_models

# ---------------------------------------------------------------------------
# Page Configuration & Custom Theme CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Food Delivery Time Estimation System",
    page_icon="🛵",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* Global spacing & typography */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1200px;
    }

    /* Hero banner */
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #0F766E 65%, #14B8A6 100%);
        padding: 2rem 2.2rem;
        border-radius: 16px;
        color: #FFFFFF;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 25px rgba(15, 23, 42, 0.12);
    }
    .hero-banner h1 {
        color: #FFFFFF;
        font-size: 2.05rem;
        font-weight: 800;
        margin: 0 0 0.4rem 0;
        letter-spacing: -0.02em;
    }
    .hero-banner p {
        color: #E2E8F0;
        font-size: 1.02rem;
        margin: 0;
        line-height: 1.5;
    }

    /* Metric / KPI cards */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #0F766E;
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.75rem;
        height: 100%;
    }
    .kpi-card.accent {
        border-top-color: #F97316;
    }
    .kpi-card.blue {
        border-top-color: #2563EB;
    }
    .kpi-label {
        color: #64748B;
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        color: #0F172A;
        font-size: 1.55rem;
        font-weight: 800;
        line-height: 1.2;
    }
    .kpi-sub {
        color: #64748B;
        font-size: 0.82rem;
        margin-top: 0.3rem;
    }

    /* Prediction result card */
    .prediction-card {
        background: linear-gradient(135deg, #F0FDFA 0%, #FFFFFF 100%);
        border: 2px solid #0F766E;
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        box-shadow: 0 8px 24px rgba(15, 118, 110, 0.10);
        margin: 1rem 0;
    }
    .prediction-label {
        color: #0F766E;
        font-size: 0.9rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }
    .prediction-number {
        color: #0F172A;
        font-size: 3.4rem;
        font-weight: 900;
        line-height: 1.1;
        margin: 0.35rem 0;
    }
    .prediction-range {
        color: #475569;
        font-size: 1rem;
        font-weight: 600;
    }

    /* Soft section card */
    .info-box {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.15rem 1.35rem;
        margin-bottom: 1rem;
    }
    .disclaimer-box {
        background: #FFF7ED;
        border-left: 4px solid #F97316;
        border-radius: 8px;
        padding: 0.85rem 1.1rem;
        color: #7C2D12;
        font-size: 0.88rem;
        margin-top: 1rem;
    }
    /* Status badges (preserved high-contrast styling) */
    .status-pill-ok {
        display: inline-block;
        background: #DCFCE7;
        color: #166534;
        border: 1px solid #86EFAC;
        padding: 0.28rem 0.72rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
        opacity: 1;
    }
    .status-pill-warn {
        display: inline-block;
        background: #FEF3C7;
        color: #92400E;
        border: 1px solid #FCD34D;
        padding: 0.28rem 0.72rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
        opacity: 1;
    }

    /* Sidebar readability & crisp light styling */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        color: #222222;
        border-right: 1px solid #E2E8F0;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #111111;
        font-weight: 800;
        opacity: 1;
    }
    section[data-testid="stSidebar"] h4,
    section[data-testid="stSidebar"] h5,
    section[data-testid="stSidebar"] h6 {
        color: #222222;
        font-weight: 700;
        opacity: 1;
    }
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
    section[data-testid="stSidebar"] small {
        color: #222222;
        opacity: 1;
    }
    section[data-testid="stSidebar"] hr {
        border-color: #E2E8F0;
        opacity: 1;
    }
    /* Radio navigation items: dark text & clear selected highlight */
    section[data-testid="stSidebar"] div[role="radiogroup"] {
        gap: 0.25rem;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label,
    section[data-testid="stSidebar"] [data-testid="stRadioOption"] {
        background-color: transparent;
        border: 1px solid transparent;
        border-radius: 8px;
        padding: 0.45rem 0.65rem;
        width: 100%;
        opacity: 1;
        transition: background-color 0.15s ease, border-color 0.15s ease;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover,
    section[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover {
        background-color: #F1F5F9;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label p,
    section[data-testid="stSidebar"] [data-testid="stRadioOption"] p,
    section[data-testid="stSidebar"] [data-testid="stRadioOption"] span {
        color: #222222;
        font-weight: 500;
        opacity: 1;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked),
    section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {
        background-color: #E6F7F5;
        border: 1px solid #99F6E4;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p,
    section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p,
    section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] span {
        color: #0F4C46;
        font-weight: 700;
        opacity: 1;
    }
    /* Preserve crisp green/amber text inside sidebar status pills */
    section[data-testid="stSidebar"] .status-pill-ok {
        color: #166534;
    }
    section[data-testid="stSidebar"] .status-pill-warn {
        color: #92400E;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached Data & Artifact Loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _cached_load_dataset(csv_path_str: str, modified_ts: float) -> pd.DataFrame:
    """Cache raw CSV loading; invalidated automatically when file timestamp changes."""
    return load_dataset(csv_path_str)


@st.cache_data(show_spinner=False)
def _cached_load_metadata(meta_path_str: str, modified_ts: float) -> Dict[str, Any]:
    """Cache model metadata JSON; invalidated automatically after retraining."""
    return load_metadata(meta_path_str)


@st.cache_resource(show_spinner=False)
def _cached_load_model(model_path_str: str, modified_ts: float) -> Any:
    """Cache trained Joblib pipeline in memory for fast predictions."""
    return load_model(model_path_str)


def get_dataset_if_available() -> pd.DataFrame | None:
    """Load dataset cleanly if present, returning None otherwise."""
    if not dataset_exists():
        return None
    stat = DEFAULT_DATASET_PATH.stat()
    return _cached_load_dataset(str(DEFAULT_DATASET_PATH), stat.st_mtime)


def get_metadata_if_available() -> Dict[str, Any] | None:
    """Load saved metadata cleanly if present, returning None otherwise."""
    if not is_model_available():
        return None
    meta_path = Path(__file__).resolve().parent / "models" / "model_metadata.json"
    return _cached_load_metadata(str(meta_path), meta_path.stat().st_mtime)


def render_kpi_card(label: str, value: str, sub: str = "", variant: str = "") -> None:
    """Render a styled KPI metric card."""
    cls = f"kpi-card {variant}".strip()
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_missing_dataset_notice() -> None:
    """Show a clear, beginner-friendly guide when the CSV dataset is absent."""
    st.warning(
        f"**Dataset not found yet:** Expected `{DEFAULT_DATASET_FILENAME}` inside "
        f"`data/raw/` (`{DATA_RAW_DIR}`).",
        icon="📂",
    )
    st.markdown(
        f"""
        <div class="info-box">
            <strong>Next steps to activate live training, EDA & predictions:</strong>
            <ol>
                <li>Place your internship starter CSV file at <code>data/raw/{DEFAULT_DATASET_FILENAME}</code>.</li>
                <li>Generate EDA charts: <code>python -m src.eda</code></li>
                <li>Train & compare all 4 ML models: <code>python -m src.train_models</code></li>
                <li>Refresh this dashboard to explore real metrics and make predictions.</li>
            </ol>
            <em>Important: This application never generates fake data or fabricated metrics.
            Note that the supplied starter dataset is synthetic and intended for learning purposes.</em>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Sidebar Navigation & Live Status
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🛵 Delivery ETA ML")
    st.caption("Internship Project Dashboard")
    st.divider()

    page = st.radio(
        "Navigate",
        options=[
            "Home Dashboard",
            "Delivery Time Prediction",
            "Model Performance",
            "Data Analysis",
            "About Project",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("#### System Status")
    has_data = dataset_exists()
    has_model = is_model_available()

    if has_data:
        st.markdown('<span class="status-pill-ok">● Dataset Ready</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-pill-warn">● Dataset Missing</span>', unsafe_allow_html=True)

    st.write("")
    if has_model:
        st.markdown('<span class="status-pill-ok">● Model Trained</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-pill-warn">● Model Not Trained</span>', unsafe_allow_html=True)

    st.divider()
    st.caption(
        "Stack: Python · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn · Streamlit · Joblib"
    )
    st.caption("Predictions are estimates, not guaranteed arrival times.")


# ---------------------------------------------------------------------------
# PAGE 1: HOME DASHBOARD
# ---------------------------------------------------------------------------
def page_home() -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <h1>Food Delivery Time Estimation System</h1>
            <p>
                End-to-end Machine Learning web application that predicts food delivery duration
                (in minutes) using pre-delivery order, restaurant, traffic, weather, and demand signals.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    df = get_dataset_if_available()
    metadata = get_metadata_if_available()

    # Top KPI row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_kpi_card(
            "Dataset Records",
            f"{len(df):,}" if df is not None else "Pending CSV",
            DEFAULT_DATASET_FILENAME if df is not None else "Place file in data/raw/",
        )
    with col2:
        render_kpi_card(
            "Target Variable",
            TARGET_COLUMN,
            "Duration in minutes",
            variant="blue",
        )
    with col3:
        if metadata:
            render_kpi_card(
                "Best ML Model",
                metadata["best_model_name"].replace(" Regressor", ""),
                f"Test R²: {metadata['best_model_metrics']['R2']:.3f}",
                variant="accent",
            )
        else:
            render_kpi_card(
                "Best ML Model",
                "Not Trained",
                "4 algorithms ready to compare",
                variant="accent",
            )
    with col4:
        if metadata:
            render_kpi_card(
                "Avg Error (Test MAE)",
                f"{metadata['best_model_metrics']['MAE']:.2f} min",
                f"RMSE: {metadata['best_model_metrics']['RMSE']:.2f} min",
            )
        else:
            render_kpi_card(
                "Avg Error (Test MAE)",
                "—",
                "Run training pipeline first",
            )

    st.write("")
    left, right = st.columns([1.25, 1])

    with left:
        st.subheader("Project Overview")
        st.markdown(
            """
            Accurate delivery time estimation improves customer trust, restaurant kitchen
            coordination, and rider dispatch efficiency. This project builds a reproducible,
            leakage-free regression pipeline covering:

            - **Automated Schema Inspection:** Checks actual column names, types, missing values, duplicates, and outliers.
            - **Leakage Prevention:** Excludes IDs and post-delivery fields; fits imputers, scalers, and encoders strictly on training data.
            - **Exploratory Data Analysis:** Saves clean Matplotlib & Seaborn visualizations in `reports/figures/`.
            - **Model Comparison:** Evaluates Linear Regression, KNN, Decision Tree, and Random Forest on identical test data.
            - **Interactive Deployment:** Serves predictions via the exact saved Joblib preprocessing + model pipeline.
            """
        )

    with right:
        st.subheader("Dataset & Model Status")
        if df is None:
            render_missing_dataset_notice()
        else:
            inspection = inspect_dataset(df, target_col=TARGET_COLUMN)
            st.success(
                f"Loaded **{DEFAULT_DATASET_FILENAME}** ({inspection['n_rows']:,} rows × {inspection['n_cols']} columns)."
            )
            st.markdown(
                f"""
                - **Missing cells:** {inspection['total_missing_cells']:,}
                - **Duplicate rows:** {inspection['duplicate_rows']:,}
                - **Numerical columns:** {len(inspection['numeric_columns'])}
                - **Categorical columns:** {len(inspection['categorical_columns'])}
                - **Data notice:** Starter dataset is **synthetic** (educational use).
                """
            )
            if not has_model:
                st.info("Dataset is ready! Click below to run EDA & train all 4 models now.")
                if st.button("🚀 Run EDA & Train Models", type="primary", width="stretch"):
                    with st.spinner("Generating EDA charts and training all 4 models..."):
                        generate_eda_charts()
                        train_and_compare_models()
                        st.cache_data.clear()
                        st.cache_resource.clear()
                    st.success("Training complete! Explore Model Performance & Prediction pages.")
                    st.rerun()
            else:
                st.caption(
                    f"Best model trained at `{metadata['trained_at_utc'][:19]} UTC` "
                    f"on {metadata['train_rows']:,} training rows and evaluated on "
                    f"{metadata['test_rows']:,} held-out test rows."
                )

    st.markdown(
        f'<div class="disclaimer-box"><strong>Disclaimer:</strong> {DISCLAIMER_TEXT}</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# PAGE 2: DELIVERY TIME PREDICTION
# ---------------------------------------------------------------------------
def _render_dynamic_feature_input(col_meta: Dict[str, Any], widget_key: str) -> Any:
    """Render an appropriate Streamlit widget based on the ACTUAL trained feature schema."""
    label = col_meta["label"]
    role = col_meta.get("role")

    if col_meta["type"] == "numerical":
        min_v = float(col_meta["min"])
        max_v = float(col_meta["max"])
        median_v = float(col_meta["median"])
        is_int = bool(col_meta.get("is_integer_like", False))

        # Choose sensible input bounds while keeping actual dataset stats visible
        if role == "order_hour":
            return st.slider(
                f"{label} (0–23)",
                min_value=0,
                max_value=23,
                value=int(max(0, min(23, round(median_v)))),
                step=1,
                key=widget_key,
                help=f"Observed in training data: {int(min_v)} to {int(max_v)}",
            )

        if is_int:
            input_min = 0 if min_v >= 0 else int(min_v - abs(min_v) * 0.5)
            input_max = int(max(max_v * 1.5, max_v + 10))
            return st.number_input(
                label,
                min_value=input_min,
                max_value=input_max,
                value=int(round(median_v)),
                step=1,
                key=widget_key,
                help=f"Training range: {int(min_v)} – {int(max_v)} (median: {int(round(median_v))})",
            )

        input_min = 0.0 if min_v >= 0 else round(min_v - abs(min_v) * 0.5, 2)
        input_max = round(max(max_v * 1.5, max_v + 10.0), 2)
        return st.number_input(
            label,
            min_value=float(input_min),
            max_value=float(input_max),
            value=round(median_v, 2),
            step=0.5,
            format="%.2f",
            key=widget_key,
            help=f"Training range: {min_v:.2f} – {max_v:.2f} (median: {median_v:.2f})",
        )

    categories: List[str] = col_meta.get("categories", [])
    default_val = col_meta.get("default", categories[0] if categories else "")
    default_idx = categories.index(default_val) if default_val in categories else 0
    return st.selectbox(
        label,
        options=categories,
        index=default_idx,
        key=widget_key,
        help=f"Actual categories seen during training ({len(categories)} total)",
    )


def page_prediction() -> None:
    st.title("🕒 Delivery Time Prediction")
    st.write(
        "Enter the order details available **when the initial estimate is made**. "
        "Inputs are dynamically built from the actual trained model schema."
    )

    if not is_model_available():
        st.warning(
            "No trained model is available yet. Predictions require a real trained Joblib pipeline."
        )
        render_missing_dataset_notice()
        return

    metadata = get_metadata_if_available()
    assert metadata is not None
    feature_schema = metadata["feature_schema"]
    feature_order: List[str] = feature_schema["feature_order"]
    features_meta: Dict[str, Dict[str, Any]] = feature_schema["features"]

    # Optional model selector
    available_models = list_available_models()
    model_labels = list(available_models.keys())

    col_sel, col_info = st.columns([1.2, 1.8])
    with col_sel:
        chosen_label = st.selectbox(
            "Select Trained Model",
            options=model_labels,
            index=0,
            help="Defaults to the best-performing model on the held-out test set.",
        )
    with col_info:
        chosen_path = available_models[chosen_label]
        clean_model_name = chosen_label.replace(" (Best)", "")
        st.info(
            f"Using **{clean_model_name}** pipeline (`{chosen_path.name}`) with the exact "
            "preprocessing steps fitted during training."
        )

    # Prediction input form
    with st.form("prediction_form"):
        st.subheader("Order & Delivery Parameters")
        user_inputs: Dict[str, Any] = {}
        cols = st.columns(2)
        for idx, col_name in enumerate(feature_order):
            with cols[idx % 2]:
                user_inputs[col_name] = _render_dynamic_feature_input(
                    features_meta[col_name],
                    widget_key=f"input_{col_name}",
                )

        submitted = st.form_submit_button(
            "🔮 Predict Delivery Time",
            type="primary",
            width="stretch",
        )

    if submitted:
        try:
            pipeline = _cached_load_model(str(chosen_path), chosen_path.stat().st_mtime)
            result = predict_delivery_time(
                input_data=user_inputs,
                model=pipeline,
                metadata=metadata,
                selected_model_name=clean_model_name,
            )

            range_html = ""
            if result.get("estimated_range"):
                r = result["estimated_range"]
                range_html = (
                    f'<div class="prediction-range">'
                    f"Typical estimate range (± Test MAE): "
                    f"<strong>{r['low']:.1f} – {r['high']:.1f} minutes</strong> "
                    f"(±{r['margin_mae']:.2f} min)"
                    f"</div>"
                )

            st.markdown(
                f"""
                <div class="prediction-card">
                    <div class="prediction-label">Estimated Delivery Duration</div>
                    <div class="prediction-number">{result['predicted_minutes']:.1f} min</div>
                    {range_html}
                    <p style="color:#64748B;font-size:0.85rem;margin-top:0.75rem;">
                        Model: <strong>{result['model_name']}</strong> · Target: <code>{result['target_column']}</code>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            for warn in result.get("warnings", []):
                st.warning(warn, icon="⚠️")

            with st.expander("View Submitted Feature Values"):
                display_df = pd.DataFrame(
                    [{"Feature": features_meta[k]["label"], "Column": k, "Value": str(v)} for k, v in user_inputs.items()]
                )
                st.dataframe(display_df, width="stretch", hide_index=True)

        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

    st.markdown(
        f'<div class="disclaimer-box"><strong>Disclaimer:</strong> {DISCLAIMER_TEXT}</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# PAGE 3: MODEL PERFORMANCE
# ---------------------------------------------------------------------------
def page_model_performance() -> None:
    st.title("📈 Model Performance & Evaluation")
    st.write(
        "Fair comparison of all four regression algorithms evaluated on the **same held-out test split** "
        "using **MAE**, **RMSE**, and **R² Score**."
    )

    results_df = load_saved_evaluation_results(MODEL_RESULTS_DIR)
    metadata = get_metadata_if_available()

    if results_df is None or metadata is None:
        st.warning("No saved model evaluation results found yet.")
        render_missing_dataset_notice()
        return

    best_name = metadata["best_model_name"]
    best_metrics = metadata["best_model_metrics"]

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_kpi_card("Winning Model", best_name.replace(" Regressor", ""), "Lowest Test RMSE", variant="accent")
    with col2:
        render_kpi_card("Test MAE", f"{best_metrics['MAE']:.3f} min", "Mean Absolute Error")
    with col3:
        render_kpi_card("Test RMSE", f"{best_metrics['RMSE']:.3f} min", "Root Mean Squared Error", variant="blue")
    with col4:
        render_kpi_card("Test R² Score", f"{best_metrics['R2']:.4f}", "Higher is better (max 1.0)")

    st.subheader("Comparison Table (Held-Out Test vs Training)")
    display_cols = [
        c for c in ["Model", "Test_MAE", "Test_RMSE", "Test_R2", "Train_MAE", "Train_RMSE", "Train_R2", "Is_Best"]
        if c in results_df.columns
    ]
    st.dataframe(
        results_df[display_cols].style.format(
            {
                "Test_MAE": "{:.3f}",
                "Test_RMSE": "{:.3f}",
                "Test_R2": "{:.4f}",
                "Train_MAE": "{:.3f}",
                "Train_RMSE": "{:.3f}",
                "Train_R2": "{:.4f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    st.caption(
        f"Train rows: {metadata['train_rows']:,} | Test rows: {metadata['test_rows']:,} "
        f"| Split ratio: {int((1 - metadata['test_size']) * 100)}/{int(metadata['test_size'] * 100)} "
        f"| Random state: {metadata['random_state']}. All metrics computed directly on held-out test data."
    )

    # Embedded evaluation visualizations
    chart_specs = [
        ("model_comparison_metrics.png", "Metric Comparison Across All 4 Algorithms"),
        ("best_model_actual_vs_predicted.png", f"Actual vs Predicted & Residual Errors ({best_name})"),
        ("best_model_feature_importance.png", f"Key Predictive Feature Drivers ({best_name})"),
    ]
    for filename, heading in chart_specs:
        chart_path = FIGURES_DIR / filename
        if chart_path.is_file():
            st.subheader(heading)
            st.image(str(chart_path), width="stretch")

    with st.expander("Metric Guide for Beginners"):
        st.markdown(
            """
            - **MAE (Mean Absolute Error):** Average absolute difference between predicted and actual delivery time in minutes. Easier to interpret directly (e.g., MAE of 3.2 means predictions are off by ~3.2 minutes on average).
            - **RMSE (Root Mean Squared Error):** Squares errors before averaging, so large misses are penalized more heavily than small ones. Lower is better.
            - **R² Score (Coefficient of Determination):** Measures how much of the variation in delivery times the model explains. `1.0` is perfect, `0.0` is equivalent to always guessing the average.
            - **Overfitting Check:** If `Train_R2` is dramatically higher than `Test_R2`, the model memorized training data instead of generalizing.
            """
        )


# ---------------------------------------------------------------------------
# PAGE 4: DATA ANALYSIS (EDA)
# ---------------------------------------------------------------------------
def page_data_analysis() -> None:
    st.title("📊 Exploratory Data Analysis")
    st.write(
        "Inspect the actual dataset structure, data quality checks, and visual feature relationships."
    )

    df = get_dataset_if_available()
    if df is None:
        render_missing_dataset_notice()
        return

    inspection = inspect_dataset(df, target_col=TARGET_COLUMN)

    # Dataset Overview KPIs
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Rows", f"{inspection['n_rows']:,}", "Total records in CSV")
    with c2:
        render_kpi_card("Columns", f"{inspection['n_cols']}", f"{len(inspection['numeric_columns'])} num / {len(inspection['categorical_columns'])} cat", variant="blue")
    with c3:
        render_kpi_card("Missing Cells", f"{inspection['total_missing_cells']:,}", "Checked before imputation", variant="accent")
    with c4:
        render_kpi_card("Duplicate Rows", f"{inspection['duplicate_rows']:,}", "Exact duplicates detected")

    st.info(
        "**Starter Dataset Notice:** The supplied starter dataset (`06_food_delivery_time.csv`) "
        "is **synthetic** and created for internship learning and demonstration."
    )

    tab_overview, tab_quality, tab_charts = st.tabs(
        ["Dataset Preview", "Quality & Outliers", "EDA Charts"]
    )

    with tab_overview:
        st.subheader("First 15 Rows")
        st.dataframe(df.head(15), width="stretch")

        st.subheader("Actual Column Schema")
        schema_rows = []
        reverse_roles = {v: k for k, v in inspection["inferred_feature_roles"].items() if v}
        for col in inspection["columns"]:
            schema_rows.append(
                {
                    "Column Name": col,
                    "Data Type": inspection["dtypes"][col],
                    "Unique Values": inspection["unique_counts"][col],
                    "Missing Count": inspection["missing_values"][col]["count"],
                    "Missing (%)": inspection["missing_values"][col]["pct"],
                    "Detected Role": reverse_roles.get(col, "target" if col == inspection["target_column"] else "—"),
                }
            )
        st.dataframe(pd.DataFrame(schema_rows), width="stretch", hide_index=True)

        if inspection["numeric_summary"]:
            st.subheader("Numerical Summary Statistics")
            st.dataframe(pd.DataFrame(inspection["numeric_summary"]).T, width="stretch")

    with tab_quality:
        suspicious = inspection["suspicious_columns"]
        st.subheader("Leakage & Non-Predictive Column Check")
        if any(suspicious.values()):
            for group, cols in suspicious.items():
                if cols:
                    st.warning(f"**{group.replace('_', ' ').title()}:** `{cols}` (excluded automatically during training)")
        else:
            st.success("No obvious ID, constant, or post-delivery leakage columns detected.")

        st.subheader("IQR Outlier Inspection")
        outlier_rows = [
            {
                "Column": col,
                "Q1": info["q1"],
                "Q3": info["q3"],
                "Lower Bound": info["lower_bound"],
                "Upper Bound": info["upper_bound"],
                "Outlier Count": info["outlier_count"],
                "Outlier (%)": info["outlier_pct"],
            }
            for col, info in inspection["outliers"].items()
        ]
        if outlier_rows:
            st.dataframe(pd.DataFrame(outlier_rows), width="stretch", hide_index=True)
            st.caption(
                "Outliers are inspected and logged rather than blindly dropped, because long deliveries "
                "under severe traffic or weather conditions can represent legitimate orders."
            )

    with tab_charts:
        eda_files = sorted(
            [
                p for p in FIGURES_DIR.glob("*.png")
                if not p.name.startswith("model_comparison") and not p.name.startswith("best_model_")
            ]
        )

        if not eda_files:
            st.info("No EDA charts generated yet.")
        if st.button("🔄 Generate / Refresh EDA Charts", type="primary"):
            with st.spinner("Generating Matplotlib & Seaborn charts..."):
                generate_eda_charts()
            st.success("EDA charts updated!")
            st.rerun()

        if eda_files:
            for idx in range(0, len(eda_files), 2):
                cols = st.columns(2)
                for j, col in enumerate(cols):
                    if idx + j < len(eda_files):
                        fig_path = eda_files[idx + j]
                        title = fig_path.stem
                        if len(title) > 3 and title[:2].isdigit() and title[2] == "_":
                            title = title[3:]
                        with col:
                            st.subheader(title.replace("_", " ").title())
                            st.image(str(fig_path), width="stretch")


# ---------------------------------------------------------------------------
# PAGE 5: ABOUT PROJECT
# ---------------------------------------------------------------------------
def page_about() -> None:
    st.title("ℹ️ About Project")

    st.markdown(
        """
        ### Problem Statement
        Food delivery platforms need to give customers an accurate estimated time of arrival (ETA)
        at checkout—using **only** information available before the food leaves the kitchen.
        Overestimating hurts conversions, while underestimating causes frustrated customers and
        support complaints.

        ### Project Objectives
        - Build a clean, modular, beginner-friendly Machine Learning pipeline from raw CSV to web deployment.
        - Prevent data leakage by excluding post-delivery columns and fitting preprocessors only on training data.
        - Generate clear exploratory visualizations to understand what drives delivery times.
        - Fairly benchmark four regression algorithms using MAE, RMSE, and R² Score.
        - Provide a polished Streamlit interface for interactive ETA estimation.

        ### Technologies Used
        | Layer | Libraries / Tools |
        |---|---|
        | Language | Python 3 |
        | Data Processing | Pandas, NumPy |
        | Machine Learning | Scikit-learn (`Pipeline`, `ColumnTransformer`, `SimpleImputer`, `StandardScaler`, `OneHotEncoder`) |
        | Visualization | Matplotlib, Seaborn |
        | Model Persistence | Joblib |
        | Web Application | Streamlit |
        | Testing | Pytest |

        ### Algorithms Implemented
        1. **Linear Regression:** Fast, interpretable baseline that fits a straight-line relationship between scaled features and delivery duration.
        2. **K-Nearest Neighbors (KNN) Regressor:** Predicts duration by averaging the nearest similar historical orders (distance-weighted, requires feature scaling).
        3. **Decision Tree Regressor:** Learns human-readable if/else rules capturing non-linear interactions (constrained depth to reduce overfitting).
        4. **Random Forest Regressor:** Ensemble of 200 decision trees that averages diverse predictions for strong accuracy and robustness.

        ### Dataset Disclosure & Project Limitations
        - The starter dataset (`06_food_delivery_time.csv`) supplied for this internship project is **synthetic**, not live production order telemetry.
        - Real-world factors such as live GPS routing, sudden road closures, accidents, restaurant staffing changes, and courier shift breaks are not captured.
        - Performance depends directly on dataset size, data quality, and representativeness of the training distribution.
        - Predictions degrade when inputs fall far outside the training data range or introduce unseen categories.

        ### Future Enhancements
        - Hyperparameter tuning using `GridSearchCV` / `RandomizedSearchCV` with cross-validation.
        - Gradient boosting models (e.g., XGBoost, LightGBM, HistGradientBoostingRegressor).
        - Real-time traffic/weather API integration and GPS distance calculation.
        - Prediction intervals (quantile regression) for tighter uncertainty bounds.
        - Automated MLflow experiment tracking and Dockerized deployment.
        """
    )

    st.markdown(
        f'<div class="disclaimer-box"><strong>Disclaimer:</strong> {DISCLAIMER_TEXT}</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page Router
# ---------------------------------------------------------------------------
PAGES = {
    "Home Dashboard": page_home,
    "Delivery Time Prediction": page_prediction,
    "Model Performance": page_model_performance,
    "Data Analysis": page_data_analysis,
    "About Project": page_about,
}

PAGES[page]()
