# Food Delivery Time Estimation System

A complete, beginner-friendly, internship-ready **Machine Learning web application** that predicts food delivery duration (in minutes) using pre-delivery order and environment information.

> **Important Disclosure:** The starter internship dataset (`06_food_delivery_time.csv`) is **synthetic** and provided for educational and portfolio demonstration purposes. This repository does **not** fabricate CSV datasets, predictions, or evaluation metrics.

---

## Problem Statement

Estimating accurate food delivery arrival times at checkout is critical for customer satisfaction, kitchen planning, and rider dispatch. Underestimating leads to late orders and poor reviews, while overestimating reduces order conversion. The goal is to predict `delivery_time_min` using **only pre-delivery features** available when the initial estimate is made (avoiding data leakage from post-delivery outcomes).

---

## Project Objectives

1. Inspect and clean the real supplied CSV dataset (`06_food_delivery_time.csv`) without assuming column names blindly.
2. Prevent data leakage by excluding IDs/post-delivery columns and fitting all preprocessing pipelines strictly on the training split.
3. Perform comprehensive Exploratory Data Analysis (EDA) with Matplotlib and Seaborn.
4. Train and fairly compare four regression algorithms on identical held-out test data.
5. Evaluate models using MAE, RMSE, and R² Score and persist artifacts with Joblib.
6. Deploy predictions inside a modern, interactive Streamlit dashboard.
7. Validate core behavior with automated `pytest` tests.

---

## Features

- **Dynamic Schema Inspection:** Automatically detects actual column names, dtypes, missing values, duplicates, potential leakage columns, and IQR outliers.
- **Leakage-Free Preprocessing:** Scikit-learn `Pipeline` + `ColumnTransformer` handles median/mode imputation, optional `StandardScaler`, and `OneHotEncoder(handle_unknown="ignore")` fitted only on training data.
- **Automated EDA Suite:** Generates delivery time distribution, distance/prep-time/traffic/weather/order-load/hour relationships, correlation heatmap, and feature distribution plots in `reports/figures/`.
- **Fair Model Benchmarking:** Trains Linear Regression, KNN Regressor, Decision Tree Regressor, and Random Forest Regressor on the same train/test split (`random_state=42`).
- **Real Artifact Saving:** Exports trained `.joblib` pipelines, `model_metadata.json`, CSV/JSON comparison tables, and evaluation charts.
- **Professional Streamlit App:** Multi-page dashboard featuring dynamic prediction inputs, model selector, KPI cards, evaluation charts, live EDA viewer, and clear disclaimers.
- **Automated Test Suite:** Verifies dataset loading, model loading, prediction flow, invalid input handling, and missing-model handling.

---

## Technologies Used

- **Python 3**
- **Pandas** & **NumPy** — data manipulation and numerical analysis
- **Scikit-learn** — preprocessing pipelines, regression algorithms, evaluation metrics
- **Matplotlib** & **Seaborn** — exploratory and evaluation visualizations
- **Joblib** — saving and loading trained ML pipelines
- **Streamlit** — interactive web dashboard
- **Jupyter** — step-by-step EDA notebook
- **Pytest** — automated unit testing

---

## Project Folder Structure

```text
Food_Delivery_Time_Estimation/
│
├── app.py                              # Multi-page Streamlit web application
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── .gitignore                          # Git ignore rules
│
├── data/
│   └── raw/
│       ├── .gitkeep
│       ├── README.md                   # Dataset placement & synthetic disclosure note
│       └── 06_food_delivery_time.csv   # (Place your supplied dataset here)
│
├── notebooks/
│   └── exploratory_data_analysis.ipynb # Interactive EDA notebook
│
├── src/
│   ├── __init__.py                     # Package initializer
│   ├── data_preprocessing.py           # Loading, inspection, cleaning, validation & pipelines
│   ├── eda.py                          # Matplotlib & Seaborn chart generation
│   ├── train_models.py                 # Trains & saves all 4 ML models + metadata
│   ├── evaluate_models.py              # MAE, RMSE, R² evaluation & comparison plots
│   └── prediction.py                   # Joblib loader & validated inference interface
│
├── models/                             # Saved .joblib pipelines & model_metadata.json
│
├── reports/
│   ├── figures/                        # Saved EDA & evaluation PNG charts
│   └── model_results/                  # Saved model_comparison.csv & .json
│
└── tests/
    └── test_prediction.py              # Automated pytest unit tests
```

---

## Installation Instructions

### 1. Navigate to the project folder
```powershell
cd Food_Delivery_Time_Estimation
```

### 2. Create and activate a virtual environment
On Windows (PowerShell):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(If `python` points to the Microsoft Store alias on Windows, use the full Python 3.12 path or `py -3.12 -m venv .venv`.)*

### 3. Install dependencies
```powershell
pip install -r requirements.txt
```

---

## Adding the Dataset

Place the internship-provided dataset inside:

```text
data/raw/06_food_delivery_time.csv
```

Expected target column: `delivery_time_min`.

Expected information (exact column names are inspected dynamically from the CSV):
- Restaurant preparation time
- Delivery distance
- Traffic level
- Weather conditions
- Nearby order load
- Order hour

> **Note:** Do not fabricate data. If the CSV is not present yet, the project modules and Streamlit UI display helpful setup instructions instead of fake numbers.

---

## How to Run the Project

### 1. Inspect the dataset & verify preprocessing
```powershell
python -m src.data_preprocessing
```

### 2. Generate EDA visualizations
```powershell
python -m src.eda
```
Charts are saved to `reports/figures/`.

### 3. Train, compare, and save all 4 models
```powershell
python -m src.train_models
```
This saves:
- Trained model pipelines in `models/`
- Best model as `models/best_model.joblib`
- Schema & real metrics in `models/model_metadata.json`
- Evaluation tables in `reports/model_results/`
- Comparison & residual charts in `reports/figures/`

### 4. Run the Streamlit Web Application
```powershell
streamlit run app.py
```
Then open the local URL printed in the terminal (typically `http://localhost:8501`).

### 5. Run automated tests
```powershell
pytest -v
```

### 6. Explore the Jupyter Notebook (optional)
```powershell
jupyter notebook notebooks/exploratory_data_analysis.ipynb
```

---

## Machine Learning Algorithms

| # | Algorithm | Why It's Included | Feature Scaling |
|---|---|---|---|
| 1 | **Linear Regression** | Simple, fast, interpretable baseline for linear trends | Yes (`StandardScaler`) |
| 2 | **K-Nearest Neighbors Regressor** | Predicts using distance-weighted similar historical orders | Yes (`StandardScaler`) |
| 3 | **Decision Tree Regressor** | Captures non-linear rules and feature interactions | No |
| 4 | **Random Forest Regressor** | Bagged ensemble of 200 trees; strong accuracy & stability | No |

All models are evaluated on the **exact same held-out test set** (`test_size=0.2`, `random_state=42`).

---

## Evaluation Metrics

- **MAE (Mean Absolute Error):** Average prediction error in minutes. *Lower is better.*
- **RMSE (Root Mean Squared Error):** Square root of average squared errors; penalizes large errors more heavily. *Lower is better.*
- **R² Score:** Proportion of variance in delivery time explained by the model. *Higher is better (1.0 is ideal).*

The best model is chosen strictly based on held-out test performance (lowest RMSE, tie-broken by lowest MAE then highest R²).

---

## Disclaimer & Limitations

- Predicted delivery times are **estimates**, **not guaranteed arrival times**.
- The starter dataset (`06_food_delivery_time.csv`) is **synthetic**, so metrics achieved on it do not guarantee identical accuracy on live production delivery systems.
- External real-time factors (sudden accidents, roadblocks, kitchen bottlenecks, courier GPS position, device outages) are not modeled.
- Predictions for values far outside the training range or unseen categories may be less reliable.

---

## Future Enhancements

- Hyperparameter tuning via `GridSearchCV` / `RandomizedSearchCV` with K-fold cross-validation.
- Additional algorithms such as `HistGradientBoostingRegressor`, XGBoost, or LightGBM.
- Real-time weather/traffic API integration and route-based distance features.
- Quantile regression for probabilistic ETA ranges (e.g., 10th–90th percentile).
- CI/CD workflow and Docker containerization for cloud deployment.
