# Food Delivery Time Estimation System

A complete, internship-ready **Machine Learning web application** that predicts food delivery duration (`delivery_time_min`, in minutes) using pre-delivery order and environmental features.

- **Live Deployed Application (Public, No Login Required):** https://food-delivery-time-estimation-system.streamlit.app/
- **GitHub Repository:** `immanuvel3126/Food-Delivery-Time-Estimation-System` (`main` branch)

> **Important Disclosure:** The supplied starter dataset (`06_food_delivery_time.csv`) is **synthetic/simulated** and intended for educational and internship training purposes. It does not represent live operational delivery records. Predicted delivery durations are ML estimates, **not** guaranteed arrival times.

---

## Problem Statement

Food delivery platforms must provide accurate arrival estimates (ETAs) at checkout using **only** information available before the food leaves the kitchen. Underestimating causes late deliveries and poor customer experience, while overestimating reduces order conversion. This project builds a leakage-free regression pipeline to predict `delivery_time_min` accurately.

---

## Features

- **Dynamic Schema Inspection & Leakage Prevention:** Validates actual CSV columns (`src/data_preprocessing.py`), excludes unique identifiers (`order_id`) and post-delivery leakage fields, and fits all imputers/scalers/encoders strictly on the training split.
- **Automated EDA Suite:** Generates 10 Matplotlib & Seaborn visualizations (`src/eda.py`) plus a fully executed Jupyter notebook (`notebooks/exploratory_data_analysis.ipynb`).
- **4-Model Benchmark:** Trains and compares Linear Regression, Random Forest, K-Nearest Neighbors, and Decision Tree regressors on the identical 80/20 split (`random_state=42`).
- **5-Page Interactive Streamlit Dashboard (`app.py`):**
  - `Home Dashboard` (KPIs, dataset overview, system status)
  - `Delivery Time Prediction` (dynamic schema-driven inputs, model selector, `±Test MAE` estimate range, disclaimer)
  - `Model Performance` (comparison table & evaluation charts)
  - `Data Analysis` (schema, quality/outlier inspection, EDA charts)
  - `About Project` (objectives, stack, limitations)
- **Automated Testing & Full Documentation:** 23 passing `pytest` unit tests, Data Dictionary, Model Comparison Report, Testing Evidence, Technical Report (`.docx` & `.pdf`), and Final Presentation (`.pptx`).

---

## Technologies Used

- **Python 3.12** | **Pandas** | **NumPy**
- **Scikit-learn** (`Pipeline`, `ColumnTransformer`, `SimpleImputer`, `StandardScaler`, `OneHotEncoder`)
- **Matplotlib** & **Seaborn**
- **Joblib**
- **Streamlit** (deployed on Streamlit Community Cloud)
- **Jupyter** & **Pytest**

---

## Dataset Description

- **File:** `data/raw/06_food_delivery_time.csv` (`5,000` rows × `8` columns, `0` missing cells, `0` duplicates)
- **Target:** `delivery_time_min` (`8.3` – `133.1` min; mean `56.84` min)
- **Features Used (6):** `preparation_time_min`, `distance_km`, `traffic` (`low`/`medium`/`high`), `weather` (`clear`/`rain`/`windy`), `active_orders_nearby` (`1`–`11`), `order_hour` (`8`–`23`)
- **Excluded Identifier:** `order_id`
- See full details in [`docs/data_dictionary.md`](docs/data_dictionary.md).

---

## Model Comparison (Held-Out Test Set: 1,000 Orders)

| Algorithm | Test MAE (min) | Test RMSE (min) | Test R² | Train R² | Best |
|---|---:|---:|---:|---:|:---:|
| **Linear Regression** | **3.0704** | **3.8642** | **0.9545** | 0.9512 | **Yes** |
| Random Forest Regressor | 3.6569 | 4.6465 | 0.9342 | 0.9825 | — |
| K-Nearest Neighbors Regressor | 4.1774 | 5.2968 | 0.9144 | 1.0000 | — |
| Decision Tree Regressor | 4.8061 | 6.1096 | 0.8862 | 0.9508 | — |

See full analysis in [`reports/final_model_comparison.md`](reports/final_model_comparison.md).

---

## Dashboard Screenshots

### Home Dashboard (Live)
![Home Dashboard](reports/screenshots/01_home_dashboard.png)

### Delivery Time Prediction (Live)
![Delivery Time Prediction](reports/screenshots/02_delivery_time_prediction.png)

---

## Project Folder Structure

```text
Food_Delivery_Time_Estimation/
├── .streamlit/config.toml              # Pinned light theme configuration
├── app.py                              # 5-page Streamlit web application
├── requirements.txt                    # Python dependencies
├── README.md
├── data/raw/
│   └── 06_food_delivery_time.csv       # Synthetic starter dataset (5,000 rows)
├── docs/
│   ├── data_dictionary.md
│   ├── Final_Technical_Project_Report.docx
│   ├── Final_Technical_Project_Report.pdf
│   ├── Food_Delivery_Time_Estimation_Final_Presentation.pptx
│   └── FINAL_SUBMISSION_CHECKLIST.md
├── models/
│   ├── best_model.joblib               # Winning Linear Regression pipeline
│   ├── linear_regression.joblib
│   ├── decision_tree_regressor.joblib
│   ├── k_nearest_neighbors_regressor.joblib
│   └── model_metadata.json
├── notebooks/
│   └── exploratory_data_analysis.ipynb # Executed EDA & preprocessing notebook
├── reports/
│   ├── final_model_comparison.md
│   ├── testing_evidence.md
│   ├── test_results.txt
│   ├── figures/                        # 13 EDA & model evaluation PNG charts
│   ├── model_results/                  # model_comparison.csv & .json
│   └── screenshots/                    # Live deployed dashboard screenshots
├── src/
│   ├── data_preprocessing.py
│   ├── eda.py
│   ├── train_models.py
│   ├── evaluate_models.py
│   └── prediction.py
└── tests/
    └── test_prediction.py              # 23 automated pytest unit tests
```

---

## Installation & Execution Instructions

### 1. Clone the repository & enter the folder
```powershell
git clone https://github.com/immanuvel3126/Food-Delivery-Time-Estimation-System.git
cd Food-Delivery-Time-Estimation-System
```

### 2. Create and activate a virtual environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies
```powershell
pip install -r requirements.txt
```

### 4. Regenerate EDA charts & all 4 trained models
```powershell
python -m src.data_preprocessing
python -m src.eda
python -m src.train_models
```
> **Note on `models/random_forest_regressor.joblib`:** The trained Random Forest file (`~43.58 MB`) was intentionally skipped from the GitHub upload due to its large file size. Running `python -m src.train_models` regenerates all 4 models locally (including `random_forest_regressor.joblib`).

### 5. Run automated tests
```powershell
pytest tests -v
```

### 6. Run the Streamlit app locally
```powershell
streamlit run app.py
```

---

## Dataset Limitations

- `06_food_delivery_time.csv` is **synthetic**; strong accuracy on it does not guarantee identical real-world performance.
- `order_hour` only spans `8` to `23` (8:00 AM–11:00 PM).
- Real-time GPS routing, road incidents, kitchen staffing, and courier batching are not included.
