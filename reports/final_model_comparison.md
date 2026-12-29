# Final Model Comparison Report — Food Delivery Time Estimation System

## 1. Experiment Setup

- **Dataset:** `data/raw/06_food_delivery_time.csv` (`5,000` synthetic records, `6` pre-delivery modeling features after excluding `order_id`).
- **Target Variable:** `delivery_time_min` (minutes).
- **Train / Test Split:** `80%` Training (`4,000` rows) / `20%` Held-out Test (`1,000` rows), reproducible `random_state=42`.
- **Leakage Prevention:** All preprocessing steps (`SimpleImputer`, `StandardScaler` where appropriate, `OneHotEncoder(handle_unknown="ignore")`) were wrapped inside scikit-learn `Pipeline` objects and **fitted strictly on the training split**.
- **Source Artifacts:** `reports/model_results/model_comparison.csv`, `reports/model_results/model_comparison.json`, and `models/model_metadata.json`.

---

## 2. Evaluation Metrics Explained (Beginner-Friendly Guide)

| Metric | Full Name | Plain-English Meaning | Ideal Direction |
|---|---|---|---|
| **MAE** | Mean Absolute Error | Average absolute difference between predicted and actual delivery times (in **minutes**). For example, an MAE of `3.07` means predictions are off by ~3.1 minutes on average. | **Lower is better** |
| **RMSE** | Root Mean Squared Error | Square root of average squared errors (in **minutes**). Because errors are squared before averaging, large misses are penalized more heavily than small ones. | **Lower is better** |
| **R² Score** | Coefficient of Determination | Proportion of variation in delivery duration explained by the model (`1.0` = perfect fit, `0.0` = no better than always predicting the average). | **Higher is better** |

---

## 3. Model Comparison Table (Verified Held-Out Test & Training Results)

All four regression algorithms were trained and evaluated on the **exact same train and test splits**:

| Rank | Algorithm | Test MAE (min) | Test RMSE (min) | Test R² | Train MAE (min) | Train RMSE (min) | Train R² | Selected |
|---:|---|---:|---:|---:|---:|---:|---:|:---:|
| **1** | **Linear Regression** | **3.0704** | **3.8642** | **0.9545** | 3.1851 | 3.9934 | 0.9512 | **Winner** |
| 2 | Random Forest Regressor | 3.6569 | 4.6465 | 0.9342 | 1.8511 | 2.3933 | 0.9825 | — |
| 3 | K-Nearest Neighbors Regressor | 4.1774 | 5.2968 | 0.9144 | 0.0000 | 0.0000 | 1.0000 | — |
| 4 | Decision Tree Regressor | 4.8061 | 6.1096 | 0.8862 | 3.1439 | 4.0095 | 0.9508 | — |

---

## 4. Visual Evaluation Charts

### 4.1 Metric Comparison Across All Four Algorithms
![Model Performance Comparison](figures/model_comparison_metrics.png)

### 4.2 Actual vs. Predicted & Residual Error Distribution (Best Model: Linear Regression)
![Actual vs Predicted and Residuals](figures/best_model_actual_vs_predicted.png)

### 4.3 Top Feature Drivers (Linear Regression Standardized Coefficients)
![Top Feature Drivers](figures/best_model_feature_importance.png)

---

## 5. Interpretation of Results

1. **Linear Regression (Best Model — Rank 1):**
   - Achieved the **lowest Test MAE (`3.0704` min)**, **lowest Test RMSE (`3.8642` min)**, and **highest Test R² (`0.9545`)**.
   - **Zero Overfitting:** Training R² (`0.9512`) and Test R² (`0.9545`) are closely aligned, showing strong generalization to unseen test orders.
   - Because the underlying synthetic relationship between delivery time and `distance_km`, `preparation_time_min`, `traffic`, `weather`, and `active_orders_nearby` is predominantly additive/linear, Linear Regression captures it cleanly without memorizing noise.

2. **Random Forest Regressor (Rank 2):**
   - Solid non-linear ensemble (`Test MAE = 3.6569` min, `Test RMSE = 4.6465` min, `Test R² = 0.9342`), but `Train R² = 0.9825` vs `Test R² = 0.9342` indicates mild overfitting compared to Linear Regression.

3. **K-Nearest Neighbors Regressor (Rank 3):**
   - `Train MAE = 0.0000` and `Train R² = 1.0000` (classic behavior of `weights="distance"` memorizing training points), dropping to `Test MAE = 4.1774` min and `Test R² = 0.9144` on unseen data.

4. **Decision Tree Regressor (Rank 4):**
   - Single constrained tree (`max_depth=10`) produces axis-aligned step splits, yielding `Test MAE = 4.8061` min, `Test RMSE = 6.1096` min, and `Test R² = 0.8862`.

---

## 6. Why Linear Regression Was Selected

- **Best Held-Out Performance:** Outperformed all other models on every test metric (MAE, RMSE, R²).
- **Generalization Stability:** Minimal train-test gap (`Test R² = 0.9545` vs `Train R² = 0.9512`).
- **Interpretability & Speed:** Standardized coefficients clearly show `distance_km`, `preparation_time_min`, `traffic`, `weather`, and `active_orders_nearby` as the primary drivers, and the serialized pipeline (`models/best_model.joblib`) is only `4.37 KB` with sub-millisecond inference.

---

## 7. Important Disclosure on Real-World Generalization

- All metrics above were measured on the held-out test split of the **synthetic starter dataset** (`06_food_delivery_time.csv`).
- Strong performance on synthetic data **does not guarantee** identical MAE/RMSE/R² on live production delivery operations, where non-linear congestion spikes, weather disruptions, and unmeasured factors occur.
- Predicted delivery times are **estimates**, **not guaranteed arrival times**.
