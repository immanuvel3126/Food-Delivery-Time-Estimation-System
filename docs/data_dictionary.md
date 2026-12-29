# Data Dictionary — Food Delivery Time Estimation System

## 1. Dataset Overview

| Property | Value |
|---|---|
| **Dataset Filename** | `06_food_delivery_time.csv` |
| **Location in Repository** | `data/raw/06_food_delivery_time.csv` |
| **Total Records (Rows)** | `5,000` |
| **Total Columns** | `8` (`1` identifier column, `6` predictive input features, `1` target variable) |
| **Target Variable** | `delivery_time_min` (continuous regression target, in minutes) |
| **Total Missing Cells** | `0` (`0.0%` missing across all columns) |
| **Exact Duplicate Rows** | `0` |
| **Data Provenance** | **Synthetic / Simulated Starter Dataset** (Big Bucks Innovation Private Limited — for educational and internship pipeline development; not real-world operational measurements) |

---

## 2. Column-by-Column Data Dictionary

All column names, data types, value ranges, and category distributions below were verified directly from `data/raw/06_food_delivery_time.csv`:

| # | Column Name | Data Type | Role | Unit | Description & Observed Values | Missing |
|---|---|---|---|---|---|---|
| 1 | `order_id` | `int64` | Identifier (**Excluded** from training) | — | Sequential unique order identifier (`1` to `5,000`; `5,000` unique values). Excluded prior to modeling to prevent memorizing non-predictive IDs. | `0` (`0.0%`) |
| 2 | `preparation_time_min` | `float64` | Numerical Feature | Minutes | Estimated restaurant food preparation duration before courier pickup. Observed range: `5.0` – `91.5` min (mean: `19.02`, median: `16.80`, std: `9.85`). | `0` (`0.0%`) |
| 3 | `distance_km` | `float64` | Numerical Feature | Kilometers (`km`) | Delivery travel distance between restaurant and customer drop-off. Observed range: `0.50` – `20.00` km (mean: `10.28`, median: `10.23`, std: `5.59`). | `0` (`0.0%`) |
| 4 | `traffic` | `object` (categorical) | Categorical Feature | Level | Road traffic congestion level at the time of order. `3` unique categories: `'medium'` (`2,244` / `44.88%`), `'low'` (`1,825` / `36.50%`), `'high'` (`931` / `18.62%`). | `0` (`0.0%`) |
| 5 | `weather` | `object` (categorical) | Categorical Feature | Condition | Weather condition during delivery. `3` unique categories: `'clear'` (`3,521` / `70.42%`), `'rain'` (`977` / `19.54%`), `'windy'` (`502` / `10.04%`). | `0` (`0.0%`) |
| 6 | `active_orders_nearby` | `int64` | Numerical Feature | Order count | Number of concurrent active delivery orders in the nearby zone when the order is placed. Observed range: `1` – `11` orders (mean: `5.96`, median: `6.00`, std: `3.15`). | `0` (`0.0%`) |
| 7 | `order_hour` | `int64` | Numerical Feature | Hour of day (24-hr) | Hour of the day when the order was placed. Observed range: `8` – `23` (`16` unique integer hours; mean: `15.49`, median: `16.00`, std: `4.60`). | `0` (`0.0%`) |
| 8 | `delivery_time_min` | `float64` | **Target Variable** | Minutes | Total food delivery duration in minutes. Observed range: `8.3` – `133.1` min (mean: `56.84`, median: `56.50`, std: `18.09`). | `0` (`0.0%`) |

---

## 3. Data Quality & Outlier Inspection Summary

- **Missing Values:** `0` missing cells in all `8` columns. Even though the starter CSV is complete, the scikit-learn preprocessing pipeline (`src/data_preprocessing.py`) still includes `SimpleImputer(strategy="median")` for numerical features and `SimpleImputer(strategy="most_frequent")` for categorical features so the pipeline remains resilient on future unseen data.
- **Duplicates:** `0` exact duplicate rows detected.
- **Data Leakage Prevention:** Only pre-delivery features available when the initial delivery estimate is made are retained (`preparation_time_min`, `distance_km`, `traffic`, `weather`, `active_orders_nearby`, `order_hour`). `order_id` is automatically excluded, and `src/data_preprocessing.py` also screens for post-delivery leakage patterns (e.g., actual arrival, delay, rating, tip, completion timestamps).
- **IQR Outlier Inspection (1.5× IQR Rule):**
  - `preparation_time_min`: `163` records (`3.26%`) outside `[-5.95, 41.65]` min.
  - `delivery_time_min`: `39` records (`0.78%`) outside `[7.10, 105.50]` min.
  - **Decision:** Outliers were **inspected and retained** rather than blindly deleted because longer preparation and delivery times under heavy traffic, rain, and high order load represent realistic operational edge cases.

---

## 4. Dataset Limitations & Disclosure

1. **Synthetic Starter Data:** `06_food_delivery_time.csv` is a **synthetic/simulated dataset** generated for educational and internship training purposes. It does **not** represent live restaurant, courier, or customer telemetry.
2. **Restricted Hour Window:** `order_hour` spans `8` to `23` (8:00 AM to 11:00 PM); late-night/early-morning hours (`0`–`7`) are not represented in the training data.
3. **Unmodeled Real-World Signals:** Factors such as exact GPS route geometry, road closures, traffic accidents, courier vehicle type, restaurant staffing spikes, and multi-order batching are not present in this schema.
4. **Generalization Caveat:** High predictive accuracy on this synthetic dataset does not guarantee identical accuracy when deployed on real production delivery data.
