# Testing Evidence Report — Food Delivery Time Estimation System

## 1. Test Environment & Execution Details

| Property | Value |
|---|---|
| **Test Date** | `2026-12-29` |
| **Operating System** | Windows |
| **Python Version** | `3.12.10` (`.venv`) |
| **Test Framework** | `pytest 8.4.2` |
| **Test Command** | `python -m pytest tests -v` |
| **Raw Test Log** | `reports/test_results.txt` |
| **Total Collected** | `23` |
| **Passed** | **`23`** (`100%`) |
| **Failed / Skipped** | `0` |
| **Execution Duration** | `46.46s` |

---

## 2. Distinction Between Data Splits & Fresh Predictions

To ensure honest, leakage-free evaluation, three distinct data sources are never mixed:

1. **Training Split (`4,000` rows — `80%` of `06_food_delivery_time.csv`):** Used exclusively to fit imputers, `StandardScaler`, `OneHotEncoder`, and the 4 regression models (`random_state=42`).
2. **Held-Out Test Split (`1,000` rows — `20%` of `06_food_delivery_time.csv`):** Never seen during training or preprocessing fitting; used strictly to measure generalization (`MAE = 3.0704 min`, `RMSE = 3.8642 min`, `R² = 0.9545` for the winning Linear Regression model).
3. **Fresh Manually Entered Prediction Inputs:** Brand-new hypothetical order scenarios passed through `predict_delivery_time()` and the live Streamlit UI (`models/best_model.joblib`) to verify end-to-end inference.

---

## 3. Automated Test Suite Coverage (`tests/test_prediction.py`)

| Category | Test Functions Verified | Outcome |
|---|---|---|
| **Dataset Loading** | `test_load_dataset_missing_file_raises`, `test_load_dataset_empty_file_raises`, `test_load_dataset_valid_csv_strips_headers`, `test_resolve_target_column_missing_raises` | `4 / 4 PASSED` |
| **Preprocessing & Leakage** | `test_cleaning_excludes_id_and_leakage_columns` (verifies `order_id` and post-delivery columns are automatically excluded, duplicates removed, missing values handled) | `1 / 1 PASSED` |
| **Model Loading & Missing Model** | `test_missing_model_handling`, `test_corrupted_metadata_raises`, `test_model_training_and_loading_roundtrip` | `3 / 3 PASSED` |
| **Prediction Functionality** | `test_prediction_returns_valid_structure`, `test_prediction_handles_unseen_category_and_out_of_range_with_warning`, `test_prediction_case_insensitive_category_matching` | `3 / 3 PASSED` |
| **Input Validation** | `test_invalid_input_non_dict_raises`, `test_invalid_input_missing_required_feature_raises`, `test_invalid_input_non_numeric_raises`, `test_invalid_input_nan_inf_bool_raises[nan/inf/-inf/True]`, `test_invalid_input_negative_distance_raises`, `test_invalid_input_order_hour_out_of_bounds_raises[-1/24/99]`, `test_invalid_input_empty_category_raises` | `12 / 12 PASSED` |

---

## 4. Actual Terminal Output (`reports/test_results.txt`)

```text
============================= test session starts =============================
platform win32 -- Python 3.12.10, pytest-8.4.2, pluggy-1.7.0
cachedir: .pytest_cache
rootdir: C:\Users\imman\OneDrive\Documents\bigbucks project\Food_Delivery_Time_Estimation
collected 23 items

tests/test_prediction.py::test_load_dataset_missing_file_raises PASSED   [  4%]
tests/test_prediction.py::test_load_dataset_empty_file_raises PASSED     [  8%]
tests/test_prediction.py::test_load_dataset_valid_csv_strips_headers PASSED [ 13%]
tests/test_prediction.py::test_resolve_target_column_missing_raises PASSED [ 17%]
tests/test_prediction.py::test_cleaning_excludes_id_and_leakage_columns PASSED [ 21%]
tests/test_prediction.py::test_missing_model_handling PASSED             [ 26%]
tests/test_prediction.py::test_corrupted_metadata_raises PASSED          [ 30%]
tests/test_prediction.py::test_model_training_and_loading_roundtrip PASSED [ 34%]
tests/test_prediction.py::test_prediction_returns_valid_structure PASSED [ 39%]
tests/test_prediction.py::test_prediction_handles_unseen_category_and_out_of_range_with_warning PASSED [ 43%]
tests/test_prediction.py::test_prediction_case_insensitive_category_matching PASSED [ 47%]
tests/test_prediction.py::test_invalid_input_non_dict_raises PASSED      [ 52%]
tests/test_prediction.py::test_invalid_input_missing_required_feature_raises PASSED [ 56%]
tests/test_prediction.py::test_invalid_input_non_numeric_raises PASSED   [ 60%]
tests/test_prediction.py::test_invalid_input_nan_inf_bool_raises[nan] PASSED [ 65%]
tests/test_prediction.py::test_invalid_input_nan_inf_bool_raises[inf] PASSED [ 69%]
tests/test_prediction.py::test_invalid_input_nan_inf_bool_raises[-inf] PASSED [ 73%]
tests/test_prediction.py::test_invalid_input_nan_inf_bool_raises[True] PASSED [ 78%]
tests/test_prediction.py::test_invalid_input_negative_distance_raises PASSED [ 82%]
tests/test_prediction.py::test_invalid_input_order_hour_out_of_bounds_raises[-1] PASSED [ 86%]
tests/test_prediction.py::test_invalid_input_order_hour_out_of_bounds_raises[24] PASSED [ 91%]
tests/test_prediction.py::test_invalid_input_order_hour_out_of_bounds_raises[99] PASSED [ 95%]
tests/test_prediction.py::test_invalid_input_empty_category_raises PASSED [100%]

============================= 23 passed in 46.46s =============================
```

---

## 5. Fresh Manually Entered Prediction Examples (`models/best_model.joblib`)

The following brand-new scenarios (not drawn from training or test rows) were evaluated using `src.prediction.predict_delivery_time`:

| Scenario | Prep Time | Distance | Traffic | Weather | Nearby Orders | Order Hour | Predicted Duration | ±Test MAE Range |
|---|---:|---:|---|---|---:|---:|---:|---:|
| **Quick Lunch** | `10.0 min` | `2.5 km` | `low` | `clear` | `2` | `13` | **`17.52 min`** | `14.4 – 20.6 min` |
| **Dinner Rush** | `18.0 min` | `7.5 km` | `medium` | `clear` | `6` | `20` | **`48.98 min`** | `45.9 – 52.0 min` |
| **Stormy Peak** | `25.0 min` | `15.0 km` | `high` | `rain` | `10` | `21` | **`96.32 min`** | `93.3 – 99.4 min` |

*Disclaimer: Predicted delivery durations are ML estimates, not guaranteed arrival times.*
