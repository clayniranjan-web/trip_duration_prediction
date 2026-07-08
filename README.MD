# NYC Taxi Trip Duration — XGBoost Regression with Hyperparameter Tuning

Predicting NYC taxi trip duration using XGBoost, with a focus on hyperparameter tuning via k-fold cross-validation.

## Problem

Given pickup/dropoff location, time, and trip metadata, predict how long a taxi trip will take (in seconds).

**Dataset:** [NYC Taxi Trip Duration](https://www.kaggle.com/datasets/yasserh/nyc-taxi-trip-duration) (Kaggle), ~1.4M rows.

## Project structure

```
01_eda_cleaning.ipynb   → load, explore, clean, engineer features, save cleaned data
02_modeling.ipynb       → encode, split, train baseline, tune hyperparameters, evaluate
```

## EDA and cleaning

- **Target (`trip_duration`) outliers:** removed trips under 10 seconds and above the 99th percentile — the raw distribution showed a smooth taper up to ~99th percentile, then jumped to a disconnected cluster around 24 hours, clearly logging errors rather than real trips.
- **Geographic outliers:** filtered pickup/dropoff coordinates to a realistic NYC bounding box, removing GPS errors placing trips far outside the city.
- **Passenger count:** removed 0-passenger rows (physically invalid) and >6 (exceeds standard taxi capacity).
- **Leakage check:** dropped `dropoff_datetime` — combined with `pickup_datetime`, it directly reconstructs the target variable.

## Feature engineering

Built only what was justified by the data, not by convention:

| Feature | Why |
|---|---|
| `distance_km` (haversine) | Strongest expected predictor — straight-line distance between pickup and dropoff |
| `hour` | Captures rush-hour vs. off-peak traffic patterns |
| `day_of_week` | Captures weekday vs. weekend traffic differences |
| `month` | Captures seasonal effects |

## Modeling

- **Model:** XGBoost Regressor (tree-based — no scaling needed, minimal encoding needed)
- **Encoding:** only `store_and_fwd_flag` required conversion (binary Y/N → 0/1); `vendor_id`, `hour`, `day_of_week`, `month` were left as raw integers, since tree splits don't require true ordinal/numeric meaning the way linear models do
- **Split:** 80/20 train-test
- **Tuning:** `RandomizedSearchCV` with 5-fold CV, searching `n_estimators`, `max_depth`, `learning_rate`, `subsample`

## Results

| Model | RMSE (seconds) | R² |
|---|---|---|
| Baseline (default hyperparameters) | 257.75 | 0.797 |
| Tuned — search on 200k-row subsample | 269.27 | 0.780 |
| **Tuned — search on 500k-row subsample** | **243.89** | **0.820** |

**Best hyperparameters:** `n_estimators=500`, `max_depth=9`, `learning_rate=0.1`, `subsample=1.0`

### A finding worth documenting: subsample size for tuning matters

The first tuning pass searched hyperparameters on a 200k-row subsample (for tractable runtime on a 1.4M-row dataset). The resulting parameters *underperformed* the untuned baseline when retrained on the full training set — a sign of overfitting to the smaller sample rather than finding parameters that generalize.

Increasing the tuning subsample to 500k rows produced hyperparameters that held up on the full dataset, giving a genuine ~5.4% RMSE reduction over baseline. The lesson: a hyperparameter search is only as good as how representative its search data is of the full dataset — too small a sample can actively mislead the search toward overfit-prone settings.

## Feature importance (final tuned model)

| Feature | Importance |
|---|---|
| `distance_km` | 0.761 |
| `hour` | 0.069 |
| `day_of_week` | 0.050 |
| `dropoff_latitude` | 0.032 |
| `dropoff_longitude` | 0.021 |
| `pickup_longitude` | 0.020 |
| `pickup_latitude` | 0.018 |
| `month` | 0.017 |
| `vendor_id` | 0.005 |
| `store_and_fwd_flag` | 0.004 |
| `passenger_count` | 0.004 |

Distance dominates, as expected. Raw pickup/dropoff coordinates were tested for removal (since `distance_km` is derived from them) but empirically improved performance when kept — a case where feature importance percentages alone didn't fully capture their contribution; a controlled train/test comparison did.

## Tools

Python, pandas, NumPy, XGBoost, scikit-learn, Seaborn, Matplotlib.