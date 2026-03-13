# CS 311 Project 1 — Gold Price Predictor (Machine Learning)

## Overview
A complete Python ML pipeline that predicts **next-month gold prices** using a
**Random Forest Regressor** trained on historical (synthetic) gold price data.

### Algorithm Choice: Random Forest
- Handles non-linear price dynamics without requiring stationary data
- Ensemble of 300 decision trees → robust against individual noisy trees
- Provides built-in feature importance for interpretability

## Prerequisites
- Python 3.8 or later
- pip

## Installation

```bash
cd CS311_Project1
pip install -r requirements.txt
```

## Running the Pipeline

```bash
python main.py
```

### What happens on first run:
1. `data_prep.py` generates `gold_prices.csv` (276 monthly records, Jan 2000 – Dec 2022)
   using Geometric Brownian Motion with gold-market parameters (9.5% drift, 15% volatility)
2. Features are engineered (lag prices, moving averages, momentum, volatility)
3. Temporal 80/20 train/test split (no shuffle — preserves time order)
4. Random Forest is trained and evaluated
5. Metrics printed to console
6. Trained model saved to `models/rf_gold_model.pkl`
7. Plot saved to `plots/gold_price_predictions.png` and displayed

## Expected Console Output

```
[data_prep] Generated 276 rows → saved to 'gold_prices.csv'
[data_prep] After feature engineering: 263 rows, 17 columns
[data_prep] Train: 210 samples | Test: 53 samples

[model] Training Random Forest Regressor …
[model] Training complete.

[model] ── Evaluation Metrics ──────────────────────
         MSE  (Mean Squared Error):          xxxxx.xx
         RMSE (Root Mean Squared Error):       xxx.xx
         MAE  (Mean Absolute Error):            xx.xx
         R²   (Coefficient of Determination):  0.xxxx
[model] ────────────────────────────────────────────

[model] Feature importances (top 5):
        Close_lag1         0.xxxx  ████████████
        MA_3               0.xxxx  ████████
        ...
```

## File Structure

```
CS311_Project1/
├── main.py           # Pipeline orchestration + visualization
├── data_prep.py      # Data generation, feature engineering, train/test split
├── model.py          # Random Forest training, evaluation, save/load
├── gold_prices.csv   # Auto-generated on first run (276 rows)
├── models/
│   └── rf_gold_model.pkl   # Saved model (created after run)
├── plots/
│   └── gold_price_predictions.png  # Chart (created after run)
├── requirements.txt
└── README.md
```

## Dataset

| Column | Description              |
|--------|--------------------------|
| Date   | First day of each month  |
| Open   | Opening price (USD/oz)   |
| High   | Monthly high (USD/oz)    |
| Low    | Monthly low  (USD/oz)    |
| Close  | Closing price (USD/oz)   |
| Volume | Simulated trading volume |

276 rows — Jan 2000 to Dec 2022.

## Metrics Reference

| Metric | Description |
|--------|-------------|
| MSE    | Mean Squared Error — penalizes large prediction errors |
| RMSE   | Root Mean Squared Error — in same units as price (USD) |
| MAE    | Mean Absolute Error — average absolute prediction error |
| R²     | Coefficient of Determination — 1.0 = perfect prediction |
