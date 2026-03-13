"""
data_prep.py — CS 311 Project 1: Gold Price Predictor
Generates a synthetic (but realistic) monthly gold price dataset using
Geometric Brownian Motion and engineers features for ML.
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

DATASET_PATH = "gold_prices.csv"


# ---------------------------------------------------------------------------
# Step 1: Generate / Load dataset
# ---------------------------------------------------------------------------

def generate_synthetic_data(path: str = DATASET_PATH, seed: int = 42) -> pd.DataFrame:
    """
    Simulate monthly gold prices (Jan 2000 – Dec 2022) using Geometric Brownian Motion.

    Parameters reflect historical gold-market dynamics:
      - Starting price: $270/oz  (approximate Jan 2000 spot price)
      - Annual drift (mu): 9.5%  (historical annualized return)
      - Annual volatility (sigma): 15%

    Returns a DataFrame and saves it to *path*.
    """
    np.random.seed(seed)

    n_months = 276          # 23 years × 12 months
    start_price = 270.0     # USD per troy ounce, Jan 2000
    mu = 0.095              # annual drift
    sigma = 0.15            # annual volatility
    dt = 1 / 12             # monthly time step

    # --- Simulate GBM price path ---
    prices = [start_price]
    for _ in range(n_months - 1):
        z = np.random.normal(0, 1)
        next_p = prices[-1] * np.exp((mu - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * z)
        prices.append(next_p)

    dates = pd.date_range(start="2000-01-01", periods=n_months, freq="MS")

    # --- Build OHLCV columns ---
    rows = []
    for date, close in zip(dates, prices):
        noise = np.random.normal(0, 0.012)
        open_p = close * (1 + noise)
        high_p = close * (1 + abs(np.random.normal(0, 0.018)))
        low_p  = close * (1 - abs(np.random.normal(0, 0.018)))
        volume = max(500_000, int(np.random.normal(1_500_000, 250_000)))
        rows.append({
            "Date":   date.strftime("%Y-%m-%d"),
            "Open":   round(open_p, 2),
            "High":   round(max(high_p, open_p, close), 2),
            "Low":    round(min(low_p,  open_p, close), 2),
            "Close":  round(close, 2),
            "Volume": volume,
        })

    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    print(f"[data_prep] Generated {len(df)} rows → saved to '{path}'")
    return df


def load_data(path: str = DATASET_PATH) -> pd.DataFrame:
    """Load the CSV dataset (generate it first if it does not exist)."""
    if not os.path.exists(path):
        print(f"[data_prep] '{path}' not found — generating synthetic data …")
        return generate_synthetic_data(path)
    df = pd.read_csv(path)
    print(f"[data_prep] Loaded {len(df)} rows from '{path}'")
    return df


# ---------------------------------------------------------------------------
# Step 2: Preprocess — engineer features & handle missing values
# ---------------------------------------------------------------------------

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Feature engineering for time-series gold price prediction.

    Features created:
      - Lag prices:         Close at t-1, t-3, t-6 months
      - Moving averages:    3-month, 6-month, 12-month rolling mean
      - Momentum:           % change over 1 month and 3 months
      - Volatility:         3-month rolling standard deviation of Close
      - Calendar features:  Month number (captures seasonality)

    Target:
      - Next_Close: Close price shifted one month into the future
    """
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    # Lag features
    df["Close_lag1"] = df["Close"].shift(1)
    df["Close_lag3"] = df["Close"].shift(3)
    df["Close_lag6"] = df["Close"].shift(6)

    # Moving averages
    df["MA_3"]  = df["Close"].rolling(window=3).mean()
    df["MA_6"]  = df["Close"].rolling(window=6).mean()
    df["MA_12"] = df["Close"].rolling(window=12).mean()

    # Momentum
    df["pct_change_1"] = df["Close"].pct_change(1)
    df["pct_change_3"] = df["Close"].pct_change(3)

    # Volatility
    df["volatility_3"] = df["Close"].rolling(window=3).std()

    # Calendar
    df["Month"] = df["Date"].dt.month

    # Target: predict next month's Close
    df["Next_Close"] = df["Close"].shift(-1)

    # Drop rows with NaN (from rolling / shifting)
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"[data_prep] After feature engineering: {len(df)} rows, {df.shape[1]} columns")
    return df


# ---------------------------------------------------------------------------
# Step 3: Scale & split
# ---------------------------------------------------------------------------

FEATURE_COLS = [
    "Close_lag1", "Close_lag3", "Close_lag6",
    "MA_3", "MA_6", "MA_12",
    "pct_change_1", "pct_change_3",
    "volatility_3", "Month",
]
TARGET_COL = "Next_Close"


def train_test_split_time(df: pd.DataFrame, test_ratio: float = 0.2):
    """
    Temporal train/test split (no random shuffle — preserves time order).
    Returns X_train, X_test, y_train, y_test, and the fitted scaler.
    """
    split_idx = int(len(df) * (1 - test_ratio))
    train = df.iloc[:split_idx]
    test  = df.iloc[split_idx:]

    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(train[FEATURE_COLS])
    X_test  = scaler.transform(test[FEATURE_COLS])
    y_train = train[TARGET_COL].values
    y_test  = test[TARGET_COL].values

    print(f"[data_prep] Train: {len(X_train)} samples | Test: {len(X_test)} samples")
    return X_train, X_test, y_train, y_test, scaler, test


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    raw = load_data()
    featured = engineer_features(raw)
    print(featured[FEATURE_COLS + [TARGET_COL]].head())
    X_tr, X_te, y_tr, y_te, scaler, test_df = train_test_split_time(featured)
    print("Feature matrix shape (train):", X_tr.shape)
