"""
model.py — CS 311 Project 1: Gold Price Predictor
Trains a Random Forest Regressor and evaluates it with standard regression metrics.
"""

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import os


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_model(X_train: np.ndarray, y_train: np.ndarray,
                n_estimators: int = 200,
                max_depth: int = 10,
                random_state: int = 42) -> RandomForestRegressor:
    """
    Train a Random Forest Regressor on the provided feature matrix.

    Random Forest was chosen because:
      - Handles non-linear relationships between price lags and future price.
      - Robust to outliers (ensemble of decision trees).
      - Built-in feature importance for interpretability.
      - No assumption of price stationarity (unlike ARIMA).
    """
    print("\n[model] Training Random Forest Regressor …")
    print(f"        n_estimators={n_estimators}, max_depth={max_depth}, "
          f"random_state={random_state}")

    rf = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1,            # use all CPU cores
    )
    rf.fit(X_train, y_train)
    print("[model] Training complete.")
    return rf


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_model(model: RandomForestRegressor,
                   X_test: np.ndarray,
                   y_test: np.ndarray) -> dict:
    """
    Generate predictions and calculate MSE, RMSE, MAE, and R² metrics.
    Returns a dict with predictions and metrics.
    """
    y_pred = model.predict(X_test)

    mse  = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae  = mean_absolute_error(y_test, y_pred)
    r2   = r2_score(y_test, y_pred)

    metrics = {
        "MSE":  round(mse,  4),
        "RMSE": round(rmse, 4),
        "MAE":  round(mae,  4),
        "R2":   round(r2,   4),
    }

    print("\n[model] ── Evaluation Metrics ──────────────────────")
    print(f"         MSE  (Mean Squared Error):          {mse:>10.2f}")
    print(f"         RMSE (Root Mean Squared Error):     {rmse:>10.2f}")
    print(f"         MAE  (Mean Absolute Error):         {mae:>10.2f}")
    print(f"         R²   (Coefficient of Determination):{r2:>10.4f}")
    print("[model] ────────────────────────────────────────────\n")

    return {"y_pred": y_pred, "metrics": metrics}


# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------

def print_feature_importance(model: RandomForestRegressor, feature_names: list) -> None:
    """Display the top-5 most important features by Gini impurity reduction."""
    importances = model.feature_importances_
    pairs = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)
    print("[model] Feature importances (top 5):")
    for name, score in pairs[:5]:
        bar = "█" * int(score * 40)
        print(f"        {name:<18} {score:.4f}  {bar}")
    print()


# ---------------------------------------------------------------------------
# Save / load
# ---------------------------------------------------------------------------

def save_model(model: RandomForestRegressor, path: str = "models/rf_gold_model.pkl") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"[model] Model saved → '{path}'")


def load_model(path: str = "models/rf_gold_model.pkl") -> RandomForestRegressor:
    model = joblib.load(path)
    print(f"[model] Model loaded from '{path}'")
    return model


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import numpy as np
    rng = np.random.default_rng(0)
    X_tr = rng.random((200, 10))
    y_tr = rng.random(200) * 1000 + 500
    X_te = rng.random((40, 10))
    y_te = rng.random(40) * 1000 + 500

    model = train_model(X_tr, y_tr, n_estimators=50)
    result = evaluate_model(model, X_te, y_te)
    print_feature_importance(model, [f"feat_{i}" for i in range(10)])
