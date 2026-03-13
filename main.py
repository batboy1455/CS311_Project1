"""
main.py — CS 311 Project 1: Gold Price Predictor
Entry point: orchestrates data loading, preprocessing, training, evaluation,
and visualization of predicted vs. historical gold prices.

Run:
    python main.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from data_prep import (
    load_data,
    engineer_features,
    train_test_split_time,
    FEATURE_COLS,
    TARGET_COL,
)
from model import (
    train_model,
    evaluate_model,
    print_feature_importance,
    save_model,
)

PLOTS_DIR = "plots"
MODELS_DIR = "models"


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_results(test_df: pd.DataFrame,
                 y_test: np.ndarray,
                 y_pred: np.ndarray,
                 metrics: dict,
                 save_path: str = None) -> None:
    """
    Plot actual vs. predicted gold prices over the test period.
    Shows RMSE and R² annotations on the chart.
    """
    dates = pd.to_datetime(test_df["Date"].values)

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), gridspec_kw={"height_ratios": [3, 1]})
    fig.suptitle("Gold Price Predictor — Random Forest\nCS 311 Project 1", fontsize=14, y=0.98)

    # --- Top: price overlay ---
    ax = axes[0]
    ax.plot(dates, y_test,  label="Actual Price",    color="#C9A227", linewidth=2)
    ax.plot(dates, y_pred,  label="Predicted Price", color="#2C7BB6", linewidth=1.8,
            linestyle="--", alpha=0.85)
    ax.fill_between(dates, y_test, y_pred,
                    where=(y_pred > y_test), alpha=0.15, color="blue",  label="Over-predicted")
    ax.fill_between(dates, y_test, y_pred,
                    where=(y_pred < y_test), alpha=0.15, color="red",   label="Under-predicted")

    # Metric annotation
    textstr = (f"RMSE : ${metrics['RMSE']:,.2f}\n"
               f"MAE  : ${metrics['MAE']:,.2f}\n"
               f"R²   : {metrics['R2']:.4f}")
    ax.text(0.02, 0.97, textstr, transform=ax.transAxes, fontsize=9,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    ax.set_ylabel("Gold Price (USD / troy oz)")
    ax.legend(loc="upper left", fontsize=8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.grid(True, alpha=0.3)
    ax.set_title("Actual vs. Predicted Monthly Gold Price (Test Set)")

    # --- Bottom: residuals ---
    residuals = y_pred - y_test
    ax2 = axes[1]
    ax2.bar(dates, residuals, color=["#C9A227" if r >= 0 else "#D94F3D" for r in residuals],
            width=20, alpha=0.7)
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_ylabel("Residual (USD)")
    ax2.set_title("Prediction Residuals")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[main] Plot saved → '{save_path}'")

    plt.show()


def print_sample_predictions(test_df: pd.DataFrame,
                             y_test: np.ndarray,
                             y_pred: np.ndarray,
                             n: int = 10) -> None:
    """Print a formatted table of sample predictions vs. actuals."""
    print("\n[main] ── Sample Predictions (first 10 test months) ──────────────")
    print(f"  {'Date':<12} {'Actual ($)':>12} {'Predicted ($)':>14} {'Error ($)':>10}")
    print("  " + "-" * 52)
    for i in range(min(n, len(y_test))):
        date = test_df["Date"].iloc[i]
        actual = y_test[i]
        pred   = y_pred[i]
        err    = pred - actual
        print(f"  {date:<12} {actual:>12.2f} {pred:>14.2f} {err:>+10.2f}")
    print()


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("  CS 311 Project 1 — Gold Price Predictor (Random Forest)")
    print("=" * 60)

    # 1. Load data
    raw_df = load_data()

    # 2. Engineer features
    featured_df = engineer_features(raw_df)

    # 3. Train / test split (temporal — no shuffle)
    X_train, X_test, y_train, y_test, scaler, test_df = train_test_split_time(
        featured_df, test_ratio=0.2
    )

    # 4. Train model
    model = train_model(X_train, y_train, n_estimators=300, max_depth=12)

    # 5. Evaluate
    result  = evaluate_model(model, X_test, y_test)
    y_pred  = result["y_pred"]
    metrics = result["metrics"]

    # 6. Feature importance
    print_feature_importance(model, FEATURE_COLS)

    # 7. Sample predictions
    print_sample_predictions(test_df, y_test, y_pred)

    # 8. Save model
    save_model(model, os.path.join(MODELS_DIR, "rf_gold_model.pkl"))

    # 9. Visualize
    plot_path = os.path.join(PLOTS_DIR, "gold_price_predictions.png")
    plot_results(test_df, y_test, y_pred, metrics, save_path=plot_path)

    print("[main] Pipeline complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
