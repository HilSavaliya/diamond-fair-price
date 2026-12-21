"""Train the price models and print how well they do on held-out stones.

Run:  python -m src.train
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from src.features import clean, encode

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "diamonds.csv"
DATA_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/diamonds.csv"
MODEL = ROOT / "models" / "price_models.joblib"
REPORT = ROOT / "models" / "metrics.json"

# Lower and upper edge of the "fair range": 80% of real prices should fall inside it.
LOW_Q, HIGH_Q = 0.10, 0.90


def gbm(**kw):
    return HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, random_state=42, **kw)


def load_data() -> pd.DataFrame:
    if not DATA.exists():
        DATA.parent.mkdir(exist_ok=True)
        pd.read_csv(DATA_URL).to_csv(DATA, index=False)
    return pd.read_csv(DATA)


def main():
    df = clean(load_data())
    X, y = encode(df), np.log(df["price"])  # prices span $300 to $18,000, so learn the log
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    # Baseline: a straight line on log(carat) plus the grades.
    lin_cols = ["carat", "cut", "color", "clarity"]
    lin_tr = X_tr[lin_cols].assign(carat=np.log(X_tr["carat"]))
    lin_te = X_te[lin_cols].assign(carat=np.log(X_te["carat"]))
    baseline = LinearRegression().fit(lin_tr, y_tr)

    mid = gbm(loss="squared_error").fit(X_tr, y_tr)

    # The range: fit the 10th/90th percentile models on 3/4 of the training data, then use the
    # last 1/4 to measure how often they miss and widen the range by exactly that much
    # (conformalized quantile regression). Without this step the range was too narrow.
    X_fit, X_cal, y_fit, y_cal = train_test_split(X_tr, y_tr, test_size=0.25, random_state=7)
    low = gbm(loss="quantile", quantile=LOW_Q).fit(X_fit, y_fit)
    high = gbm(loss="quantile", quantile=HIGH_Q).fit(X_fit, y_fit)
    misses = np.maximum(low.predict(X_cal) - y_cal, y_cal - high.predict(X_cal))
    n = len(misses)
    offset = float(np.quantile(misses, np.ceil((n + 1) * (HIGH_Q - LOW_Q)) / n, method="higher"))

    price = np.exp(y_te)

    def scores(pred_log):
        p = np.exp(pred_log)
        return {
            "mae_usd": round(float(np.mean(np.abs(p - price))), 1),
            "median_pct_error": round(float(np.median(np.abs(p - price) / price) * 100), 2),
        }

    raw_lo, raw_hi = np.exp(low.predict(X_te)), np.exp(high.predict(X_te))
    lo, hi = np.exp(low.predict(X_te) - offset), np.exp(high.predict(X_te) + offset)
    metrics = {
        "rows_used": int(len(df)),
        "test_rows": int(len(X_te)),
        "baseline_linear": scores(baseline.predict(lin_te)),
        "gradient_boosting": scores(mid.predict(X_te)),
        "fair_range_coverage_pct_before_calibration": round(float(np.mean((price >= raw_lo) & (price <= raw_hi)) * 100), 1),
        "fair_range_coverage_pct": round(float(np.mean((price >= lo) & (price <= hi)) * 100), 1),
        "fair_range_median_width_pct": round(float(np.median((hi - lo) / price) * 100), 1),
    }

    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump({"mid": mid, "low": low, "high": high, "offset": offset}, MODEL)
    REPORT.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
