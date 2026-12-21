"""Estimate a fair price for one stone and judge a quoted price against it."""
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import encode

MODEL = Path(__file__).resolve().parent.parent / "models" / "price_models.joblib"


@dataclass
class Estimate:
    low: float
    mid: float
    high: float

    def verdict(self, quoted: float) -> str:
        if quoted < self.low:
            return "below the usual range: check the certificate before you trust it"
        if quoted > self.high:
            return "above the usual range: there is room to negotiate"
        return "inside the usual range"


def load(path: Path = MODEL):
    if not path.exists():
        raise FileNotFoundError("No trained model yet. Run: python -m src.train")
    return joblib.load(path)


def estimate(models, carat, cut, color, clarity, depth=61.8, table=57.0, x=None, y=None, z=None) -> Estimate:
    # If the measurements are unknown, approximate them from carat for a round brilliant.
    if x is None or y is None or z is None:
        diameter = 6.45 * carat ** (1 / 3)
        x = y = diameter
        z = diameter * depth / 100
    row = pd.DataFrame([dict(carat=carat, cut=cut, color=color, clarity=clarity,
                             depth=depth, table=table, x=x, y=y, z=z)])
    X = encode(row)
    offset = models.get("offset", 0.0)  # calibration margin, in log-price
    mid = float(np.exp(models["mid"].predict(X)[0]))
    lo = float(np.exp(models["low"].predict(X)[0] - offset))
    hi = float(np.exp(models["high"].predict(X)[0] + offset))
    # Quantile models are trained separately, so keep the three numbers in order.
    lo, hi = min(lo, mid), max(hi, mid)
    return Estimate(round(lo), round(mid), round(hi))
