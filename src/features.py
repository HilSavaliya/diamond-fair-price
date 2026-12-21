"""Turn the raw diamonds table into numbers a model can use.

The three quality grades (cut, color, clarity) have a natural order,
so they become integers instead of one-hot columns.
"""
import pandas as pd

CUT = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
COLOR = ["J", "I", "H", "G", "F", "E", "D"]          # J is the most tinted, D is colourless
CLARITY = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]

FEATURES = ["carat", "cut", "color", "clarity", "depth", "table", "x", "y", "z"]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows that can't be real stones (a side length of 0 mm, or absurd sizes)."""
    df = df.copy()
    bad = (df[["x", "y", "z"]] <= 0).any(axis=1) | (df[["y", "z"]] > 30).any(axis=1)
    return df.loc[~bad].reset_index(drop=True)


def encode(df: pd.DataFrame) -> pd.DataFrame:
    """Map the grade names to their rank. Unknown grades raise an error."""
    out = df[FEATURES].copy()
    for col, order in (("cut", CUT), ("color", COLOR), ("clarity", CLARITY)):
        ranks = out[col].map({name: i for i, name in enumerate(order)})
        if ranks.isna().any():
            unknown = sorted(out.loc[ranks.isna(), col].astype(str).unique())
            raise ValueError(f"Unknown {col} grade(s): {unknown}")
        out[col] = ranks.astype(int)
    return out.astype(float)
