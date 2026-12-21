import pandas as pd
import pytest

from src.features import clean, encode
from src.predict import MODEL, Estimate, estimate, load


def test_clean_drops_impossible_stones():
    df = pd.DataFrame({"x": [4.0, 0.0], "y": [4.0, 4.0], "z": [2.5, 2.5]})
    assert len(clean(df)) == 1


def test_encode_rejects_unknown_grade():
    row = pd.DataFrame([dict(carat=1, cut="Perfect", color="G", clarity="VS1",
                             depth=61, table=57, x=6, y=6, z=4)])
    with pytest.raises(ValueError, match="cut"):
        encode(row)


def test_verdict_edges():
    e = Estimate(low=900, mid=1000, high=1200)
    assert "below" in e.verdict(800)
    assert "inside" in e.verdict(1000)
    assert "above" in e.verdict(1500)


def test_bigger_stone_costs_more():
    if not MODEL.exists():
        from src.train import main as train
        train()
    m = load()
    small = estimate(m, 0.5, "Ideal", "G", "VS1")
    big = estimate(m, 1.5, "Ideal", "G", "VS1")
    assert big.mid > small.mid
    assert small.low <= small.mid <= small.high
