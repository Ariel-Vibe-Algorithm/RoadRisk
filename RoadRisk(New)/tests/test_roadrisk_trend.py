"""Tests for src.roadrisk_trend (how to follow the rising trend of severe accidents)."""
import numpy as np
import pandas as pd
import pytest

from src.roadrisk_data import day_type_counts
from src.roadrisk_model import FEATURES
from src.roadrisk_trend import build, calibrate, severe_panel, target_rate, weighted_history


@pytest.fixture
def data():
    """Two segments on road 1; accidents grow every year on segment 1-0."""
    rows = []
    for year in range(2015, 2021):
        for i in range(year - 2013):                       # 2 in 2015 ... 7 in 2020
            rows.append(("1-0", year, i % 8, 0, 0))
        rows.append(("1-2", year, 3, 1, 1))
    acc = pd.DataFrame(rows, columns=["segment", "year", "block", "day_type", "is_junction"])
    segs = pd.DataFrame({"segment": ["1-0", "1-2"], "road": 1, "segment_start_km": [0, 2]})
    p = severe_panel(acc.assign(held_out=False), segs)
    return p[p["year"] <= 2020], acc


def test_panel_counts_every_accident_and_has_zeros(data):
    p, acc = data
    assert p["accidents"].sum() == len(acc)
    assert (p["accidents"] == 0).mean() > 0.5
    assert len(p) == 2 * 6 * 8 * 3


def test_equal_weights_match_m3_and_decay_favours_recent_years(data):
    p, acc = data
    hist = [2015, 2016, 2017, 2018, 2019]
    equal = weighted_history(p, acc, hist, None)["seg"]
    decay = weighted_history(p, acc, hist, 1)["seg"]
    days = sum(sum(day_type_counts(y).values()) for y in hist)
    assert equal.loc["1-0", "seg_rate"] == pytest.approx((2 + 3 + 4 + 5 + 6) / days)
    assert decay.loc["1-0", "seg_rate"] > equal.loc["1-0", "seg_rate"]      # growth: recent years higher


def test_features_use_only_earlier_years(data):
    p, acc = data
    base = build(p, acc, [2019], 2)
    p2 = p.copy()
    p2.loc[p2["year"] >= 2019, "accidents"] = 9
    acc2 = acc.copy()
    acc2.loc[acc2["year"] >= 2019, "is_junction"] = 1
    pd.testing.assert_frame_equal(base[FEATURES], build(p2, acc2, [2019], 2)[FEATURES])


def test_target_rate_level_and_trend_use_earlier_years(data):
    p, _ = data
    per_day = {y: p.loc[p["year"] == y, "accidents"].sum() / sum(day_type_counts(y).values()) for y in range(2015, 2020)}
    assert target_rate(p, 2020, "none") is None
    assert target_rate(p, 2020, "level") == pytest.approx(per_day[2019])
    assert target_rate(p, 2020, "trend") > per_day[2019]                    # growing series
    p2 = p.copy()
    p2.loc[p2["year"] == 2020, "accidents"] = 100
    assert target_rate(p2, 2020, "trend") == pytest.approx(target_rate(p, 2020, "trend"))


def test_calibrate_sets_the_total_and_keeps_ratios():
    rows = pd.DataFrame({"year": [2023, 2023, 2023]})
    lam = np.array([1.0, 2.0, 3.0])
    out = calibrate(lam, rows, 0.01)
    assert out.sum() == pytest.approx(0.01 * 365)
    assert np.allclose(out / out.sum(), lam / lam.sum())
    assert calibrate(lam, rows, None) is lam
