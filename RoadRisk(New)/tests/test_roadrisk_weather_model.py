"""Tests for src.roadrisk_weather_model (weather experiment) on tiny synthetic data."""
import numpy as np
import pandas as pd
import pytest

from src.roadrisk_weather_model import MAX_DRY_DAYS, block_weather, build_panel, day_type_of


def hourly(cell, start, days, rain_on=()):
    t = pd.date_range(start, periods=24 * days, freq="h")
    rain = [2.0 if (ts.normalize() in rain_on and ts.hour == 13) else 0.0 for ts in t]
    return pd.DataFrame({"cell": cell, "time": t, "precipitation": rain, "temperature_2m": 20.0,
                         "relative_humidity_2m": 50.0, "wind_gusts_10m": 10.0, "cloud_cover": 30.0})


def test_block_weather_rain_and_days_since_rain():
    rainy = pd.Timestamp("2020-01-03")
    b = block_weather(hourly("c1", "2020-01-01", 6, rain_on=[rainy]))
    assert len(b) == 6 * 8
    day = b.set_index(["date", "block"])
    assert day.loc[(rainy, 4), "rain_mm"] == pytest.approx(2.0)          # 13:00 is in block 12-15
    assert day.loc[(rainy, 0), "rain_mm"] == 0
    # Before any rain: the cap. The rainy day itself counts the PREVIOUS rain only.
    assert day.loc[(pd.Timestamp("2020-01-02"), 0), "days_since_rain"] == MAX_DRY_DAYS
    assert day.loc[(rainy, 0), "days_since_rain"] == MAX_DRY_DAYS
    assert day.loc[(pd.Timestamp("2020-01-04"), 0), "days_since_rain"] == 1
    assert day.loc[(pd.Timestamp("2020-01-06"), 0), "days_since_rain"] == 3


def test_day_type_of_matches_cbs_day_types():
    d = pd.Series(pd.to_datetime(["2026-12-04", "2026-12-05", "2026-12-06"]))   # Fri, Sat, Sun
    assert day_type_of(d).tolist() == [1, 2, 0]


def test_exposure_uses_only_earlier_years():
    w = block_weather(pd.concat([hourly("c1", "2015-01-01", 365 * 3 + 1)]))
    loc = pd.DataFrame({"segment": ["1-0"], "cell": ["c1"]})

    def accidents(n_2017):
        rows = [(pd.Timestamp("2015-03-01 10:00"),)] * 5 + [(pd.Timestamp("2017-03-01 10:00"),)] * n_2017
        a = pd.DataFrame(rows, columns=["ts"])
        a["date"], a["block"], a["year"] = a["ts"].dt.normalize(), a["ts"].dt.hour // 3, a["ts"].dt.year
        a["segment"] = "1-0"
        return a

    p1 = build_panel(accidents(1), loc, w)
    p2 = build_panel(accidents(50), loc, w)                 # change 2017 only
    first = p1[p1["year"] <= 2017].reset_index(drop=True)
    second = p2[p2["year"] <= 2017].reset_index(drop=True)
    assert np.allclose(first["base"], second["base"])       # 2016-2017 exposure unchanged
    assert p1["year"].min() == 2016                         # 2015 is history only
    assert p2.loc[p2["year"] == 2017, "y"].sum() == 50      # the target did change
