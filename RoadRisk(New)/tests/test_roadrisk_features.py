"""Tests for the model-improvement features and harness (no network, synthetic data)."""
import numpy as np
import pandas as pd
import pytest

from src.roadrisk_data import build_segment_panel, clean_interurban
from src.roadrisk_experiments import Arm, bootstrap_gains, calibrate, fit_predict
from src.roadrisk_features import EXTRA_NUM, build_extended, extended_history, gamma_poisson_shrink
from src.roadrisk_model import NUM_FEATURES
from tests.test_roadrisk_model import raw_accidents


@pytest.fixture
def history():
    rng = np.random.default_rng(2)
    rows, pk = [], 0
    for year in range(2018, 2024):
        for _ in range(80):
            pk += 1
            hot = rng.random() < 0.6
            road = 1 if rng.random() < 0.7 else 2
            km = int(rng.integers(0, 20)) if hot else int(rng.integers(20, 100))
            rows.append((pk, year, road, km, int(rng.integers(1, 97)), int(rng.integers(1, 8)), 4))
    raw = raw_accidents(rows)
    raw["X"] = 200000 + raw["KM"] * 100.0
    raw["Y"] = 600000 + raw["KVISH1"] * 3000.0
    raw["MEHIRUT_MUTERET"] = rng.integers(0, 9, len(raw))
    raw["ROHAV"] = rng.integers(0, 6, len(raw))
    acc, _ = clean_interurban(raw)
    return build_segment_panel(acc), acc


def test_extended_features_use_only_earlier_years(history):
    panel, acc = history
    rows = build_extended(panel, acc, [2022], first_hist=2018)
    # Change everything from 2022 on: the 2022 rows' features must not move
    p2 = panel.copy()
    p2.loc[p2["year"] >= 2022, "accidents"] = 7
    a2 = acc.copy()
    a2.loc[a2["year"] >= 2022, ["MEHIRUT_MUTERET", "RAV_MASLUL", "ROHAV", "severe"]] = 1
    rows2 = build_extended(p2, a2, [2022], first_hist=2018)
    cols = NUM_FEATURES + EXTRA_NUM
    pd.testing.assert_frame_equal(rows[cols], rows2[cols])


def test_window_limits_history(history):
    panel, acc = history
    full = build_extended(panel, acc, [2023], first_hist=2018)
    win = build_extended(panel, acc, [2023], first_hist=2018, window=2)
    assert (full["n_hist_years"] == 5).all() and (win["n_hist_years"] == 2).all()
    # with a 2-year window, only 2021-2022 count
    p2 = panel.copy()
    p2.loc[p2["year"] <= 2020, "accidents"] = 0
    win2 = build_extended(p2, acc, [2023], first_hist=2018, window=2)
    np.testing.assert_allclose(win["seg_rate"], win2["seg_rate"])


def test_recency_weights_favour_recent_years(history):
    panel, acc = history
    h_eq = extended_history(panel, acc, list(range(2018, 2023)))
    h_w = extended_history(panel, acc, list(range(2018, 2023)), half_life=1)
    seg = "1-0"
    recent = panel[(panel["segment"] == seg) & (panel["year"] == 2022)]["accidents"].sum() / 365
    assert abs(h_w["seg"].loc[seg, "seg_rate"] - recent) < abs(h_eq["seg"].loc[seg, "seg_rate"] - recent)


def test_gamma_poisson_shrink():
    prior = np.array([1.0, 1.0, 1.0, 1.0])
    n = np.array([0, 2, 10, 40])
    # small exposure: pulled to the prior; huge exposure: close to the raw rate
    small, _ = gamma_poisson_shrink(n, np.full(4, 2.0), prior)
    assert np.all(np.abs(small - 1) < np.abs(n / 2 - 1) + 1e-12)
    big, _ = gamma_poisson_shrink(n * 1000, np.full(4, 2000.0), prior)
    np.testing.assert_allclose(big, n / 2, rtol=0.05, atol=0.01)


def test_calibrate_uses_earlier_years_only(history):
    panel, _ = history
    lam = np.ones(100)
    a = calibrate(lam, panel[panel["year"] < 2023], 2023, "level")
    p2 = panel.copy()
    p2.loc[p2["year"] == 2023, "accidents"] = 999
    b = calibrate(lam, p2[p2["year"] < 2023], 2023, "level")
    np.testing.assert_allclose(a, b)
    days_2023 = 365
    assert np.isclose(a.sum(), panel.query("year == 2022")["accidents"].sum() / 365 * days_2023)


def test_bootstrap_same_model_has_zero_gain(history):
    panel, acc = history
    val = build_extended(panel, acc, [2023], first_hist=2018)
    lam = (val["base_rate"] * val["n_days"]).to_numpy()
    g = bootstrap_gains(val, lam, lam, n=20)
    assert g["pr_auc_gain"]["mean"] == 0 and g["deviance_reduction"]["mean"] == 0


def test_chrono_early_stopping_runs(history):
    panel, acc = history
    train = build_extended(panel, acc, [2020, 2021, 2022], first_hist=2018)
    val = build_extended(panel, acc, [2023], first_hist=2018)
    arm = Arm("t", "t", list(NUM_FEATURES) + EXTRA_NUM, early_stop="chrono",
              hgb_params=dict(min_samples_leaf=20))
    lam, info = fit_predict("hgb", arm, train, val)
    assert len(lam) == len(val) and np.all(lam >= 0)
    assert "chrono_n_iter" in info and info["n_iter"] == max(info["chrono_n_iter"], 10)


def test_by_unit_coarser_units_and_top_share():
    from src.roadrisk_experiments import UNITS, by_unit
    rows = pd.DataFrame([(s, b, d) for s in ("1-0", "1-2") for b in range(8) for d in range(3)],
                        columns=["segment", "block", "day_type"])
    rows["accidents"] = 0
    rows.loc[(rows["segment"] == "1-0") & (rows["block"] == 3) & (rows["day_type"] == 0), "accidents"] = 2
    lam = np.where(rows["segment"] == "1-0", 0.2, 0.01)
    out = by_unit(rows, lam)
    assert set(UNITS) <= set(out)
    assert out["segment x year"]["share_with_accident"] == 0.5
    assert out["segment x year"]["pr_auc"] == 1.0                  # the risky segment had the accident
    assert out["segment x block x day type"]["share_with_accident"] == 1 / 48
    assert out["share_of_accidents_in_top_cells"]["20%"] <= 1.0
