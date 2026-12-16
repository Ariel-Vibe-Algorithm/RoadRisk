"""Tests for src.roadrisk_model on a small synthetic accident history."""
import numpy as np
import pandas as pd
import pytest

from src.roadrisk_data import EXPECTED_COLUMNS, build_segment_panel, clean_interurban
from src.roadrisk_model import (
    FEATURES,
    attach_features,
    build_dataset,
    evaluate,
    expected_count,
    fit,
    history_features,
    make_models,
    pr_auc_ceiling,
    predict_cells,
)


def raw_accidents(rows):
    """rows: (pk, year, road, km in CBS units, SHAA slot, weekday, road type)."""
    out = []
    for pk, year, road, km, shaa, weekday, sug in rows:
        r = dict.fromkeys(EXPECTED_COLUMNS, 0)
        r.update(pk_teuna_fikt=pk, SUG_DEREH=sug, KVISH1=road, KM=km, SHNAT_TEUNA=year,
                 HODESH_TEUNA=1, SHAA=shaa, YOM_BASHAVUA=weekday, HUMRAT_TEUNA=3,
                 MEZEG_AVIR=1, YOM_LAYLA=1, SUG_YOM=4)
        out.append(r)
    return pd.DataFrame(out)


@pytest.fixture
def history():
    rng = np.random.default_rng(1)
    rows, pk = [], 0
    for year in range(2020, 2024):
        for _ in range(60):
            pk += 1
            hot = rng.random() < 0.7                       # road 1 km 0-2 is the busy segment
            km = int(rng.integers(0, 20)) if hot else int(rng.integers(20, 100))
            rows.append((pk, year, 1, km, int(rng.integers(61, 72)), int(rng.integers(1, 6)), 4))
    acc, _ = clean_interurban(raw_accidents(rows))
    return build_segment_panel(acc), acc


def test_features_use_only_earlier_years(history):
    panel, acc = history
    base = build_dataset(panel, acc, [2022])
    # Change everything that happened in 2022 and later: 2022 features must not move
    acc2 = acc.copy()
    acc2.loc[acc2["year"] >= 2022, "segment"] = "1-8"
    acc2.loc[acc2["year"] >= 2022, "is_junction"] = 1
    panel2 = panel.copy()
    panel2.loc[panel2["year"] >= 2022, "accidents"] = 5
    changed = build_dataset(panel2, acc2, [2022])
    pd.testing.assert_frame_equal(base[FEATURES], changed[FEATURES])


def test_first_year_has_no_history(history):
    panel, acc = history
    with pytest.raises(ValueError, match="no history"):
        build_dataset(panel, acc, [2020])


def test_neighbour_rate_and_baseline_feature(history):
    panel, acc = history
    h = history_features(panel, acc, [2020, 2021])
    seg = h["seg"]
    assert seg.loc["1-2", "neigh_rate"] == pytest.approx((seg.loc["1-0", "seg_rate"] + seg.loc["1-4", "seg_rate"]) / 2)
    # The first segment has only one neighbour (km 2), and its rate is used alone
    assert seg.loc["1-0", "neigh_rate"] == pytest.approx(seg.loc["1-2", "seg_rate"])
    rows = attach_features(panel[panel["year"] == 2022], h)
    assert np.allclose(rows["base_rate"], rows["seg_rate"] * rows["profile"])


def test_evaluate_perfect_ranking_and_counts():
    counts = np.array([0, 0, 1, 0, 2])
    lam = np.array([0.01, 0.02, 1.0, 0.03, 2.0])
    r = evaluate(counts, lam)
    assert r["pr_auc"] == pytest.approx(1.0)
    assert r["roc_auc"] == pytest.approx(1.0)
    assert r["predicted_over_actual"] == pytest.approx(lam.sum() / 3)


def test_pr_auc_ceiling_reflects_chance_and_heterogeneity():
    flat = np.full(5000, 0.05)                         # every cell the same risk
    mixed = np.r_[np.full(4900, 0.001), np.full(100, 3.0)]  # a few cells far riskier
    assert pr_auc_ceiling(flat) == pytest.approx(1 - np.exp(-0.05), abs=0.02)   # ~ random guess
    assert pr_auc_ceiling(mixed) > 0.8
    assert pr_auc_ceiling(flat, extra_sd=1.0) > pr_auc_ceiling(flat)


@pytest.mark.parametrize("name", list(make_models()))
def test_models_fit_and_rank_the_busy_segment_first(history, name):
    panel, acc = history
    train = build_dataset(panel, acc, [2021, 2022])
    test = build_dataset(panel, acc, [2023])
    lam = expected_count(fit(make_models()[name], train), test)
    assert (lam >= 0).all() and len(lam) == len(test)
    by_seg = pd.Series(lam, index=test["segment"]).groupby(level=0).sum()
    assert by_seg.idxmax() == "1-0"


def test_predict_cells_from_bundle_only(history):
    panel, acc = history
    years = [2020, 2021, 2022, 2023]
    model = fit(make_models()["Gradient boosting (Poisson)"], build_dataset(panel, acc, [2021, 2022, 2023]))
    bundle = {"pipeline": model, "history": history_features(panel, acc, years),
              "days_per_year": {0: 261.0, 1: 52.2, 2: 52.2}}
    cells = predict_cells(bundle, road=1)
    assert len(cells) == panel["segment"].nunique() * 8 * 3
    assert cells["p_any"].between(0, 1).all()
    assert (cells["expected_per_year"] >= 0).all()
