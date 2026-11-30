"""Tests for src.roadrisk_severity on a small synthetic accident history."""
import numpy as np
import pandas as pd
import pytest

from src.roadrisk_data import build_segment_panel, clean_interurban
from src.roadrisk_severity import (
    FEATURES,
    build_dataset,
    evaluate,
    fit,
    history_features,
    make_models,
    predict_proba,
    predict_severity,
    shift_to_level,
    shrink,
)


def test_shift_to_level_keeps_ranking_and_hits_target():
    p = np.array([0.2, 0.5, 0.6, 0.9])
    w = np.array([1.0, 2.0, 3.0, 4.0])
    q = shift_to_level(p, w, 0.4)
    assert np.average(q, weights=w) == pytest.approx(0.4, abs=1e-6)
    assert (np.argsort(q) == np.argsort(p)).all()
    assert (q < p).all()                                         # the level went down for everyone
from tests.test_roadrisk_model import raw_accidents


@pytest.fixture
def history():
    """Road 1, km 0-100. Km 0-20 (segments 1-0 ... 1-18) is open road where most accidents are
    severe; the rest are mostly light. 300 accidents a year, 2020-2023 (enough rows for the
    gradient boosting leaves of 100)."""
    rng = np.random.default_rng(2)
    rows, sev, pk = [], [], 0
    for year in range(2020, 2024):
        for _ in range(300):
            pk += 1
            open_road = rng.random() < 0.4
            km = int(rng.integers(0, 200)) if open_road else int(rng.integers(200, 1000))
            rows.append((pk, year, 1, km, int(rng.integers(1, 96)), int(rng.integers(1, 8)), 4))
            sev.append(1 if rng.random() < (0.8 if open_road else 0.15) else 3)
    raw = raw_accidents(rows)
    raw["HUMRAT_TEUNA"] = sev
    acc, _ = clean_interurban(raw)
    return build_segment_panel(acc), acc


def test_shrink_pulls_small_samples_to_the_prior():
    assert shrink(0, 0, 0.3, 5) == pytest.approx(0.3)            # no history: the prior
    assert shrink(1, 1, 0.3, 5) == pytest.approx(2.5 / 6)        # one severe accident: a little above
    assert shrink(100, 100, 0.3, 5) > 0.95                       # lots of history: the data


def test_features_use_only_earlier_years(history):
    panel, acc = history
    base = build_dataset(panel, acc, [2022], k=5)
    acc2 = acc.copy()
    later = acc2["year"] >= 2022
    acc2.loc[later, "severe"] = 1 - acc2.loc[later, "severe"]
    acc2.loc[later, "is_junction"] = 1
    changed = build_dataset(panel, acc2, [2022], k=5)
    pd.testing.assert_frame_equal(base[FEATURES], changed[FEATURES])
    assert not base["severe"].equals(changed["severe"])          # only the target moved


def test_first_year_has_no_history(history):
    panel, acc = history
    with pytest.raises(ValueError, match="no history"):
        build_dataset(panel, acc, [2020], k=5)


def test_history_covers_every_segment_and_neighbours(history):
    panel, acc = history
    h = history_features(panel, acc, [2020, 2021], k=5)
    seg = h["seg"]
    assert set(seg.index) == set(panel["segment"])
    ha = acc[acc["year"].isin([2020, 2021])]
    assert h["prior"] == pytest.approx(ha["severe"].mean())
    assert h["prev_year_share"] == pytest.approx(ha.loc[ha["year"] == 2021, "severe"].mean())
    # Neighbours of 1-2 are 1-0 and 1-4, pooled
    n = seg.loc[["1-0", "1-4"], "n"].sum()
    s = seg.loc[["1-0", "1-4"], "sev"].sum()
    assert seg.loc["1-2", "neigh_severe_share"] == pytest.approx(shrink(s, n, h["prior"], 5))


def test_evaluate_perfect_ranking():
    r = evaluate([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert r["pr_auc"] == pytest.approx(1.0) and r["roc_auc"] == pytest.approx(1.0)
    assert r["actual_share"] == pytest.approx(0.5)


@pytest.mark.parametrize("name", list(make_models()))
def test_models_find_the_severe_stretch(history, name):
    panel, acc = history
    train = build_dataset(panel, acc, [2021, 2022], k=5)
    test = build_dataset(panel, acc, [2023], k=5)
    p = predict_proba(fit(make_models()[name], train), test)
    assert ((p >= 0) & (p <= 1)).all()
    open_road = test["segment_start_km"] < 20
    assert p[open_road].mean() > p[~open_road].mean() + 0.2


@pytest.mark.parametrize("use_model", [True, False])
def test_predict_severity_from_bundle_only(history, use_model):
    panel, acc = history
    model = fit(make_models()["Logistic regression"], build_dataset(panel, acc, [2021, 2022, 2023], k=5))
    h = history_features(panel, acc, [2020, 2021, 2022, 2023], k=5)
    bundle = {"pipeline": model, "history": h, "model_used_in_app": use_model}
    cells = pd.DataFrame([(s, b, d) for s in h["seg"].index for b in range(8) for d in range(3)],
                         columns=["segment", "block", "day_type"])
    p = predict_severity(bundle, cells)
    assert len(p) == len(cells) and ((p >= 0) & (p <= 1)).all()
    if not use_model:                                            # baseline: the segment's shrunk share
        assert np.allclose(p, cells["segment"].map(h["seg"]["seg_severe_share"]))
