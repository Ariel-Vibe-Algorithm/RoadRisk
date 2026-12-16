"""Smoke tests: the RoadRisk app renders and reacts to its controls, from the saved model only."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    not (ROOT / "models" / "roadrisk_severe_model.joblib").exists(),
    reason="model not trained (run python -m src.roadrisk_severe_model)",
)


def run_app():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_app_renders_all_tabs():
    at = run_app()
    assert len(at.tabs) == 3
    assert any("PR-AUC" in m.value for m in at.markdown)
    assert any("כמה גבוה אפשר" in s.value for s in at.subheader)  # the PR-AUC ceiling section


def test_changing_controls_updates_the_reading():
    at = run_app()
    before = at.metric[0].value
    at.radio(key="day").set_value(2).run()
    at.select_slider(key="block").set_value(1).run()
    assert not at.exception
    assert at.metric[0].value != before                  # Saturday 03-06 differs from Sun-Thu 15-18


def test_switching_road_lists_that_roads_segments():
    import joblib
    seg = joblib.load(ROOT / "models" / "roadrisk_severe_model.joblib")["history"]["seg"]
    road90 = sorted(seg.loc[seg["road"] == 90, "km"].astype(int))
    at = run_app()
    at.selectbox(key="road").set_value(90).run()
    assert not at.exception
    km_box = at.selectbox(key="km")
    assert [int(o.split("–")[0].split()[-1]) for o in km_box.options] == road90
    assert int(km_box.value) in road90


def test_top_segments_filter():
    at = run_app()
    at.radio(key="tday").set_value(2).run()
    at.selectbox(key="tblock").set_value(7).run()
    assert not at.exception
    assert len(at.dataframe[0].value) == 20


def test_app_is_about_severe_accidents_only():
    at = run_app()
    assert "קשות" in at.title[0].value
    assert not any("מודל שני" in s.value for s in at.subheader)      # the severity model was removed
    table = at.dataframe[0].value
    expected = table["תאונות קשות צפויות בשנה"].to_numpy()
    assert (expected[:-1] >= expected[1:]).all()                        # top table sorted by the model
