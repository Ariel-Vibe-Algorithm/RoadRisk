"""The severe/fatal model loads only the years it may use."""
import pandas as pd

from src import roadrisk_severe_model as m


def test_load_inputs_drops_held_out_and_future_years(tmp_path, monkeypatch):
    acc = pd.DataFrame({
        "segment": ["1-0", "1-0", "1-0", "1-2"],
        "year": [2015, 2024, 2025, 2026],
        "block": [0, 1, 2, 3], "day_type": [0, 0, 1, 2],
        "held_out": [False, False, True, True], "is_junction": [0, 1, 0, 0],
    })
    seg = pd.DataFrame({"segment": ["1-0", "1-2"], "road": [1, 1], "segment_start_km": [0, 2]})
    acc.to_parquet(tmp_path / "anyway_severe_accidents.parquet")
    seg.to_parquet(tmp_path / "roadrisk_panel.parquet")
    monkeypatch.setattr(m, "PROCESSED", tmp_path)

    a, panel = m.load_inputs()
    assert sorted(a["year"]) == [2015, 2024]
    assert panel["year"].min() == m.FIRST_YEAR and panel["year"].max() == m.TEST_YEAR
    assert panel["accidents"].sum() == 2
