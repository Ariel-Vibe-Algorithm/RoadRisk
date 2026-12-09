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


def test_place_as_of_uses_no_cbs_point_of_the_evaluated_year_or_later():
    cbs = pd.DataFrame({"pk_teuna_fikt": [1, 2], "road": [1.0, 1.0], "X": [0.0, 5000.0],
                        "Y": [0.0, 0.0], "segment": ["1-0", "1-4"], "year": [2020, 2024]})
    acc = pd.DataFrame({
        "year": [2018, 2018, 2024, 2025], "road": [1.0] * 4,
        "X": [100.0, 5100.0, 5000.0, 5000.0], "Y": [0.0] * 4,
        # as placed by roadrisk_anyway, through all CBS points (2020-2024)
        "segment": ["1-0", "1-4", "1-4", "1-4"], "dist_m": [100.0, 100.0, 0.0, 0.0],
    })
    out = m.place_as_of(acc, cbs, 2024)
    assert out["year"].tolist() == [2018, 2018, 2024]                  # later years dropped
    assert out.loc[0, "segment"] == "1-0"                              # through the 2020 point
    assert pd.isna(out.loc[1, "segment"])                              # only a 2024 point was near
    assert out.loc[2, "segment"] == "1-4"                              # the label keeps its place
