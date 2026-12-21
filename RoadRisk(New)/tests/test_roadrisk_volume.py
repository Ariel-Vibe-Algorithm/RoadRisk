"""Tests for src.roadrisk_volume on hand-made counts (no CBS file needed)."""
import numpy as np
import pandas as pd
import pytest

from src.roadrisk_data import N_BLOCKS
from src.roadrisk_volume import (VOLUME_FEATURES, cell_features, combine_years, section_cells,
                                 segment_sections)


def week(road, keta, maslul, per_hour):
    """One counted week (Sunday..Saturday) with a constant count per hour."""
    rows = [(2019, road, keta, maslul, 1, d, d, h, per_hour) for d in range(1, 8) for h in range(24)]
    return pd.DataFrame(rows, columns=["shana", "road", "keta", "maslul", "hodesh", "taarich", "yom", "shaa",
                                       "nefah"])


def test_section_cells_directions():
    both = week(1, 10, 0, 100)                                        # both directions in one count
    split = pd.concat([week(2, 10, 1, 60), week(2, 10, 2, 40)])        # each direction counted
    one = week(3, 10, 1, 50)                                          # one direction only: doubled
    cells = section_cells(pd.concat([both, split, one]))
    per_sec = cells.groupby("road")["vol"].unique()
    assert all(len(v) == 1 for v in per_sec)                         # flat week: same in every cell
    assert per_sec[1][0] == 300 and per_sec[2][0] == 300 and per_sec[3][0] == 300   # 3 hours x 100
    assert len(cells) == 3 * 3 * N_BLOCKS


def test_partial_week_is_dropped():
    c = week(1, 10, 0, 100)
    c = c[c["yom"] != 7]                                              # no Saturday counted
    assert section_cells(c).empty


def test_segment_sections_overlap_and_gap():
    secs = pd.DataFrame({"road": [1, 1], "keta": [10, 20], "km_from": [0.0, 3.0], "km_to": [3.0, 4.0]})
    seg = pd.DataFrame({"segment": ["1-2", "1-8", "1-30", "2-0"], "road": [1, 1, 1, 2],
                        "segment_start_km": [2, 8, 30, 0]})
    links = segment_sections(seg, secs, max_gap=10)
    s2 = links[links["segment"] == "1-2"].set_index("keta")
    assert s2.loc[10, "weight"] == pytest.approx(1) and s2.loc[20, "weight"] == pytest.approx(1)
    s8 = links[links["segment"] == "1-8"].iloc[0]
    assert s8["keta"] == 20 and s8["gap_km"] == pytest.approx(4)
    assert "1-30" not in set(links["segment"])                       # 26 km away: no volume invented
    assert "2-0" not in set(links["segment"])                        # road never counted


def test_cell_features_values():
    secs = pd.DataFrame({"road": [1], "keta": [10], "km_from": [0.0], "km_to": [4.0], "year": [2019]})
    cells = section_cells(week(1, 10, 0, 100))
    secs, cells = combine_years({2019: (secs, cells)})
    seg = pd.DataFrame({"segment": ["1-0", "1-40", "22-0"], "road": [1, 1, 22], "segment_start_km": [0, 40, 0]})
    f = cell_features(seg, secs, cells)
    assert list(f.columns) == ["segment", "block", "day_type"] + VOLUME_FEATURES
    assert len(f) == 3 * N_BLOCKS * 3
    on = f[f["segment"] == "1-0"]
    assert np.allclose(on["log_adt"], np.log1p(2400))                 # 24 h x 100 vehicles
    assert np.allclose(on["vol_share"], 1 / N_BLOCKS)
    assert (on["vol_gap_km"] == 0).all()
    far = f[f["segment"] == "1-40"]
    assert far["log_adt"].isna().all() and np.allclose(far["road_log_adt"], np.log1p(2400))
    assert far["vol_share"].notna().all()                             # class profile fallback
    assert f.loc[f["segment"] == "22-0", "road_log_adt"].isna().all()
