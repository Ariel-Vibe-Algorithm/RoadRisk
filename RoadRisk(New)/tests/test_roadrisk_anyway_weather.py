"""Tests for src.roadrisk_anyway (ANYWAY severe/fatal accidents) and src.roadrisk_weather."""
import numpy as np
import pandas as pd
import pytest

from src.roadrisk_anyway import TO_ITM, TO_WGS, assign_segments, load_casualties, to_accidents
from src.roadrisk_weather import cell_of, segment_locations


def casualties(rows):
    """rows: (id, timestamp, severity, road type, road, lat, lon)."""
    return pd.DataFrame(rows, columns=["_id", "accident_timestamp", "injury_severity_hebrew",
                                       "road_type_hebrew", "road1", "latitude", "longitude"])


def test_casualties_become_one_interurban_accident():
    cas = casualties([
        (1, "2024-03-08 15:30", "הרוג", "לא-עירונית לא בצומת", 1, 31.8, 35.0),
        (2, "2024-03-08 15:30", "פצוע קשה", "לא-עירונית לא בצומת", 1, 31.8, 35.0),   # same accident
        (3, "2024-03-09 02:00", "פצוע קשה", "לא-עירונית בצומת", 1, 31.9, 35.1),
        (4, "2024-03-09 02:00", "פצוע קשה", "עירונית בצומת (ובכלל זה צומת כפרית)", None, 32.0, 34.8),
    ])
    acc = to_accidents(cas).sort_values("ts").reset_index(drop=True)
    assert len(acc) == 2                                       # urban row dropped, two casualties merged
    first, second = acc.iloc[0], acc.iloc[1]
    assert first["n_casualties"] == 2 and first["fatal"] == 1 and first["is_junction"] == 0
    assert first["weekday"] == 6 and first["day_type"] == 1    # Friday, CBS coding
    assert first["slot"] == 15 * 4 + 2 + 1 and first["block"] == 5   # SHAA 1 = 00:00-00:14
    assert second["fatal"] == 0 and second["is_junction"] == 1 and second["day_type"] == 2


def test_load_refuses_a_cut_export(tmp_path):
    pd.DataFrame({"_id": range(8192)}).to_csv(tmp_path / "big.csv", index=False)
    with pytest.raises(ValueError, match="cut"):
        load_casualties(tmp_path)


def test_assign_segments_nearest_on_same_road_and_exclusion():
    # CBS reference: road 1 points every 1 km along x, segment by km; road 2 far away
    cbs = pd.DataFrame({"pk_teuna_fikt": [10, 11, 12, 13], "road": [1, 1, 1, 2],
                        "X": [200000.0, 201000.0, 202000.0, 201000.0], "Y": [600000.0] * 3 + [700000.0],
                        "segment": ["1-0", "1-0", "1-2", "2-0"]})
    acc = pd.DataFrame({"road": [1, 1, 2, 3], "X": [201900.0, 201100.0, 201000.0, 201000.0],
                        "Y": [600000.0, 600050.0, 650000.0, 600000.0]})
    out = assign_segments(acc, cbs)
    assert out.loc[0, "segment"] == "1-2" and out.loc[1, "segment"] == "1-0"
    assert out.loc[2, "segment"] is None                       # 50 km from road 2's only point
    assert out.loc[3, "segment"] is None                       # road 3 not in CBS
    # Excluding the accident's own CBS record falls back to the next nearest point
    ex = assign_segments(acc.iloc[[0]], cbs, exclude_pk=pd.Series([12], index=[0]))
    assert ex.loc[0, "segment"] == "1-0" and ex.loc[0, "dist_m"] == pytest.approx(900, abs=1)


def test_projection_round_trip():
    x, y = TO_ITM.transform([35.0], [31.8])
    lon, lat = TO_WGS.transform(x, y)
    assert lat[0] == pytest.approx(31.8, abs=1e-7) and lon[0] == pytest.approx(35.0, abs=1e-7)


def test_cell_of_snaps_to_quarter_degree():
    assert cell_of([31.81, 29.6], [35.13, 34.9]).tolist() == ["31.75_35.25", "29.50_35.00"]


def test_segment_locations_interpolates_segments_without_accidents():
    x0, y0 = TO_ITM.transform([35.0], [31.0])
    x1, y1 = TO_ITM.transform([35.0], [31.2])
    cbs = pd.DataFrame({"segment": ["1-0", "1-4"], "X": [x0[0], x1[0]], "Y": [y0[0], y1[0]]})
    segs = pd.DataFrame({"segment": ["1-0", "1-2", "1-4"], "road": 1, "segment_start_km": [0, 2, 4]})
    loc = segment_locations(cbs, segs).set_index("segment")
    assert loc.loc["1-2", "lat"] == pytest.approx(31.1, abs=1e-3)       # halfway
    assert loc.loc["1-0", "cell"] == "31.00_35.00"
    assert np.isfinite(loc[["lat", "lon"]].to_numpy()).all()
