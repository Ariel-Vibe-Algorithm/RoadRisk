import json

import pandas as pd

from src.roadrisk_map import CENTRES_FILE, MISPLACED, fix_misplaced, map_data, map_section
from src.roadrisk_report import render
from tests.test_roadrisk_report import _report

DAYS = {0: 260.9, 1: 52.2, 2: 52.2}


def _cells(segments=("1-0", "1-1")):
    rows = [{"segment": s, "road": 1, "segment_start_km": 2 * i, "block": b, "day_type": d,
             "expected_per_year": 0.001 * (i + 1) * (b + 1) * (d + 1)}
            for i, s in enumerate(segments) for d in range(3) for b in range(8)]
    return pd.DataFrame(rows)


def test_map_data_orders_values_by_day_then_block_and_drops_unplaced():
    centres = pd.DataFrame({"segment": ["1-0"], "road": [1], "lat": [31.5], "lon": [34.9]})  # extra column ok
    d = map_data(_cells(), centres, DAYS)
    assert d["missing"] == 1 and len(d["segments"]) == 1
    road, km, lat, lon, vals = d["segments"][0]
    assert (road, km, lat, lon) == (1, 0, 31.5, 34.9) and len(vals) == 24
    assert vals[0] == 10 and vals[1 * 8 + 2] == round(0.001 * 3 * 2 * 1e4)    # day 1, block 2
    assert d["edges"] == sorted(d["edges"]) and len(d["edges"]) == 4
    json.dumps(d)                                                          # embeddable


def test_page_has_the_map_only_with_centres():
    rep = _report()
    assert "risk-map" not in render(rep) and map_section(None, "") == ""
    centres = pd.DataFrame({"segment": ["1-0", "1-1"], "lat": [31.5, 31.6], "lon": [34.9, 35.0]})
    page = render(rep, risk_map=map_data(_cells(), centres, DAYS))
    assert 'id="risk-map"' in page and "leaflet" in page and "אין בנתונים נפח תנועה" in page


def test_misplaced_segments_sit_next_to_their_road():
    centres = pd.read_csv(CENTRES_FILE)
    loc = centres.set_index("segment")
    for seg in MISPLACED:
        road, km = map(int, seg.split("-"))
        step = (loc.loc[seg] - loc.loc[f"{road}-{km + 2}"]).abs()
        assert step.max() < 0.03, seg                                      # about 3 km
    pd.testing.assert_frame_equal(fix_misplaced(centres), centres)         # already fixed in the file
