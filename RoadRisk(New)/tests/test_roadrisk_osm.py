"""Tests for src.roadrisk_osm on a hand-made road network (no OSM file needed)."""
from collections import defaultdict

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("osmium")
from src.roadrisk_osm import OSM_FEATURES, TO_ITM, _vertices_by_road, segment_features  # noqa: E402

TO_WGS = __import__("pyproj").Transformer.from_crs("EPSG:2039", "EPSG:4326", always_xy=True)


class FakeHandler:
    """Road 1: straight 2 km. Road 2: 2 km with a 90-degree bend, crossing road 1 at its first node."""

    def __init__(self):
        def way(refs, hw, xy, ids, lanes=2.0, oneway=False):
            lon, lat = TO_WGS.transform(*np.array(xy, dtype=float).T)
            return (refs, hw, lanes, 90.0, oneway, False, False, np.array(ids), np.asarray(lon), np.asarray(lat))
        x0, y0 = 200000, 600000
        self.ways = [way(("1",), "trunk", [(x0, y0), (x0 + 1000, y0), (x0 + 2000, y0)], [1, 2, 3], oneway=True),
                     way(("2",), "secondary", [(x0, y0), (x0, y0 + 1000), (x0 + 1000, y0 + 1000)], [1, 4, 5])]
        self.node_ways = defaultdict(int, {1: 2, 2: 1, 3: 1, 4: 1, 5: 1})
        lon, lat = TO_WGS.transform(x0 + 500, y0 + 300)
        self.points = {"settlement": [(lon, lat)], "town": [(lon, lat)], "fuel": [(lon, lat)],
                       "signals": [], "motorway_junction": []}


def test_turn_angles_and_lengths():
    v = _vertices_by_road(FakeHandler())
    np.testing.assert_allclose(v["1"]["turn"], 0, atol=1e-6)
    np.testing.assert_allclose(np.degrees(v["2"]["turn"].max()), 90, atol=0.5)
    np.testing.assert_allclose(v["1"]["len"].sum(), 2000, rtol=0.01)


def test_segment_features():
    seg = pd.DataFrame({"road": [1, 2, 3], "X": [200800.0, 200100.0, np.nan], "Y": [600000.0, 600800.0, np.nan]},
                       index=["1-0", "2-0", "3-0"])
    f = segment_features(FakeHandler(), seg)
    assert list(f.columns) == OSM_FEATURES
    assert f.loc["1-0", "osm_class"] == 4 and f.loc["2-0", "osm_class"] == 2
    assert f.loc["1-0", "osm_curvature"] == pytest.approx(0, abs=1e-6)
    assert f.loc["2-0", "osm_curvature"] == pytest.approx(45, abs=1)      # 90 degrees over 2 km
    assert f.loc["1-0", "osm_oneway_share"] == 1 and f.loc["2-0", "osm_oneway_share"] == 0
    assert f.loc["1-0", "osm_intersections"] == 1          # node 1 is shared with road 2
    assert f.loc["1-0", "osm_fuel"] == 1
    assert f.loc["3-0"].isna().all()                        # no location: nothing invented
