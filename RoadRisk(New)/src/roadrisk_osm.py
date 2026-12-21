"""RoadRisk IL: road geometry for every 2-km segment, from OpenStreetMap (Course C).

    python -m src.roadrisk_osm      (after src.roadrisk_data and src.roadrisk_download)

Source: OpenStreetMap contributors, ODbL 1.0 (attribution required in the app).
The extract is Geofabrik's dated snapshot of 2022-01-01
(data/raw/osm/israel-and-palestine-220101.osm.pbf), so the roads are as they were
BEFORE every validation and test year (2022-2024): a 2026 extract would show roads
built or widened later.

Segment locations come from CBS accidents of 2018-2021 only (the median point, else
interpolated along the road), for the same reason. Each segment is matched to the
OSM ways whose `ref` is its road number, within R_M of its location.

    -> data/processed/osm_segment_features.parquet   one row per segment, OSM_FEATURES
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import osmium
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

from src.roadrisk_data import RAW_DIR, clean_interurban, load_accidents
from src.roadrisk_features import segment_xy

ROOT = Path(__file__).resolve().parents[1]
PBF = ROOT / "data" / "raw" / "osm" / "israel-and-palestine-220101.osm.pbf"
OUT = ROOT / "data" / "processed" / "osm_segment_features.parquet"
LOCATION_YEARS = range(2018, 2022)
R_M = 1200            # metres around the segment's location
TO_ITM = Transformer.from_crs("EPSG:4326", "EPSG:2039", always_xy=True)

CLASS = {"motorway": 5, "trunk": 4, "primary": 3, "secondary": 2, "tertiary": 1}
ROAD_TYPES = set(CLASS) | {f"{c}_link" for c in CLASS} | {"unclassified", "residential", "service", "track",
                                                           "living_street", "road"}
OSM_FEATURES = ["osm_match_m", "osm_class", "osm_lanes", "osm_maxspeed", "osm_oneway_share", "osm_curvature",
                "osm_bridge_share", "osm_tunnel_share", "osm_intersections", "osm_link_share",
                "osm_motorway_junctions", "osm_signals", "osm_fuel", "osm_settlement_km", "osm_town_km",
                "osm_settlements_5km"]


def _num(v: str | None) -> float:
    try:
        return float(str(v).split(";")[0].split()[0])
    except (TypeError, ValueError, IndexError):
        return np.nan


class _Handler(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.ways = []                      # (refs, highway, lanes, maxspeed, oneway, bridge, tunnel, node ids, lon, lat)
        self.node_ways = defaultdict(int)   # node id -> number of road ways through it
        self.points = defaultdict(list)     # kind -> [(lon, lat)]

    def node(self, n):
        t = n.tags
        kind = None
        if t.get("highway") == "motorway_junction":
            kind = "motorway_junction"
        elif t.get("highway") == "traffic_signals":
            kind = "signals"
        elif t.get("amenity") == "fuel":
            kind = "fuel"
        elif t.get("place") in ("city", "town"):
            kind = "town"
        elif t.get("place") in ("village", "hamlet", "isolated_dwelling", "suburb"):
            kind = "settlement"
        if kind and n.location.valid():
            self.points[kind].append((n.location.lon, n.location.lat))
            if kind == "town":
                self.points["settlement"].append((n.location.lon, n.location.lat))

    def way(self, w):
        hw = w.tags.get("highway")
        if hw not in ROAD_TYPES:
            return
        try:
            nodes = [(nd.ref, nd.location.lon, nd.location.lat) for nd in w.nodes if nd.location.valid()]
        except osmium.InvalidLocationError:
            return
        if len(nodes) < 2:
            return
        for ref, _, _ in nodes:
            self.node_ways[ref] += 1
        refs = tuple(r.strip() for r in (w.tags.get("ref") or "").split(";") if r.strip())
        ids, lon, lat = zip(*nodes)
        self.ways.append((refs, hw, _num(w.tags.get("lanes")), _num(w.tags.get("maxspeed")),
                          w.tags.get("oneway") in ("yes", "1", "true"), "bridge" in w.tags, "tunnel" in w.tags,
                          np.array(ids), np.array(lon), np.array(lat)))


def read_osm(path: Path = PBF) -> _Handler:
    h = _Handler()
    h.apply_file(str(path), locations=True, idx="flex_mem")
    return h


def _vertices_by_road(h: _Handler) -> dict[str, pd.DataFrame]:
    """Every vertex of the ways with each ref, with its way's attributes and the turn angle there."""
    rows = defaultdict(list)
    for wi, (refs, hw, lanes, speed, oneway, bridge, tunnel, ids, lon, lat) in enumerate(h.ways):
        if not refs:
            continue
        x, y = TO_ITM.transform(lon, lat)
        seg_len = np.hypot(np.diff(x), np.diff(y))
        heading = np.arctan2(np.diff(y), np.diff(x))
        turn = np.zeros(len(x))
        turn[1:-1] = np.abs((np.diff(heading) + np.pi) % (2 * np.pi) - np.pi)
        length = np.zeros(len(x))         # half of each adjacent edge: a vertex's share of the way's length
        length[:-1] += seg_len / 2
        length[1:] += seg_len / 2
        base = hw.replace("_link", "")
        frame = pd.DataFrame({"x": x, "y": y, "len": length, "turn": turn, "node": ids,
                              "cls": CLASS.get(base, 0), "link": hw.endswith("_link"), "lanes": lanes,
                              "speed": speed, "oneway": oneway, "bridge": bridge, "tunnel": tunnel, "way": wi})
        for r in refs:
            rows[r].append(frame)
    return {r: pd.concat(f, ignore_index=True) for r, f in rows.items()}


def _wmean(v: pd.Series, w: pd.Series) -> float:
    ok = v.notna()
    return float(np.average(v[ok], weights=w[ok])) if ok.any() and w[ok].sum() > 0 else np.nan


def segment_features(h: _Handler, seg_xy: pd.DataFrame) -> pd.DataFrame:
    """OSM_FEATURES for every segment (index: segment; columns road, X, Y)."""
    by_road = _vertices_by_road(h)
    trees = {r: cKDTree(v[["x", "y"]].to_numpy()) for r, v in by_road.items()}
    pts = {}
    for kind, ll in h.points.items():
        if not ll:
            continue
        lon, lat = np.array(ll).T
        pts[kind] = cKDTree(np.column_stack(TO_ITM.transform(lon, lat)))
    out = []
    for segment, s in seg_xy.iterrows():
        rec = {"segment": segment}
        if np.isnan(s["X"]):
            out.append(rec)
            continue
        p = np.array([s["X"], s["Y"]])
        road = str(int(s["road"]))
        if road in by_road:
            d, _ = trees[road].query(p)
            rec["osm_match_m"] = float(d)
            v = by_road[road].iloc[trees[road].query_ball_point(p, R_M)]
            if len(v):
                main = v[~v["link"]]
                m = main if len(main) else v
                rec.update(
                    osm_class=float(m["cls"].max()), osm_lanes=_wmean(m["lanes"], m["len"]),
                    osm_maxspeed=_wmean(m["speed"], m["len"]),
                    osm_oneway_share=_wmean(m["oneway"].astype(float), m["len"]),
                    osm_curvature=float(np.degrees(m["turn"].sum()) / max(m["len"].sum() / 1000, 0.2)),
                    osm_bridge_share=_wmean(m["bridge"].astype(float), m["len"]),
                    osm_tunnel_share=_wmean(m["tunnel"].astype(float), m["len"]),
                    osm_link_share=_wmean(v["link"].astype(float), v["len"]),
                    # nodes of this road shared with another road way: junctions and accesses
                    osm_intersections=int(m.loc[m["node"].map(h.node_ways) > 1, "node"].nunique()),
                )
        for kind, col, r in [("motorway_junction", "osm_motorway_junctions", R_M), ("signals", "osm_signals", R_M),
                             ("fuel", "osm_fuel", R_M)]:
            rec[col] = len(pts[kind].query_ball_point(p, r)) if kind in pts else 0
        rec["osm_settlement_km"] = float(pts["settlement"].query(p)[0] / 1000)
        rec["osm_town_km"] = float(pts["town"].query(p)[0] / 1000)
        rec["osm_settlements_5km"] = len(pts["settlement"].query_ball_point(p, 5000))
        out.append(rec)
    df = pd.DataFrame(out).set_index("segment")
    return df.reindex(columns=OSM_FEATURES)


def main() -> None:
    panel = pd.read_parquet(ROOT / "data" / "processed" / "roadrisk_panel.parquet",
                            columns=["segment", "road", "segment_start_km"]).drop_duplicates("segment")
    acc = pd.read_parquet(ROOT / "data" / "processed" / "roadrisk_accidents.parquet")
    old, _ = clean_interurban(load_accidents(RAW_DIR / "older"))
    acc = pd.concat([old, acc], ignore_index=True)
    acc = acc[acc["year"].isin(LOCATION_YEARS)]
    seg = panel.rename(columns={"segment_start_km": "km"}).set_index("segment")
    xy = seg[["road"]].join(segment_xy(acc, seg))
    print(f"segments with a location from 2018-2021: {xy['X'].notna().sum()} of {len(xy)}")
    h = read_osm()
    print(f"OSM: {len(h.ways)} road ways, points: { {k: len(v) for k, v in h.points.items()} }")
    feats = segment_features(h, xy)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    feats.reset_index().to_parquet(OUT, index=False)
    print(feats.describe().T[["count", "mean", "min", "max"]].round(2).to_string())
    print(f"saved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
