"""One-off: docs/app/basemap.json, the coast and the lakes behind the map (needs shapely).

    python docs/app/build_basemap.py ne_10m_land.geojson ne_10m_lakes.geojson

Natural Earth 1:10m, public domain. Land and water only, no political borders.
"""
import json
import sys
from pathlib import Path

from shapely.geometry import box, shape
from shapely.ops import unary_union

BOX = box(24, 23, 46, 40)          # wider than any view, so no cut edge shows


def rings(path, names=None):
    feats = json.loads(Path(path).read_text(encoding="utf-8"))["features"]
    geoms = [shape(f["geometry"]).buffer(0).intersection(BOX) for f in feats
             if names is None or f["properties"].get("name") in names]
    g = unary_union(geoms).simplify(0.002)
    return [[[round(x, 3), round(y, 3)] for x, y in p.exterior.coords]
            for p in getattr(g, "geoms", [g]) if p.area > 1e-3]


out = {"land": rings(sys.argv[1]), "lakes": rings(sys.argv[2], {"Sea of Galilee", "Dead Sea"})}
Path(__file__).with_name("basemap.json").write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
print({k: [len(r) for r in v] for k, v in out.items()})
