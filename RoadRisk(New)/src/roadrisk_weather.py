"""RoadRisk IL: hourly rain for every road segment, from the Open-Meteo archive.

    python -m src.roadrisk_weather      (after python -m src.roadrisk_data)

Source: Open-Meteo Historical Weather API (https://open-meteo.com/, reanalysis,
free for non-commercial use, attribution CC BY 4.0).

Every 2-km segment gets a location (the median of its CBS accident points; segments
without accidents are interpolated along their road), and is snapped to a 0.25 degree
grid, the resolution of ERA5. About 55 grid points cover the interurban network.
One request per grid point downloads the hourly VARIABLES below for 2015 to the last
export date, in Israel local time. Visibility (fog) is not in the archive: the API
returns it empty for past years (checked 2026-12-01). Each point is cached under data/raw/weather/, so a run
that stops (rate limit) resumes where it stopped.

    -> data/processed/segment_locations.parquet  segment, lat, lon, cell
    -> data/processed/weather_hourly.parquet     cell, time, one column per variable
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from src.roadrisk_anyway import TO_WGS

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
CACHE_DIR = ROOT / "data" / "raw" / "weather"

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
GRID_DEG = 0.25
START, END = "2015-01-01", "2026-09-30"
# temperature C, relative humidity %, precipitation mm in the hour, gusts km/h, cloud cover %
VARIABLES = ["temperature_2m", "relative_humidity_2m", "precipitation", "wind_gusts_10m", "cloud_cover"]


def cell_of(lat, lon, grid: float = GRID_DEG) -> pd.Series:
    """Grid cell id like '31.75_35.00' for each location."""
    la = np.round(np.asarray(lat) / grid) * grid
    lo = np.round(np.asarray(lon) / grid) * grid
    return pd.Series([f"{a:.2f}_{b:.2f}" for a, b in zip(la, lo)])


def segment_locations(cbs: pd.DataFrame, segments: pd.DataFrame) -> pd.DataFrame:
    """lat/lon for every segment: the median CBS accident point, else interpolated by km on its road."""
    pts = cbs.dropna(subset=["X", "Y"]).groupby("segment")[["X", "Y"]].median()
    seg = segments[["segment", "road", "segment_start_km"]].drop_duplicates("segment").set_index("segment")
    seg = seg.join(pts)
    for road, s in seg.groupby("road"):
        known = s.dropna(subset=["X"]).sort_values("segment_start_km")
        if known.empty:
            continue
        for col in ["X", "Y"]:     # np.interp holds the edge values beyond the known range
            seg.loc[s.index, col] = np.interp(s["segment_start_km"], known["segment_start_km"], known[col])
    lon, lat = TO_WGS.transform(seg["X"].to_numpy(), seg["Y"].to_numpy())
    seg["lat"], seg["lon"] = lat, lon
    seg["cell"] = cell_of(lat, lon).to_numpy()
    return seg.reset_index()[["segment", "road", "segment_start_km", "lat", "lon", "cell"]]


def fetch_cell(cell: str, start: str = START, end: str = END, retries: int = 4) -> pd.DataFrame:
    """Hourly VARIABLES for one grid cell, from the cache or the API."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{cell}_{start}_{end}_{len(VARIABLES)}vars.json"
    if not path.exists():
        lat, lon = cell.split("_")
        q = urllib.parse.urlencode({"latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
                                    "hourly": ",".join(VARIABLES), "timezone": "Asia/Jerusalem"})
        for attempt in range(retries):
            try:
                with urllib.request.urlopen(f"{ARCHIVE_URL}?{q}", timeout=120) as r:
                    path.write_bytes(r.read())
                break
            except urllib.error.HTTPError as e:
                if e.code != 429 or attempt == retries - 1:
                    raise
                time.sleep(60 * (attempt + 1))          # rate limit: wait and retry
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                if attempt == retries - 1:
                    raise
                time.sleep(15 * (attempt + 1))          # dropped connection: wait and retry
    h = json.loads(path.read_text(encoding="utf-8"))["hourly"]
    return pd.DataFrame({"cell": cell, "time": pd.to_datetime(h["time"]), **{v: h[v] for v in VARIABLES}})


def main() -> None:
    cbs = pd.read_parquet(PROCESSED_DIR / "roadrisk_accidents.parquet")
    panel = pd.read_parquet(PROCESSED_DIR / "roadrisk_panel.parquet")
    loc = segment_locations(cbs, panel)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    loc.to_parquet(PROCESSED_DIR / "segment_locations.parquet", index=False)
    cells = sorted(loc["cell"].unique())
    print(f"{len(loc)} segments -> {len(cells)} grid cells of {GRID_DEG} degrees")
    parts = []
    for i, c in enumerate(cells, 1):
        cached = any(CACHE_DIR.glob(f"{c}_*_{len(VARIABLES)}vars.json"))
        parts.append(fetch_cell(c))
        print(f"  {i}/{len(cells)} {c}{' (cache)' if cached else ''}", flush=True)
        if not cached:
            time.sleep(1)                               # be gentle with the free API
    w = pd.concat(parts, ignore_index=True)
    w.to_parquet(PROCESSED_DIR / "weather_hourly.parquet", index=False)
    print(f"saved {len(w):,} hourly rows | missing share per variable:", w[VARIABLES].isna().mean().round(4).to_dict())


if __name__ == "__main__":
    main()
