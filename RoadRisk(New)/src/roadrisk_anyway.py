"""RoadRisk IL: severe and fatal accidents with exact dates, from ANYWAY safety-data.

    python -m src.roadrisk_anyway      (after python -m src.roadrisk_data)

Source: https://safety-data.anyway.co.il/ (Data for Change), exported by hand one
year per file (the site caps an export at 8,192 rows) into
data/raw/roadrisk/dataAccidents/. One row per CASUALTY (killed or severely
injured), 2015 to Sept 2026, all road types. Same source as the CBS file: in
2021-2024, 822 of 824 interurban fatal accidents match one to one.

What this adds to the CBS PUF: the exact date of every severe and fatal accident
(the PUF has only year, month and weekday), and the years 2015-2019 and 2025-2026.
What it lacks: a km post. Each accident is placed on a 2-km segment through the
nearest CBS accident on the same road (CBS has road, km and ITM X/Y).

    load_casualties  -> to_accidents -> assign_segments
    -> data/processed/anyway_severe_accidents.parquet, anyway_report.json

2025-2026 are a held-out test: this module only counts them.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "roadrisk" / "dataAccidents"
PROCESSED_DIR = ROOT / "data" / "processed"

EXPORT_CAP = 8192                       # rows; a file this long was cut by the site
KILLED = "הרוג"
INTERURBAN_PREFIX = "לא-עירונית"        # "לא-עירונית בצומת" / "לא-עירונית לא בצומת"
NOT_AT_JUNCTION = "לא בצומת"
MAX_DIST_M = 1000                       # farther from any CBS accident on the road: not placed
HELD_OUT_FROM = 2025

TO_ITM = Transformer.from_crs("EPSG:4326", "EPSG:2039", always_xy=True)
TO_WGS = Transformer.from_crs("EPSG:2039", "EPSG:4326", always_xy=True)


def load_casualties(raw_dir: Path | str = RAW_DIR) -> pd.DataFrame:
    files = sorted(glob.glob(str(Path(raw_dir) / "*.csv")))
    if not files:
        raise FileNotFoundError(f"No ANYWAY exports in {raw_dir}")
    parts = []
    for f in files:
        d = pd.read_csv(f, encoding="utf-8-sig", na_values=["null"])
        if len(d) >= EXPORT_CAP:
            raise ValueError(f"{Path(f).name} has {len(d)} rows: the export was probably cut. Export a shorter period")
        parts.append(d)
    out = pd.concat(parts, ignore_index=True)
    return out.drop_duplicates("_id").reset_index(drop=True)


def to_accidents(cas: pd.DataFrame) -> pd.DataFrame:
    """Casualties -> one row per accident (same time, place and road), interurban only."""
    c = cas[cas["road_type_hebrew"].str.startswith(INTERURBAN_PREFIX, na=False)].copy()
    c["killed"] = (c["injury_severity_hebrew"] == KILLED).astype(int)
    key = ["accident_timestamp", "latitude", "longitude", "road1"]
    acc = (c.groupby(key, dropna=False)
             .agg(n_killed=("killed", "sum"), n_casualties=("killed", "size"),
                  road_type=("road_type_hebrew", "first"))
             .reset_index())
    ts = pd.to_datetime(acc["accident_timestamp"])
    acc["ts"] = ts
    acc["year"], acc["month"], acc["hour"] = ts.dt.year, ts.dt.month, ts.dt.hour
    acc["date"] = ts.dt.normalize()
    acc["slot"] = ts.dt.hour * 4 + ts.dt.minute // 15 + 1                 # CBS SHAA
    acc["weekday"] = (ts.dt.day_of_week + 1) % 7 + 1                     # 1 = Sunday, as CBS
    acc["block"] = acc["hour"] // 3
    acc["day_type"] = np.select([acc["weekday"] == 6, acc["weekday"] == 7], [1, 2], 0)
    acc["fatal"] = (acc["n_killed"] > 0).astype(int)
    acc["is_junction"] = (~acc["road_type"].str.endswith(NOT_AT_JUNCTION)).astype(int)
    acc["road"] = pd.to_numeric(acc["road1"], errors="coerce")
    x, y = TO_ITM.transform(acc["longitude"].to_numpy(), acc["latitude"].to_numpy())
    acc["X"], acc["Y"] = x, y
    acc[["X", "Y"]] = acc[["X", "Y"]].replace([np.inf, -np.inf], np.nan)   # no coordinates
    return acc.drop(columns=["road1", "road_type"])


def assign_segments(acc: pd.DataFrame, cbs: pd.DataFrame, exclude_pk: pd.Series | None = None,
                    max_dist: float = MAX_DIST_M) -> pd.DataFrame:
    """Segment of the nearest CBS accident on the same road (NaN if none within max_dist).

    exclude_pk: for validation, a CBS pk per row that must not be used (the same
    accident), so the placement is tested as it works for a new accident.
    """
    out = acc.copy()
    out["segment"], out["dist_m"] = None, np.nan
    ref = cbs.dropna(subset=["X", "Y"])
    for road, rows in out.dropna(subset=["road", "X", "Y"]).groupby("road"):
        r = ref[ref["road"] == road]
        if r.empty:
            continue
        tree = cKDTree(r[["X", "Y"]].to_numpy())
        k = min(2, len(r))
        d, i = tree.query(rows[["X", "Y"]].to_numpy(), k=k)
        d, i = d.reshape(len(rows), k), i.reshape(len(rows), k)
        pk = r["pk_teuna_fikt"].to_numpy()[i]
        take = np.zeros(len(rows), dtype=int)
        if exclude_pk is not None and k == 2:
            take = (pk[:, 0] == exclude_pk.loc[rows.index].to_numpy()).astype(int)
        rr = np.arange(len(rows))
        out.loc[rows.index, "segment"] = r["segment"].to_numpy()[i[rr, take]]
        out.loc[rows.index, "dist_m"] = d[rr, take]
    out.loc[out["dist_m"] > max_dist, "segment"] = None
    return out


def match_cbs(acc: pd.DataFrame, cbs: pd.DataFrame) -> pd.Series:
    """CBS pk of the same accident (year, month, weekday, quarter hour, road), if exactly one."""
    k = ["year", "month", "weekday", "slot", "road"]
    c = cbs.assign(month=cbs["HODESH_TEUNA"], weekday=cbs["YOM_BASHAVUA"], slot=cbs["SHAA"])
    c = c[c["severe"] == 1].drop_duplicates(k, keep=False)[k + ["pk_teuna_fikt"]]
    m = acc[k].reset_index().merge(c, on=k, how="left").set_index("index")
    return m["pk_teuna_fikt"]


def main() -> None:
    cbs = pd.read_parquet(PROCESSED_DIR / "roadrisk_accidents.parquet")
    cas = load_casualties()
    acc = to_accidents(cas)

    # Validation on 2021-2024 (CBS years): place each matched accident without using itself
    pk = match_cbs(acc, cbs)
    val = acc[pk.notna() & acc["year"].between(2021, 2024)]
    truth = val.index.map(pk).map(cbs.set_index("pk_teuna_fikt")["segment"])
    placed = assign_segments(val, cbs, exclude_pk=pk)
    same_point = assign_segments(val, cbs)["dist_m"]
    ok = placed["segment"].notna()
    agree = float((placed.loc[ok, "segment"] == truth[ok.to_numpy()]).mean())
    print(f"validation 2021-2024: {len(val)} matched accidents | placed {ok.mean():.1%} | "
          f"same segment as CBS {agree:.1%} | median distance to own CBS point {same_point.median():.1f} m")

    acc = assign_segments(acc, cbs)
    acc["held_out"] = acc["year"] >= HELD_OUT_FROM
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    acc.to_parquet(PROCESSED_DIR / "anyway_severe_accidents.parquet", index=False)
    report = {
        "casualties": int(len(cas)),
        "interurban_accidents": int(len(acc)),
        "accidents_by_year": {int(y): int(n) for y, n in acc.groupby("year").size().items()},
        "placed_share_up_to_2024": float(acc.loc[~acc["held_out"], "segment"].notna().mean()),
        "validation_2021_2024": {"matched": int(len(val)), "placed": float(ok.mean()),
                                 "same_segment_as_cbs": agree,
                                 "median_m_to_own_cbs_point": float(same_point.median())},
        "max_dist_m": MAX_DIST_M,
    }
    (PROCESSED_DIR / "anyway_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
