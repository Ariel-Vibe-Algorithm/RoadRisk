"""RoadRisk IL: traffic volume for every segment x 3-hour block x day type (Course D).

    python -m src.roadrisk_volume      (after src.roadrisk_data)

Source: CBS traffic-count survey PUF ("סקר ספירות תנועה"), 2018 (puf_2018.zip) and
2019 (puf109.zip), downloaded by hand from data.gov.il into data/raw/traffic/ and
unpacked to data/raw/traffic/y2018 and y2019. Each counted road section ("קטע", with
km from/to in H<year>1091RoadsNonUrban.xls) has one week (sometimes two) of hourly
vehicle counts per direction (<year>109H1TabMef.csv):
    maslul 0 = both directions together, 1/2 = one direction each.
A section counted in one direction only is doubled (and flagged in the log).

The counts are from 2018-2019, before every validation and test year (2022-2024).
Volume is exposure, not an outcome, so it holds no accident information.

Per section and year: vehicles in each (day type, 3-hour block), averaged over the
counted days of that day type. Years are combined by the mean of logs. A segment gets
the length-weighted mean (in logs) of the sections it overlaps; with none, the
nearest section on the same road within MAX_GAP_KM, with the gap as a feature.

    -> data/processed/traffic_cell_features.parquet
       segment, block, day_type, VOLUME_FEATURES
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.roadrisk_data import BLOCK_HOURS, DAY_TYPES, N_BLOCKS, SEGMENT_KM

ROOT = Path(__file__).resolve().parents[1]
TRAFFIC_DIR = ROOT / "data" / "raw" / "traffic"
OUT = ROOT / "data" / "processed" / "traffic_cell_features.parquet"
YEARS = (2018, 2019)
MAX_GAP_KM = 10.0
SECTION_COLS = ["road", "keta", "km_from", "name_from", "km_to", "name_to", "km_post", "post_desc", "X", "Y"]
VOLUME_FEATURES = ["log_adt", "log_vol_cell", "vol_share", "vol_gap_km", "road_log_adt"]
# CBS weekday 1 = Sunday ... 7 = Saturday -> the panel's day types
DAY_TYPE_OF_WEEKDAY = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 1, 7: 2}
DAYS_PER_WEEK = {0: 5, 1: 1, 2: 1}
assert set(DAYS_PER_WEEK) == set(DAY_TYPES)


# --------------------------------------------------------------------------- load
def load_sections(year: int, folder: Path = TRAFFIC_DIR) -> pd.DataFrame:
    s = pd.read_excel(folder / f"y{year}" / f"H{year}1091RoadsNonUrban.xls")
    if s.shape[1] != len(SECTION_COLS):
        raise ValueError(f"{year}: section table has {s.shape[1]} columns, expected {len(SECTION_COLS)}")
    s.columns = SECTION_COLS
    s = s.dropna(subset=["road", "keta", "km_from", "km_to"])
    s[["road", "keta"]] = s[["road", "keta"]].astype(int)
    if (s["km_to"] < s["km_from"]).any():
        raise ValueError(f"{year}: a section ends before it starts")
    return s[["road", "keta", "km_from", "km_to"]].assign(year=year)


def load_counts(year: int, folder: Path = TRAFFIC_DIR) -> pd.DataFrame:
    c = pd.read_csv(folder / f"y{year}" / f"{year}109H1TabMef.csv")
    c.columns = c.columns.str.lower()
    need = {"kvish", "keta", "maslul", "hodesh", "taarich", "yom", "shaa", "nefah"}
    if not need <= set(c.columns) or set(c["shana"]) != {year}:
        raise ValueError(f"{year}: unexpected count file")
    return c.rename(columns={"kvish": "road"})


# --------------------------------------------------------------------- per section
def section_cells(counts: pd.DataFrame) -> pd.DataFrame:
    """Vehicles per day in each (section, day type, block): both directions, mean over counted days."""
    c = counts.copy()
    dirs = c.groupby(["road", "keta"])["maslul"].agg(lambda m: frozenset(m))
    one_way = dirs[dirs.map(lambda d: 0 not in d and len(d) == 1)].index
    if len(one_way):
        print(f"  {len(one_way)} sections counted in one direction only: doubled")
    c["factor"] = np.where(c.set_index(["road", "keta"]).index.isin(one_way), 2.0, 1.0)
    c["veh"] = c["nefah"] * c["factor"]
    c["day_type"] = c["yom"].map(DAY_TYPE_OF_WEEKDAY)
    c["block"] = c["shaa"] // BLOCK_HOURS
    per_day = (c.groupby(["road", "keta", "hodesh", "taarich", "day_type", "block"])["veh"].sum()
                .reset_index())
    cells = (per_day.groupby(["road", "keta", "day_type", "block"])["veh"].mean()
                    .rename("vol").reset_index())
    # keep sections with every (day type, block): a partial week cannot give an ADT
    full = cells.groupby(["road", "keta"]).size() == len(DAY_TYPES) * N_BLOCKS
    return cells[cells.set_index(["road", "keta"]).index.isin(full[full].index)]


def combine_years(per_year: dict[int, tuple[pd.DataFrame, pd.DataFrame]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(sections, cells) over all years: the latest km range, the mean log volume."""
    secs = pd.concat([s for s, _ in per_year.values()]).sort_values("year")
    secs = secs.drop_duplicates(["road", "keta"], keep="last").drop(columns="year")
    cells = pd.concat([c.assign(log_vol=np.log1p(c["vol"])) for _, c in per_year.values()])
    cells = cells.groupby(["road", "keta", "day_type", "block"])["log_vol"].mean().reset_index()
    secs = secs.merge(cells[["road", "keta"]].drop_duplicates(), on=["road", "keta"])
    return secs.reset_index(drop=True), cells


# ---------------------------------------------------------------------- to segments
def segment_sections(seg: pd.DataFrame, secs: pd.DataFrame, max_gap: float = MAX_GAP_KM) -> pd.DataFrame:
    """(segment, road, keta, weight, gap_km): the sections each segment takes its volume from."""
    out = []
    by_road = {r: g for r, g in secs.groupby("road")}
    for segment, road, start in seg[["segment", "road", "segment_start_km"]].itertuples(index=False):
        g = by_road.get(road)
        if g is None:
            continue
        lo, hi = float(start), float(start) + SEGMENT_KM
        overlap = np.minimum(g["km_to"].to_numpy(), hi) - np.maximum(g["km_from"].to_numpy(), lo)
        if (overlap > 0).any():
            for keta, w in zip(g["keta"].to_numpy()[overlap > 0], overlap[overlap > 0]):
                out.append((segment, road, keta, w, 0.0))
            continue
        gap = np.maximum(g["km_from"].to_numpy() - hi, lo - g["km_to"].to_numpy())
        i = int(np.argmin(gap))
        if gap[i] <= max_gap:
            out.append((segment, road, g["keta"].iloc[i], 1.0, float(gap[i])))
    return pd.DataFrame(out, columns=["segment", "road", "keta", "weight", "gap_km"])


def cell_features(seg: pd.DataFrame, secs: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    """VOLUME_FEATURES for every (segment, block, day type) of `seg` (columns segment, road, segment_start_km)."""
    links = segment_sections(seg, secs)
    v = links.merge(cells, on=["road", "keta"])
    v["wl"] = v["weight"] * v["log_vol"]
    vol = v.groupby(["segment", "day_type", "block"]).agg(wl=("wl", "sum"), w=("weight", "sum"),
                                                          vol_gap_km=("gap_km", "min")).reset_index()
    vol["log_vol_cell"] = vol["wl"] / vol["w"]
    vol["vol"] = np.expm1(vol["log_vol_cell"])
    daily = vol.groupby(["segment", "day_type"])["vol"].transform("sum")
    vol["vol_share"] = vol["vol"] / daily
    adt = (vol.assign(wd=vol["vol"] * vol["day_type"].map(DAYS_PER_WEEK))
              .groupby("segment")["wd"].sum() / sum(DAYS_PER_WEEK.values()))
    vol["log_adt"] = np.log1p(vol["segment"].map(adt))

    # the road's own mean, length-weighted over its sections (for segments far from any count)
    sec_adt = (cells.assign(vol=np.expm1(cells["log_vol"]) * cells["day_type"].map(DAYS_PER_WEEK))
                    .groupby(["road", "keta"])["vol"].sum() / sum(DAYS_PER_WEEK.values()))
    s = secs.set_index(["road", "keta"]).assign(log_adt=np.log1p(sec_adt), len=lambda d: d["km_to"] - d["km_from"])
    road = s.groupby("road").apply(lambda g: np.average(g["log_adt"], weights=g["len"].clip(lower=0.1)))

    # every block's share of the day, network-wide by road class, for segments with no count
    rc = seg.set_index("segment")["road"].astype(str).str.len().clip(upper=4)
    prof = vol.assign(road_class=vol["segment"].map(rc)).groupby(["road_class", "day_type", "block"])["vol_share"].mean()

    grid = pd.MultiIndex.from_product([seg["segment"], range(N_BLOCKS), list(DAY_TYPES)],
                                      names=["segment", "block", "day_type"]).to_frame(index=False)
    out = grid.merge(vol[["segment", "day_type", "block", "log_vol_cell", "vol_share", "log_adt", "vol_gap_km"]],
                     on=["segment", "day_type", "block"], how="left")
    out["road_log_adt"] = out["segment"].map(seg.set_index("segment")["road"]).map(road)
    fallback = pd.Series(list(zip(out["segment"].map(rc), out["day_type"], out["block"]))).map(prof)
    out["vol_share"] = out["vol_share"].fillna(fallback.set_axis(out.index))
    return out[["segment", "block", "day_type"] + VOLUME_FEATURES]


def main() -> None:
    panel = pd.read_parquet(ROOT / "data" / "processed" / "roadrisk_panel.parquet",
                            columns=["segment", "road", "segment_start_km", "accidents"])
    seg = panel.groupby(["segment", "road", "segment_start_km"], as_index=False)["accidents"].sum()
    per_year = {}
    for y in YEARS:
        s, c = load_sections(y), load_counts(y)
        cells = section_cells(c)
        per_year[y] = (s, cells)
        print(f"{y}: {len(s)} sections in the table, {cells.groupby(['road', 'keta']).ngroups} with a full week")
    secs, cells = combine_years(per_year)
    feats = cell_features(seg, secs, cells)
    per_seg = feats.drop_duplicates("segment").set_index("segment")
    has = per_seg["log_adt"].notna()
    on = per_seg["vol_gap_km"] == 0
    acc = seg.set_index("segment")["accidents"]
    print(f"sections used: {len(secs)} on {secs['road'].nunique()} roads")
    print(f"segments with volume: {has.sum()} of {len(per_seg)} ({on.sum()} on a counted section), "
          f"holding {acc[has].sum() / acc.sum():.0%} of accidents ({acc[on].sum() / acc.sum():.0%} on a section)")
    print(f"segments with a road mean: {per_seg['road_log_adt'].notna().sum()}")
    print(per_seg[VOLUME_FEATURES].describe().T.round(2).to_string())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(OUT, index=False)
    print(f"saved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
