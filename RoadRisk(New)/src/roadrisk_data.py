"""RoadRisk IL: CBS road-accident files -> clean interurban accidents -> segment panel.

Pipeline (python -m src.roadrisk_data):
    data/raw/roadrisk/h20??13??data.csv   one CBS public-use file per year (2020-2024),
                                          one row per road accident with casualties
      -> load_accidents        read every year, check that the columns are identical
      -> clean_interurban      keep interurban accidents that have a road number and km,
                               add time, severity and segment columns
      -> build_segment_panel   one row per (2-km road segment, year, 3-hour block, day type)
                               with the number of accidents in it (zeros included)
      -> data/processed/roadrisk_accidents.parquet, roadrisk_panel.parquet,
         roadrisk_cleaning_report.json

Source: Central Bureau of Statistics, "Road accidents with casualties - PUF",
data.gov.il dataset `2023-puf` (2020-2024), license shown on the portal: Other (Open).

Coding facts used below (from the 2024 codebook, checked 2026-11-29):
    SUG_DEREH   1 urban junction, 2 urban non-junction, 3 interurban junction, 4 interurban non-junction
    KM          kilometre post in units of 100 m (e.g. 2185 = km 218.5)
    SHAA        96 quarter-hour slots: 1 = 00:00-00:14 ... 96 = 23:45-23:59
    YOM_BASHAVUA 1 Sunday ... 7 Saturday
    YOM_LAYLA   1 day, 5 night (computed by CBS from daylight hours)
    SUG_YOM     1 holiday, 2 holiday eve, 3 chol hamoed, 4 other day
    HUMRAT_TEUNA 1 fatal, 2 severe, 3 light
    MEZEG_AVIR  1 clear, 2 rainy, 3 hot/sharav, 4 foggy, 5 other, 9 unknown
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "roadrisk"
PROCESSED_DIR = ROOT / "data" / "processed"

EXPECTED_COLUMNS = [
    "pk_teuna_fikt", "sug_tik", "THUM_GEOGRAFI", "SUG_DEREH", "SEMEL_YISHUV", "REHOV1",
    "REHOV2", "BAYIT", "ZOMET_IRONI", "KVISH1", "KVISH2", "KM", "ZOMET_LO_IRONI", "YEHIDA",
    "SHNAT_TEUNA", "HODESH_TEUNA", "SHAA", "SUG_YOM", "YOM_LAYLA", "YOM_BASHAVUA",
    "HUMRAT_TEUNA", "SUG_TEUNA", "HAD_MASLUL", "RAV_MASLUL", "MEHIRUT_MUTERET", "TKINUT",
    "ROHAV", "SIMUN_TIMRUR", "TEURA", "MEZEG_AVIR", "PNE_KVISH", "SUG_EZEM", "MERHAK_EZEM",
    "LO_HAZA", "OFEN_HAZIYA", "MEKOM_HAZIYA", "KIVUN_HAZIYA", "MAHOZ", "NAFA", "EZOR_TIVI",
    "MAAMAD_MINIZIPALI", "ZURAT_ISHUV", "STATUS_IGUN", "X", "Y",
]

INTERURBAN_ROAD_TYPES = {3, 4}
KM_UNITS_PER_KM = 10          # KM is stored in hundreds of metres
SEGMENT_KM = 2                # segment length used for the panel
BLOCK_HOURS = 3               # 8 blocks of 3 hours
N_BLOCKS = 24 // BLOCK_HOURS
UNKNOWN_WEATHER = 9

# Day type from the weekday only (holidays are a later feature, see SUG_YOM).
DAY_TYPES = {0: "Sun-Thu", 1: "Friday", 2: "Saturday"}


# --------------------------------------------------------------------------- load
def load_accidents(raw_dir: Path | str = RAW_DIR) -> pd.DataFrame:
    """Read every yearly data file and stack them. Fails loudly on a schema change."""
    files = sorted(Path(raw_dir).glob("h20*data.csv"))
    if not files:
        raise FileNotFoundError(
            f"No CBS accident files in {raw_dir}. Download 'data - <year>' from "
            "https://data.gov.il/he/datasets/lamas/2023-puf (see README)."
        )
    frames = []
    for path in files:
        df = pd.read_csv(path, encoding="utf-8-sig")
        if list(df.columns) != EXPECTED_COLUMNS:
            raise ValueError(f"{path.name}: columns differ from the 2024 codebook")
        frames.append(df)
    acc = pd.concat(frames, ignore_index=True)
    if acc["pk_teuna_fikt"].duplicated().any():
        raise ValueError("Duplicate accident ids across yearly files")
    return acc


# -------------------------------------------------------------------------- clean
def clean_interurban(acc: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Keep interurban accidents that can be placed on a road segment.

    Returns the clean table and a report with the row count after every step,
    so each cleaning decision can be quoted with its effect.
    """
    report = {"all_accidents": len(acc)}

    df = acc[acc["SUG_DEREH"].isin(INTERURBAN_ROAD_TYPES)].copy()
    report["interurban"] = len(df)

    has_position = df["KVISH1"].notna() & df["KM"].notna()
    report["dropped_no_road_or_km"] = int((~has_position).sum())
    df = df[has_position]

    negative_km = df["KM"] < 0
    report["dropped_negative_km"] = int(negative_km.sum())
    df = df[~negative_km].copy()

    df["road"] = df["KVISH1"].astype(int)
    df["km"] = df["KM"] / KM_UNITS_PER_KM
    df["segment_start_km"] = (df["km"] // SEGMENT_KM * SEGMENT_KM).astype(int)
    df["segment"] = df["road"].astype(str) + "-" + df["segment_start_km"].astype(str)

    df["year"] = df["SHNAT_TEUNA"].astype(int)
    df["month"] = df["HODESH_TEUNA"].astype(int)
    df["hour"] = ((df["SHAA"] - 1) // 4).astype(int)
    df["block"] = df["hour"] // BLOCK_HOURS
    df["weekday"] = df["YOM_BASHAVUA"].astype(int)          # 1 Sunday ... 7 Saturday
    df["day_type"] = np.select([df["weekday"] == 6, df["weekday"] == 7], [1, 2], 0)
    df["is_night"] = (df["YOM_LAYLA"] == 5).astype(int)
    df["is_junction"] = (df["SUG_DEREH"] == 3).astype(int)
    df["holiday_type"] = df["SUG_YOM"].astype(int)

    df["severe"] = (df["HUMRAT_TEUNA"] <= 2).astype(int)    # fatal or severe
    df["fatal"] = (df["HUMRAT_TEUNA"] == 1).astype(int)

    # "Unknown" weather is missing information, not a weather type.
    df["weather"] = df["MEZEG_AVIR"].where(df["MEZEG_AVIR"] != UNKNOWN_WEATHER)
    df["is_rain"] = (df["MEZEG_AVIR"] == 2).astype(int)

    report["clean_interurban"] = len(df)
    report["years"] = sorted(int(y) for y in df["year"].unique())
    return df.reset_index(drop=True), report


# -------------------------------------------------------------------------- panel
def day_type_counts(year: int) -> dict[int, int]:
    """Number of calendar days of each day type in a year (exposure in days)."""
    days = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    dow = days.day_of_week                   # Monday 0 ... Sunday 6
    return {0: int((dow <= 3).sum() + (dow == 6).sum()),  # Sunday-Thursday
            1: int((dow == 4).sum()),
            2: int((dow == 5).sum())}


def segment_universe(acc: pd.DataFrame) -> pd.DataFrame:
    """All 2-km segments between the lowest and highest km seen on each road.

    Segments that never had an accident are included, so the panel has real zeros.
    Kilometre posts do not always start at 0 (road 3 runs from about km 228,
    continuing another road's count), so the range starts at the lowest km seen.
    A road's ends that never had an accident are therefore cut short.
    """
    bounds = acc.groupby("road")["segment_start_km"].agg(["min", "max"])
    rows = [(road, start) for road, (lo, hi) in bounds.iterrows()
            for start in range(lo, hi + SEGMENT_KM, SEGMENT_KM)]
    seg = pd.DataFrame(rows, columns=["road", "segment_start_km"])
    seg["segment"] = seg["road"].astype(str) + "-" + seg["segment_start_km"].astype(str)
    return seg


def build_segment_panel(acc: pd.DataFrame) -> pd.DataFrame:
    """One row per (segment, year, 3-hour block, day type), with the accident count.

    `n_days` is the number of calendar days of that day type in the year: the
    exposure in time. Accidents per day in the cell = accidents / n_days.
    Note: there is no traffic volume, so this is a count of reported accidents,
    not a risk per vehicle.
    """
    seg = segment_universe(acc)
    years = sorted(acc["year"].unique())
    grid = pd.MultiIndex.from_product(
        [seg["segment"], years, range(N_BLOCKS), list(DAY_TYPES)],
        names=["segment", "year", "block", "day_type"],
    ).to_frame(index=False)
    grid = grid.merge(seg, on="segment", how="left")

    days = pd.DataFrame([(y, t, n) for y in years for t, n in day_type_counts(y).items()],
                        columns=["year", "day_type", "n_days"])
    grid = grid.merge(days, on=["year", "day_type"], how="left")

    counts = (acc.groupby(["segment", "year", "block", "day_type"]).size()
                 .rename("accidents").reset_index())
    panel = grid.merge(counts, on=["segment", "year", "block", "day_type"], how="left")
    panel["accidents"] = panel["accidents"].fillna(0).astype(int)
    panel["any_accident"] = (panel["accidents"] > 0).astype(int)
    if panel["accidents"].sum() != len(acc):
        raise AssertionError("Panel lost or duplicated accidents")
    return panel


# --------------------------------------------------------------------------- main
def main() -> None:
    acc = load_accidents()
    clean, report = clean_interurban(acc)
    panel = build_segment_panel(clean)
    report.update(
        segments=int(panel["segment"].nunique()),
        roads=int(panel["road"].nunique()),
        panel_rows=len(panel),
        panel_rows_with_accident=int(panel["any_accident"].sum()),
    )
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(PROCESSED_DIR / "roadrisk_accidents.parquet", index=False)
    panel.to_parquet(PROCESSED_DIR / "roadrisk_panel.parquet", index=False)
    (PROCESSED_DIR / "roadrisk_cleaning_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    for key, value in report.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
