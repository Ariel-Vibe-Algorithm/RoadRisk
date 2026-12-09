"""RoadRisk IL: severe and fatal accidents are rising. How should the model follow the trend?

    python -m src.roadrisk_trend
    (after src.roadrisk_data and src.roadrisk_anyway)

Target: severe or fatal interurban accidents (ANYWAY, exact dates, 2015-2024) in the
M3 panel unit: 2-km segment x year x 3-hour block x day type, on the 3,120 CBS segments.
Interurban severe and fatal accidents rose from 768 (2015) to 1,167 (2024).

Two ways to follow the trend, fixed before looking at any result, crossed:
    history weights   equal (as M3) | exponential decay, half-life 2 or 4 years
    total calibration none | LEVEL: scale the year's total to the last history year's
                      rate | TREND: to a log-linear fit of the last 5 history years
Each variant is scored for the M3 baseline (segment rate x profile) and for the M3
algorithm (Poisson gradient boosting). Calibration multiplies all rows of a year by
one number, so it changes deviance and predicted/actual but not PR-AUC.

Everything is computed from years before the scored year. Validation: 2023 (train
2016-2022) and 2022 (train 2016-2021). 2024 is kept for the run after the freeze;
2025-2026 are the held-out test and are not loaded.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.roadrisk_data import day_type_counts
from src.roadrisk_model import attach_features, evaluate, expected_count, fit, history_features, make_models

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"

FIRST_YEAR, LAST_YEAR = 2015, 2024
HALF_LIVES = [None, 4, 2]                  # None = equal weights, as in M3
CALIBRATIONS = ["none", "level", "trend"]
TREND_YEARS = 5
ALGO = "Gradient boosting (Poisson)"


# ------------------------------------------------------------------------- data
def severe_panel(acc: pd.DataFrame, segments: pd.DataFrame) -> pd.DataFrame:
    """Every (CBS segment, year, block, day type), 2015-2024, with severe/fatal accident counts."""
    a = acc[acc["segment"].notna() & acc["year"].between(FIRST_YEAR, LAST_YEAR)]
    seg = segments[["segment", "road", "segment_start_km"]].drop_duplicates("segment")
    years = list(range(FIRST_YEAR, LAST_YEAR + 1))
    grid = pd.MultiIndex.from_product([seg["segment"], years, range(8), [0, 1, 2]],
                                      names=["segment", "year", "block", "day_type"]).to_frame(index=False)
    grid = grid.merge(seg, on="segment", how="left")
    days = pd.DataFrame([(y, t, n) for y in years for t, n in day_type_counts(y).items()],
                        columns=["year", "day_type", "n_days"])
    grid = grid.merge(days, on=["year", "day_type"])
    counts = a.groupby(["segment", "year", "block", "day_type"]).size().rename("accidents").reset_index()
    p = grid.merge(counts, on=["segment", "year", "block", "day_type"], how="left")
    p["accidents"] = p["accidents"].fillna(0).astype(int)
    if p["accidents"].sum() != a["segment"].isin(seg["segment"]).sum():
        raise AssertionError("Panel lost or duplicated accidents")
    return p


# --------------------------------------------------------------------- history
def weighted_history(panel: pd.DataFrame, acc: pd.DataFrame, hist_years: list[int],
                     half_life: float | None) -> dict:
    """M3 history features with year weights 0.5 ** ((last year - year) / half_life)."""
    if half_life is None:
        return history_features(panel, acc, hist_years)
    w = 0.5 ** ((max(hist_years) - panel["year"]) / half_life)
    return history_features(panel.assign(accidents=panel["accidents"] * w, n_days=panel["n_days"] * w),
                            acc, hist_years)


def build(panel: pd.DataFrame, acc: pd.DataFrame, years: list[int], half_life: float | None) -> pd.DataFrame:
    """Rows of the given years, each with (weighted) features from all earlier years."""
    parts = [attach_features(panel[panel["year"] == y],
                             weighted_history(panel, acc, list(range(FIRST_YEAR, y)), half_life))
             for y in years]
    return pd.concat(parts, ignore_index=True)


def target_rate(panel: pd.DataFrame, year: int, how: str) -> float | None:
    """Accidents per day expected network-wide in `year`, from earlier years only."""
    yearly = panel[panel["year"] < year].groupby("year").agg(n=("accidents", "sum"))
    yearly["days"] = [sum(day_type_counts(y).values()) for y in yearly.index]
    rate = yearly["n"] / yearly["days"]
    if how == "none":
        return None
    if how == "level":
        return float(rate.iloc[-1])
    last = rate.iloc[-TREND_YEARS:]
    b, a = np.polyfit(last.index.to_numpy(), np.log(last.to_numpy()), 1)
    return float(np.exp(a + b * year))


def calibrate(lam: np.ndarray, rows: pd.DataFrame, rate: float | None) -> np.ndarray:
    """Scale a year's expected counts so their total matches rate x days in the year."""
    if rate is None:
        return lam
    days = sum(day_type_counts(int(rows["year"].iloc[0])).values())
    return lam * (rate * days / lam.sum())


# ------------------------------------------------------------------------- main
def main() -> None:
    acc = pd.read_parquet(PROCESSED / "anyway_severe_accidents.parquet")
    acc = acc[~acc["held_out"] & acc["year"].le(LAST_YEAR)]
    segments = pd.read_parquet(PROCESSED / "roadrisk_panel.parquet", columns=["segment", "road", "segment_start_km"])
    panel = severe_panel(acc, segments)
    per_year = panel.groupby("year")["accidents"].sum()
    print("severe/fatal accidents placed per year:", per_year.to_dict())

    results = {}
    for val_year in (2023, 2022):
        rows = []
        for hl in HALF_LIVES:
            train = build(panel, acc, list(range(FIRST_YEAR + 1, val_year)), hl)
            val = build(panel, acc, [val_year], hl)
            lam = {"Baseline (segment rate x profile)": (val["base_rate"] * val["n_days"]).to_numpy(),
                   ALGO: expected_count(fit(make_models()[ALGO], train), val)}
            for cal in CALIBRATIONS:
                rate = target_rate(panel, val_year, cal)
                for model, l in lam.items():
                    s = evaluate(val["accidents"], calibrate(l, val, rate))
                    rows.append({"model": model, "half_life": hl or "equal", "calibration": cal, **s})
        df = pd.DataFrame(rows)
        results[str(val_year)] = df.to_dict(orient="records")
        print(f"\nvalidation {val_year} (actual {per_year[val_year]} accidents):")
        print(df[["model", "half_life", "calibration", "pr_auc", "poisson_deviance", "predicted_over_actual"]]
              .round(4).to_string(index=False))

    MODELS.mkdir(parents=True, exist_ok=True)
    (MODELS / "roadrisk_trend_experiment.json").write_text(json.dumps({
        "target": "severe or fatal interurban accidents (ANYWAY), segment x year x block x day type",
        "accidents_per_year": {int(k): int(v) for k, v in per_year.items()},
        "half_lives": [h or "equal" for h in HALF_LIVES], "calibrations": CALIBRATIONS,
        "trend_years": TREND_YEARS, "validation": results,
        "note": "2024 not scored (kept for the freeze); 2025-2026 not loaded.",
    }, indent=2, default=str), encoding="utf-8")
    print("\nsaved models/roadrisk_trend_experiment.json")


if __name__ == "__main__":
    main()
