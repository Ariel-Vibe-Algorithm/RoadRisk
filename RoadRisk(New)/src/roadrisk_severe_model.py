"""RoadRisk IL: the main model, on severe and fatal accidents only.

    python -m src.roadrisk_severe_model
    (after python -m src.roadrisk_data and python -m src.roadrisk_anyway)

Decision of 1.12.2026: light accidents are ignored; the app is about severe and fatal
accidents. A year-by-year check (9.12) also found that light accidents are reported
less every year (interurban: -38% from 2021 to 2024, while severe and fatal rose 19%),
so a count that includes them drifts for reasons that are not road safety.

y = severe or fatal interurban accidents (ANYWAY safety-data, placed on the 3,120 CBS
2-km segments, see src.roadrisk_anyway) per (segment, year, 3-hour block, day type).
Features, algorithms and the decision rule are exactly those of the M3 model in
src.roadrisk_model; only the target and the years change.

Protocol (all splits by year; 2015 is history only):
    choose the algorithm   train 2016-2022, validate 2023
    test                   train 2016-2023, test 2024 (reported numbers, one run)
    production model       train 2016-2024, features from 2015-2024
2025-2026 are the held-out test of the ANYWAY data and are not loaded.

Placement without the future (fixed 9.12.2026): src.roadrisk_anyway places every
accident through the nearest CBS accident of 2020-2024. When a year Y is evaluated,
that would place its history through CBS points of Y and later, and drop old accidents
with no later CBS accident nearby, so the history would "know" where accidents happen
in Y. For validation and test, the accidents before Y are placed again with CBS points
of years before Y only (`place_as_of`). Before the fix the reported PR-AUC was about
0.001-0.002 too high. The production model may use all of 2020-2024: it is past for
the years it predicts.
The app uses the model only if it beats the baseline on 2024 and the 95% bootstrap
interval of the PR-AUC gain is above zero; otherwise the baseline.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import joblib
import pandas as pd

from src.roadrisk_anyway import assign_segments
from src.roadrisk_model import (bootstrap_pr_auc_gain, build_dataset, ceiling_report, evaluate,
                                expected_count, fit, history_features, make_models, FEATURES)
from src.roadrisk_trend import severe_panel

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"

FIRST_YEAR, VAL_YEAR, TEST_YEAR = 2015, 2023, 2024
BASELINE = "Baseline (segment rate x profile)"
BUNDLE_FILE = "roadrisk_severe_model.joblib"
METRICS_FILE = "roadrisk_severe_metrics.json"


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Severe/fatal accidents up to TEST_YEAR (held-out years dropped) and their panel."""
    acc = pd.read_parquet(PROCESSED / "anyway_severe_accidents.parquet")
    acc = acc[~acc["held_out"] & acc["year"].between(FIRST_YEAR, TEST_YEAR)]
    segments = pd.read_parquet(PROCESSED / "roadrisk_panel.parquet",
                               columns=["segment", "road", "segment_start_km"])
    return acc, severe_panel(acc, segments)


def place_as_of(acc: pd.DataFrame, cbs: pd.DataFrame, year: int) -> pd.DataFrame:
    """Accidents up to `year`, as they could be placed when `year` is predicted.

    Accidents before `year` are placed again through CBS points of earlier years only.
    Accidents of `year` keep their placement: their location is the label, not a feature.
    Later years are dropped.
    """
    hist = assign_segments(acc[acc["year"] < year].drop(columns=["segment", "dist_m"]),
                           cbs[cbs["year"] < year])
    return pd.concat([hist, acc[acc["year"] == year]]).sort_index()


def evaluation_inputs(acc: pd.DataFrame, cbs: pd.DataFrame, segments: pd.DataFrame,
                      year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Accidents and panel for evaluating `year`, with placement free of `year` and later."""
    a = place_as_of(acc, cbs, year)
    lost = int((acc.loc[acc["year"] < year, "segment"].notna()
                & a.loc[a["year"] < year, "segment"].isna()).sum())
    print(f"evaluating {year}: {lost} history accidents not placed without CBS points of {year} and later")
    return a, severe_panel(a, segments)


def main() -> None:
    acc, panel = load_inputs()
    per_year = panel.groupby("year")["accidents"].sum()
    print("severe/fatal accidents per year:", per_year.to_dict())
    cbs = pd.read_parquet(PROCESSED / "roadrisk_accidents.parquet",
                          columns=["pk_teuna_fikt", "road", "X", "Y", "segment", "year"])
    segments = panel[["segment", "road", "segment_start_km"]].drop_duplicates("segment")

    # 1. Choose the algorithm on VAL_YEAR
    acc_v, panel_v = evaluation_inputs(acc, cbs, segments, VAL_YEAR)
    train_v = build_dataset(panel_v, acc_v, list(range(FIRST_YEAR + 1, VAL_YEAR)))
    val = build_dataset(panel_v, acc_v, [VAL_YEAR])
    validation = {BASELINE: evaluate(val["accidents"], val["base_rate"] * val["n_days"])}
    for name, model in make_models().items():
        validation[name] = evaluate(val["accidents"], expected_count(fit(model, train_v), val))
        print(f"validation {VAL_YEAR} | {name}: PR-AUC {validation[name]['pr_auc']:.4f}")
    best = max((k for k in validation if k != BASELINE), key=lambda k: validation[k]["pr_auc"])

    # 2. Test on TEST_YEAR (all algorithms, for the record; only `best` counts)
    acc_t, panel_t = evaluation_inputs(acc, cbs, segments, TEST_YEAR)
    train_t = build_dataset(panel_t, acc_t, list(range(FIRST_YEAR + 1, TEST_YEAR)))
    test = build_dataset(panel_t, acc_t, [TEST_YEAR])
    lam_base = test["base_rate"].to_numpy() * test["n_days"].to_numpy()
    results = {BASELINE: evaluate(test["accidents"], lam_base)}
    lam_test = {}
    for name, model in make_models().items():
        lam_test[name] = expected_count(fit(model, train_t), test)
        results[name] = evaluate(test["accidents"], lam_test[name])
        print(f"test {TEST_YEAR} | {name}: PR-AUC {results[name]['pr_auc']:.4f}")
    gain = bootstrap_pr_auc_gain(test, lam_test[best], lam_base)
    beats = results[best]["pr_auc"] > results[BASELINE]["pr_auc"] and gain["ci95"][0] > 0
    print(f"chosen: {best} | PR-AUC gain {gain['mean']:+.4f}, 95% CI {gain['ci95']} | used in app: {beats}")
    ceiling = ceiling_report(test, lam_test[best], panel_t)
    print(f"PR-AUC ceiling {TEST_YEAR}: {ceiling}")

    # 3. Production model: all labelled years; features for the future from FIRST_YEAR-TEST_YEAR
    final = fit(make_models()[best], build_dataset(panel, acc, list(range(FIRST_YEAR + 1, TEST_YEAR + 1))))
    years = list(range(FIRST_YEAR, TEST_YEAR + 1))
    type_days = panel.drop_duplicates(["year", "day_type"]).groupby("day_type")["n_days"].sum()
    bundle = {
        "pipeline": final, "features": FEATURES, "history_years": years,
        "history": history_features(panel, acc, years),
        "days_per_year": {int(d): float(n) / len(years) for d, n in type_days.items()},
        "model_used_in_app": bool(beats),
        "target": "severe or fatal accidents",
    }
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODELS / BUNDLE_FILE, compress=3)        # a random forest is ~30 MB raw
    (MODELS / METRICS_FILE).write_text(json.dumps({
        "trained_on": str(date.today()),
        "source": "ANYWAY safety-data (killed and severely injured), placed on CBS 2-km segments",
        "unit": "2-km interurban segment x year x 3-hour block x day type",
        "target": "severe or fatal accidents in the cell; scores use P(at least one) = 1 - exp(-expected)",
        "accidents_per_year": {int(k): int(v) for k, v in per_year.items()},
        "chosen_on_validation": VAL_YEAR,
        "chosen_algorithm": best,
        "validation": validation,
        "test_year": TEST_YEAR,
        "test": results,
        "pr_auc_gain_vs_baseline": gain,
        "pr_auc_ceiling": ceiling,
        "model_used_in_app": bool(beats),
        "note": "2025-2026 held out and not loaded. Validation and test place the history only "
                "through CBS points of earlier years (place_as_of); the production model uses all.",
    }, indent=2), encoding="utf-8")
    print(f"saved models/{BUNDLE_FILE} and models/{METRICS_FILE}")


if __name__ == "__main__":
    main()
