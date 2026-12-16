"""RoadRisk IL: does weather help predict severe and fatal accidents? (an experiment)

    python -m src.roadrisk_weather_model
    (after src.roadrisk_data, src.roadrisk_anyway and src.roadrisk_weather)

Unit: weather grid cell (0.25 degrees) x date x 3-hour block. y = severe or fatal
interurban accidents placed in the cell (ANYWAY data, exact dates).

Exposure: the cell's past rate for that block and day type, from EARLIER years only
(expanding window from 2015), so the models predict a multiplier on it.

Two models, same algorithm (Poisson gradient boosting), same rows:
    time only        month, block, day type
    time + weather   + rain in the block, mean and max temperature, humidity,
                       max gust, cloud cover, days since the last rainy day
The gap between them is what weather adds BEYOND the season and the hour.
The weather set was fixed before looking at any result.

Protocol: validate on 2023 (train 2016-2022) and, as a second check, on 2022
(train 2016-2021). 2024 is kept for the single run after the freeze on 12.12 and
2025-2026 are a held-out test: neither is used here.
Weather is the OBSERVED weather: in the app it would come from a forecast (up to
about 16 days) or from a dry / rainy switch.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, mean_poisson_deviance

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"

FIRST_YEAR, LAST_YEAR = 2015, 2023
TIME_FEATURES = ["month", "block", "day_type"]
WEATHER_FEATURES = ["rain_mm", "temp_mean", "temp_max", "humidity", "gust_max", "cloud", "days_since_rain"]
RAINY_DAY_MM = 1.0
MAX_DRY_DAYS = 120


# ------------------------------------------------------------------------- data
def block_weather(hourly: pd.DataFrame) -> pd.DataFrame:
    """Hourly weather -> one row per (cell, date, 3-hour block)."""
    h = hourly.copy()
    h["date"], h["block"] = h["time"].dt.normalize(), h["time"].dt.hour // 3
    b = h.groupby(["cell", "date", "block"]).agg(
        rain_mm=("precipitation", "sum"), temp_mean=("temperature_2m", "mean"),
        temp_max=("temperature_2m", "max"), humidity=("relative_humidity_2m", "mean"),
        gust_max=("wind_gusts_10m", "max"), cloud=("cloud_cover", "mean")).reset_index()
    # Days since the last rainy day BEFORE this date (the "first rain" effect)
    d = h.groupby(["cell", "date"])["precipitation"].sum().rename("mm").reset_index().sort_values(["cell", "date"])
    last = d["date"].where(d["mm"] >= RAINY_DAY_MM).groupby(d["cell"]).shift(1)
    d["last_rain"] = last.groupby(d["cell"]).ffill()
    d["days_since_rain"] = ((d["date"] - d["last_rain"]).dt.days.fillna(MAX_DRY_DAYS)).clip(upper=MAX_DRY_DAYS)
    return b.merge(d[["cell", "date", "days_since_rain"]], on=["cell", "date"], how="left")


def day_type_of(dates: pd.Series) -> np.ndarray:
    wd = dates.dt.day_of_week                       # Monday 0 ... Friday 4, Saturday 5
    return np.select([wd == 4, wd == 5], [1, 2], 0)


def build_panel(acc: pd.DataFrame, loc: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Every (cell, date, block) with weather, y, time features and the expanding-window exposure."""
    a = acc[acc["segment"].notna() & acc["year"].between(FIRST_YEAR, LAST_YEAR)]
    a = a.merge(loc[["segment", "cell"]], on="segment")
    y = a.groupby(["cell", "date", "block"]).size().rename("y")
    p = weather[weather["date"].dt.year.between(FIRST_YEAR, LAST_YEAR)].merge(
        y.reset_index(), on=["cell", "date", "block"], how="left")
    p["y"] = p["y"].fillna(0).astype(int)
    p["year"], p["month"] = p["date"].dt.year, p["date"].dt.month
    p["day_type"] = day_type_of(p["date"])

    # Exposure: (past accidents + 0.5) / past days, per cell x block x day type, years before
    parts = []
    for yr in range(FIRST_YEAR + 1, LAST_YEAR + 1):
        hist = p[p["year"] < yr]
        g = hist.groupby(["cell", "block", "day_type"]).agg(n=("y", "sum"), days=("y", "size"))
        base = ((g["n"] + 0.5) / g["days"]).rename("base")
        cur = p[p["year"] == yr].join(base, on=["cell", "block", "day_type"])
        parts.append(cur)
    out = pd.concat(parts, ignore_index=True)
    return out.dropna(subset=["base"])


# ------------------------------------------------------------------------ model
def make_model(features: list[str], seed: int = 0) -> HistGradientBoostingRegressor:
    cat = [features.index(c) for c in TIME_FEATURES if c in features]
    return HistGradientBoostingRegressor(loss="poisson", learning_rate=0.05, max_iter=300, max_leaf_nodes=15,
                                         min_samples_leaf=200, l2_regularization=1.0,
                                         categorical_features=cat or None, random_state=seed)


def fit_predict(features: list[str], train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Fit a multiplier on the exposure (rate = y / base, weight = base); return expected counts."""
    m = make_model(features).fit(train[features], train["y"] / train["base"], sample_weight=train["base"])
    return np.clip(m.predict(test[features]), 1e-9, None) * test["base"].to_numpy(), m


def scores(y, lam) -> dict:
    y, lam = np.asarray(y), np.asarray(lam)
    return {"poisson_deviance": float(mean_poisson_deviance(y, lam)),
            "pr_auc": float(average_precision_score(y > 0, 1 - np.exp(-lam))),
            "predicted_over_actual": float(lam.sum() / y.sum())}


def bootstrap_gain(test: pd.DataFrame, lam_a, lam_b, n: int = 300, seed: int = 0) -> dict:
    """95% intervals of (b - a) for deviance and PR-AUC, resampling whole DATES."""
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(test["date"])
    rows_of = pd.Series(np.arange(len(test))).groupby(codes).apply(np.array).to_list()
    y = test["y"].to_numpy()
    dev, pr = [], []
    for _ in range(n):
        idx = np.concatenate([rows_of[i] for i in rng.integers(0, len(uniq), len(uniq))])
        sa, sb = scores(y[idx], lam_a[idx]), scores(y[idx], lam_b[idx])
        dev.append(sb["poisson_deviance"] - sa["poisson_deviance"])
        pr.append(sb["pr_auc"] - sa["pr_auc"])
    ci = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
    return {"deviance_change": {"mean": float(np.mean(dev)), "ci95": ci(dev)},
            "pr_auc_change": {"mean": float(np.mean(pr)), "ci95": ci(pr)}}


def permutation_importance(model, test: pd.DataFrame, features: list[str], cols: list[str],
                           repeats: int = 3, seed: int = 0) -> dict:
    """Rise in validation deviance when one weather column is shuffled."""
    rng = np.random.default_rng(seed)
    base_lam = np.clip(model.predict(test[features]), 1e-9, None) * test["base"].to_numpy()
    ref = mean_poisson_deviance(test["y"], base_lam)
    out = {}
    for c in cols:
        rises = []
        for _ in range(repeats):
            x = test[features].copy()
            x[c] = rng.permutation(x[c].to_numpy())
            lam = np.clip(model.predict(x), 1e-9, None) * test["base"].to_numpy()
            rises.append(mean_poisson_deviance(test["y"], lam) - ref)
        out[c] = float(np.mean(rises))
    return out


# ------------------------------------------------------------------------- main
def main() -> None:
    acc = pd.read_parquet(PROCESSED / "anyway_severe_accidents.parquet")
    acc = acc[~acc["held_out"]]
    loc = pd.read_parquet(PROCESSED / "segment_locations.parquet")
    weather = block_weather(pd.read_parquet(PROCESSED / "weather_hourly.parquet"))
    panel = build_panel(acc, loc, weather)
    print(f"panel {len(panel):,} rows (cell x date x block, {FIRST_YEAR + 1}-{LAST_YEAR}), "
          f"{panel['y'].sum():,} accidents, {(panel['y'] > 0).mean():.2%} of rows with one")

    with_weather = TIME_FEATURES + WEATHER_FEATURES
    results = {}
    for val_year in (2023, 2022):
        train = panel[panel["year"] < val_year]
        test = panel[panel["year"] == val_year].reset_index(drop=True)
        lam_base = test["base"].to_numpy()
        lam_time, _ = fit_predict(TIME_FEATURES, train, test)
        lam_wx, m_wx = fit_predict(with_weather, train, test)
        r = {"exposure only (baseline)": scores(test["y"], lam_base),
             "time only": scores(test["y"], lam_time),
             "time + weather": scores(test["y"], lam_wx),
             "weather_gain_vs_time_only": bootstrap_gain(test, lam_time, lam_wx)}
        if val_year == 2023:
            r["permutation_importance_deviance_rise"] = permutation_importance(m_wx, test, with_weather,
                                                                               WEATHER_FEATURES)
        results[str(val_year)] = r
        g = r["weather_gain_vs_time_only"]
        print(f"validation {val_year}: deviance time {r['time only']['poisson_deviance']:.5f} -> "
              f"+weather {r['time + weather']['poisson_deviance']:.5f} "
              f"(change {g['deviance_change']['mean']:+.5f}, 95% CI {np.round(g['deviance_change']['ci95'], 5)}) | "
              f"PR-AUC {r['time only']['pr_auc']:.4f} -> {r['time + weather']['pr_auc']:.4f} "
              f"(95% CI of change {np.round(g['pr_auc_change']['ci95'], 4)})")
    print("permutation importance on 2023 (deviance rise):",
          {k: f"{v:.2e}" for k, v in results["2023"]["permutation_importance_deviance_rise"].items()})

    MODELS.mkdir(parents=True, exist_ok=True)
    (MODELS / "roadrisk_weather_experiment.json").write_text(json.dumps({
        "unit": "0.25-degree weather cell x date x 3-hour block; y = severe or fatal interurban accidents",
        "weather_features": WEATHER_FEATURES, "time_features": TIME_FEATURES,
        "rows": int(len(panel)), "accidents": int(panel["y"].sum()),
        "note": "2024-2026 not used. Observed weather; the app would need a forecast or a switch.",
        "validation": results,
    }, indent=2), encoding="utf-8")
    print("saved models/roadrisk_weather_experiment.json")


if __name__ == "__main__":
    main()
