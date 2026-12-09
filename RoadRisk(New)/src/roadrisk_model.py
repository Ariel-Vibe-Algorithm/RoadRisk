"""RoadRisk IL, M3: model the expected number of accidents per panel cell.

    python -m src.roadrisk_model      (after python -m src.roadrisk_data)

One row = (2-km segment, year, 3-hour block, day type), as built by
src.roadrisk_data. y = number of injury accidents in the cell. The models
predict a RATE per day (Poisson loss, sample weight = n_days), so the
expected count is rate x n_days and P(at least one) = 1 - exp(-count).

No leakage: every feature of a row in year Y is computed from years < Y only
(an expanding window). 2020 has no history, so rows start in 2021.

Protocol (all splits by year):
    choose the algorithm   train 2021-2022, validate 2023
    test                   train 2021-2023, test 2024 (reported numbers)
    production model       train 2021-2024, features from 2020-2024
The app uses the model only if it beats the baseline on 2024 and the 95%
bootstrap interval of the PR-AUC gain is above zero; otherwise the baseline.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import average_precision_score, brier_score_loss, mean_poisson_deviance, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"

NUM_FEATURES = ["base_rate", "seg_rate", "seg_cell_share", "neigh_rate", "road_rate",
                "junction_share", "profile", "n_hist_years"]
CAT_FEATURES = ["block", "day_type", "road_class"]
FEATURES = NUM_FEATURES + CAT_FEATURES
# Floor inside log() for the linear model. Rates are about 0.001-0.07 accidents a day;
# 1e-6 made zero-history segments extreme (log = -13.8). Chosen on the 2023 validation
# (PR-AUC 0.212 with 1e-6, 0.237 with 1e-3, 0.230 with 1e-2); trees are unaffected.
EPS = 1e-3


# ----------------------------------------------------------------------- features
def history_features(panel: pd.DataFrame, acc: pd.DataFrame, hist_years: list[int]) -> dict:
    """Everything a model may know, computed from the history years only."""
    hp = panel[panel["year"].isin(hist_years)]
    ha = acc[acc["year"].isin(hist_years)]
    type_days = hp.drop_duplicates(["year", "day_type"]).groupby("day_type")["n_days"].sum()
    days = float(type_days.sum())

    seg = hp.groupby("segment").agg(road=("road", "first"), km=("segment_start_km", "first"),
                                    n=("accidents", "sum"))
    seg["seg_rate"] = seg["n"] / days                                 # accidents per day

    # Neighbours: the 2-km segments just before and after on the same road
    key = seg.reset_index().set_index(["road", "km"])["seg_rate"]
    prev = key.reindex(pd.MultiIndex.from_arrays([seg["road"], seg["km"] - 2])).to_numpy()
    nxt = key.reindex(pd.MultiIndex.from_arrays([seg["road"], seg["km"] + 2])).to_numpy()
    both = np.vstack([prev, nxt])
    n_known = (~np.isnan(both)).sum(axis=0)
    seg["neigh_rate"] = np.where(n_known > 0, np.nansum(both, axis=0) / np.maximum(n_known, 1), np.nan)

    road = seg.groupby("road").agg(rn=("n", "sum"), rs=("n", "size"))
    seg["road_rate"] = seg["road"].map(road["rn"] / road["rs"] / days)
    seg["junction_share"] = ha.groupby("segment")["is_junction"].mean()   # NaN if no accident
    seg["road_class"] = seg["road"].astype(str).str.len().clip(upper=4)

    # Network hour/day profile: a cell's accidents per day relative to an average day
    cell = hp.groupby(["block", "day_type"])["accidents"].sum()
    profile = (cell / cell.index.get_level_values("day_type").map(type_days).to_numpy()
               / (hp["accidents"].sum() / days)).rename("profile")

    # The segment's own share of accidents in each (block, day type), NaN without history
    sc = hp.groupby(["segment", "block", "day_type"])["accidents"].sum().rename("sc").reset_index()
    sc["seg_cell_share"] = sc["sc"] / sc["segment"].map(seg["n"]).replace(0, np.nan)
    return {"seg": seg, "profile": profile, "seg_cell": sc.set_index(["segment", "block", "day_type"]),
            "n_hist_years": len(hist_years)}


def attach_features(rows: pd.DataFrame, h: dict) -> pd.DataFrame:
    """Add the feature columns to panel rows (one year), from a history_features() result."""
    out = rows.copy()
    seg = h["seg"]
    for col in ["seg_rate", "neigh_rate", "road_rate", "junction_share", "road_class"]:
        out[col] = out["segment"].map(seg[col])
    out["profile"] = pd.MultiIndex.from_frame(out[["block", "day_type"]]).map(h["profile"]).to_numpy()
    idx = pd.MultiIndex.from_frame(out[["segment", "block", "day_type"]])
    out["seg_cell_share"] = h["seg_cell"]["seg_cell_share"].reindex(idx).to_numpy()
    out["base_rate"] = out["seg_rate"] * out["profile"]                 # baseline C, per day
    out["n_hist_years"] = h["n_hist_years"]
    return out


def build_dataset(panel: pd.DataFrame, acc: pd.DataFrame, years: list[int]) -> pd.DataFrame:
    """Rows of the given years, each with features from all EARLIER years (expanding window)."""
    first = int(panel["year"].min())
    parts = []
    for y in years:
        hist = list(range(first, y))
        if not hist:
            raise ValueError(f"Year {y} has no history year before it")
        parts.append(attach_features(panel[panel["year"] == y], history_features(panel, acc, hist)))
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------------------- models
def _log(x):
    return np.log(np.asarray(x, dtype=float) + EPS)


def make_models(seed: int = 0) -> dict[str, Pipeline]:
    """Three algorithms, each predicting the accident RATE per day with Poisson-type loss."""
    glm = Pipeline([
        ("prep", ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                              ("log", FunctionTransformer(_log)), ("sc", StandardScaler())]), NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
        ])),
        ("model", PoissonRegressor(alpha=1e-4, max_iter=1000)),
    ])
    rf = Pipeline([
        ("prep", ColumnTransformer([("num", SimpleImputer(strategy="constant", fill_value=-1), FEATURES)])),
        ("model", RandomForestRegressor(n_estimators=150, min_samples_leaf=200, max_features=0.6,
                                        n_jobs=-1, random_state=seed)),
    ])
    hgb = Pipeline([
        ("prep", ColumnTransformer([("num", "passthrough", FEATURES)])),
        ("model", HistGradientBoostingRegressor(
            loss="poisson", learning_rate=0.05, max_iter=300, max_leaf_nodes=15,
            min_samples_leaf=200, l2_regularization=1.0,
            categorical_features=[FEATURES.index(c) for c in CAT_FEATURES], random_state=seed)),
    ])
    return {"Poisson GLM": glm, "Random forest": rf, "Gradient boosting (Poisson)": hgb}


def fit(model: Pipeline, data: pd.DataFrame) -> Pipeline:
    rate = data["accidents"] / data["n_days"]
    return model.fit(data[FEATURES], rate, model__sample_weight=data["n_days"])


def expected_count(model: Pipeline, data: pd.DataFrame) -> np.ndarray:
    return np.clip(model.predict(data[FEATURES]), 0, None) * data["n_days"].to_numpy()


# --------------------------------------------------------------------- evaluation
def evaluate(counts: np.ndarray, lam: np.ndarray) -> dict:
    """Scores for one set of expected counts against the actual counts."""
    counts, lam = np.asarray(counts), np.asarray(lam)
    y = counts > 0
    p = 1 - np.exp(-lam)
    order = np.argsort(-lam, kind="stable")
    top5 = order[: max(1, int(0.05 * len(lam)))]
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "poisson_deviance": float(mean_poisson_deviance(counts, np.clip(lam, 1e-6, None))),
        "top5pct_share_of_accidents": float(counts[top5].sum() / counts.sum()),
        "predicted_over_actual": float(lam.sum() / counts.sum()),
    }


def bootstrap_pr_auc_gain(data: pd.DataFrame, lam_model, lam_base, n: int = 300, seed: int = 0) -> dict:
    """95% interval of PR-AUC(model) - PR-AUC(baseline), resampling whole segments.

    Rows of one segment are correlated, so segments, not rows, are resampled.
    """
    rng = np.random.default_rng(seed)
    codes, uniques = pd.factorize(data["segment"])
    rows_of = pd.Series(np.arange(len(data))).groupby(codes).apply(np.array).to_list()
    y = data["accidents"].to_numpy() > 0
    pm, pb = 1 - np.exp(-np.asarray(lam_model)), 1 - np.exp(-np.asarray(lam_base))
    gains = []
    for _ in range(n):
        idx = np.concatenate([rows_of[i] for i in rng.integers(0, len(uniques), len(uniques))])
        if y[idx].any():
            gains.append(average_precision_score(y[idx], pm[idx]) - average_precision_score(y[idx], pb[idx]))
    lo, hi = np.percentile(gains, [2.5, 97.5])
    return {"mean": float(np.mean(gains)), "ci95": [float(lo), float(hi)]}


def pr_auc_ceiling(lam, extra_sd: float = 0.0, n_sims: int = 20, seed: int = 0) -> float:
    """PR-AUC that a PERFECT model would get if the true expected counts were `lam`.

    Accidents are drawn as Poisson(true rate) many times and scored with the true
    rate itself, so the result is the ceiling set by chance alone. `extra_sd` > 0
    multiplies the rates by gamma noise (mean 1, that sd): true risk varying more
    than the model sees, which raises the ceiling.
    """
    rng = np.random.default_rng(seed)
    lam = np.asarray(lam, dtype=float)
    scores = []
    for _ in range(n_sims):
        true = lam
        if extra_sd > 0:
            k = 1 / extra_sd**2
            true = lam * rng.gamma(k, 1 / k, len(lam))
        y = rng.poisson(true) > 0
        if y.any():
            scores.append(average_precision_score(y, true))
    return float(np.mean(scores))


def ceiling_report(test: pd.DataFrame, lam_model, panel: pd.DataFrame) -> dict:
    """How far PR-AUC on the test year could go, to put the model's score in context."""
    counts = test["accidents"].to_numpy()
    lam = np.asarray(lam_model) * counts.sum() / np.sum(lam_model)  # level-calibrated to the test year
    cells = ["segment", "block", "day_type"]
    g = panel.groupby(cells)[["accidents", "n_days"]].sum()
    peek = test[cells].merge((g["accidents"] / g["n_days"]).rename("r"), left_on=cells,
                             right_index=True, how="left")["r"].to_numpy()
    return {
        "random_guess": float((counts > 0).mean()),
        "if_model_rates_were_true": pr_auc_ceiling(lam),
        "if_true_risk_varies_more_sd_0.5": pr_auc_ceiling(lam, extra_sd=0.5),
        "if_true_risk_varies_more_sd_1.0": pr_auc_ceiling(lam, extra_sd=1.0),
        # Not a model: it uses the test year's own accidents (all years' cell rate)
        "cheating_oracle_cell_rate_incl_test_year": float(average_precision_score(counts > 0, peek)),
    }


# ---------------------------------------------------------------------- inference
def future_rows(h: dict, days_per_year: dict[int, float]) -> pd.DataFrame:
    """Every (segment, block, day type) of the network, as rows for a coming year."""
    seg = h["seg"].reset_index()[["segment", "road", "km"]].rename(columns={"km": "segment_start_km"})
    grid = seg.merge(pd.DataFrame([(b, d) for b in range(8) for d in (0, 1, 2)],
                                  columns=["block", "day_type"]), how="cross")
    grid["n_days"] = grid["day_type"].map(days_per_year)
    return attach_features(grid, h)


def predict_cells(bundle: dict, road: int | None = None) -> pd.DataFrame:
    """Expected accidents per year and P(at least one) for every cell (optionally one road).

    Uses only what is stored in the model bundle (no raw data needed), so the app
    can run it on Streamlit Cloud.
    """
    rows = future_rows(bundle["history"], bundle["days_per_year"])
    if road is not None:
        rows = rows[rows["road"] == road]
    rows = rows.copy()
    rows["expected_per_year"] = expected_count(bundle["pipeline"], rows)
    rows["baseline_per_year"] = rows["base_rate"] * rows["n_days"]
    rows["p_any"] = 1 - np.exp(-rows["expected_per_year"])
    return rows[["segment", "road", "segment_start_km", "block", "day_type",
                 "expected_per_year", "baseline_per_year", "p_any"]].reset_index(drop=True)


# --------------------------------------------------------------------------- main
def main() -> None:
    panel = pd.read_parquet(PROCESSED / "roadrisk_panel.parquet")
    acc = pd.read_parquet(PROCESSED / "roadrisk_accidents.parquet")

    # 1. Choose the algorithm on 2023
    train_v, val = build_dataset(panel, acc, [2021, 2022]), build_dataset(panel, acc, [2023])
    validation = {"Baseline (segment rate x profile)": evaluate(val["accidents"], val["base_rate"] * val["n_days"])}
    for name, model in make_models().items():
        validation[name] = evaluate(val["accidents"], expected_count(fit(model, train_v), val))
        print(f"validation 2023 | {name}: PR-AUC {validation[name]['pr_auc']:.4f}")
    best = max((k for k in validation if not k.startswith("Baseline")), key=lambda k: validation[k]["pr_auc"])

    # 2. Test the chosen algorithm (and the others, for the record) on 2024
    train_t, test = build_dataset(panel, acc, [2021, 2022, 2023]), build_dataset(panel, acc, [2024])
    lam_base = test["base_rate"].to_numpy() * test["n_days"].to_numpy()
    results = {"Baseline (segment rate x profile)": evaluate(test["accidents"], lam_base)}
    lam_test = {}
    for name, model in make_models().items():
        lam_test[name] = expected_count(fit(model, train_t), test)
        results[name] = evaluate(test["accidents"], lam_test[name])
        print(f"test 2024 | {name}: PR-AUC {results[name]['pr_auc']:.4f}")
    gain = bootstrap_pr_auc_gain(test, lam_test[best], lam_base)
    beats = results[best]["pr_auc"] > results["Baseline (segment rate x profile)"]["pr_auc"] and gain["ci95"][0] > 0
    print(f"chosen: {best} | PR-AUC gain on 2024 {gain['mean']:+.4f}, 95% CI {gain['ci95']} | used in app: {beats}")
    ceiling = ceiling_report(test, lam_test[best], panel)
    print(f"PR-AUC ceiling 2024: {ceiling}")

    # 3. Production model: all labelled years; features for the future come from 2020-2024
    final = fit(make_models()[best], build_dataset(panel, acc, [2021, 2022, 2023, 2024]))
    years = sorted(int(y) for y in panel["year"].unique())
    type_days = panel.drop_duplicates(["year", "day_type"]).groupby("day_type")["n_days"].sum()
    bundle = {
        "pipeline": final, "features": FEATURES, "history_years": years,
        # Aggregates per segment from 2020-2024: what the app needs to build features
        "history": history_features(panel, acc, years),
        "days_per_year": {int(d): float(n) / len(years) for d, n in type_days.items()},
        "model_used_in_app": bool(beats),
    }
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODELS / "roadrisk_model.joblib")
    (MODELS / "roadrisk_metrics.json").write_text(json.dumps({
        "trained_on": str(date.today()),
        "unit": "2-km interurban segment x year x 3-hour block x day type",
        "target": "injury accidents in the cell; scores use P(at least one) = 1 - exp(-expected)",
        "chosen_on_validation_2023": best,
        "validation_2023": validation,
        "test_2024": results,
        "pr_auc_gain_vs_baseline_2024": gain,
        "pr_auc_ceiling_2024": ceiling,
        "model_used_in_app": bool(beats),
    }, indent=2), encoding="utf-8")
    print("saved models/roadrisk_model.joblib and models/roadrisk_metrics.json")


if __name__ == "__main__":
    main()
