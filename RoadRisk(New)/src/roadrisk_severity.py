"""RoadRisk IL, second model: how likely is an accident to be fatal or severe?

    python -m src.roadrisk_severity      (after python -m src.roadrisk_data)

One row = one interurban injury accident. y = severe (HUMRAT_TEUNA 1 or 2).
The question: GIVEN an accident on this segment, in this 3-hour block and day
type, what is P(fatal or severe)? Combined with the count model in the app:
expected severe accidents = expected accidents x P(severe).

Features: only what the app knows about a cell BEFORE an accident: the place,
the hour block, the day type, and history from earlier years. Fields recorded at
the accident (accident type, surface, weather, lighting, and even whether this
accident was at a junction) are not features; the segment's past junction share
is used instead. Every feature of an accident in year Y comes from years < Y.

Drift: the severe share rose every year (24% in 2020 to 40% in 2024), so the
network share of the previous year is a feature, and calibration is reported.

Protocol (as in src.roadrisk_model):
    choose the algorithm   train 2021-2022, validate 2023
    test                   train 2021-2023, test 2024 (reported numbers)
    production model       train 2021-2024, features from 2020-2024
Baseline: the segment's past severe share, shrunk to the network share with
strength K (K chosen on 2023). The app uses the model only if it beats the
baseline on 2024 and the 95% segment-bootstrap interval of the PR-AUC gain is
above zero; otherwise the baseline.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"

NUM_FEATURES = ["seg_severe_share", "neigh_severe_share", "road_severe_share", "seg_per_year",
                "junction_share", "seg_cell_severe_share", "prev_year_share"]
CAT_FEATURES = ["block", "day_type", "road_class"]
FEATURES = NUM_FEATURES + CAT_FEATURES
K_GRID = [2, 5, 10, 20, 50]        # shrinkage strength of the baseline, chosen on 2023
BASELINE = "Baseline (segment's past severe share)"


def shrink(severe, n, prior, k: float):
    """(severe + k * prior) / (n + k): the observed share pulled toward the prior."""
    return (np.asarray(severe, dtype=float) + k * prior) / (np.asarray(n, dtype=float) + k)


# ----------------------------------------------------------------------- features
def history_features(panel: pd.DataFrame, acc: pd.DataFrame, hist_years: list[int], k: float) -> dict:
    """Severity aggregates from the history years only, for every segment of the panel."""
    ha = acc[acc["year"].isin(hist_years)]
    prior = float(ha["severe"].mean())
    last = ha[ha["year"] == max(hist_years)]

    seg = panel.drop_duplicates("segment").set_index("segment")[["road", "segment_start_km"]]
    seg = seg.rename(columns={"segment_start_km": "km"})
    g = ha.groupby("segment").agg(n=("severe", "size"), sev=("severe", "sum"), junction_share=("is_junction", "mean"))
    seg = seg.join(g)
    seg[["n", "sev"]] = seg[["n", "sev"]].fillna(0)
    seg["seg_severe_share"] = shrink(seg["sev"], seg["n"], prior, k)
    seg["seg_per_year"] = seg["n"] / len(hist_years)

    # Neighbours: pool the accidents of the segments just before and after on the same road
    key = seg.reset_index().set_index(["road", "km"])[["n", "sev"]]
    nb = sum(key.reindex(pd.MultiIndex.from_arrays([seg["road"], seg["km"] + d])).fillna(0).to_numpy()
             for d in (-2, 2))
    seg["neigh_severe_share"] = shrink(nb[:, 1], nb[:, 0], prior, k)

    road = seg.groupby("road")[["n", "sev"]].sum()
    road_share = pd.Series(shrink(road["sev"], road["n"], prior, k), index=road.index)
    seg["road_severe_share"] = seg["road"].map(road_share)
    seg["road_class"] = seg["road"].astype(str).str.len().clip(upper=4)

    # The segment's own severe share in each (block, day type), shrunk to the segment's share
    sc = ha.groupby(["segment", "block", "day_type"])["severe"].agg(["size", "sum"]).reset_index()
    sc["seg_cell_severe_share"] = shrink(sc["sum"], sc["size"], sc["segment"].map(seg["seg_severe_share"]), k)
    return {"seg": seg, "seg_cell": sc.set_index(["segment", "block", "day_type"])["seg_cell_severe_share"],
            "prior": prior, "prev_year_share": float(last["severe"].mean()), "k": k}


def attach_features(rows: pd.DataFrame, h: dict) -> pd.DataFrame:
    """Add the feature columns to rows that have segment, block and day_type."""
    out = rows.copy()
    seg = h["seg"]
    for col in ["seg_severe_share", "neigh_severe_share", "road_severe_share", "seg_per_year",
                "junction_share", "road_class"]:
        out[col] = out["segment"].map(seg[col]).to_numpy()
    idx = pd.MultiIndex.from_frame(out[["segment", "block", "day_type"]])
    cell = h["seg_cell"].reindex(idx).to_numpy()
    out["seg_cell_severe_share"] = np.where(np.isnan(cell), out["seg_severe_share"], cell)
    out["prev_year_share"] = h["prev_year_share"]
    return out


def build_dataset(panel: pd.DataFrame, acc: pd.DataFrame, years: list[int], k: float) -> pd.DataFrame:
    """Accidents of the given years, each with features from all EARLIER years."""
    first = int(panel["year"].min())
    parts = []
    for y in years:
        hist = list(range(first, y))
        if not hist:
            raise ValueError(f"Year {y} has no history year before it")
        parts.append(attach_features(acc[acc["year"] == y], history_features(panel, acc, hist, k)))
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------------------- models
def make_models(seed: int = 0) -> dict[str, Pipeline]:
    logit = Pipeline([
        ("prep", ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                              ("sc", StandardScaler())]), NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
        ])),
        ("model", LogisticRegression(C=1.0, max_iter=2000)),
    ])
    hgb = Pipeline([
        ("prep", ColumnTransformer([("num", "passthrough", FEATURES)])),
        ("model", HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=100,
            l2_regularization=1.0, categorical_features=[FEATURES.index(c) for c in CAT_FEATURES],
            random_state=seed)),
    ])
    return {"Logistic regression": logit, "Gradient boosting": hgb}


def fit(model: Pipeline, data: pd.DataFrame) -> Pipeline:
    return model.fit(data[FEATURES], data["severe"])


def predict_proba(model: Pipeline, data: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(data[FEATURES])[:, 1]


# --------------------------------------------------------------------- evaluation
def evaluate(y, p) -> dict:
    y, p = np.asarray(y), np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "mean_predicted": float(p.mean()),
        "actual_share": float(y.mean()),
    }


def bootstrap_pr_auc_gain(data: pd.DataFrame, p_model, p_base, n: int = 500, seed: int = 0) -> dict:
    """95% interval of PR-AUC(model) - PR-AUC(baseline), resampling whole segments."""
    rng = np.random.default_rng(seed)
    codes, uniques = pd.factorize(data["segment"])
    rows_of = pd.Series(np.arange(len(data))).groupby(codes).apply(np.array).to_list()
    y, pm, pb = data["severe"].to_numpy(), np.asarray(p_model), np.asarray(p_base)
    gains = []
    for _ in range(n):
        idx = np.concatenate([rows_of[i] for i in rng.integers(0, len(uniques), len(uniques))])
        if 0 < y[idx].sum() < len(idx):
            gains.append(average_precision_score(y[idx], pm[idx]) - average_precision_score(y[idx], pb[idx]))
    lo, hi = np.percentile(gains, [2.5, 97.5])
    return {"mean": float(np.mean(gains)), "ci95": [float(lo), float(hi)]}


# ---------------------------------------------------------------------- inference
def predict_severity(bundle: dict, cells: pd.DataFrame) -> np.ndarray:
    """P(fatal or severe | an accident) for rows with segment, block and day_type.

    Uses only the severity bundle (no raw data). Falls back to the baseline if
    the model did not pass the rule on 2024.
    """
    rows = attach_features(cells[["segment", "block", "day_type"]], bundle["history"])
    if bundle["model_used_in_app"]:
        return predict_proba(bundle["pipeline"], rows)
    return rows["seg_severe_share"].to_numpy()


def shift_to_level(p, weights, target: float) -> np.ndarray:
    """Add one constant to every log-odds so the weighted mean of p equals target.

    The ranking of the cells does not change. The app uses it to show the level of
    the last known year instead of the model's extrapolated trend: on 2024 the
    model predicted 47% severe against 40% actual, and for the coming year it
    would say about 50%. This display choice was made after seeing the 2024 test.
    """
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    w = np.asarray(weights, dtype=float)
    logit = np.log(p / (1 - p))
    lo, hi = -10.0, 10.0
    for _ in range(60):                                          # bisection on the shift
        mid = (lo + hi) / 2
        if np.average(1 / (1 + np.exp(-(logit + mid))), weights=w) < target:
            lo = mid
        else:
            hi = mid
    return 1 / (1 + np.exp(-(logit + (lo + hi) / 2)))


# --------------------------------------------------------------------------- main
def main() -> None:
    panel = pd.read_parquet(PROCESSED / "roadrisk_panel.parquet")
    acc = pd.read_parquet(PROCESSED / "roadrisk_accidents.parquet")

    # 0. Shrinkage strength of the baseline (and of the share features), chosen on 2023
    k_scores = {}
    for k in K_GRID:
        v = build_dataset(panel, acc, [2023], k)
        k_scores[k] = average_precision_score(v["severe"], v["seg_severe_share"])
    k = max(k_scores, key=k_scores.get)
    print("baseline K on 2023:", {kk: round(s, 4) for kk, s in k_scores.items()}, "-> K =", k)

    # 1. Choose the algorithm on 2023
    train_v, val = build_dataset(panel, acc, [2021, 2022], k), build_dataset(panel, acc, [2023], k)
    validation = {"Network share (no model)": evaluate(val["severe"], np.full(len(val), val["prev_year_share"].iloc[0])),
                  BASELINE: evaluate(val["severe"], val["seg_severe_share"])}
    for name, model in make_models().items():
        validation[name] = evaluate(val["severe"], predict_proba(fit(model, train_v), val))
        print(f"validation 2023 | {name}: PR-AUC {validation[name]['pr_auc']:.4f}")
    best = max(make_models(), key=lambda m: validation[m]["pr_auc"])

    # 2. Test on 2024
    train_t, test = build_dataset(panel, acc, [2021, 2022, 2023], k), build_dataset(panel, acc, [2024], k)
    p_base = test["seg_severe_share"].to_numpy()
    results = {"Network share (no model)": evaluate(test["severe"], np.full(len(test), test["prev_year_share"].iloc[0])),
               BASELINE: evaluate(test["severe"], p_base)}
    p_test = {}
    for name, model in make_models().items():
        p_test[name] = predict_proba(fit(model, train_t), test)
        results[name] = evaluate(test["severe"], p_test[name])
        print(f"test 2024 | {name}: PR-AUC {results[name]['pr_auc']:.4f} | "
              f"mean predicted {results[name]['mean_predicted']:.3f} vs actual {results[name]['actual_share']:.3f}")
    gain = bootstrap_pr_auc_gain(test, p_test[best], p_base)
    beats = results[best]["pr_auc"] > results[BASELINE]["pr_auc"] and gain["ci95"][0] > 0
    print(f"baseline 2024: PR-AUC {results[BASELINE]['pr_auc']:.4f} | chosen: {best} | "
          f"gain {gain['mean']:+.4f}, 95% CI {gain['ci95']} | used in app: {beats}")

    # Calibration of the chosen model on 2024, by fifths of predicted probability
    bins = pd.qcut(p_test[best], 5, labels=False, duplicates="drop")
    calib = (pd.DataFrame({"bin": bins, "p": p_test[best], "y": test["severe"]})
               .groupby("bin").agg(predicted=("p", "mean"), actual=("y", "mean"), n=("y", "size")))

    # 3. Production model: all labelled years; features for the future from 2020-2024
    final = fit(make_models()[best], build_dataset(panel, acc, [2021, 2022, 2023, 2024], k))
    years = sorted(int(y) for y in panel["year"].unique())
    bundle = {"pipeline": final, "features": FEATURES, "history_years": years,
              "history": history_features(panel, acc, years, k), "model_used_in_app": bool(beats)}
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODELS / "roadrisk_severity.joblib")
    (MODELS / "roadrisk_severity_metrics.json").write_text(json.dumps({
        "trained_on": str(date.today()),
        "unit": "one interurban injury accident",
        "target": "fatal or severe (HUMRAT_TEUNA 1-2) vs light",
        "severe_share_by_year": {int(y): float(s) for y, s in acc.groupby("year")["severe"].mean().items()},
        "baseline_k_on_2023": {"chosen": k, "pr_auc_by_k": {str(kk): s for kk, s in k_scores.items()}},
        "chosen_on_validation_2023": best,
        "validation_2023": validation,
        "test_2024": results,
        "pr_auc_gain_vs_baseline_2024": gain,
        "calibration_2024_by_fifth": calib.reset_index().to_dict(orient="records"),
        "model_used_in_app": bool(beats),
    }, indent=2), encoding="utf-8")
    print("saved models/roadrisk_severity.joblib and models/roadrisk_severity_metrics.json")


if __name__ == "__main__":
    main()
