"""RoadRisk IL: compare ways to improve the accident model, on validation years only.

    python -m src.roadrisk_experiments [--quick]

Each ARM is a (feature set, history setting, algorithm) and is scored on 2023 and
2022, with training rows from earlier years only. 2024 (the test year) is never
used: the panel is cut to year <= the validation year before any feature, row or
calibration target is built.

Every arm is compared with "M3" (the model in the app: Poisson gradient boosting on
the M3 features) through a segment bootstrap of the gain in PR-AUC and in Poisson
deviance. Pass rule, fixed before the first run (docs/roadrisk_model_findings.md):
    the mean PR-AUC or deviance gain vs M3 is positive in BOTH validation years, and
    the 2023 95% interval of that gain excludes zero.

Output: models/roadrisk_experiments.json
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.roadrisk_data import RAW_DIR, clean_interurban, day_type_counts, load_accidents
from src.roadrisk_features import EXTRA_NUM, build_extended
from src.roadrisk_model import CAT_FEATURES, EPS, NUM_FEATURES, evaluate, make_models, pr_auc_ceiling

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
VAL_YEARS = (2023, 2022)
TEST_YEAR = 2024
M3_NAME = "M3 (HGB, M3 features)"

A1 = ["eb_seg_rate", "eb_cell_rate", "eb_base_rate"]
A2 = ["neigh4_rate", "neigh6_rate", "xy3_rate", "xy6_rate"]
A3 = ["speed_limit", "dual_share", "undivided_share", "width_code", "n_junctions", "n_cross_roads", "severe_share"]
assert set(A1 + A2 + A3) == set(EXTRA_NUM)
# Course C: OpenStreetMap geometry (src.roadrisk_osm). osm_match_m and osm_link_share stay out:
# they mostly measure how well a segment could be located, not the road.
C = ["osm_class", "osm_lanes", "osm_maxspeed", "osm_oneway_share", "osm_curvature", "osm_bridge_share",
     "osm_tunnel_share", "osm_intersections", "osm_motorway_junctions", "osm_signals", "osm_fuel",
     "osm_settlement_km", "osm_town_km", "osm_settlements_5km"]
OSM_PATH = PROCESSED / "osm_segment_features.parquet"
# Course D: traffic volume from the CBS traffic-count survey 2018-2019 (src.roadrisk_volume),
# plus the segment's past accident rate per vehicle (history / volume, in logs).
D = ["log_adt", "log_vol_cell", "vol_share", "vol_gap_km", "road_log_adt", "log_rate_per_veh"]
VOLUME_PATH = PROCESSED / "traffic_cell_features.parquet"


# --------------------------------------------------------------------------- data
def load_all_injury(older: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The M3 panel (2020-2024), optionally with 2018-2019 rows on the SAME 3,120 segments."""
    panel = pd.read_parquet(PROCESSED / "roadrisk_panel.parquet")
    acc = pd.read_parquet(PROCESSED / "roadrisk_accidents.parquet")
    if not older:
        return panel, acc
    old, _ = clean_interurban(load_accidents(RAW_DIR / "older"))
    old = old[old["segment"].isin(set(panel["segment"]))]       # same segment universe as M3
    seg = panel.drop_duplicates("segment")[["segment", "road", "segment_start_km"]]
    years = sorted(old["year"].unique())
    grid = pd.MultiIndex.from_product([seg["segment"], years, range(8), [0, 1, 2]],
                                      names=["segment", "year", "block", "day_type"]).to_frame(index=False)
    grid = grid.merge(seg, on="segment")
    days = pd.DataFrame([(y, t, n) for y in years for t, n in day_type_counts(y).items()],
                        columns=["year", "day_type", "n_days"])
    grid = grid.merge(days, on=["year", "day_type"])
    counts = old.groupby(["segment", "year", "block", "day_type"]).size().rename("accidents").reset_index()
    grid = grid.merge(counts, on=["segment", "year", "block", "day_type"], how="left")
    grid["accidents"] = grid["accidents"].fillna(0).astype(int)
    grid["any_accident"] = (grid["accidents"] > 0).astype(int)
    return (pd.concat([grid[panel.columns], panel], ignore_index=True),
            pd.concat([old, acc], ignore_index=True))


# ------------------------------------------------------------------------- models
def _log(x):
    return np.log(np.asarray(x, dtype=float) + EPS)


def hgb(num, cat, *, early_stop: str = "random", **params) -> Pipeline:
    """Poisson HGB. early_stop: 'random' (sklearn's 10% of rows, as M3) or 'chrono' (see fit_arm)."""
    p = dict(loss="poisson", learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=200,
             l2_regularization=1.0, random_state=0)
    p.update(params)
    feats = num + cat
    return Pipeline([("prep", ColumnTransformer([("num", "passthrough", feats)])),
                     ("model", HistGradientBoostingRegressor(
                         categorical_features=[feats.index(c) for c in cat],
                         early_stopping="auto", **p))])


def glm(num, cat, alpha: float = 1e-4) -> Pipeline:
    return Pipeline([
        ("prep", ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                              ("log", FunctionTransformer(_log)), ("sc", StandardScaler())]), num),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])),
        ("model", PoissonRegressor(alpha=alpha, max_iter=1000))])


def rf(num, cat) -> Pipeline:
    return Pipeline([
        ("prep", ColumnTransformer([("num", SimpleImputer(strategy="constant", fill_value=-1), num + cat)])),
        ("model", RandomForestRegressor(n_estimators=150, min_samples_leaf=200, max_features=0.6,
                                        n_jobs=-1, random_state=0))])


# --------------------------------------------------------------------------- arms
@dataclass
class Arm:
    name: str
    course: str
    num: list[str]
    algos: list[str] = field(default_factory=lambda: ["hgb"])   # several = average of their rates
    older: bool = False                 # history from 2018 (B2)
    train_from: int = 2021              # first training-row year
    window: int | None = None           # history years per row (None = all earlier years)
    half_life: float | None = None
    early_stop: str = "random"
    hgb_params: dict = field(default_factory=dict)
    calibration: str | None = None      # None | "level" | "trend" (A6)
    cat: list[str] = field(default_factory=lambda: list(CAT_FEATURES))


def make(algo: str, arm: Arm) -> Pipeline:
    if algo == "hgb":
        return hgb(arm.num, arm.cat, early_stop=arm.early_stop, **arm.hgb_params)
    if algo == "glm":
        return glm(arm.num, arm.cat)
    if algo == "rf":
        return rf(arm.num, arm.cat)
    if algo == "m3":                    # the exact M3 pipeline, as saved in the app's bundle
        return make_models()["Gradient boosting (Poisson)"]
    raise ValueError(algo)


def fit_predict(algo: str, arm: Arm, train: pd.DataFrame, val: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """Expected counts on `val`, and the boosting curve (the 'epochs') for HGB."""
    feats = arm.num + arm.cat
    rate = train["accidents"] / train["n_days"]
    model = make(algo, arm)
    info = {}
    if algo == "hgb" and arm.early_stop == "chrono" and train["year"].nunique() > 1:
        # Choose the number of iterations on the LAST training year, then refit on all years
        last = train["year"].max()
        fit_part, stop_part = train[train["year"] < last], train[train["year"] == last]
        probe = make(algo, arm)
        probe.set_params(model__early_stopping=True, model__validation_fraction=None, model__max_iter=1000)
        Xs = probe.named_steps["prep"].fit(fit_part[feats]).transform(stop_part[feats])
        probe.fit(fit_part[feats], fit_part["accidents"] / fit_part["n_days"], model__sample_weight=fit_part["n_days"],
                  model__X_val=Xs, model__y_val=stop_part["accidents"] / stop_part["n_days"],
                  model__sample_weight_val=stop_part["n_days"])
        n_iter = int(probe.named_steps["model"].n_iter_)
        model.set_params(model__early_stopping=False, model__max_iter=max(n_iter, 10))
        info["chrono_n_iter"] = n_iter
    model.fit(train[feats], rate, model__sample_weight=train["n_days"])
    est = model.named_steps["model"]
    if isinstance(est, HistGradientBoostingRegressor):
        info["n_iter"] = int(est.n_iter_)
        if len(getattr(est, "validation_score_", [])):
            v = -np.asarray(est.validation_score_)
            info["val_loss_every_10_iters"] = [round(float(x), 7) for x in v[::10]]
            info["best_iter"] = int(np.argmin(v))
        info["train_loss_every_10_iters"] = [round(float(-x), 7) for x in np.asarray(est.train_score_)[::10]]
    return np.clip(model.predict(val[feats]), 0, None) * val["n_days"].to_numpy(), info


def calibrate(lam: np.ndarray, panel: pd.DataFrame, year: int, how: str | None) -> np.ndarray:
    """Scale a year's total to the network rate expected from earlier years (A6)."""
    if how is None:
        return lam
    yearly = panel[panel["year"] < year].groupby("year")["accidents"].sum()
    rate = yearly / [sum(day_type_counts(int(y)).values()) for y in yearly.index]
    if how == "level":
        target = float(rate.iloc[-1])
    else:   # log-linear trend of the last (up to) 5 years
        last = rate.iloc[-5:]
        b, a = np.polyfit(last.index.to_numpy(dtype=float), np.log(last.to_numpy()), 1)
        target = float(np.exp(a + b * year))
    return lam * target * sum(day_type_counts(year).values()) / lam.sum()


# --------------------------------------------------------------------- statistics
UNITS = {"segment x block x day type": ["segment", "block", "day_type"],
         "segment x day type": ["segment", "day_type"],
         "segment x year": ["segment"]}


def by_unit(val: pd.DataFrame, lam: np.ndarray, top: tuple[float, ...] = (0.01, 0.05, 0.10, 0.20)) -> dict:
    """How the same predictions score on coarser units, and the share of accidents in the top cells.

    PR-AUC depends on how rare the positive class is: summing a year's cells into one
    segment-year makes "any accident" far more common and the score far higher, with
    the same model. The app's unit is the first one; the others only help read it.
    """
    v = val[["segment", "block", "day_type", "accidents"]].assign(lam=lam)
    out = {}
    for name, keys in UNITS.items():
        g = v.groupby(keys)[["accidents", "lam"]].sum()
        y = (g["accidents"] > 0).astype(int)
        out[name] = {"share_with_accident": float(y.mean()),
                     "pr_auc": float(average_precision_score(y, 1 - np.exp(-g["lam"])))}
    order = np.argsort(-lam, kind="stable")
    cum = np.cumsum(v["accidents"].to_numpy()[order]) / v["accidents"].sum()
    out["share_of_accidents_in_top_cells"] = {f"{q:.0%}": float(cum[max(int(len(v) * q), 1) - 1]) for q in top}
    return out


def bootstrap_gains(data: pd.DataFrame, lam: np.ndarray, lam_ref: np.ndarray, n: int = 300, seed: int = 0) -> dict:
    """95% intervals of PR-AUC gain and deviance reduction vs the reference, resampling segments."""
    rng = np.random.default_rng(seed)
    codes, uniques = pd.factorize(data["segment"])
    rows_of = pd.Series(np.arange(len(data))).groupby(codes).apply(np.array).to_list()
    y = data["accidents"].to_numpy().astype(float)
    hit = y > 0

    def dev(mu):
        mu = np.clip(mu, 1e-6, None)
        return 2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0) - (y - mu))

    d, d_ref = dev(lam), dev(lam_ref)
    pr, dv = [], []
    for _ in range(n):
        idx = np.concatenate([rows_of[i] for i in rng.integers(0, len(uniques), len(uniques))])
        if hit[idx].any():
            pr.append(average_precision_score(hit[idx], lam[idx]) - average_precision_score(hit[idx], lam_ref[idx]))
            dv.append(d_ref[idx].mean() - d[idx].mean())          # > 0: deviance went DOWN (better)
    ci = lambda g: [float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))]
    return {"pr_auc_gain": {"mean": float(np.mean(pr)), "ci95": ci(pr)},
            "deviance_reduction": {"mean": float(np.mean(dv)), "ci95": ci(dv)}}


# ------------------------------------------------------------------------- runner
class Runner:
    def __init__(self, n_boot: int = 300):
        self.n_boot = n_boot
        self.data = {older: load_all_injury(older) for older in (False, True)}
        self._cache: dict = {}
        self.osm = pd.read_parquet(OSM_PATH) if OSM_PATH.exists() else None
        self.volume = pd.read_parquet(VOLUME_PATH) if VOLUME_PATH.exists() else None

    def dataset(self, arm: Arm, years: list[int], val_year: int) -> pd.DataFrame:
        key = (arm.older, tuple(years), arm.window, arm.half_life, val_year)
        if key not in self._cache:
            panel, acc = self.data[arm.older]
            panel, acc = panel[panel["year"] <= val_year], acc[acc["year"] <= val_year]   # never the test year
            assert TEST_YEAR not in set(panel["year"]) and TEST_YEAR not in set(acc["year"])
            first = int(panel["year"].min())
            rows = build_extended(panel, acc, years, first, arm.window, arm.half_life)
            if self.osm is not None:
                rows = rows.merge(self.osm, on="segment", how="left")
            if self.volume is not None:
                rows = rows.merge(self.volume, on=["segment", "block", "day_type"], how="left")
                rows["log_rate_per_veh"] = np.log(rows["seg_rate"] + 1e-4) - rows["log_adt"]
            self._cache[key] = rows
        return self._cache[key]

    def run(self, arm: Arm, val_year: int) -> tuple[np.ndarray, pd.DataFrame, dict]:
        train = self.dataset(arm, list(range(arm.train_from, val_year)), val_year)
        val = self.dataset(arm, [val_year], val_year)
        lams, infos = [], {}
        for algo in arm.algos:
            lam, info = fit_predict(algo, arm, train, val)
            lams.append(lam)
            infos[algo] = info
        lam = np.mean(lams, axis=0)
        panel = self.data[arm.older][0]
        lam = calibrate(lam, panel[panel["year"] < val_year], val_year, arm.calibration)
        return lam, val, infos


def arms() -> list[Arm]:
    M3F = list(NUM_FEATURES)
    ALL = M3F + A1 + A2 + A3
    return [
        Arm(M3_NAME, "reference", M3F, algos=["m3"]),
        Arm("A1 EB shrinkage", "A", M3F + A1),
        Arm("A2 wider spatial context", "A", M3F + A2),
        Arm("A3 road infrastructure", "A", M3F + A3),
        Arm("A1+A2+A3", "A", ALL),
        Arm("A4 recency half-life 2y (M3 features)", "A", M3F, half_life=2),
        Arm("A4 recency half-life 4y (M3 features)", "A", M3F, half_life=4),
        Arm("A5 HGB deeper, slower (A1-A3)", "A", ALL, hgb_params=dict(learning_rate=0.03, max_iter=600,
                                                                        max_leaf_nodes=31, min_samples_leaf=300)),
        Arm("A5 HGB shallow (A1-A3)", "A", ALL, hgb_params=dict(max_leaf_nodes=7, min_samples_leaf=500)),
        Arm("A5 ensemble HGB+RF+GLM (A1-A3)", "A", ALL, algos=["hgb", "rf", "glm"]),
        Arm("A6 M3 + level calibration", "A", M3F, algos=["m3"], calibration="level"),
        Arm("A6 M3 + trend calibration", "A", M3F, algos=["m3"], calibration="trend"),
        Arm("B2 history from 2018 (M3 features, same train rows)", "B", M3F, older=True),
        Arm("B2 history from 2018, train rows from 2019", "B", M3F, older=True, train_from=2019,
            early_stop="chrono"),
        Arm("B2 + A1-A3, train rows from 2019", "B", ALL, older=True, train_from=2019, early_stop="chrono"),
        Arm("B2 + A1-A3, 4-year window, train rows from 2019", "B", ALL, older=True, train_from=2019,
            window=4, early_stop="chrono"),
        Arm("C geometry only + time profile (no history)", "C", C + ["profile"]),
        Arm("C OSM geometry (M3 features)", "C", M3F + C),
        Arm("C + A1-A3", "C", ALL + C),
        Arm("B2 + A1-A3 + C, train rows from 2019", "B+C", ALL + C, older=True, train_from=2019,
            early_stop="chrono"),
        Arm("B2 + C (M3 features), train rows from 2019", "B+C", M3F + C, older=True, train_from=2019,
            early_stop="chrono"),
        Arm("D volume (M3 features)", "D", M3F + D),
        Arm("D volume + C geometry + time profile (no history)", "D", D[:-1] + C + ["profile"]),
        Arm("D + C (M3 features)", "D", M3F + D + C),
        Arm("D + A1-A3", "D", ALL + D),
        Arm("D + B2 + A1-A3, 4-year window, train rows from 2019", "B+D", ALL + D, older=True, train_from=2019,
            window=4, early_stop="chrono"),
        Arm("D + B2 + A1-A3 + C, 4-year window, train rows from 2019", "B+C+D", ALL + D + C, older=True,
            train_from=2019, window=4, early_stop="chrono"),
    ]


def main(quick: bool = False, only: str | None = None) -> None:
    """only: run just the arms whose name contains this text (plus M3), merging into the saved JSON."""
    t0 = time.time()
    runner = Runner(n_boot=100 if quick else 300)
    out = {"run_on": str(date.today()), "val_years": list(VAL_YEARS), "test_year_used": False, "arms": {}}
    path = MODELS / "roadrisk_experiments.json"
    if only and path.exists():
        out["arms"] = json.loads(path.read_text(encoding="utf-8"))["arms"]
    ref: dict[int, np.ndarray] = {}
    for arm in arms():
        if only and arm.name != M3_NAME and only not in arm.name:
            continue
        res = {"course": arm.course, "features": arm.num + arm.cat, "algos": arm.algos, "older": arm.older,
               "train_from": arm.train_from, "window": arm.window, "half_life": arm.half_life,
               "early_stop": arm.early_stop, "hgb_params": arm.hgb_params, "calibration": arm.calibration}
        for vy in VAL_YEARS:
            lam, val, info = runner.run(arm, vy)
            scores = evaluate(val["accidents"], lam)
            r = {**scores, "boosting": info}
            if arm.name == M3_NAME:
                ref[vy] = lam
                base = (val["base_rate"] * val["n_days"]).to_numpy()
                r["baseline_C"] = evaluate(val["accidents"], base)
                r["by_unit"] = by_unit(val, lam)
                r["baseline_C_by_unit"] = by_unit(val, base)
                r["pr_auc_ceiling_if_rates_true"] = pr_auc_ceiling(lam * val["accidents"].sum() / lam.sum())
            else:
                r["vs_M3"] = bootstrap_gains(val, lam, ref[vy], n=runner.n_boot)
            res[str(vy)] = r
            print(f"{time.time() - t0:6.0f}s | {vy} | {arm.name:<52} PR-AUC {scores['pr_auc']:.4f} "
                  f"dev {scores['poisson_deviance']:.4f} pred/act {scores['predicted_over_actual']:.3f}"
                  + (f" | gain {r['vs_M3']['pr_auc_gain']['mean']:+.4f} {np.round(r['vs_M3']['pr_auc_gain']['ci95'], 4)}"
                     if "vs_M3" in r else ""), flush=True)
        if arm.name != M3_NAME:
            g = {vy: res[str(vy)]["vs_M3"] for vy in VAL_YEARS}
            res["passes"] = any(
                all(g[vy][k]["mean"] > 0 for vy in VAL_YEARS) and g[2023][k]["ci95"][0] > 0
                for k in ("pr_auc_gain", "deviance_reduction"))
        out["arms"][arm.name] = res
        MODELS.mkdir(parents=True, exist_ok=True)
        (MODELS / "roadrisk_experiments.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"saved models/roadrisk_experiments.json ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(quick="--quick" in sys.argv, only=args[0] if args else None)
