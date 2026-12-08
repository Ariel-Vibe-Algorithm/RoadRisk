"""RoadRisk IL: extra history features for the model-improvement experiments.

Every feature of a row in year Y comes from history years < Y only, like M3's
history_features(), which this module extends:

    A1  Empirical-Bayes (gamma-Poisson) shrinkage
          eb_seg_rate    the segment's rate, shrunk toward its neighbours and road
          eb_cell_rate   the (segment, block, day type) rate, shrunk toward eb_seg_rate x profile
    A2  wider spatial context
          neigh4_rate, neigh6_rate   mean rate of the segments within 4 / 6 km on the same road
          xy3_rate, xy6_rate         mean rate of all segments (any road) within 3 / 6 km, by ITM X/Y
    A3  road infrastructure, as recorded at the segment's past accidents
          speed_limit, dual_share, undivided_share, width_code, n_junctions, n_cross_roads, severe_share
    A4  recency weights: history years weighted 0.5 ** (age / half_life)
    B2  older history years (2018-2019) and a fixed-length history window

Fields describing the moment of an accident (lighting TEURA, road condition TKINUT,
weather, surface, accident type) are never used.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.roadrisk_model import attach_features, history_features

SPEED_KMH = {1: 50, 2: 60, 3: 70, 4: 80, 5: 90, 6: 100, 7: 110, 8: 120}   # MEHIRUT_MUTERET, 0 = unknown
NEIGH_KM = (4, 6)
XY_RADII_M = (3000, 6000)
EXTRA_NUM = ["eb_seg_rate", "eb_cell_rate", "eb_base_rate", "neigh4_rate", "neigh6_rate", "xy3_rate", "xy6_rate",
             "speed_limit", "dual_share", "undivided_share", "width_code", "n_junctions", "n_cross_roads",
             "severe_share"]


# ------------------------------------------------------------------- weighting
def weighted(panel: pd.DataFrame, hist_years: list[int], half_life: float | None) -> pd.DataFrame:
    """The panel with accidents and n_days of each year scaled by its recency weight."""
    if half_life is None:
        return panel
    w = 0.5 ** ((max(hist_years) - panel["year"]) / half_life)
    return panel.assign(accidents=panel["accidents"] * w, n_days=panel["n_days"] * w)


# ------------------------------------------------------------------ shrinkage
def gamma_poisson_shrink(n: np.ndarray, exposure: np.ndarray, prior: np.ndarray) -> tuple[np.ndarray, float]:
    """Posterior-mean rates under a gamma prior with mean `prior` and one shared shape.

    The shape alpha comes from the method of moments: the variance of observed/prior
    ratios, minus the part that Poisson noise alone would give.
    """
    n, exposure, prior = (np.asarray(a, dtype=float) for a in (n, exposure, prior))
    ok = (exposure > 0) & (prior > 0)
    ratio = n[ok] / exposure[ok] / prior[ok]
    excess = ratio.var() - np.mean(1 / (prior[ok] * exposure[ok]))
    alpha = 1 / max(excess, 1e-3)
    return (n + alpha) / (exposure + alpha / prior), float(alpha)


# ------------------------------------------------------------------ locations
def segment_xy(acc: pd.DataFrame, seg: pd.DataFrame) -> pd.DataFrame:
    """ITM X/Y per segment: the median of its accidents, else interpolated by km on its road."""
    pts = acc.dropna(subset=["X", "Y"]).groupby("segment")[["X", "Y"]].median()
    out = seg[["road", "km"]].join(pts)
    for _, s in out.groupby("road"):
        known = s.dropna(subset=["X"]).sort_values("km")
        if known.empty:
            continue
        for col in ["X", "Y"]:
            out.loc[s.index, col] = np.interp(s["km"], known["km"], known[col])
    return out[["X", "Y"]]


def _mean_of_others(values: np.ndarray, groups: list[list[int]]) -> np.ndarray:
    out = np.full(len(values), np.nan)
    for i, idx in enumerate(groups):
        idx = [j for j in idx if j != i]
        if idx:
            out[i] = values[idx].mean()
    return out


# ---------------------------------------------------------------------- build
def extended_history(panel: pd.DataFrame, acc: pd.DataFrame, hist_years: list[int],
                     half_life: float | None = None) -> dict:
    """history_features() plus the A1-A3 features, from `hist_years` only."""
    hp = weighted(panel[panel["year"].isin(hist_years)], hist_years, half_life)
    ha = acc[acc["year"].isin(hist_years)]
    h = history_features(hp, ha, hist_years)
    seg = h["seg"].copy()
    type_days = hp.drop_duplicates(["year", "day_type"]).groupby("day_type")["n_days"].sum()
    days = float(type_days.sum())

    # A1: segment rate shrunk toward its surroundings (neighbours if known, and its road)
    floor = 0.1 * seg["seg_rate"].mean()
    prior = seg["road_rate"].where(seg["neigh_rate"].isna(), 0.5 * (seg["neigh_rate"] + seg["road_rate"]))
    prior = prior.clip(lower=floor)
    seg["eb_seg_rate"], h["alpha_seg"] = gamma_poisson_shrink(seg["n"], np.full(len(seg), days), prior)

    # A2: wider neighbourhoods on the same road, and across roads by distance
    rate = seg["seg_rate"].to_numpy()
    road, km = seg["road"].to_numpy(), seg["km"].to_numpy()
    for k in NEIGH_KM:
        groups = [list(np.flatnonzero((road == road[i]) & (np.abs(km - km[i]) <= k))) for i in range(len(seg))]
        seg[f"neigh{k}_rate"] = _mean_of_others(rate, groups)
    xy = segment_xy(ha, seg)
    has = xy["X"].notna().to_numpy()
    tree = cKDTree(xy.loc[has, ["X", "Y"]].to_numpy())
    pos = np.flatnonzero(has)
    for r in XY_RADII_M:
        groups = [[] for _ in range(len(seg))]
        for i, nb in zip(pos, tree.query_ball_point(xy.loc[has, ["X", "Y"]].to_numpy(), r)):
            groups[i] = list(pos[nb])
        seg[f"xy{r // 1000}_rate"] = _mean_of_others(rate, groups)

    # A3: road infrastructure recorded at the segment's past accidents (NaN without any)
    a = ha.assign(speed=ha["MEHIRUT_MUTERET"].map(SPEED_KMH),
                  dual=(ha["RAV_MASLUL"] > 0).astype(float),
                  undivided=ha["HAD_MASLUL"].isin([2, 3]).astype(float),
                  width=ha["ROHAV"].where(ha["ROHAV"] > 0),
                  junction_id=ha["ZOMET_LO_IRONI"],
                  cross=ha["KVISH2"].where(ha["KVISH2"] > 0))
    g = a.groupby("segment")
    seg["speed_limit"] = g["speed"].median()
    seg["dual_share"] = g["dual"].mean()
    seg["undivided_share"] = g["undivided"].mean()
    seg["width_code"] = g["width"].median()
    seg["n_junctions"] = g["junction_id"].nunique()
    seg["n_cross_roads"] = g["cross"].nunique()
    seg["severe_share"] = (g["severe"].sum() + 0.3 * 5) / (g["severe"].size() + 5)   # shrunk to ~30%
    for col in ["n_junctions", "n_cross_roads"]:
        seg[col] = seg[col].fillna(0)

    # A1: cell rate shrunk toward eb_seg_rate x profile
    sc = hp.groupby(["segment", "block", "day_type"])["accidents"].sum().rename("n").reset_index()
    sc["exposure"] = sc["day_type"].map(type_days).to_numpy()
    prof = pd.MultiIndex.from_frame(sc[["block", "day_type"]]).map(h["profile"]).to_numpy()
    sc["prior"] = sc["segment"].map(seg["eb_seg_rate"]).to_numpy() * prof
    sc["eb_cell_rate"], h["alpha_cell"] = gamma_poisson_shrink(sc["n"], sc["exposure"], sc["prior"])

    h["seg"] = seg
    h["cell_eb"] = sc.set_index(["segment", "block", "day_type"])["eb_cell_rate"]
    return h


def attach_extended(rows: pd.DataFrame, h: dict) -> pd.DataFrame:
    out = attach_features(rows, h)
    seg = h["seg"]
    for col in EXTRA_NUM:
        if col in seg.columns:
            out[col] = out["segment"].map(seg[col])
    idx = pd.MultiIndex.from_frame(out[["segment", "block", "day_type"]])
    out["eb_cell_rate"] = h["cell_eb"].reindex(idx).to_numpy()
    out["eb_base_rate"] = out["eb_seg_rate"] * out["profile"]
    return out


def build_extended(panel: pd.DataFrame, acc: pd.DataFrame, years: list[int], first_hist: int,
                   window: int | None = None, half_life: float | None = None) -> pd.DataFrame:
    """Rows of `years`, each with features from [max(first_hist, Y - window), Y - 1]."""
    parts = []
    for y in years:
        start = first_hist if window is None else max(first_hist, y - window)
        hist = list(range(start, y))
        if not hist:
            raise ValueError(f"Year {y} has no history year before it")
        parts.append(attach_extended(panel[panel["year"] == y], extended_history(panel, acc, hist, half_life)))
    return pd.concat(parts, ignore_index=True)
