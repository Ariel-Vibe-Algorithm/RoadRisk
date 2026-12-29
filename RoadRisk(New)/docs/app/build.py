"""Build what the app page needs: docs/app/data.json and docs/app/model.bin.

    python docs/app/build.py        (run from RoadRisk(New)/, no raw data needed)

The page runs the saved severe-accident model itself (model.js): no forecast is stored.
  - model.bin: the random forest of models/roadrisk_severe_model.joblib, as flat arrays.
  - data.json: the model's inputs, i.e. each segment's accident history (the bundle's history
    aggregates), plus the map and the test numbers. The page computes every cell's features
    from it the way src/roadrisk_model.py does (attach_features), then walks the trees.
At the end, check_model.mjs (Node) runs model.js and must give predict_cells' numbers.
The page itself is docs/app/index.html, written by hand.
The real road lines (roads.bin, read by match.js) come from build_roads.py, which reads data.json:
run it after this file when the segments change.
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from src.roadrisk_map import CENTRES_FILE  # noqa: E402
from src.roadrisk_model import FEATURES, predict_cells  # noqa: E402
from src.roadrisk_severe_model import BASELINE, BUNDLE_FILE, METRICS_FILE  # noqa: E402

CELLS = [(b, d) for d in range(3) for b in range(8)]       # cell i = day_type * 8 + block, as in the page


def export_forest(pipeline, path: Path) -> None:
    """The random forest as flat arrays that model.js walks (little-endian):
    "RRF1", trees, nodes, features (uint32 each); each tree's first node (uint32 x trees);
    padding to 8 bytes; per node: threshold, or the leaf's value (float64); the right child,
    counted from the tree's first node (uint16); the feature, 255 on a leaf (uint8).
    The left child is always the next node (depth-first trees, checked below)."""
    prep, forest = pipeline.named_steps["prep"], pipeline.named_steps["model"]
    (_, imp, cols), = prep.transformers_                    # one step: missing -> -1, columns in FEATURES order
    assert list(cols) == FEATURES and imp.fill_value == -1 and forest.n_outputs_ == 1
    trees = [e.tree_ for e in forest.estimators_]
    starts = np.cumsum([0] + [t.node_count for t in trees[:-1]])
    val, right, feat = [], [], []
    for t in trees:
        leaf = t.children_left < 0
        assert (t.children_left[~leaf] == np.flatnonzero(~leaf) + 1).all() and t.node_count < 2 ** 16
        val.append(np.where(leaf, t.value[:, 0, 0], t.threshold))
        right.append(np.where(leaf, 0, t.children_right))
        feat.append(np.where(leaf, 255, t.feature))
    n = int(sum(t.node_count for t in trees))
    head = b"RRF1" + np.array([len(trees), n, len(FEATURES)], "<u4").tobytes() + np.asarray(starts, "<u4").tobytes()
    head += b"\0" * (-len(head) % 8)
    path.write_bytes(head + np.concatenate(val).astype("<f8").tobytes() + np.concatenate(right).astype("<u2").tobytes()
                     + np.concatenate(feat).astype("u1").tobytes())


bundle = joblib.load(ROOT / "models" / BUNDLE_FILE)
metrics = json.loads((ROOT / "models" / METRICS_FILE).read_text(encoding="utf-8"))
assert list(bundle["features"]) == FEATURES
h = bundle["history"]
seg = h["seg"].sort_values(["road", "km"])
days = np.array([bundle["days_per_year"][d] for d in range(3)], dtype=float)
# The history's length in days: seg_rate = n / days, a whole number of days
hist_days = float(np.round(seg["n"] / seg["seg_rate"])[seg["n"] > 0].unique().item())
assert (seg["n"] / hist_days == seg["seg_rate"]).all()
# Accidents of each segment in each cell (24 columns in the page's cell order)
sc = h["seg_cell"]["sc"].unstack(["block", "day_type"])[CELLS].reindex(seg.index)
assert not sc.isna().any().any()

centres = pd.read_csv(CENTRES_FILE)
loc = {tuple(map(int, s.split("-"))): [la, lo] for s, la, lo in centres.itertuples(index=False)}
# [road, km, lat, lon, severe accidents in the history, share at junctions (%, for the text),
#  share at junctions (exact; null without accidents) and the accidents in each of the 24 cells (the model's inputs)]
segments = [[int(r.road), int(r.km), *loc[int(r.road), int(r.km)], int(r.n),
             int(round(100 * float(np.nan_to_num(r.junction_share)))),
             None if np.isnan(r.junction_share) else float(r.junction_share),
             [int(v) for v in sc.loc[s]]]
            for s, r in seg.iterrows()]
export_forest(bundle["pipeline"], HERE / "model.bin")

best, test = metrics["chosen_algorithm"], metrics["test"]
names = {BASELINE: "הכלל הפשוט"}
data = {
    "days": days.tolist(),
    "years": [int(bundle["history_years"][0]), int(bundle["history_years"][-1])],
    # the rest of the model's inputs: the history's length, its number of years and the network's
    # hour profile (accidents per day in each cell relative to an average day), in cell order
    "hist": {"features": FEATURES, "days": hist_days, "years": int(h["n_hist_years"]),
             "profile": [float(h["profile"].loc[(b, d)]) for b, d in CELLS]},
    "segments": segments, "basemap": json.loads((HERE / "basemap.json").read_text(encoding="utf-8")),
    "model": {"name": best, "test_year": metrics["test_year"], "chosen_on": metrics["chosen_on_validation"],
              "random": metrics["pr_auc_ceiling"]["random_guess"], "ci": metrics["pr_auc_gain_vs_baseline"]["ci95"],
              "top5": test[best]["top5pct_share_of_accidents"], "top5_rule": test[BASELINE]["top5pct_share_of_accidents"], "per_year": metrics["accidents_per_year"],
              "ratio": test[best]["predicted_over_actual"],
              "table": [[names.get(n, n), t["pr_auc"], n == best] for n, t in test.items()]},
}
out = HERE / "data.json"
out.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
print(f"{out.name}: {len(segments)} segments, {out.stat().st_size / 1024:.0f} KB; "
      f"model.bin: {(HERE / 'model.bin').stat().st_size / 1024:.0f} KB")

# The page must give the saved model's numbers: run model.js (Node) against predict_cells
cells = predict_cells(bundle).set_index(["segment", "block", "day_type"])["expected_per_year"]
expected = [[float(cells.loc[(s, b, d)]) for b, d in CELLS] for s in seg.index]
with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
    json.dump(expected, f)
try:
    subprocess.run(["node", str(HERE / "check_model.mjs"), str(out), str(HERE / "model.bin"), f.name], check=True)
except FileNotFoundError:
    print("node not found: model.js was not checked against predict_cells")
except subprocess.CalledProcessError:
    sys.exit("model.js does not match predict_cells")
finally:
    Path(f.name).unlink()

# GitHub Pages serves docs/ in the repo root: https://ariel-vibe-algorithm.github.io/RoadRisk/app/
# qr.svg is that address as a QR code (shown on a computer, "open it on your phone"), made once with
#   segno.make(URL, error="m").save("qr.svg", scale=1, border=2, dark="#172027", light="#fff", omitsize=True)
PAGES = ROOT.parent / "docs" / "app"
PAGES.mkdir(exist_ok=True)
for name in ("index.html", "data.json", "model.bin", "model.js", "match.js", "roads.bin", "logo.svg", "qr.svg"):
    shutil.copy(HERE / name, PAGES / name)
