"""Build docs/app/data.json: everything the redesigned app page shows.

    python docs/app/build.py        (run from RoadRisk(New)/, no raw data needed)

The forecasts are the saved severe-accident model's (predict_cells, the same numbers as
app.py). The page itself is docs/app/index.html, written by hand; it only reads data.json.
"""
import json
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from src.roadrisk_map import CENTRES_FILE, CUTS  # noqa: E402
from src.roadrisk_model import predict_cells  # noqa: E402
from src.roadrisk_severe_model import BASELINE, BUNDLE_FILE, METRICS_FILE  # noqa: E402

SCALE = 1e4

bundle = joblib.load(ROOT / "models" / BUNDLE_FILE)
metrics = json.loads((ROOT / "models" / METRICS_FILE).read_text(encoding="utf-8"))
cells = predict_cells(bundle)
hist = bundle["history"]["seg"]
days = np.array([bundle["days_per_year"][d] for d in range(3)], dtype=float)

centres = pd.read_csv(CENTRES_FILE)
loc = {tuple(map(int, s.split("-"))): [la, lo] for s, la, lo in centres.itertuples(index=False)}
per_day = cells["expected_per_year"].to_numpy() / days[cells["day_type"].to_numpy()]
cells["i"] = cells["day_type"] * 8 + cells["block"]
wide = cells.pivot_table(index=["segment", "road", "segment_start_km"], columns="i",
                         values="expected_per_year").sort_index(level=["road", "segment_start_km"])
# [road, km, lat, lon, severe accidents in the history, share at junctions (%), 24 x expected per year]
segments = [[int(r), int(k), *loc[int(r), int(k)], int(hist["n"].get(s, 0)),
             int(round(100 * float(np.nan_to_num(hist["junction_share"].get(s, 0))))),
             [int(round(v * SCALE)) for v in vals]]
            for (s, r, k), vals in zip(wide.index, wide.to_numpy())]

best, test = metrics["chosen_algorithm"], metrics["test"]
names = {BASELINE: "הכלל הפשוט"}
data = {
    "scale": SCALE, "days": days.tolist(), "edges": [float(e) for e in np.quantile(per_day, CUTS)],
    "years": [int(bundle["history_years"][0]), int(bundle["history_years"][-1])],
    "segments": segments, "basemap": json.loads((HERE / "basemap.json").read_text(encoding="utf-8")),
    "model": {"name": best, "test_year": metrics["test_year"], "chosen_on": metrics["chosen_on_validation"],
              "random": metrics["pr_auc_ceiling"]["random_guess"], "ci": metrics["pr_auc_gain_vs_baseline"]["ci95"],
              "top5": test[best]["top5pct_share_of_accidents"], "top5_rule": test[BASELINE]["top5pct_share_of_accidents"], "per_year": metrics["accidents_per_year"],
              "ratio": test[best]["predicted_over_actual"],
              "table": [[names.get(n, n), t["pr_auc"], n == best] for n, t in test.items()]},
}
out = HERE / "data.json"
out.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
print(f"{out.name}: {len(segments)} segments, {out.stat().st_size / 1024:.0f} KB; edges {data['edges']}")

# GitHub Pages serves docs/ in the repo root: https://ariel-vibe-algorithm.github.io/RoadRisk/app/
# qr.svg is that address as a QR code (shown on a computer, "open it on your phone"), made once with
#   segno.make(URL, error="m").save("qr.svg", scale=1, border=2, dark="#172027", light="#fff", omitsize=True)
PAGES = ROOT.parent / "docs" / "app"
PAGES.mkdir(exist_ok=True)
for name in ("index.html", "data.json", "logo.svg", "qr.svg"):
    shutil.copy(HERE / name, PAGES / name)
