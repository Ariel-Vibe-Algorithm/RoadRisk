"""Build docs/app_artifact.html: the RoadRisk page, from the processed CBS data.

    python docs/artifact/build.py      (run from RoadRisk(New)/, after python -m src.roadrisk_data)

Only aggregates go into the page (accident counts per 2-km segment and an
hourly profile), never individual accident rows. The estimate shown is the
EDA baseline C (segment's rate x hour/day-type profile), not a trained model.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
HERE = Path(__file__).resolve().parent

acc = pd.read_parquet(PROC / "roadrisk_accidents.parquet")
panel = pd.read_parquet(PROC / "roadrisk_panel.parquet")

years = sorted(acc["year"].unique())
type_days = panel.drop_duplicates(["year", "day_type"]).groupby("day_type")["n_days"].sum()
total_days = int(type_days.sum())

# Segments: [road, start_km, accidents 2020-2024, fatal or severe]
seg = panel.groupby(["road", "segment_start_km"])["accidents"].sum().rename("n").reset_index()
sev = acc.groupby(["road", "segment_start_km"])["severe"].sum().rename("sev")
seg = seg.merge(sev, on=["road", "segment_start_km"], how="left").fillna({"sev": 0})
segments = seg[["road", "segment_start_km", "n", "sev"]].astype(int).values.tolist()

# Network accidents per calendar day, by day type and hour (for the 24-hour profile)
hourly = (acc.groupby(["day_type", "hour"]).size().unstack(fill_value=0)
             .reindex(index=[0, 1, 2], columns=range(24), fill_value=0))
per_day = hourly.div(type_days, axis=0)
avg_day = len(acc) / total_days
# share[d][h]: accidents in hour h on a day of type d, relative to an average day's total
share = (per_day / avg_day).round(5).values.tolist()

data = {
    "years": [int(years[0]), int(years[-1])],
    "days": total_days,
    "days_per_year": {int(d): round(n / len(years), 1) for d, n in type_days.items()},
    "accidents": int(len(acc)),
    "segments": segments,
    "share": share,
    "baseline": {"pr_auc": 0.235, "roc_auc": 0.817, "brier": 0.0289, "random_pr_auc": 0.033},
}
template = (HERE / "template.html").read_text(encoding="utf-8")
out = ROOT / "docs" / "app_artifact.html"
out.write_text(template.replace("/*DATA*/null", json.dumps(data, separators=(",", ":"))), encoding="utf-8")
print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB): {len(segments)} segments, {len(acc)} accidents")
