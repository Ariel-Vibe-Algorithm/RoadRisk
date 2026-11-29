# RoadRisk IL: where and when road accidents concentrate

**Target users:** people planning an interurban drive in Israel. RoadRisk shows how many injury accidents are expected on a road segment at a given time of day and day type, compared with other segments.

> Academic project. Course: Vibe Coding with Claude, Ariel University, Fall 2026. Status: data and EDA done; the M3 model is next.

**[Open the RoadRisk page](https://claude.ai/artifact/1yKYpHBzbkYuGf1gszEiDi)** (Claude artifact):

- **What you choose:** a road, a 2-km segment, a day type and a time block.
- **What it shows:** how many accidents that segment had in 2020–2024, how it compares with the average segment, and the expected accidents by hour.
- **How it's calculated:** the numbers come from the EDA baseline, not yet from an ML model.
- **Source:** [`docs/app_artifact.html`](docs/app_artifact.html), rebuilt with `python docs/artifact/build.py`. Only per-segment aggregates are embedded.

## The problem

Navigation apps choose routes by time and distance. They don't show where and when injury accidents tend to happen on the road ahead. Accident maps such as ANYWAY show the past. RoadRisk estimates the expected number of accidents for a segment, an hour and a day type.

**Limitation:** the data has no traffic volume. More accidents at 16:00 mostly reflect more cars on the road. RoadRisk therefore reports expected *reported accidents*, not a driver's personal risk.

## Data

| | |
|---|---|
| **Source** | Central Bureau of Statistics, "תאונות דרכים עם נפגעים – PUF", 2020–2024: <https://data.gov.il/he/datasets/lamas/2023-puf>. License on the portal: Other (Open) |
| **Size** | 49,941 accidents with casualties, 45 columns, one file per year |
| **Used** | 16,316 interurban accidents with a road number and km |
| **Download** | Manual. For each year, download `data - <year>` and `Dictionary - <year>` into `data/raw/roadrisk/` (git-ignored), then run `python -m src.roadrisk_data` |

## y and task

- **Unit:** one row per 2-km road segment × year × 3-hour block × day type (Sun–Thu, Friday, Saturday). There are 374,400 rows; zero-accident cells are included.
- **y:** `accidents`, the number of accidents in the cell, computed by counting the accident records that fall in it. The task is Poisson regression. A classification version uses `any_accident = accidents > 0`.
- **Balance:** only 3.8% of the cells have an accident.

## What we fixed and why

1. **Kept interurban roads only.** Only about 40% of urban non-junction accidents have an exact position.
2. **Dropped 141 rows with no road or km, and 36 with a negative km.** They cannot be placed on a segment.
3. **KM is in units of 100 m.** Segments run from each road's lowest to its highest km, because km posts don't always start at 0 (road 3 starts at about km 228).
4. **Weather "unknown" (code 9) is treated as missing.** Weather is recorded only for accidents that happened, so it isn't used as a feature.

Details: [docs/roadrisk_eda_findings.md](docs/roadrisk_eda_findings.md).

## Insight

**We found that accidents concentrate in fixed places:** 10% of interurban segments hold 48% of the accidents. A segment's 2020–2023 count predicts 2024 (Spearman 0.51).

## Baseline

The baselines are trained on 2020–2023 and tested on 2024.

| Baseline | Result |
|---|---|
| Majority class ("never an accident") | 96.7% accuracy. Meaningless, because the data is imbalanced |
| **Segment's past rate × hour/day profile** | **PR-AUC 0.235**, ROC-AUC 0.817, Brier 0.0289 |
| Random guess | PR-AUC 0.033 |

The M3 model has to beat the segment's past-rate baseline.

## How to run

```bash
python -m pip install -r requirements.txt
python -m src.roadrisk_data        # raw CBS files -> data/processed/
python -m pytest                   # tests
jupyter notebook notebooks/roadrisk_eda.ipynb
```

## Files

| Path | What |
|---|---|
| `src/roadrisk_data.py` | Load, clean and build the segment panel |
| `tests/test_roadrisk_data.py` | Tests on synthetic rows |
| `notebooks/roadrisk_eda.ipynb` | EDA: column types, quality, distributions, correlation and leakage, baseline |
| `docs/roadrisk_eda_findings.md` | All conclusions in one file |

The team table is in the [root README](../README.md).
