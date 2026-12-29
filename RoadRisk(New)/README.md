# RoadRisk IL: where and when road accidents concentrate

**Target users:** drivers on Israel's interurban roads, and road-safety bodies. RoadRisk shows how many **severe or fatal** accidents are expected on a road segment at a given time of day and day type, compared with other segments.

> Academic project. Course: Vibe Coding with Claude, Ariel University, Fall 2026.

## The app

The product is the web app on GitHub Pages: **<https://ariel-vibe-algorithm.github.io/RoadRisk/app/>**. What it shows, in its two modes ("אני בדרך" and "אני מארגון"), is described in the [root README](../README.md#the-app).

- **The numbers** come from the saved model of severe and fatal accidents (`models/roadrisk_severe_model.joblib`, see [below](#the-model-in-the-app-severe-and-fatal-accidents)).
- **The code:** the page is `docs/app/index.html`. `python docs/app/build.py` rebuilds the app's files from the saved model (no raw data needed) and copies them to `docs/app/` at the repo root, which GitHub Pages serves.
- **The roads on the map** come from OpenStreetMap (`docs/app/roads.bin`, built by `python docs/app/build_roads.py`). In "אני בדרך", `docs/app/match.js` matches each location to the road it fits best, by distance and direction of travel, against the interurban roads and the other roads next to them (ramps, service roads, streets). So a street next to a highway counts as "not on an interurban road". `node docs/app/check_match.mjs` tests it on simulated drives. 97% of the segments (3,024 of 3,120, with 99.3% of the severe accidents) follow real OSM roads; the other 96 have an approximate line, and the app never says a driver is on it. Most of them are where OSM has no way with the road's number and there are no CBS accident points to show where the road goes (roads 57 and 356 in the West Bank), or where the CBS points of a road all lie in one place (road 4490).

## The problem

Navigation apps choose routes by time and distance. They don't show where and when injury accidents tend to happen on the road ahead. Accident maps such as ANYWAY show the past. RoadRisk estimates the expected number of accidents for a segment, an hour and a day type.

**Limitation:** the data has no traffic volume. More accidents at 16:00 mostly reflect more cars on the road. RoadRisk therefore reports expected *reported accidents*, not a driver's personal risk.

## Data

Two sources. **ANYWAY** gives the accidents that the app's model counts: severe and fatal ones. **The CBS file** gives the 2-km road segments, and places the ANYWAY accidents on them, because ANYWAY has no km post. The first M3 model (29.11) used the CBS file alone, with all injury accidents.

| | ANYWAY: the accidents the app's model counts | CBS: the segments and the placement |
|---|---|---|
| **Source** | ANYWAY safety-data (<https://safety-data.anyway.co.il>): exports of killed and severely injured people, without light injuries | Central Bureau of Statistics, "תאונות דרכים עם נפגעים – PUF", 2020–2024: <https://data.gov.il/he/datasets/lamas/2023-puf> |
| **Size** | 33,169 killed or severely injured people, 2015 to September 2026, one export per year | 49,941 accidents with casualties, 45 columns, one file per year |
| **Used** | The interurban accidents of 2015–2024, merged from people into accidents and placed on the CBS segments by the nearest CBS accident on the same road (`src/roadrisk_anyway.py`). 2025–2026 are held out and not loaded | 16,316 interurban accidents with a road number and km. They define the 3,120 segments and place the ANYWAY accidents. The first M3 model counted them directly |
| **License** | Not checked yet (open question 8 in [WORKLOG.md](../WORKLOG.md)). The app credits ANYWAY | On the portal: Other (Open). The CBS PUF page restricts redistribution, so the CBS-derived parquet files stay out of git (an open question) |
| **Download** | Manual, into `data/raw/roadrisk/dataAccidents/` (git-ignored), then `python -m src.roadrisk_anyway` | Manual. For each year, download `data - <year>` and `Dictionary - <year>` into `data/raw/roadrisk/` (git-ignored), then run `python -m src.roadrisk_data` |

**The road lines in the app: OpenStreetMap.** © OpenStreetMap contributors, <https://www.openstreetmap.org/copyright>. `python docs/app/build_roads.py` downloads the numbered roads and the drivable roads within 120 m of them from the Overpass API, once, into `data/raw/osm/` (git-ignored); then, for the segments where the numbered roads alone leave gaps, every drivable road within 1.5 km (`extra.json`); and builds `docs/app/roads.bin`. The paths pass through the CBS accident points of each segment, and the km along them is calibrated on the CBS points of 2020–2023 (from `data/processed/roadrisk_accidents.parquet`; without it, on the segment centres). Checked on the 2024 points, which the build does not use: the median km error is 0.01 km (90% within 0.13 km), and 94% of the points get the same 2-km segment as in the CBS data. OSM data is under the Open Database License (ODbL): the app credits OpenStreetMap on the map, on the entry screen and in the limitations window, and **`docs/app/roads.bin`, a database derived from OSM, is available under the ODbL**. It holds road geometry only, no accident data.

## y and task

- **Unit:** one row per 2-km road segment × year × 3-hour block × day type (Sun–Thu, Friday, Saturday). There are 374,400 rows; zero-accident cells are included.
- **y:** `accidents`, the number of accidents in the cell, computed by counting the accident records that fall in it. The task is Poisson regression. A classification version uses `any_accident = accidents > 0`.
- **Balance:** only 3.8% of the cells have an accident.

## What we fixed and why (CBS file)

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

## Model (M3): model card

| | |
|---|---|
| **Task** | Count regression (Poisson). The model predicts the accident rate per day in a cell, and expected count = rate × days. The score P(at least one) = 1 − e^(−expected) is used for classification-style metrics |
| **y** | Injury accidents in the cell (segment × year × 3-hour block × day type) |
| **X** | Features computed from **earlier years only** (expanding window, no leakage). See the list below |
| **Primary metric** | PR-AUC, because only about 3% of cells have an accident. Also reported: ROC-AUC, Brier, Poisson deviance, the share of accidents in the top 5% of cells, and predicted ÷ actual |
| **Split** | By year. The algorithm is chosen on 2023 (trained on 2021–2022); the test is 2024 (trained on 2021–2023); the production model is trained on 2021–2024. 2020 only provides history |
| **Algorithms compared** | Poisson GLM (scikit-learn `PoissonRegressor`), random forest, gradient boosting with Poisson loss (`HistGradientBoostingRegressor`) |

**Features in X**, all computed from earlier years only:

- the segment's past accident rate;
- the average rate of its neighbouring segments;
- the road's rate;
- the share of junction accidents;
- the segment's own share in this hour block and day type;
- the network hour/day profile;
- the baseline value;
- the number of history years;
- block, day type and road class (number of digits in the road number).

**Results on 2024 (test):**

| Model | PR-AUC | ROC-AUC | Brier | Poisson deviance | Top 5% of cells hold | Predicted ÷ actual |
|---|---|---|---|---|---|---|
| Baseline (segment rate × profile) | 0.235 | 0.817 | 0.0289 | 0.197 | 41.4% of accidents | 1.20 |
| Poisson GLM | 0.237 | 0.840 | 0.0286 | 0.190 | 41.9% | 1.29 |
| Random forest | 0.245 | 0.849 | 0.0283 | 0.183 | 42.1% | 1.13 |
| **Gradient boosting (chosen on 2023)** | **0.242** | **0.851** | **0.0283** | **0.183** | **42.5%** | **1.11** |

- **Chosen model:** gradient boosting was chosen on the 2023 validation (PR-AUC 0.241 vs 0.239 for the forest), so the forest's slightly higher test score was not used to choose.
- **Gain over the baseline:** PR-AUC +0.007. The 95% bootstrap interval (resampling whole segments) is +0.001 to +0.013. The gain is small but above zero, so **the app uses the model**.
- **Over-prediction:** all models still predict more accidents than happened in 2024, because accidents fell year after year. The model reduces this from 20% to 11%.
- **Ceiling:** accidents are largely random, so even a model that knew every cell's exact risk would not rank them perfectly. `ceiling_report()` in `src/roadrisk_model.py` estimates how far PR-AUC on 2024 could go:

| Scenario (2024) | PR-AUC |
|---|---|
| Random guess | 0.033 |
| **Our model (actual)** | **0.242** |
| Perfect model, if true risk = the model's rates (Poisson simulation) | 0.234 |
| Perfect model, if true risk varies more than the model sees (gamma noise, sd 0.5) | 0.266 |
| Perfect model, if true risk varies much more (sd 1.0) | 0.323 |
| "Cheating oracle": each cell's rate over all years, **including 2024** | 0.274 |

  So the model is already close to what accident history allows; a realistic ceiling is about 0.27–0.32. Going much higher would need real-time data (traffic sensors, speeds), which is not public. The sd values are assumptions, not measured.

**Files:**

- `src/roadrisk_model.py`: features, models, evaluation and inference (`predict_cells`).
- `models/roadrisk_model.joblib`: the fitted pipeline plus per-segment history aggregates, so the app needs no raw data.
- `models/roadrisk_metrics.json`: all the numbers above.

To retrain, run `python -m src.roadrisk_model` (about 30 seconds).

## The model in the app: severe and fatal accidents

**Why:** the team decided on 1.12 to ignore light accidents, because the app is about severe and fatal ones. A year-by-year check on 9.12 supports this: on interurban roads, light accidents fell 38% from 2021 to 2024 while severe and fatal accidents rose 19%. That pattern points to fewer light accidents being reported, not to safer roads (cause not verified against an official source). A count that includes light accidents therefore drifts for reasons that are not road safety.

| | |
|---|---|
| **Data** | ANYWAY safety-data exports (killed and severely injured people, 2015–2024), merged into accidents and placed on the 3,120 CBS 2-km segments by the nearest CBS accident on the same road (`src/roadrisk_anyway.py`). Check on 2021–2024: 93% land on the same segment as in the CBS file. 2025–2026 are held out and not loaded |
| **Unit / y** | As in M3: segment × year × 3-hour block × day type. y = severe or fatal accidents in the cell. 1.5% of 2024 cells have one |
| **X, algorithms, decision rule** | Exactly as in M3 (same code) |
| **Split** | 2015 is history only. Choose on 2023 (train 2016–2022), test on 2024 (train 2016–2023), production on 2016–2024 |
| **Placement without the future** | ANYWAY has no km post, so each accident is placed through the nearest CBS accident (2020–2024). When year Y is evaluated, the accidents before Y are placed again through CBS points of earlier years only. Otherwise the history would be placed through points of Y itself, and old accidents with no later CBS accident nearby would be dropped. That leak was found and fixed on 9.12: before the fix every reported PR-AUC was about 0.001–0.002 too high |

**Results on 2024 (test, one run after the placement fix):**

| Model | PR-AUC | ROC-AUC | Poisson deviance | Top 5% hold | Predicted / actual |
|---|---|---|---|---|---|
| Random guess | 0.015 | 0.500 | | | |
| Baseline (segment rate × profile) | 0.092 | 0.767 | 0.142 | 34.5% | 0.74 |
| Poisson GLM | 0.096 | 0.802 | 0.108 | 34.7% | 1.20 |
| **Random forest (chosen on 2023)** | **0.098** | **0.808** | **0.107** | **34.5%** | **0.92** |
| Gradient boosting | 0.099 | 0.814 | 0.106 | 34.8% | 0.93 |

- **Chosen model:** random forest won on 2023 (PR-AUC 0.0839 vs 0.0829 gradient boosting, 0.0821 GLM, 0.0805 baseline). Gradient boosting's slightly higher 2024 score was not used to choose. Before the placement fix gradient boosting had won on 2023.
- **Gain over the baseline:** PR-AUC +0.006, 95% segment-bootstrap interval +0.002 to +0.010, so **the app uses the model**. The bigger gain is in deviance (0.107 vs 0.142): the model follows the rising level (92% of actual) much better than the baseline (74%).
- **Ceiling:** if the model's rates were the true ones, a perfect model would get PR-AUC ≈ 0.092; with more hidden variation (sd 0.5 / 1.0) 0.114 / 0.162. The model is close to what history allows.
- **Known data issues (9.12 check, not fixed):** placement of 2015–2019 accidents is noisier (about 7% on a wrong segment, vs almost none for 2020–2024); non-fatal severe accidents rose 42% from 2015–17 to 2022–24 while fatal ones rose 14%, and severe accidents at junctions almost doubled. This may be a change in how severity or junctions are recorded (not verified).
- **Files:** `src/roadrisk_severe_model.py`, `models/roadrisk_severe_model.joblib`, `models/roadrisk_severe_metrics.json`. To retrain: `python -m src.roadrisk_anyway`, then `python -m src.roadrisk_severe_model`.

## How to run

```bash
python -m pip install -r requirements.txt
python -m src.roadrisk_data        # raw CBS files -> data/processed/
python -m src.roadrisk_model       # M3 (all injury accidents): models/roadrisk_model.joblib
python -m src.roadrisk_anyway      # ANYWAY exports -> severe/fatal accidents on CBS segments
python -m src.roadrisk_severe_model  # the app's model: models/roadrisk_severe_model.joblib
python -m pytest                   # tests
python docs/app/build.py           # the app's files from the saved model -> docs/app/ at the repo root
python docs/app/build_roads.py     # road lines from OpenStreetMap -> docs/app/roads.bin (after build.py: it reads data.json)
node docs/app/check_match.mjs      # map matching (match.js) on simulated drives
python -m http.server 8000 --directory ../docs   # the app locally: http://localhost:8000/app/
jupyter notebook notebooks/roadrisk_eda.ipynb
```

## Files

| Path | What |
|---|---|
| `src/roadrisk_data.py` | Load, clean and build the segment panel |
| `src/roadrisk_model.py` | M3: leakage-safe features, 3 models vs baseline, saved pipeline, inference |
| `src/roadrisk_anyway.py` | ANYWAY exports -> severe/fatal accidents placed on the CBS segments |
| `src/roadrisk_severe_model.py` | The app's model: severe and fatal accidents, M3 features and algorithms, 2015–2024 |
| `docs/app/` | The app: the page (`index.html`); `build.py`, which builds its files from the saved model; `build_roads.py` (road lines from OpenStreetMap, `roads.bin`); `match.js` (matches the location to a road) and its test, `check_match.mjs` |
| `tests/` | Tests on synthetic rows, including a no-leakage test |
| `notebooks/roadrisk_eda.ipynb` | EDA: column types, quality, distributions, correlation and leakage, baseline |
| `docs/roadrisk_eda_findings.md` | All conclusions in one file |

The team table is in the [root README](../README.md).
