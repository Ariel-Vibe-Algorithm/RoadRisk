# RoadRisk IL: where and when road accidents concentrate

**Target users:** people planning an interurban drive in Israel. RoadRisk shows how many **severe or fatal** accidents are expected on a road segment at a given time of day and day type, compared with other segments.

> Academic project. Course: Vibe Coding with Claude, Ariel University, Fall 2026. Status: data, EDA, the M3 model and the Streamlit app (`app.py`) are done. Since 9.12 the app uses the model of severe and fatal accidents (see below), not the M3 model of all injury accidents. Next: deployment to Streamlit Community Cloud.

**The app (`streamlit run app.py`)** has three tabs:

- **Check a segment:** choose a road, a 2-km segment, a day type and a time window. You get the model's expected severe or fatal accidents per year, the probability of at least one, and a comparison with the average segment. Two charts show the segment by hour and the road's segments.
- **Top segments:** the 20 segments with the most expected severe or fatal accidents, filtered by day type and time window.
- **About the model:** the evaluation table and the limitations.

All numbers come from the saved model (`models/roadrisk_severe_model.joblib`) through `predict_cells`.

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
- **How to read 0.24:** it is a good score for this question, not "24% accurate".
  - The question is very fine-grained: which 3-hour slot on which 2 km of road will have an accident. Only about 3–4% of cells do.
  - On this scale, random is 0.033 and a perfect model would reach about 0.27–0.32.
  - Plainly: **the 5% of cells the model ranks riskiest held 42.5% of all 2024 accidents.**
  - The same predictions summed to whole segment-years score 0.77 (validation 2023), because "any accident on this 2 km this year" is a far easier question. We report the fine unit, because it is the one the app shows. Details: `docs/roadrisk_model_findings.md`.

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

## Second model: severity classifier (no longer in the app)

Removed from the app on 9.12: with a target of severe and fatal accidents it is redundant. The code and its saved files stay in the repo.

| | |
|---|---|
| **Task** | Binary classification: GIVEN an accident in this segment, hour block and day type, P(fatal or severe). In the app, expected accidents × P(severe) = expected severe accidents |
| **Unit / y** | One interurban injury accident (16,316). y = `HUMRAT_TEUNA` 1 or 2 (30% overall) |
| **X** | Only what is known about a cell **before** an accident, from earlier years: the segment's past severe share (shrunk toward the network share), the neighbours' and the road's severe shares, the segment's accidents per year, its past junction share, its own severe share in this block and day type, the network severe share of the previous year, block, day type, road class. Fields recorded at the accident (accident type, surface, weather, lighting, whether this accident was at a junction) are **not** used |
| **Split** | As in M3: choose on 2023 (train 2021–2022), test on 2024 (train 2021–2023), production on 2021–2024 |
| **Baseline** | The segment's past severe share, shrunk with strength K (K = 2, chosen on 2023) |
| **Algorithms compared** | Logistic regression, gradient boosting (`HistGradientBoostingClassifier`) |

**Results on 2024 (test):** 40.3% of 2024 accidents were severe, so a random guess gets PR-AUC ≈ 0.403.

| Model | PR-AUC | ROC-AUC | Brier | Mean predicted (actual 40.3%) |
|---|---|---|---|---|
| Network share of the previous year (no ranking) | 0.403 | 0.500 | 0.244 | 34.7% |
| Baseline (segment's past share) | 0.508 | 0.609 | 0.252 | 27.5% |
| **Logistic regression (chosen on 2023)** | **0.542** | **0.641** | **0.231** | **47.4%** |
| Gradient boosting | 0.546 | 0.640 | 0.229 | 35.0% |

- **Chosen model:** logistic regression won on 2023 (PR-AUC 0.496 vs 0.470). Gradient boosting's slightly higher 2024 score was not used to choose.
- **Gain over the baseline:** PR-AUC +0.035, 95% segment-bootstrap interval +0.011 to +0.058, so **the app uses the model**.
- **Weak signal:** ROC-AUC 0.64. The model separates segments and hours, but it can't predict a single accident's outcome.
- **Drift:** the severe share rose every year: 24% (2020), 26%, 29%, 35%, 40% (2024). We have not checked whether this is a real change or a change in how light accidents are reported. The model follows the trend through the previous-year feature and **over-shoots**: 47% predicted for 2024 against 40% actual (on the 2023 validation it was calibrated: 34% vs 35%). For the coming year it would say about 50%.
- **Display level:** the app keeps the model's ranking but shifts all log-odds by one constant, so the accident-weighted average equals the 2024 share (40.3%) instead of an extrapolated trend (`shift_to_level`). **This choice was made after seeing the 2024 test**, so it is not validated on held-out data.

**Files:** `src/roadrisk_severity.py`, `models/roadrisk_severity.joblib`, `models/roadrisk_severity_metrics.json` (including calibration by fifths). To retrain: `python -m src.roadrisk_severity` (a few seconds).

## How to run

```bash
python -m pip install -r requirements.txt
python -m src.roadrisk_data        # raw CBS files -> data/processed/
python -m src.roadrisk_model       # M3 (all injury accidents): models/roadrisk_model.joblib
python -m src.roadrisk_anyway      # ANYWAY exports -> severe/fatal accidents on CBS segments
python -m src.roadrisk_severe_model  # the app's model: models/roadrisk_severe_model.joblib
python -m pytest                   # tests
streamlit run app.py               # the app (needs only roadrisk_severe_model.joblib and roadrisk_severe_metrics.json)
jupyter notebook notebooks/roadrisk_eda.ipynb
```

## Files

| Path | What |
|---|---|
| `src/roadrisk_data.py` | Load, clean and build the segment panel |
| `src/roadrisk_model.py` | M3: leakage-safe features, 3 models vs baseline, saved pipeline, inference |
| `src/roadrisk_anyway.py` | ANYWAY exports -> severe/fatal accidents placed on the CBS segments |
| `src/roadrisk_severe_model.py` | The app's model: severe and fatal accidents, M3 features and algorithms, 2015–2024 |
| `src/roadrisk_severity.py` | Second model: P(fatal or severe) per accident. Not used by the app since 9.12 |
| `app.py` | Streamlit app: segment check, top segments, model card. Uses only the saved severe/fatal model |
| `tests/` | Tests on synthetic rows, including a no-leakage test |
| `notebooks/roadrisk_eda.ipynb` | EDA: column types, quality, distributions, correlation and leakage, baseline |
| `docs/roadrisk_eda_findings.md` | All conclusions in one file |

The team table is in the [root README](../README.md).
