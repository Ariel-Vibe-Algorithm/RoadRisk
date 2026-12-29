# RoadRisk IL: EDA findings (29.11.2026)

Notebook: [notebooks/roadrisk_eda.ipynb](../notebooks/roadrisk_eda.ipynb). Data code: [src/roadrisk_data.py](../src/roadrisk_data.py).

**Status:** written before the team decided on the pivot from FlyCheck. On 30.11 the team chose RoadRisk.

## Question and y

- **Question:** can we predict where and when injury road accidents happen on Israel's interurban roads, from the road segment, the time of day and the day type?
- **Unit:** one row per 2-km road segment × year × 3-hour block × day type (Sun–Thu, Friday, Saturday).
- **y:** `accidents`, the number of accidents in the cell. It is computed by a formula: a count of the CBS accident records that fall in the cell. Classification version: `any_accident = accidents > 0`.

## Insight

**We found that accidents concentrate in fixed places.**

- 10% of interurban road segments hold 48% of the accidents of 2020–2024.
- A segment's accident count in 2020–2023 predicts 2024 (Spearman 0.51).

## Data and download

**Source:** Central Bureau of Statistics, "תאונות דרכים עם נפגעים – PUF", 2020–2024, https://data.gov.il/he/datasets/lamas/2023-puf (license on the portal: Other (Open)).

**Download:** automatic download is blocked, so download in a browser, for each year, `data - <year>` and `Dictionary - <year>`. Put them in `data/raw/roadrisk/`, then run `python -m src.roadrisk_data`.

**Schema:** all 5 years have the same 45 columns and an identical dictionary.

| Year | Accidents (all roads) | Interurban |
|---|---|---|
| 2020 | 10,836 | 3,256 |
| 2021 | 11,554 | 3,706 |
| 2022 | 10,404 | 3,557 |
| 2023 | 8,832 | 3,106 |
| 2024 | 8,315 | 2,868 |

## What we fixed and why

1. **Interurban roads only (16,493 of 49,941).** On urban non-junction roads only about 40% of accidents have an exact position; the rest are placed at the street or town centre. Interurban accidents almost always have a road number and km.
2. **Dropped 141 accidents with no road or km, and 36 with a negative km.** They cannot be placed on a segment, and a negative km is a recording error. Together they are 1.1% of interurban accidents.
3. **KM is in units of 100 m** (2185 = km 218.5). This was checked against known road lengths.
4. **Segments run from the lowest to the highest km seen on each road, not from 0.** Kilometre posts can continue another road's count (road 3 starts around km 228). Starting from 0 would create 113 fake empty segments on road 3 alone.
5. **The panel includes cells with no accident (real zeros).** Without them there are no negative examples.
6. **Weather code 9 ("unknown") is missing, not a category.** Weather is not used as a feature:
   - it exists only for accidents that happened;
   - the share of "unknown" rose from 9% (2020) to 17% (2024).

**Result:** 16,316 clean accidents → 3,120 segments on 565 roads → 374,400 panel rows. 14,062 of them (3.8%) have an accident.

## The four questions

**1. Column types.** Road number, 3-hour block and day type are categories that look like numbers. y is a count.

**2. Quality.**

- No duplicate accidents or panel cells.
- The missing values are structural: there is no second road or no junction.
- 98.8% of interurban accidents are geocoded exactly.

**3. Distributions.**

- **y is very imbalanced:** 96.2% of cells have no accident, so accuracy is meaningless.
- **Hour of day:** a 7× gap between the 15:00–18:00 peak and 03:00–04:00. This mostly reflects traffic volume.
- **Day type:** Saturday has fewer accidents per day (7.1) than Sun–Thu (9.2).
- **Trend:** accidents fell from 3,686 (2021) to 2,823 (2024).

**4. Correlation and leakage.**

- **Spearman correlations are low:** most of y is zero, and the hour effect is not monotonic.
- **Effect by place:** in 2024, cells in the top decile of the segment's 2020–2023 rate had an accident 13.5% of the time; the bottom five deciles had 0.8–1.6%.
- **Effect by hour:** 5.2% of cells in 15:00–18:00 vs 1.4% in 03:00–06:00.
- **No feature reaches 0.9.** The highest is the same-year segment count (0.27), which contains y, so it was removed; historical rates use earlier years only.
- **Removed: columns known only after an accident** (severity, accident type, road surface, recorded weather and lighting).

## Baseline (train 2020–2023, test 2024)

| Baseline | PR-AUC | ROC-AUC | Brier |
|---|---|---|---|
| Majority class "never" | — (accuracy 96.7%) | — | — |
| A: same national rate × hour/day profile | 0.081 | 0.740 | 0.0315 |
| B: segment's past rate | 0.210 | 0.808 | 0.0293 |
| **C: segment's past rate × hour/day profile** | **0.235** | **0.817** | **0.0289** |

- **Random guess:** PR-AUC 0.033.
- **Over-prediction:** all baselines expected about 3,380 accidents in 2024; 2,823 happened, about 20% fewer. This is drift that needs handling.

## Severity (possible second model)

| Group | Fatal or severe |
|---|---|
| All interurban accidents | 30% |
| At a junction | 19% |
| Not at a junction | 38% |
| Night | 34% |
| Day | 29% |
| Rain | 25% |

## Limitations

- **No traffic volume.** The output is expected reported accidents, not a driver's personal risk.
- **Abnormal years:** 2020 had COVID lockdowns; 2023–2024 were war years.
- **Coverage:** interurban roads only.
- **Short road ends:** a road's ends with no accident in 5 years are not in the segment list.
