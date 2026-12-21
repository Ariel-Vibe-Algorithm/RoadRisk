# RoadRisk IL: model-improvement experiments (8.12.2026)

**Code:** [src/roadrisk_experiments.py](../src/roadrisk_experiments.py) (harness), [src/roadrisk_features.py](../src/roadrisk_features.py) (Courses A and B), [src/roadrisk_osm.py](../src/roadrisk_osm.py) (Course C), [src/roadrisk_volume.py](../src/roadrisk_volume.py) (Course D), [src/roadrisk_download.py](../src/roadrisk_download.py) (data).
**Results:** [models/roadrisk_experiments.json](../models/roadrisk_experiments.json). Rerun with `python -m src.roadrisk_experiments`, which takes about 8 minutes.
**Target:** all-injury accidents (the M3 model). The severe+fatal target is still waiting for the ANYWAY exports.

## Summary

- **No course, traffic volume included, gives a significant PR-AUC gain over M3 on 2023.** The best arm gains +0.003 on 2023, with a 95% CI of −0.003 to +0.007. This matches the ceiling analysis of 7.12: with history-based features, ranking is close to what Poisson noise allows.
- **Older history (2018–2019) is the one course that helps consistently:**
  - **Count accuracy:** Poisson deviance improves significantly in **both** validation years.
  - **Ranking:** PR-AUC rises by +0.009 on 2022, a significant gain, but by only +0.001 on 2023.
  - **Why the two years differ:** On 2022, M3 has only 2 years of history; on 2023 it has 3. More history helps up to about 4 years, then levels off.
- **Road geometry from OpenStreetMap, with no accident history at all, nearly matches the baseline** (0.227 vs 0.231 on 2023). It is useful for segments without history, but adds almost nothing on top of history.
- **Traffic volume (Course D), from the CBS traffic counts of 2018–2019, does not break the ceiling either.**
  - Volume is strongly tied to accidents: from the lowest fifth of segments by daily volume to the highest, accidents per segment rise about 9×.
  - But on top of accident history it adds about +0.001 PR-AUC, not significant. History already "contains" the volume.
  - Without any accident history, volume + OSM geometry reaches 0.229 on 2023 and 0.261 on 2022: close to the baseline, and better than geometry alone.
- **Calibration:**
  - "Level" calibration (scaling to last year's network rate) cuts the over-prediction from 1.15 to 1.04 on 2022 and from 1.20 to 1.15 on 2023, without changing the ranking.
  - "Trend" calibration makes it worse, because the 2020 COVID dip creates a false upward trend.

## How good is a PR-AUC of 0.24?

**Good for this question, and close to the most that is possible.** Read it on its own scale, not as a share of 1:

| | PR-AUC, 2023 |
|---|---|
| Random guess (the share of cells with an accident) | 0.036 |
| Baseline C | 0.231 |
| **M3** | **0.241** |
| Estimated ceiling: a perfect model that knew every cell's true risk (README, `ceiling_report()`) | about 0.27–0.32 |

- **Why it cannot approach 1:**
  - A score near 1 would mean knowing in advance **which** 3-hour slot on which 2 km would have an accident.
  - That part is chance. Even a dangerous cell passes most years with no accident.
  - A model can know the **risk** of a cell, not the outcome. So even with perfect knowledge of risk, the ranking keeps missing.
- **The score depends on the unit, not just on the model.** The same M3 predictions, summed to coarser units (`by_unit()` in the harness, validation 2023):

  | Unit | Share with an accident | M3 | Baseline C |
  |---|---|---|---|
  | Segment × 3-hour block × day type (**the app's unit**) | 3.6% | 0.241 | 0.231 |
  | Segment × day type | 19.6% | 0.599 | 0.564 |
  | Segment, whole year | 44.3% | 0.773 | 0.730 |

  The coarser units are easier questions, not a better model. The app keeps the fine unit, because the time of day is its point. Never report the 0.77 as the model's score.
- **A plainer way to say it** (2023): the 1% of cells the model ranks riskiest hold 16% of the year's accidents. The top 5% hold 42%, the top 10% hold 56%, and the top 20% hold 71%. On the 2024 test, the top 5% held 42.5% (`roadrisk_metrics.json`).
- **What would raise the ceiling:** only information that makes a given slot's outcome less random, such as live traffic, the weather on the day, or roadworks and events. That is a live-forecast product, not a history-based one. The 2018–2019 traffic counts (Course D) did not raise it.

## Method

- **Validation only:** 2023 and 2022. **2024 was not used:** the panel is cut to year ≤ the validation year before anything is built, and a test checks this.
- **Reference:** M3 exactly as in the app. The harness reproduces the stored 2023 numbers exactly: M3 0.2411, baseline C 0.2314.
- **Gain vs M3:** a 95% interval from 300 bootstrap resamples of whole segments, for PR-AUC and for deviance.
- **Pass rule, fixed before the first run:** the mean gain (in PR-AUC or deviance) is above 0 in both years, **and** the 2023 interval excludes 0.

## Data

| Source | Years | How |
|---|---|---|
| CBS PUF, dataset `2023-puf` | 2020–2024 | data.gov.il datastore API (`src/roadrisk_download.py`). The direct file links refuse scripts. The rows match the EDA counts exactly |
| CBS short PUF (`teunot2019`, `2018-puf`) | 2018–2019 | Same API. **Same 45 columns**: 3,743 and 3,768 interurban accidents placed on the 3,120 M3 segments |
| OpenStreetMap, Geofabrik snapshot of **1.1.2022** | — | Roads as they were before every validation and test year (ODbL; the app needs attribution) |
| CBS traffic-count survey PUF (`puf_2018.zip`, `puf109.zip`) | 2018–2019 | Downloaded in a browser. One week of hourly counts per road section and direction; 544 sections on 244 roads. Volume reaches 1,999 of the 3,120 segments, which hold 78% of accidents (65% on a counted section itself, the rest within 10 km on the same road) |
| CBS PUF 2025 | — | **Not published.** CBS has only summary figures for 2025 (press release 176/2026) |

## Results

PR-AUC gain and deviance reduction are measured vs M3. A positive deviance reduction means a better model. **Bold** marks a 95% interval that excludes 0.

| Arm | PR-AUC 2023 | PR-AUC 2022 | PR-AUC gain 2023 | PR-AUC gain 2022 | Deviance reduction 2023 | Deviance reduction 2022 | Pass |
|---|---|---|---|---|---|---|---|
| Baseline C | 0.2314 | 0.2687 | | | | | |
| **M3 (reference)** | **0.2411** | **0.2794** | | | | | |
| A1 EB shrinkage | 0.2397 | 0.2803 | −0.0013 | +0.0009 | −0.0002 | **+0.0012** | no |
| A2 wider spatial context | 0.2392 | 0.2789 | −0.0017 | −0.0005 | +0.0003 | **+0.0014** | no |
| A3 road infrastructure from past accidents | 0.2397 | 0.2780 | −0.0013 | −0.0014 | −0.0001 | +0.0004 | no |
| A1+A2+A3 | 0.2417 | 0.2805 | +0.0008 | +0.0011 | +0.0006 | **+0.0022** | no |
| A4 recency half-life 2 years | 0.2406 | 0.2795 | −0.0003 | +0.0002 | −0.0003 | +0.0004 | no |
| A4 recency half-life 4 years | 0.2413 | 0.2788 | +0.0003 | −0.0006 | +0.0000 | +0.0001 | no |
| A5 HGB deeper and slower | 0.2372 | 0.2771 | **−0.0035** | −0.0024 | −0.0005 | **+0.0014** | no |
| A5 HGB shallow | 0.2380 | 0.2805 | −0.0027 | +0.0010 | +0.0001 | **+0.0020** | no |
| A5 ensemble HGB+RF+GLM | 0.2411 | 0.2821 | +0.0001 | +0.0027 | −0.0000 | **+0.0012** | no |
| A6 M3 + level calibration | 0.2411 | 0.2794 | 0 | 0 | **+0.0005** | **+0.0008** | yes* |
| A6 M3 + trend calibration | 0.2411 | 0.2794 | 0 | 0 | **−0.0008** | **−0.0007** | no |
| B2 history from 2018 (same training rows) | 0.2406 | 0.2856 | −0.0004 | **+0.0063** | +0.0008 | **+0.0051** | no |
| B2 history from 2018, training rows from 2019 | 0.2380 | 0.2878 | −0.0029 | **+0.0086** | +0.0010 | **+0.0063** | no |
| B2 + A1–A3, training rows from 2019 | 0.2400 | 0.2877 | −0.0010 | **+0.0085** | **+0.0018** | **+0.0070** | yes |
| **B2 + A1–A3, 4-year window, training rows from 2019** | **0.2425** | **0.2877** | +0.0014 | **+0.0085** | **+0.0022** | **+0.0070** | **yes** |
| C geometry only + time profile, no history | 0.2268 | 0.2513 | **−0.0144** | **−0.0280** | **−0.0040** | **−0.0113** | no |
| C OSM + M3 features | 0.2420 | 0.2781 | +0.0011 | −0.0014 | +0.0007 | **−0.0033** | no |
| C + A1–A3 | 0.2383 | 0.2783 | −0.0024 | −0.0011 | +0.0001 | **−0.0035** | no |
| B2 + A1–A3 + C | 0.2421 | 0.2882 | +0.0009 | **+0.0090** | **+0.0018** | +0.0016 | yes |
| B2 + C (M3 features) | 0.2432 | 0.2875 | +0.0021 | **+0.0083** | **+0.0024** | +0.0009 | yes |
| D volume (M3 features) | 0.2400 | 0.2793 | −0.0011 | −0.0002 | +0.0000 | **+0.0012** | no |
| D volume + C geometry + time profile, no history | 0.2291 | 0.2613 | **−0.0118** | **−0.0180** | **−0.0029** | **−0.0097** | no |
| D + C (M3 features) | 0.2407 | 0.2782 | −0.0001 | −0.0014 | +0.0004 | **−0.0021** | no |
| D + A1–A3 | 0.2395 | 0.2804 | −0.0013 | +0.0011 | +0.0003 | **+0.0025** | no |
| **D + B2 + A1–A3, 4-year window, training rows from 2019** | **0.2438** | **0.2891** | +0.0026 | **+0.0099** | **+0.0025** | **+0.0073** | **yes** |
| D + B2 + A1–A3 + C, 4-year window, training rows from 2019 | 0.2433 | 0.2892 | +0.0023 | **+0.0100** | **+0.0024** | +0.0016 | yes |

\* Calibration multiplies every prediction by one number, so it cannot change PR-AUC. It passes on deviance only.

**Every arm passes on deviance, not on PR-AUC.**

**Best candidates for the freeze:**
- **"B2 + A1–A3, 4-year window".** It has the most consistent gains, a significant deviance gain in both years, and less over-prediction (1.135 vs 1.195 on 2023). Add level calibration on top.
- **The same arm with volume (D)** has the highest PR-AUC in both years. Compared **directly** with the arm without volume (same segments, 300 bootstrap resamples), volume adds:
  - PR-AUC +0.0012 on 2023, 95% CI [−0.0005, +0.0029], and +0.0014 on 2022, CI [−0.0004, +0.0034];
  - deviance +0.0004 on 2023, CI [−0.0000, +0.0007], and +0.0004 on 2022, CI [−0.0001, +0.0008].

  **Not significant.** It costs one more data source in the app. Its main argument is the product, not the score: it makes "accidents per vehicle" possible (see below).

## Boosting curves (the "epochs")

- **HGB has no epochs.** It adds trees one at a time, and early stopping picks when to stop.
- **Training stops early and the curves are flat.**
  - The production model saved for the app stopped at iteration 160 of 300; its best iteration was 152.
  - M3 on 2023 stopped at iteration 107 (best 101); on 2022 at 86 (best 83).
  - The validation loss has made about 90% of its total drop by iteration 40.
  - The gap between training and validation loss stays small.
- **The model is neither underfit nor overfit.** Changing its capacity, deeper or shallower (A5), did not help.
- **Exception:** the "geometry only" arm hit the 300-iteration cap on 2023, so it may be slightly underfit.
- **For the Course B arms,** the number of iterations was chosen on the last training year, not on random rows (chronological early stopping).
- The curves for every arm are in the JSON, every 10 iterations.

## What this means

1. **The limit is the information in the features, not the algorithm.**
   - Tuning, ensembling, shrinkage and spatial smoothing each move PR-AUC by ±0.003 or less.
   - History-based features already carry what they can.
2. **More history pays off only when history is short.**
   - For the 2024 test, M3 already has 4 years of history; B2 would give it 6.
   - Judging by 2023, the expected PR-AUC gain is small. The deviance gain is the more reliable part.
3. **Geometry is a substitute for history, not an addition to it.**
   - It helps where history is missing: new segments, and the app's view of segments with no past accidents.
   - It is a good point for the demo: "even without past accidents, the road's shape predicts most of the risk".
4. **Traffic volume did not give the jump either.**
   - Volume and history overlap: busy roads are the ones with many past accidents, and the model already ranks them high.
   - The counts are thin: one week per section, from 2018–2019, and 22% of accidents are on segments with no count within 10 km.
   - **Its value is in the product.** Volume allows showing accidents per million vehicle-km, the measure the main limitation in CLAUDE.md asks for. Shown in the app, it must be marked as based on one counted week in 2018–2019.
5. **Conclusion for M3:** with the public data available, the all-injury model is close to its ceiling. The honest claims are a stable gain in deviance (count accuracy), a small, inconsistent gain in ranking, and better calibration.

## Still open

- **Course D: done (above).** Build the table with `python -m src.roadrisk_volume`, after unpacking `puf_2018.zip` into `data/raw/traffic/y2018/` and `puf109.zip` into `data/raw/traffic/y2019/`. The licence of the counts in a public app has not been checked, the same open question as the CBS accident PUF.
- **The severe+fatal target and B1 (cross-target history)** need the ANYWAY yearly exports for 2015–2026, made **in the site UI**, in `data/raw/roadrisk/dataAccidents/`. ANYWAY 2025 would then be a never-seen test for that target.
- **The 2024 test** stays unused until the team picks the final configuration (proposed freeze: about 15.12). It is then run once, and every arm above is reported, including the ones that failed.
