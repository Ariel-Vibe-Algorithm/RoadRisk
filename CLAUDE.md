# Project context for Claude

Academic team project: Vibe Coding with Claude, Ariel University, Fall 2026.

**Course milestones:**
- **9.12, 14:00 (Zoom):** bring `baseline.md` on `main`, merged through a PR that another team member approved. The meeting opens with a quick round: "what is your baseline?"
- **16.12:** an M3 working session on integrating the model into the app.
- **M3 submission, 23.12, 14:00 (instructor's guidelines, version 3, 16.12):** one public page on GitHub Pages (`docs/index.html`), with its link pasted in Moodle. The demo is at the start of the 23.12 session: open the page and explain one row the model got wrong.
  - **On the page:** three models in one table vs the baseline and the rule, on the test only; the chosen model and why; 30 random test rows (what happened, what the model said, right or wrong); the team's explanation of the 30 rows vs the full-test number, plus one row the model got wrong.
  - **The 30 rows are drawn by code and never re-drawn.** When the answer is rare, decide in advance to draw 15 of each class, and say so on the page.
  - **Claude trains and builds the page; the students write the choice and the explanation.**
  - **In the repo:** a notebook with an honest check (one sentence on overfitting, the train vs test gap; one on leakage, a column not known at prediction time), which runs with Restart and Run All; an updated requirements file; work on a branch with a PR another member approves.
  - **Grading:** team grade 85 for the submission + 15 for the demo. Each member gets 70% team grade + 30% role: Product (choice and demo), Data (table, 30 rows, honest check), Code (notebook runs end to end), Design (page clear to the reader). Only members listed in the README team table are graded.
- **The model inside the app:** done together in class on 30.12. Deployment target is Streamlit Community Cloud.
- **Demo day, 6.1.2027.**

**Course rules:** plain scikit-learn models; a baseline first; a chronological split; and honest reporting.

## Repository layout

- `RoadRisk(New)/`: the **active** project. Each folder is self-contained: `src/`, `tests/`, `notebooks/`, `docs/`, `data/`. Run commands from inside it, e.g. `cd "RoadRisk(New)" && python -m pytest`.
- The previous project, FlyCheck (flight delays at TLV), was removed from the tree on 29.12 at the team's request. It is in the git history, and its M2 state is in the branch `flycheck-archive` (`78c448b`).
- `presentation/`: the demo-day presentation, its earlier versions and the source of the opening film. Read `presentation/CLAUDE.md` before touching it. It is not under `docs/`, because GitHub Pages would put it online.
- `WORKLOG.md` (root): the journal, in Hebrew. Entries before 29.11 are about FlyCheck.

## RoadRisk IL

- **Question:** expected number of injury road accidents on an interurban road segment, for a time of day and a day type.
- **Data:** CBS "תאונות דרכים עם נפגעים – PUF" 2020–2024, from data.gov.il dataset `2023-puf`.
  - Downloads are manual (automatic downloads are blocked) into `RoadRisk(New)/data/raw/roadrisk/`. That folder is git-ignored.
  - One row per accident; 45 columns, identical in all years. The codebook is in `data/raw/roadrisk/h20241331codebook.xlsx`.
- **Pipeline:** `python -m src.roadrisk_data`.
  - Output: 16,316 interurban accidents → 3,120 segments of 2 km → a panel of 374,400 rows (segment × year × 3-hour block × day type).
  - Zero cells are included; 3.8% of rows have an accident.
- **Verified coding facts:**
  - `KM` is in units of 100 m.
  - Km posts do not always start at 0 (road 3 starts at about km 228).
  - `SHAA` is 96 quarter-hour slots.
  - `YOM_BASHAVUA`: 1 = Sunday.
  - `HUMRAT_TEUNA`: 1 fatal, 2 severe, 3 light.
  - `MEZEG_AVIR` 9 = unknown.
- **EDA:**
  - Notebook: `RoadRisk(New)/notebooks/roadrisk_eda.ipynb`. Findings: `RoadRisk(New)/docs/roadrisk_eda_findings.md`.
  - 10% of segments hold 48% of accidents.
  - Best baseline: the segment's past rate × hour/day-type profile. Train 2020–2023, test 2024: PR-AUC 0.235, ROC-AUC 0.817, Brier 0.0289. A random guess gets PR-AUC 0.033.
- **Leakage rules:**
  - Historical rates come from earlier years only.
  - Never use fields that are known only after an accident (severity, accident type, surface, recorded weather and lighting) as features of the panel.
- **Main limitation:** there is no traffic volume. Present the output as expected reported accidents, never as a driver's personal risk, and never as a "safer departure time".
- **M3 model (done 29.11):** `src/roadrisk_model.py`.
  - **Features:** an expanding window, so every row's features come from earlier years only (a test checks this).
  - **Algorithms:** Poisson GLM, random forest and Poisson gradient boosting, predicting a rate per day with sample_weight = n_days.
  - **Protocol:** the algorithm is chosen on 2023 (gradient boosting won); the test is 2024.
  - **Results on 2024:** PR-AUC 0.242 vs 0.235 for the baseline. The 95% segment-bootstrap interval of the gain is +0.001 to +0.013, so the model is used in the app. Deviance 0.183 vs 0.197.
  - **Remaining issue:** all models over-predict 2024 (the model by 11%, the baseline by 20%), because accidents are falling.
  - **Saved file:** the bundle `models/roadrisk_model.joblib` holds the pipeline plus the 2020–2024 history aggregates. `predict_cells()` needs no raw data.
- **The app's model since 9.12: severe and fatal accidents only** (`src/roadrisk_severe_model.py`).
  - **Why:** decision of 1.12, light accidents are ignored. A check on 9.12 showed that light accidents are reported less every year (interurban: -38% from 2021 to 2024, while severe and fatal rose 19%).
  - **Data:** ANYWAY exports in `data/raw/roadrisk/dataAccidents/` (killed and severely injured, exported with light injuries unchecked). `src/roadrisk_anyway.py` places them on the CBS segments (93% on the same segment). The training years are 2015–2024. 2025–2026 are held out.
  - **Method:** the same features, algorithms and decision rule as M3. The algorithm is chosen on 2023 (random forest since the 9.12 leak fix; gradient boosting before it); the test is 2024.
  - **Leakage rule (9.12):** in validation and test, accidents before the evaluated year Y are placed only through CBS points of years before Y (`place_as_of`). Placing them through all 2020–2024 points leaked Y into the history and inflated PR-AUC by about 0.001–0.002.
  - **Results on 2024 (after the fix):** random forest PR-AUC 0.098 vs 0.092 for the baseline, with a 95% CI of the gain of +0.002 to +0.010. A random guess gets 0.015. Deviance 0.107 vs 0.142. The model predicts 92% of the actual count; the baseline predicts 74%.
  - **Known data issues (not fixed):** the 2015–2019 placement is noisier. Possible recording drift: non-fatal severe +42% vs fatal +14% (2015–17 to 2022–24), and junction accidents almost doubled. 2026 locations are mostly km-centre (only 32% exact).
  - **Saved files:** `models/roadrisk_severe_model.joblib` (compressed, about 9 MB) and `roadrisk_severe_metrics.json`.
- **App (done 29.11, switched 9.12):** `RoadRisk(New)/app.py` (Streamlit, Hebrew RTL, 3 tabs: segment check, top segments, model card). It loads only `models/roadrisk_severe_model.joblib` and `roadrisk_severe_metrics.json`, so it can be deployed without the data. Tests: `tests/test_app.py` (AppTest).
- **Severity model (done 29.11, removed from the app 9.12, not relevant):** `src/roadrisk_severity.py`.
  - **Question:** P(fatal or severe | an accident) per segment × block × day type. Features are only what is known before an accident, from earlier years.
  - **Drift:** the severe share rose from 24% (2020) to 40% (2024). The cause has not been checked.
  - **Results on 2024:** logistic regression (chosen on 2023) PR-AUC 0.542 vs 0.508 for the baseline (the segment's past share). The 95% CI of the gain is +0.011 to +0.058. ROC-AUC 0.64.
  - **Calibration:** the model over-shoots 2024 (47% vs 40%). The app shifts the level to the 2024 share with `shift_to_level`. This choice was made after the test, and the docs say so.
  - **Saved file:** `models/roadrisk_severity.joblib`. The app no longer uses it.
- **M3 submission page:** `docs/index.html` (repo root), generated by `cd "RoadRisk(New)" && python -m src.roadrisk_report`; never edit it by hand. The team's own words (part 2, part 4, the error row) come from `RoadRisk(New)/docs/m3/*.md`; never write them for the team. `--render-only` rebuilds the page from `models/roadrisk_report.json` without the data. Since 16.12 it shows the severe/fatal model (branch `m3-page-severe`, not merged on 21.12). **The M3 task split for the four roles (21.12) is in `RoadRisk(New)/docs/M3_TASKS.md`:** what is missing, the order of work, each member's checklist and who approves whose PR. When a team member asks about their M3 role, explain it from that file.
- **GitHub:** the repo was renamed to `Ariel-Vibe-Algorithm/RoadRisk` (the old FlyCheck URL redirects); the local remote points to the new URL since 16.12.
- **Demo day (6.1.2027):** the checklist is in `RoadRisk(New)/docs/DEMO_CHECKLIST.md` and each member's tasks are in `RoadRisk(New)/docs/DEMO_TASKS.md` (24.12). When a team member asks about their demo-day tasks, explain them from that file. Team decisions of 24.12: "אני בדרך" works on phones only; "אני מארגון" shows information only, with no police, patrol cars or shifts; a demo video prepared in advance shows both modes.
- **Next:** the M3 submission on 23.12 (above). After it: deploy to Streamlit Community Cloud (main file `RoadRisk(New)/app.py`), and update the artifact page to show model predictions. Optional: a rain multiplier from Open-Meteo.
- **Open questions:**
  - The license for committing the CBS-derived parquet files. The portal says "Other (Open)"; the CBS PUF page says no redistribution. (Decided 22.12: the per-segment centre points, `models/segment_centres.csv`, are committed; they hold no accident rows.)
- **Risk map on the M3 page (22.12, branch `m3-map`):** `src/roadrisk_map.py` draws one dot per segment with Leaflet, coloured by the expected severe accidents on one day of the chosen type and 3-hour block. It needs `models/segment_centres.csv` (made by `python -m src.roadrisk_map` from the CBS data); without the file the page has no map.
  - The instructor has not yet been told about the pivot.

## Working rules

- Act as a senior Python/ML developer and teaching partner.
- Work in small, tested steps. Inspect files before editing them, and don't overwrite student work.
- Never invent data, metrics or results. Mark anything unverified as such.
- **WORKLOG.md is mandatory.** Update it in Hebrew at the end of every session and at every significant decision: the current status, the decisions table, the open questions, and a dated log entry.
- Don't put personal details in it.
