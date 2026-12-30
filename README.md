# Vibe Coding with Claude: team project (Ariel University, Fall 2026)

> **The app: <https://ariel-vibe-algorithm.github.io/RoadRisk/app/>**
> RoadRisk IL, our product: where severe and fatal accidents are expected on Israel's interurban roads, by place, hours and day type.
>
> **M3 page: <https://ariel-vibe-algorithm.github.io/RoadRisk/>**
> Our chosen model for severe and fatal accidents, how it compares with the simple rule on 2024, and 30 test rows with one the model got wrong.

The project lives in one self-contained folder, with its own code, tests, data and README.

| Folder | Project | Status |
|---|---|---|
| [`RoadRisk(New)/`](RoadRisk(New)/README.md) | **RoadRisk IL**: expected severe and fatal road accidents on Israel's interurban roads, by 2-km segment, hours and day type (CBS segments, ANYWAY accidents 2015–2024; the first model, 29.11, used all CBS injury accidents 2020–2024) | Active since 29.11.2026 |

**The previous project, FlyCheck** (flight-delay risk at Ben Gurion Airport; M1 and M2 were submitted on it), was removed from `main` on 29.12.2026. It stays in the git history, and its M2 state is in the branch [`flycheck-archive`](https://github.com/Ariel-Vibe-Algorithm/RoadRisk/tree/flycheck-archive).

**Why we switched:** FlyCheck had only 889 labelled flights from 10 days. Seasonality could not be learned, and no model beat a simple baseline. RoadRisk has 16,316 interurban accidents from 5 years. See [WORKLOG.md](WORKLOG.md), entry of 29.11.2026 (in Hebrew).

## The app

**<https://ariel-vibe-algorithm.github.io/RoadRisk/app/>** runs in the browser, with no server and no sign-in. The entry screen offers two modes:

- **אני בדרך (I'm on the road), on a phone:** from the phone's location and the time, it says whether you are in an accident hotspot right now, and how far the next one is. Entering a hotspot triggers an alert. The location stays on the phone. Without a location you can pick a road on the map, or run a sample drive. On a computer this mode shows a QR code to open the app on a phone.
- **אני מארגון (I'm from an organisation):** the places with the most expected severe and fatal accidents, so road-safety bodies know where to focus.

All the numbers come from our saved model of severe and fatal accidents. The data, the model and its evaluation are in [RoadRisk(New)/README.md](RoadRisk(New)/README.md). An installable Android version, with alerts while the app is in the background, is in PR #24 (`RoadRisk(New)/mobile/`).

## Running the project

**New here? See [QUICKSTART.md](QUICKSTART.md)**: setup, tests, the app and common errors, step by step.

In short (PowerShell, from the repository root):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1    # macOS/Linux: source .venv/bin/activate
cd "RoadRisk(New)"
python -m pip install -r requirements.txt
python -m pytest
python -m http.server 8000 --directory ..\docs   # the app locally: http://localhost:8000/app/
```

## The demo-day presentation

In [`presentation/`](presentation/README.md). Run it with `python presentation/start.py`.

## Team

Roles are the four M3 roles in the course guidelines (version 3, 16.12). The PR numbers link each item to the work on GitHub.

| Name | Faculty | M3 role | GitHub | What I did in M3 |
|---|---|---|---|---|
| Noam Gibor | Mechanical Engineering | **Product**: the choice and the demo | [Noam-Gibor](https://github.com/Noam-Gibor) | Wrote why we chose the model, the row the model got wrong and this team table (#13); the quick-start guide (#14); the interactive map on the page and the app GIF (#15). Presents the page on 23.12 |
| Tal Hadary | Computer Science | **Data**: the table, the 30 rows, the honest check | [countDookim](https://github.com/countDookim) | Wrote the script that builds the M3 page, `src/roadrisk_report.py` (16.12), and moved it to the severe model (#5); drew the 30 rows as 15 with an accident and 15 without, and named the Baseline row in the table (#7); kept the CBS-derived files out of git (#8); the explanation of the 30 rows vs the full test, and the overfitting and leakage sentences in the notebook (#20) |
| Aviv Neeman | Computer Science | **Code**: the notebook runs end to end | [aviv15616](https://github.com/aviv15616) | Split the M3 work between the four roles, following the guidelines ([`M3_TASKS.md`](RoadRisk(New)/docs/M3_TASKS.md), 21.12); the severe and fatal model behind the page (#4); ran the page on the data and opened its PR (#5); the team's texts read from `docs/m3/` (#6); the page rebuilt with the 15+15 rows (#10); the M3 notebook with the honest check (#11); the map's segment centres (#16); reviewed and merged Tal's #7 and #8 |
| Omer Barak | Mechanical Engineering | **Design**: the page is clear to the reader | [Ombarak15](https://github.com/Ombarak15) | The page design: the answer box, the glossary, the colour legend, the highlighted row and the phone layout (#12); the app redesign: a night map of Israel with every segment coloured by the model, road-number signs, road search, an hour slider and a logo (#19, [`RoadRisk(New)/docs/app/`](RoadRisk(New)/docs/app/)) |
