# Vibe Coding with Claude: team project (Ariel University, Fall 2026)

> **M3 page: <https://ariel-vibe-algorithm.github.io/RoadRisk/>**
> Our chosen model for severe and fatal accidents, how it compares with the simple rule on 2024, and 30 test rows with one the model got wrong.

The repository holds two projects. Each folder is self-contained, with its own code, tests, data and README.

| Folder | Project | Status |
|---|---|---|
| [`RoadRisk(New)/`](RoadRisk(New)/README.md) | **RoadRisk IL**: when and where injury road accidents concentrate on Israel's interurban roads (CBS data, 2020–2024) | Active since 29.11.2026 |
| [`flycheck(Old)/`](flycheck(Old)/README.md) | **FlyCheck**: flight-delay risk and airport congestion for departures from Ben Gurion Airport. M1 and M2 were submitted on this project | Archived |

**Why we switched:** FlyCheck had only 889 labelled flights from 10 days. Seasonality could not be learned, and no model beat a simple baseline. RoadRisk has 16,316 interurban accidents from 5 years. See [WORKLOG.md](WORKLOG.md), entry of 29.11.2026 (in Hebrew).

## Demo

The RoadRisk IL app: pick a road, a segment, a day type and hours, and see how many severe or fatal accidents the model expects there. The other tabs show the segments with the most expected severe accidents, and the model card.

![The RoadRisk IL app: checking a segment, switching to Friday, the top segments and the model card](docs/media/app_demo.gif)

## Running a project

**New here? See [QUICKSTART.md](QUICKSTART.md)**: setup, tests, the app and common errors, step by step.

In short (PowerShell, from the repository root):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1    # macOS/Linux: source .venv/bin/activate
cd "RoadRisk(New)"            # or "flycheck(Old)"
python -m pip install -r requirements.txt
python -m pytest
```

## Team

Roles are the four M3 roles in the course guidelines (version 3, 16.12). The PR numbers link each item to the work on GitHub.

| Name | Faculty | M3 role | GitHub | What I did in M3 |
|---|---|---|---|---|
| Noam Gibor | Mechanical Engineering | **Product**: the choice and the demo | [Noam-Gibor](https://github.com/Noam-Gibor) | Wrote why we chose the model and the row the model got wrong (#13). Presents the page on 23.12 |
| Tal Hadary | Computer Science | **Data**: the table, the 30 rows, the honest check | [countDookim](https://github.com/countDookim) | Drew the 30 rows as 15 with an accident and 15 without, and named the Baseline row in the table (#7) |
| Aviv Neeman | Computer Science | **Code**: the notebook runs end to end | [aviv15616](https://github.com/aviv15616) | The page on the severe model (#5), the team's texts read from `docs/m3/` (#6), the page rebuilt with the 15+15 rows (#10), and the M3 notebook with the honest check (#11) |
| Omer Barak | Mechanical Engineering | **Design**: the page is clear to the reader | [Ombarak15](https://github.com/Ombarak15) | The page design: the answer box, the glossary, the colour legend, the highlighted row and the phone layout (#12) |
