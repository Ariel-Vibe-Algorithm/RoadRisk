# Vibe Coding with Claude: team project (Ariel University, Fall 2026)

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

Run commands from inside the project's folder:

```bash
python -m venv .venv
# activate the virtual environment, then:
cd "RoadRisk(New)"            # or "flycheck(Old)"
python -m pip install -r requirements.txt
python -m pytest
```

## Team

| Name | Faculty | Role | GitHub |
|---|---|---|---|
| Tal Hadary | Computer Science | Data | [countDookim](https://github.com/countDookim) |
| Omer Barak | Mechanical Engineering | Product, UI/UX | [Ombarak15](https://github.com/Ombarak15) |
| Aviv Neeman | Computer Science | Programmer | [aviv15616](https://github.com/aviv15616) |
| Noam Gibor | Mechanical Engineering| Product manager | [noamgibor](https://github.com/noamgibor) |
