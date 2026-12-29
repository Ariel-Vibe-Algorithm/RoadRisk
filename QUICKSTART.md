# Quick start: RoadRisk IL

From a fresh clone to passing tests and the running app. The commands are for **PowerShell on Windows**; macOS/Linux variants are noted where they differ.

## 1. Create and activate a virtual environment

From the repository root (`RoadRisk/`):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1        # macOS/Linux: source .venv/bin/activate
```

The prompt now starts with `(.venv)`. **Do not skip the activation:** without it, `pip` installs into your global Python, and a terminal that later activates `.venv` (VS Code does this automatically) finds no packages.

If PowerShell says running scripts is disabled, run this once and activate again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

## 2. Install and run the tests

```powershell
cd "RoadRisk(New)"
python -m pip install -r requirements.txt
python -m pytest
```

All tests should pass. They need no raw data.

## 3. Open the app

The app is online: <https://ariel-vibe-algorithm.github.io/RoadRisk/app/>. To run it locally, serve the `docs/` folder at the repo root:

```powershell
python -m http.server 8000 --directory ..\docs
```

Then open <http://localhost:8000/app/>. To rebuild the app's files from the saved model (no raw data needed):

```powershell
python docs/app/build.py
```

## 4. Rebuild the M3 page (optional)

```powershell
python -m src.roadrisk_report --render-only
```

This rebuilds `docs/index.html` (repo root) from `models/roadrisk_report.json`, without the data. Never edit `docs/index.html` by hand. The team's text comes from `RoadRisk(New)/docs/m3/*.md`.

## 5. Full pipeline (only with the raw data)

The raw CBS and ANYWAY files are downloaded by hand into `RoadRisk(New)/data/raw/roadrisk/` (git-ignored). See [RoadRisk(New)/README.md](RoadRisk(New)/README.md) for the sources and for the retraining commands.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `No module named pytest` (or `sklearn`) | The packages went into a different Python than the one running | Activate `.venv` (step 1), then install again (step 2) |
| `running scripts is disabled on this system` | PowerShell execution policy | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `python -m pip install` lists paths outside `.venv` | `.venv` is not active | Check that the prompt starts with `(.venv)` |
