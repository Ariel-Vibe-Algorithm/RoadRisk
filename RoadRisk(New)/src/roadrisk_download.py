"""Download the CBS accident files through the data.gov.il datastore API.

    python -m src.roadrisk_download

The portal's direct file links (e.data.gov.il/.../download/...) refuse scripted
downloads (CloudFront 403), but the CKAN datastore API serves the same rows.
This writes one CSV per year with the 45 PUF columns, in the codebook's order:

    data/raw/roadrisk/h<year>data.csv          2020-2024 (dataset 2023-puf), read by src.roadrisk_data
    data/raw/roadrisk/older/h<year>data.csv    2018-2019 (short PUF files), extra history only

The older years sit in their own folder so the M3 pipeline (2020-2024) is unchanged.
Checked 8.12.2026: all seven years have the same 45 columns; no 2025 PUF is published.
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from src.roadrisk_data import EXPECTED_COLUMNS, RAW_DIR

API = "https://data.gov.il/api/3/action/"
OLDER_DIR = RAW_DIR / "older"
PAGE = 10_000

# (year, dataset id on data.gov.il, folder)
SOURCES = [(2024, "2023-puf", RAW_DIR), (2023, "2023-puf", RAW_DIR), (2022, "2023-puf", RAW_DIR),
           (2021, "2023-puf", RAW_DIR), (2020, "2023-puf", RAW_DIR),
           (2019, "teunot2019", OLDER_DIR), (2018, "2018-puf", OLDER_DIR)]


def _get(action: str, **params) -> dict:
    url = API + action + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research script)"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                out = json.load(r)
            if not out.get("success"):
                raise RuntimeError(f"{action} failed: {out.get('error')}")
            return out["result"]
        except (OSError, RuntimeError):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def data_resource_id(dataset: str, year: int) -> str:
    """The id of the yearly accident-data CSV in a dataset."""
    res = _get("package_show", id=dataset)["resources"]
    cands = [r for r in res if (r.get("format") or "").upper() == "CSV" and r["name"].lower().startswith("data")]
    if len(cands) > 1:
        cands = [r for r in cands if str(year) in r["name"]]
    if len(cands) != 1:
        raise ValueError(f"{dataset}: cannot find the data CSV for {year}: {[r['name'] for r in res]}")
    return cands[0]["id"]


def fetch_rows(resource_id: str) -> pd.DataFrame:
    """Every row of a datastore resource, paged."""
    rows, offset, total = [], 0, None
    while total is None or offset < total:
        r = _get("datastore_search", resource_id=resource_id, limit=PAGE, offset=offset)
        total = r["total"]
        rows.extend(r["records"])
        offset += PAGE
    df = pd.DataFrame(rows)
    if len(df) != total:
        raise ValueError(f"got {len(df)} rows, expected {total}")
    return df


def download_year(year: int, dataset: str, folder: Path) -> Path:
    df = fetch_rows(data_resource_id(dataset, year))
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{year}: columns missing from the API: {missing}")
    df = df[EXPECTED_COLUMNS].apply(pd.to_numeric, errors="coerce")
    years = df["SHNAT_TEUNA"].dropna().unique()
    if list(years) != [year]:
        raise ValueError(f"{dataset}: expected year {year}, found {years}")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"h{year}data.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def main() -> None:
    for year, dataset, folder in SOURCES:
        path = download_year(year, dataset, folder)
        print(f"{year}: {sum(1 for _ in open(path, encoding='utf-8-sig')) - 1} rows -> {path.relative_to(RAW_DIR.parents[1])}")


if __name__ == "__main__":
    main()
