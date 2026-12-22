"""RoadRisk IL: the risk map on the M3 page.

    python -m src.roadrisk_map      (needs data/processed/ from python -m src.roadrisk_data)
    -> models/segment_centres.csv   segment, lat, lon: one centre point per 2-km segment

The centre is the median CBS accident point of the segment, else interpolated by km
along its road (src.roadrisk_weather.segment_locations). The file holds no accident
rows, so it is committed (team decision of 22.12) and the page can be rebuilt without data.

map_data() joins the centres with the model's forecast for every cell (predict_cells,
the same numbers as the app) and map_section() draws them with Leaflet: one dot per
segment, coloured by the expected severe accidents on one day of the chosen type in
the chosen 3-hour block, relative to all cells.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CENTRES_FILE = ROOT / "models" / "segment_centres.csv"
CUTS = [0.50, 0.80, 0.95, 0.99]          # class edges, as shares of all cells
SCALE = 1e4                              # expected per year is stored as an integer in 1/10,000
# Segments at the start of a road that the CBS points put tens of km off it (found 22.12), in the
# order they are fixed: road 90 starts at Eilat and road 60 near Beer Sheva.
MISPLACED = ["90-6", "90-4", "90-2", "90-0", "60-0"]

# Ordinal red ramp, light to dark (validated: dataviz validate_palette.js --ordinal, surface
# #f2f2f0, 22.12). The lowest class is neutral grey; size grows with the class too.
COLOURS = ["#b8bec5", "#ef8a62", "#e0533a", "#b8232b", "#6e0d1d"]
RADII = [2, 3.5, 5, 6.5, 8]
LABELS = ["נמוך (חצי מהמקרים)", "בינוני", "גבוה", "גבוה מאוד", "הכי גבוה (1% העליונים)"]


def fix_misplaced(centres: pd.DataFrame) -> pd.DataFrame:
    """MISPLACED segments continue the straight line of the next two segments (an estimate)."""
    loc = centres.set_index("segment")[["lat", "lon"]]
    for seg in MISPLACED:
        road, km = map(int, seg.split("-"))
        loc.loc[seg] = (2 * loc.loc[f"{road}-{km + 2}"] - loc.loc[f"{road}-{km + 4}"]).round(4)
    return loc.reset_index()


def export_centres() -> pd.DataFrame:
    from src.roadrisk_weather import PROCESSED_DIR, segment_locations
    cbs = pd.read_parquet(PROCESSED_DIR / "roadrisk_accidents.parquet")
    panel = pd.read_parquet(PROCESSED_DIR / "roadrisk_panel.parquet")
    loc = segment_locations(cbs, panel)[["segment", "lat", "lon"]].round(4)   # 4 decimals: ~10 m
    loc = fix_misplaced(loc)
    loc.to_csv(CENTRES_FILE, index=False)
    return loc


def map_data(cells: pd.DataFrame, centres: pd.DataFrame, days_per_year: dict) -> dict:
    """Per segment: road, km, lat, lon and 24 expected-per-year values (index day_type * 8 + block)."""
    days = np.array([days_per_year[d] for d in range(3)])
    per_day = cells["expected_per_year"].to_numpy() / days[cells["day_type"].to_numpy()]
    edges = np.quantile(per_day, CUTS)
    loc = centres.set_index("segment")[["lat", "lon"]]
    c = cells.assign(i=cells["day_type"] * 8 + cells["block"]).join(loc, on="segment").dropna(subset=["lat"])
    wide = c.pivot_table(index=["segment", "road", "segment_start_km", "lat", "lon"], columns="i",
                         values="expected_per_year").reindex(columns=range(24))
    segs = [[int(road), int(km), lat, lon, [int(round(v * SCALE)) for v in vals]]
            for (_, road, km, lat, lon), vals in zip(wide.index, wide.to_numpy())]
    return {"segments": segs, "edges": [float(e) for e in edges], "scale": SCALE,
            "days": [float(d) for d in days], "missing": int(cells["segment"].nunique() - len(segs))}


def load_map_data(bundle_file: Path, centres_file: Path = CENTRES_FILE) -> dict | None:
    """None when the centres file is not there yet: the page is then built without the map."""
    if not centres_file.exists():
        return None
    import joblib
    from src.roadrisk_model import predict_cells
    bundle = joblib.load(bundle_file)
    return map_data(predict_cells(bundle), pd.read_csv(centres_file), bundle["days_per_year"])


def map_section(data: dict | None, years: str) -> str:
    """The map's HTML (Leaflet from unpkg, OpenStreetMap tiles in grey); empty when there is no data."""
    if not data:
        return ""
    legend = "".join(
        f'<span><i style="background:{c};width:{2 * r + 2}px;height:{2 * r + 2}px"></i>{html.escape(t)}</span>'
        for c, r, t in zip(COLOURS, RADII, LABELS))
    payload = json.dumps({**data, "colours": COLOURS, "radii": RADII, "labels": LABELS},
                         separators=(",", ":"))
    return f"""
<h2>המפה: איפה ומתי צפויות תאונות קשות</h2>
<p>כל נקודה היא קטע כביש בין-עירוני של 2 ק"מ. בוחרים יום ושעות, והצבע מראה כמה תאונות קשות וקטלניות
המודל מצפה בקטע ביום אחד כזה, בשלוש השעות האלה, לעומת כל הקטעים וכל השעות. מעבירים את העכבר מעל נקודה (או לוחצים עליה) כדי לראות את המספר.</p>
<div class="map-controls">
<div class="days" role="group" aria-label="סוג יום">
<button type="button" data-day="0" aria-pressed="true">א'–ה'</button><button type="button" data-day="1" aria-pressed="false">שישי</button><button type="button" data-day="2" aria-pressed="false">שבת</button>
</div>
<label class="hours">שעות: <b id="map-hours" class="num">00:00–03:00</b>
<input id="map-block" type="range" min="0" max="7" step="1" value="0" dir="ltr" aria-label="בלוק שעות"></label>
<button type="button" id="map-play" aria-label="הפעלה: מעבר אוטומטי על כל השעות">▶ כל היום</button>
</div>
<div id="risk-map" role="img" aria-label="מפת הסיכון של הקטעים"></div>
<div class="legend map-legend"><b>תאונות קשות צפויות ביום אחד כזה:</b>{legend}</div>
<details class="box"><summary><b>10 הקטעים עם הכי הרבה תאונות קשות צפויות, בשעות ובסוג היום שנבחרו</b></summary>
<ol id="map-top"></ol></details>
<p class="note">התחזית היא של המודל שנבחר, אותה תחזית כמו באפליקציה: כל ההיסטוריה של {years}, לשנה שאחריה.
הצבעים לפי חלוקה של כל התאים (קטע × שעות × סוג יום): אפור = חצי התאים עם הכי מעט תאונות צפויות, אדום כהה = 1% העליונים.
<b>אין בנתונים נפח תנועה:</b> קטע אדום הוא קטע שבו צפויות יותר תאונות מדווחות, לא בהכרח קטע מסוכן יותר לנהג אחד, ושעה בהירה היא לא "שעה בטוחה לנסוע".
מיקום הקטע הוא נקודת האמצע של התאונות בו (לפי נתוני הלמ"ס), ובקטע בלי תאונות הוא מוערך לפי הק"מ לאורך הכביש.
רקע המפה: © OpenStreetMap contributors.</p>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" crossorigin="">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js" crossorigin=""></script>
<script>
(function () {{
  const D = {payload};
  const DAYS = ["א'–ה'", "שישי", "שבת"], DAYS_IN = ["בימי א'–ה'", "בימי שישי", "בשבת"];
  const hours = b => String(3 * b).padStart(2, "0") + ":00–" + String(3 * b + 3).padStart(2, "0") + ":00";
  let day = 0, block = 0, timer = null;
  const map = L.map("risk-map", {{preferCanvas: true, scrollWheelZoom: false, zoomSnap: 0.25}}).setView([31.5, 34.95], 8);
  L.tileLayer("https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png", {{
    maxZoom: 14,
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
  }}).addTo(map);
  const perYear = s => s[4][day * 8 + block] / D.scale;
  const cls = s => {{ const v = perYear(s) / D.days[day]; let k = 0; while (k < D.edges.length && v > D.edges[k]) k++; return k; }};
  function words(y) {{
    if (y >= 1) return "כ-" + y.toFixed(1) + " תאונות קשות בשנה";
    const gap = 1 / y;
    return "תאונה קשה אחת בערך כל " + (gap < 10 ? gap.toFixed(1) : Math.round(gap)) + " שנים";
  }}
  const tip = s => "<b>כביש " + s[0] + ", ק\\"מ " + s[1] + "–" + (s[1] + 2) + "</b><br>" + DAYS_IN[day] + ", <span class='num'>" + hours(block) + "</span>" +
    ":<br>" + words(perYear(s)) + " בשעות האלה<br><span>רמה: " + D.labels[cls(s)] + "</span>";
  const marks = D.segments.map(s => L.circleMarker([s[2], s[3]], {{stroke: false, fillOpacity: 0.85}})
    .bindTooltip(() => tip(s), {{direction: "top"}}).addTo(map));
  map.fitBounds(D.segments.map(s => [s[2], s[3]]), {{padding: [12, 12]}});  // the whole country, Eilat to the Golan
  function draw() {{
    D.segments.forEach((s, i) => {{ const k = cls(s); marks[i].setStyle({{fillColor: D.colours[k], radius: D.radii[k]}}); if (k >= 3) marks[i].bringToFront(); }});
    document.getElementById("map-hours").textContent = hours(block);
    document.querySelectorAll(".days button").forEach(b => b.setAttribute("aria-pressed", String(+b.dataset.day === day)));
    const top = D.segments.map(s => [perYear(s), s]).sort((a, b) => b[0] - a[0]).slice(0, 10);
    document.getElementById("map-top").innerHTML = top.map(([y, s]) =>
      "<li>כביש " + s[0] + ", ק\\"מ <span class='num'>" + s[1] + "–" + (s[1] + 2) + "</span>: " + words(y) + " " + DAYS_IN[day] + " ב-<span class='num'>" + hours(block) + "</span></li>").join("");
  }}
  document.querySelectorAll(".days button").forEach(b => b.addEventListener("click", () => {{ day = +b.dataset.day; draw(); }}));
  const slider = document.getElementById("map-block");
  slider.addEventListener("input", () => {{ block = +slider.value; draw(); }});
  const play = document.getElementById("map-play");
  play.addEventListener("click", () => {{
    if (timer) {{ clearInterval(timer); timer = null; play.textContent = "▶ כל היום"; return; }}
    play.textContent = "⏸ עצירה";
    timer = setInterval(() => {{ block = (block + 1) % 8; slider.value = block; draw(); }}, 1200);
  }});
  draw();
}})();
</script>
"""


MAP_CSS = """
#risk-map{height:720px;border:1px solid var(--line);border-radius:8px;background:#f2f2f0;margin:10px 0}
.map-controls{display:flex;flex-wrap:wrap;gap:10px 20px;align-items:center;margin:12px 0}
.map-controls button{font:inherit;padding:6px 14px;border:1px solid var(--line);background:#fff;border-radius:18px;cursor:pointer}
.map-controls .days button{border-radius:0;margin:0}.map-controls .days button:first-child{border-radius:0 18px 18px 0}
.map-controls .days button:last-child{border-radius:18px 0 0 18px}
.map-controls button[aria-pressed="true"]{background:var(--ink);color:#fff;border-color:var(--ink)}
.map-controls .hours{display:flex;gap:8px;align-items:center}.map-controls input[type=range]{width:200px}
.map-legend i{display:inline-block;border-radius:50%;vertical-align:middle;margin-left:6px}
.leaflet-tile-pane{filter:grayscale(1) brightness(1.04) contrast(.85)}
.leaflet-tooltip{direction:rtl;text-align:right;font-family:inherit}
@media (max-width:700px){#risk-map{height:560px}.map-controls input[type=range]{width:140px}}
"""


if __name__ == "__main__":
    loc = export_centres()
    print(f"saved {CENTRES_FILE.relative_to(ROOT)}: {len(loc)} segments, "
          f"{loc['lat'].isna().sum()} without a location")
