"""RoadRisk IL: Streamlit app.  Run from RoadRisk(New)/:  streamlit run app.py

All numbers come from the saved M3 model (models/roadrisk_model.joblib) through
src.roadrisk_model.predict_cells; no raw data is needed.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.roadrisk_model import predict_cells

ROOT = Path(__file__).resolve().parent
DAYS = {0: "א'-ה'", 1: "שישי", 2: "שבת"}
BLOCKS = {b: f"{3 * b:02d}:00–{3 * b + 3:02d}:00" for b in range(8)}
RED, GREY, YELLOW = "#e03a3e", "#b8bec5", "#f2c230"

st.set_page_config(page_title="RoadRisk IL", page_icon="🛣️", layout="wide")
st.markdown("""<style>
.stApp, .stMarkdown, .stMetric, [data-testid="stSidebar"] {direction: rtl; text-align: right;}
.js-plotly-plot, .stDataFrame {direction: ltr;}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def load_bundle():
    return joblib.load(ROOT / "models" / "roadrisk_model.joblib")


@st.cache_data
def load_cells():
    cells = predict_cells(load_bundle())
    hist = load_bundle()["history"]["seg"]
    cells["past_accidents"] = cells["segment"].map(hist["n"]).astype(int)
    cells["junction_share"] = cells["segment"].map(hist["junction_share"])
    return cells


@st.cache_data
def load_metrics():
    return json.loads((ROOT / "models" / "roadrisk_metrics.json").read_text(encoding="utf-8"))


def every(per_year: float) -> str:
    if per_year <= 0:
        return "כמעט אין תאונות צפויות"
    if per_year >= 1:
        return f"כ-{per_year:.1f} תאונות בשנה"
    return f"תאונה אחת בערך כל {1 / per_year:.1f} שנים"


cells = load_cells()
metrics = load_metrics()
bundle = load_bundle()
years = bundle["history_years"]
seg_year = cells.groupby(["segment", "road", "segment_start_km"], as_index=False).agg(
    expected=("expected_per_year", "sum"), past=("past_accidents", "first"), junction=("junction_share", "first"))
road_rank = seg_year.groupby("road")["expected"].sum().sort_values(ascending=False)

st.title("RoadRisk IL: איפה ומתי קורות תאונות דרכים")
st.caption(f"כמה תאונות דרכים עם נפגעים צפויות בשנה בכל קטע של 2 ק\"מ בכבישים הבין-עירוניים, "
           f"לפי מודל שאומן על נתוני הלמ\"ס {years[0]}–{years[-1]}. זו תחזית סטטיסטית, לא מצב כביש בזמן אמת.")

tab_seg, tab_top, tab_about = st.tabs(["בדיקת קטע", "הקטעים עם הכי הרבה תאונות", "על המודל"])

# --------------------------------------------------------------------- segment check
with tab_seg:
    c1, c2, c3, c4 = st.columns([1.2, 1.2, 1, 1.4])
    road = c1.selectbox("כביש", road_rank.index.tolist(), key="road",
                        format_func=lambda r: f"כביש {r} · {road_rank[r]:.0f} תאונות צפויות בשנה")
    segs = seg_year[seg_year["road"] == road].sort_values("segment_start_km")
    default_km = int(segs.loc[segs["expected"].idxmax(), "segment_start_km"])
    kms = segs["segment_start_km"].tolist()
    km = c2.selectbox("קטע", kms, index=kms.index(default_km), key="km",
                      format_func=lambda k: f"ק\"מ {k}–{k + 2}")
    day = c3.radio("סוג יום", list(DAYS), format_func=DAYS.get, key="day", horizontal=True)
    block = c4.select_slider("שעות", options=list(BLOCKS), value=5, format_func=BLOCKS.get, key="block")

    seg_cells = cells[(cells["road"] == road) & (cells["segment_start_km"] == km)]
    row = seg_cells[(seg_cells["day_type"] == day) & (seg_cells["block"] == block)].iloc[0]
    same_cell = cells[(cells["day_type"] == day) & (cells["block"] == block)]
    ratio = row["expected_per_year"] / same_cell["expected_per_year"].mean()
    seg_total = seg_cells["expected_per_year"].sum()
    pct = (seg_year["expected"] < seg_total).mean()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"צפוי ב{DAYS[day]} {BLOCKS[block]}", f"{row['expected_per_year']:.2f}", help="תאונות בשנה, בחלון הזה בלבד")
    m2.metric("סיכוי לתאונה אחת לפחות בשנה", f"{row['p_any']:.0%}", help="בחלון הזה, במהלך שנה")
    m3.metric("לעומת קטע ממוצע באותן שעות", f"פי {ratio:.1f}")
    m4.metric(f"תאונות בקטע {years[0]}–{years[-1]}", f"{int(row['past_accidents'])}",
              help=f"בכל השעות. הקטע עובר {pct:.0%} מהקטעים בארץ בתחזית השנתית")
    st.markdown(f"**בקטע הזה, ב{DAYS[day]} {BLOCKS[block]}: {every(row['expected_per_year'])}.** "
                f"בכל השבוע: {every(seg_total)}. "
                f"(ה-baseline הפשוט היה אומר {row['baseline_per_year']:.2f} בחלון הזה.)")

    g1, g2 = st.columns(2)
    day_cells = seg_cells[seg_cells["day_type"] == day].sort_values("block")
    fig = go.Figure(go.Bar(x=[BLOCKS[b] for b in day_cells["block"]], y=day_cells["expected_per_year"],
                           marker_color=[RED if b == block else GREY for b in day_cells["block"]]))
    fig.update_layout(title=f"תאונות צפויות בשנה לפי שעות, {DAYS[day]}", height=340,
                      margin=dict(l=10, r=10, t=50, b=10), yaxis_title="תאונות בשנה")
    g1.plotly_chart(fig, width="stretch")

    fig2 = go.Figure(go.Bar(x=segs["segment_start_km"], y=segs["expected"],
                            marker_color=[YELLOW if k == km else RED for k in segs["segment_start_km"]],
                            hovertemplate="ק\"מ %{x}: %{y:.2f} בשנה<extra></extra>"))
    fig2.update_layout(title=f"כביש {road}: תאונות צפויות בשנה לכל קטע של 2 ק\"מ", height=340,
                       margin=dict(l=10, r=10, t=50, b=10), xaxis_title="ק\"מ", yaxis_title="תאונות בשנה")
    g2.plotly_chart(fig2, width="stretch")

    st.info("שעה עם הרבה תאונות היא בעיקר שעה עם הרבה מכוניות. אין לנו נתוני נפח תנועה, ולכן המספרים מראים "
            "איפה ומתי קורות תאונות, לא כמה מסוכן לך לנסוע. אל תדחו נסיעה רק בגלל המספרים, ותמיד פעלו לפי "
            "הוראות הבטיחות בדרכים.")

# ----------------------------------------------------------------------- top segments
with tab_top:
    t1, t2 = st.columns(2)
    tday = t1.radio("סוג יום", ["כל השבוע"] + list(DAYS), key="tday", horizontal=True,
                    format_func=lambda d: d if isinstance(d, str) else DAYS[d])
    tblock = t2.selectbox("שעות", ["כל היום"] + list(BLOCKS), key="tblock",
                          format_func=lambda b: b if isinstance(b, str) else BLOCKS[b])
    sel = cells
    if tday != "כל השבוע":
        sel = sel[sel["day_type"] == tday]
    if tblock != "כל היום":
        sel = sel[sel["block"] == tblock]
    top = (sel.groupby(["road", "segment_start_km"], as_index=False)
              .agg(expected=("expected_per_year", "sum"), past=("past_accidents", "first"),
                   junction=("junction_share", "first"))
              .sort_values("expected", ascending=False).head(20))
    share = top["expected"].sum() / sel["expected_per_year"].sum()
    st.markdown(f"**20 הקטעים האלה (פחות מ-1% מ-{len(seg_year):,} הקטעים) מרכזים כ-{share:.0%} "
                f"מהתאונות הצפויות בחלון שנבחר.**")
    table = pd.DataFrame({
        "כביש": top["road"], "ק\"מ": [f"{k}–{k + 2}" for k in top["segment_start_km"]],
        "תאונות צפויות בשנה": top["expected"].round(2),
        f"תאונות {years[0]}–{years[-1]}": top["past"],
        "חלק בצומת": (top["junction"] * 100).round(0).astype("Int64").astype(str) + "%",
    })
    st.dataframe(table, hide_index=True, width="stretch")

# ----------------------------------------------------------------------------- about
with tab_about:
    best = metrics["chosen_on_validation_2023"]
    test = metrics["test_2024"]
    base_name = "Baseline (segment rate x profile)"
    gain = metrics["pr_auc_gain_vs_baseline_2024"]
    st.subheader("איך זה עובד")
    st.markdown(f"""
- **מה המודל חוזה:** כמה תאונות עם נפגעים צפויות בשנה בכל קטע של 2 ק"מ, בכל חלון של 3 שעות ובכל סוג יום (Poisson).
- **ממה הוא לומד:**
  - קצב התאונות של הקטע בשנים קודמות;
  - קצב התאונות של הקטעים השכנים ושל הכביש;
  - חלק התאונות בצומת;
  - פרופיל השעות של הקטע;
  - השעה וסוג היום.
- **אין דליפה:** כל הפיצ'רים מחושבים רק משנים קודמות.
- **האלגוריתם:** {best} (scikit-learn). הוא נבחר מתוך שלושה אלגוריתמים לפי התוצאה על 2023, ונבדק על 2024, שנה שהמודל לא ראה.
- **מבחן על 2024:** PR-AUC של {test[best]['pr_auc']:.3f}, לעומת {test[base_name]['pr_auc']:.3f} לכלל הפשוט (ה-baseline). בניחוש אקראי מקבלים כ-0.033.
  - השיפור קטן אבל אמין: רווח הסמך של 95% הוא {gain['ci95'][0]:+.3f} עד {gain['ci95'][1]:+.3f}.
  - 5% מהתאים שהמודל דירג כמסוכנים ביותר הכילו {test[best]['top5pct_share_of_accidents']:.0%} מהתאונות של 2024.
""")
    names = [base_name, "Poisson GLM", "Random forest", best]
    st.dataframe(pd.DataFrame({
        "model": [n.replace(base_name, "Baseline (simple rule)") for n in dict.fromkeys(names)],
        "PR-AUC": [round(test[n]["pr_auc"], 3) for n in dict.fromkeys(names)],
        "ROC-AUC": [round(test[n]["roc_auc"], 3) for n in dict.fromkeys(names)],
        "Brier": [round(test[n]["brier"], 4) for n in dict.fromkeys(names)],
        "top 5% hold": [f"{test[n]['top5pct_share_of_accidents']:.0%}" for n in dict.fromkeys(names)],
        "predicted / actual": [round(test[n]["predicted_over_actual"], 2) for n in dict.fromkeys(names)],
    }), hide_index=True, width="stretch")
    st.subheader("מגבלות")
    st.markdown("""
- **אין נפח תנועה:** המודל חוזה תאונות מדווחות, לא סיכון אישי לנהג.
- **רק דרכים בין-עירוניות.** אין מזג אוויר, אין עבודות בכביש, ואין אירועים בזמן אמת.
- **שנים חריגות:** 2020 הייתה שנת סגרים, ו-2023–2024 היו שנות מלחמה. מספר התאונות ירד בשנים האחרונות, והמודל עדיין חזה ל-2024 כ-11% יותר תאונות מאשר היו בפועל.
- **דיוק מוגבל:** תאונה היא אירוע מקרי במידה רבה, ולכן גם מודל מושלם לא היה מגיע הרבה מעל PR-AUC של כ-0.29.
""")
    st.caption(f"מקור: הלשכה המרכזית לסטטיסטיקה, \"תאונות דרכים עם נפגעים – PUF\", {years[0]}–{years[-1]}, "
               f"data.gov.il. המודל אומן ב-{metrics['trained_on']}. פרויקט אקדמי, קורס Vibe Coding with Claude, "
               "אוניברסיטת אריאל.")
