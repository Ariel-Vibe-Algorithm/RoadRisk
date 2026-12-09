"""RoadRisk IL: Streamlit app.  Run from RoadRisk(New)/:  streamlit run app.py

All numbers come from the saved model of severe and fatal accidents
(models/roadrisk_severe_model.joblib, built by src.roadrisk_severe_model) through
src.roadrisk_model.predict_cells; no raw data is needed.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.roadrisk_model import predict_cells
from src.roadrisk_severe_model import BASELINE as BASE_NAME
from src.roadrisk_severe_model import BUNDLE_FILE, METRICS_FILE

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
    return joblib.load(ROOT / "models" / BUNDLE_FILE)


@st.cache_data
def load_cells():
    cells = predict_cells(load_bundle())
    hist = load_bundle()["history"]["seg"]
    cells["past_accidents"] = cells["segment"].map(hist["n"]).astype(int)
    cells["junction_share"] = cells["segment"].map(hist["junction_share"])
    return cells


@st.cache_data
def load_metrics():
    return json.loads((ROOT / "models" / METRICS_FILE).read_text(encoding="utf-8"))


def every(per_year: float) -> str:
    if per_year <= 0:
        return "כמעט אין תאונות קשות צפויות"
    if per_year >= 1:
        return f"כ-{per_year:.1f} תאונות קשות או קטלניות בשנה"
    gap = 1 / per_year
    return f"תאונה קשה או קטלנית אחת בערך כל {gap:.1f} שנים" if gap < 10 else \
        f"תאונה קשה או קטלנית אחת בערך כל {gap:.0f} שנים"


cells = load_cells()
metrics = load_metrics()
bundle = load_bundle()
years = bundle["history_years"]
seg_year = cells.groupby(["segment", "road", "segment_start_km"], as_index=False).agg(
    expected=("expected_per_year", "sum"),
    past=("past_accidents", "first"), junction=("junction_share", "first"))
road_rank = seg_year.groupby("road")["expected"].sum().sort_values(ascending=False)

st.title("RoadRisk IL: איפה ומתי קורות תאונות דרכים קשות")
st.caption(f"כמה תאונות דרכים קשות או קטלניות צפויות בשנה בכל קטע של 2 ק\"מ בכבישים הבין-עירוניים, "
           f"לפי מודל שאומן על התאונות של {years[0]}–{years[-1]}. זו תחזית סטטיסטית, לא מצב כביש בזמן אמת.")

tab_seg, tab_top, tab_about = st.tabs(["בדיקת קטע", "הקטעים עם הכי הרבה תאונות קשות", "על המודל"])

# --------------------------------------------------------------------- segment check
with tab_seg:
    c1, c2, c3, c4 = st.columns([1.2, 1.2, 1, 1.4])
    road = c1.selectbox("כביש", road_rank.index.tolist(), key="road",
                        format_func=lambda r: f"כביש {r} · {road_rank[r]:.1f} תאונות קשות צפויות בשנה")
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
    m1.metric(f"צפוי ב{DAYS[day]} {BLOCKS[block]}", f"{row['expected_per_year']:.3f}",
              help="תאונות קשות או קטלניות בשנה, בחלון הזה בלבד")
    m2.metric("סיכוי לתאונה קשה אחת לפחות בשנה", f"{row['p_any']:.1%}", help="בחלון הזה, במהלך שנה")
    m3.metric("לעומת קטע ממוצע באותן שעות", f"פי {ratio:.1f}")
    m4.metric(f"תאונות קשות בקטע {years[0]}–{years[-1]}", f"{int(row['past_accidents'])}",
              help=f"בכל השעות. הקטע עובר {pct:.0%} מהקטעים בארץ בתחזית השנתית")
    st.markdown(f"**בקטע הזה, ב{DAYS[day]} {BLOCKS[block]}: {every(row['expected_per_year'])}.** "
                f"בכל השבוע: {every(seg_total)}. "
                f"(ה-baseline הפשוט היה אומר {row['baseline_per_year']:.3f} בחלון הזה.)")

    g1, g2 = st.columns(2)
    day_cells = seg_cells[seg_cells["day_type"] == day].sort_values("block")
    fig = go.Figure(go.Bar(x=[BLOCKS[b] for b in day_cells["block"]], y=day_cells["expected_per_year"],
                           marker_color=[RED if b == block else GREY for b in day_cells["block"]]))
    fig.update_layout(title=f"תאונות קשות צפויות בשנה לפי שעות, {DAYS[day]}", height=340,
                      margin=dict(l=10, r=10, t=50, b=10), yaxis_title="תאונות בשנה")
    g1.plotly_chart(fig, width="stretch")

    fig2 = go.Figure(go.Bar(x=segs["segment_start_km"], y=segs["expected"],
                            marker_color=[YELLOW if k == km else RED for k in segs["segment_start_km"]],
                            hovertemplate="ק\"מ %{x}: %{y:.3f} בשנה<extra></extra>"))
    fig2.update_layout(title=f"כביש {road}: תאונות קשות צפויות בשנה לכל קטע של 2 ק\"מ", height=340,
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
              .agg(expected=("expected_per_year", "sum"),
                   past=("past_accidents", "first"), junction=("junction_share", "first"))
              .sort_values("expected", ascending=False).head(20))
    share = top["expected"].sum() / sel["expected_per_year"].sum()
    st.markdown(f"**20 הקטעים האלה (פחות מ-1% מ-{len(seg_year):,} הקטעים) מרכזים כ-{share:.0%} "
                f"מהתאונות הקשות והקטלניות הצפויות בחלון שנבחר.**")
    table = pd.DataFrame({
        "כביש": top["road"], "ק\"מ": [f"{k}–{k + 2}" for k in top["segment_start_km"]],
        "תאונות קשות צפויות בשנה": top["expected"].round(3),
        f"תאונות קשות {years[0]}–{years[-1]}": top["past"],
        "חלק בצומת": (top["junction"] * 100).round(0).astype("Int64").astype(str) + "%",
    })
    st.dataframe(table, hide_index=True, width="stretch")

# ----------------------------------------------------------------------------- about
with tab_about:
    best = metrics["chosen_algorithm"]
    test = metrics["test"]
    ty, vy = metrics["test_year"], metrics["chosen_on_validation"]
    gain = metrics["pr_auc_gain_vs_baseline"]
    ceiling = metrics["pr_auc_ceiling"]
    per_year = metrics["accidents_per_year"]
    st.subheader("איך זה עובד")
    st.markdown(f"""
- **מה המודל חוזה:** כמה תאונות **קשות או קטלניות** צפויות בשנה בכל קטע של 2 ק"מ, בכל חלון של 3 שעות ובכל סוג יום (Poisson).
- **למה בלי תאונות קלות:** האפליקציה עוסקת בתאונות הקשות. בנוסף, תאונות קלות נרשמות פחות משנה לשנה:
  בכבישים הבין-עירוניים הן ירדו ב-38% בין 2021 ל-2024, בזמן שהקשות והקטלניות עלו. ספירה שכוללת אותן משתנה מסיבות של רישום, לא של בטיחות.
- **ממה הוא לומד:**
  - קצב התאונות הקשות של הקטע בשנים קודמות;
  - קצב התאונות של הקטעים השכנים ושל הכביש;
  - חלק התאונות בצומת;
  - פרופיל השעות של הקטע;
  - השעה וסוג היום.
- **אין דליפה:** כל הפיצ'רים מחושבים רק משנים קודמות.
- **האלגוריתם:** {best} (scikit-learn). הוא נבחר מתוך שלושה אלגוריתמים לפי התוצאה על {vy}, ונבדק על {ty}, שנה שהמודל לא ראה.
- **מבחן על {ty}:** PR-AUC של {test[best]['pr_auc']:.3f}, לעומת {test[BASE_NAME]['pr_auc']:.3f} לכלל הפשוט (ה-baseline). בניחוש אקראי מקבלים כ-{ceiling['random_guess']:.3f}.
  - השיפור קטן: רווח הסמך של 95% הוא {gain['ci95'][0]:+.3f} עד {gain['ci95'][1]:+.3f}.
  - 5% מהתאים שהמודל דירג כמסוכנים ביותר הכילו {test[best]['top5pct_share_of_accidents']:.0%} מהתאונות הקשות של {ty}.
""")
    names = [BASE_NAME, "Poisson GLM", "Random forest", best]
    st.dataframe(pd.DataFrame({
        "model": [n.replace(BASE_NAME, "Baseline (simple rule)") for n in dict.fromkeys(names)],
        "PR-AUC": [round(test[n]["pr_auc"], 3) for n in dict.fromkeys(names)],
        "ROC-AUC": [round(test[n]["roc_auc"], 3) for n in dict.fromkeys(names)],
        "Poisson deviance": [round(test[n]["poisson_deviance"], 4) for n in dict.fromkeys(names)],
        "top 5% hold": [f"{test[n]['top5pct_share_of_accidents']:.0%}" for n in dict.fromkeys(names)],
        "predicted / actual": [round(test[n]["predicted_over_actual"], 2) for n in dict.fromkeys(names)],
    }), hide_index=True, width="stretch")

    st.subheader("כמה גבוה אפשר בכלל להגיע?")
    st.markdown(f"""
תאונה קשה היא אירוע נדיר ומקרי במידה רבה. גם בתא מסוכן, ברוב השנים לא קורית תאונה קשה.
לכן גם מודל מושלם לא יגיע ל-PR-AUC קרוב ל-1. סימולציה על {ty} מראה איפה נמצאת התקרה:
""")
    st.dataframe(pd.DataFrame({
        "תרחיש": ["ניחוש אקראי",
                  "המודל שלנו (בפועל)",
                  "מודל מושלם, אם הסיכון האמיתי הוא מה שהמודל רואה",
                  "מודל מושלם, אם הסיכון האמיתי משתנה יותר (סטיית תקן 0.5)",
                  "מודל מושלם, אם הסיכון האמיתי משתנה הרבה יותר (סטיית תקן 1.0)",
                  f"\"מודל רמאי\" שמשתמש בתאונות של {ty} עצמה"],
        "PR-AUC": [round(v, 3) for v in (
            ceiling["random_guess"], test[best]["pr_auc"],
            ceiling["if_model_rates_were_true"], ceiling["if_true_risk_varies_more_sd_0.5"],
            ceiling["if_true_risk_varies_more_sd_1.0"],
            ceiling["cheating_oracle_cell_rate_incl_test_year"])],
    }), hide_index=True, width="stretch")
    st.caption("המסקנה: המודל קרוב לתקרה שההיסטוריה מאפשרת. כדי לעלות משמעותית צריך מידע בזמן אמת "
               "(חיישני תנועה, מהירויות), שאין בדאטה הציבורי.")

    st.subheader("מגבלות")
    st.markdown(f"""
- **אין נפח תנועה:** המודל חוזה תאונות מדווחות, לא סיכון אישי לנהג.
- **רק דרכים בין-עירוניות.** אין מזג אוויר, אין עבודות בכביש, ואין אירועים בזמן אמת.
- **מגמה:** התאונות הקשות והקטלניות עלו מ-{per_year[str(years[0])]:,} ב-{years[0]} ל-{per_year[str(years[-1])]:,} ב-{years[-1]}.
  המודל חזה ל-{ty} {test[best]['predicted_over_actual']:.0%} מהתאונות שהיו בפועל, וה-baseline {test[BASE_NAME]['predicted_over_actual']:.0%}.
- **שנים חריגות:** 2020 הייתה שנת סגרים, ו-2023–2024 היו שנות מלחמה.
- **מיקום:** התאונות שובצו בקטעים לפי תאונת הלמ"ס הקרובה באותו כביש. בבדיקה על 2021–2024, 93% מהתאונות שובצו באותו קטע כמו בלמ"ס.
""")
    st.caption(f"מקור: ANYWAY safety-data (הרוגים ופצועים קשה), {years[0]}–{years[-1]}, ומיקום הקטעים מקובץ "
               f"\"תאונות דרכים עם נפגעים – PUF\" של הלמ\"ס, data.gov.il. המודל אומן ב-{metrics['trained_on']}. "
               "פרויקט אקדמי, קורס Vibe Coding with Claude, אוניברסיטת אריאל.")
