"""RoadRisk IL: Streamlit app.  Run from RoadRisk(New)/:  streamlit run app.py

All numbers come from the saved M3 model (models/roadrisk_model.joblib) through
src.roadrisk_model.predict_cells; no raw data is needed.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.roadrisk_model import predict_cells
from src.roadrisk_severity import BASELINE as SEV_BASELINE
from src.roadrisk_severity import predict_severity, shift_to_level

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


@st.cache_resource
def load_severity_bundle():
    return joblib.load(ROOT / "models" / "roadrisk_severity.joblib")


@st.cache_data
def load_cells():
    cells = predict_cells(load_bundle())
    hist = load_bundle()["history"]["seg"]
    cells["past_accidents"] = cells["segment"].map(hist["n"]).astype(int)
    cells["junction_share"] = cells["segment"].map(hist["junction_share"])
    # P(fatal or severe | an accident): the model's ranking, at the level of the last known year
    sev = load_severity_bundle()
    cells["p_severe"] = shift_to_level(predict_severity(sev, cells), cells["expected_per_year"],
                                       sev["history"]["prev_year_share"])
    cells["expected_severe"] = cells["expected_per_year"] * cells["p_severe"]
    return cells


@st.cache_data
def load_metrics(name: str = "roadrisk_metrics.json"):
    return json.loads((ROOT / "models" / name).read_text(encoding="utf-8"))


def every(per_year: float) -> str:
    if per_year <= 0:
        return "כמעט אין תאונות צפויות"
    if per_year >= 1:
        return f"כ-{per_year:.1f} תאונות בשנה"
    return f"תאונה אחת בערך כל {1 / per_year:.1f} שנים"


cells = load_cells()
metrics = load_metrics()
sev_metrics = load_metrics("roadrisk_severity_metrics.json")
bundle = load_bundle()
years = bundle["history_years"]
seg_year = cells.groupby(["segment", "road", "segment_start_km"], as_index=False).agg(
    expected=("expected_per_year", "sum"), severe=("expected_severe", "sum"),
    past=("past_accidents", "first"), junction=("junction_share", "first"))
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
    window_sev = float(np.average(same_cell["p_severe"], weights=same_cell["expected_per_year"]))
    seg_sev = seg_year.loc[seg_year["segment"] == row["segment"], "severe"].iloc[0]
    st.markdown(f"**אם קורית כאן תאונה בחלון הזה, הסיכוי שהיא קשה או קטלנית: {row['p_severe']:.0%}** "
                f"(בכל הארץ באותן שעות: {window_sev:.0%}). "
                f"תאונות קשות או קטלניות צפויות בקטע בכל השבוע: {every(seg_sev)}.")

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
    t0, t1, t2 = st.columns([1.2, 1, 1])
    trank = t0.radio("דירוג לפי", ["כל התאונות", "תאונות קשות או קטלניות"], key="trank", horizontal=True)
    tday = t1.radio("סוג יום", ["כל השבוע"] + list(DAYS), key="tday", horizontal=True,
                    format_func=lambda d: d if isinstance(d, str) else DAYS[d])
    tblock = t2.selectbox("שעות", ["כל היום"] + list(BLOCKS), key="tblock",
                          format_func=lambda b: b if isinstance(b, str) else BLOCKS[b])
    sel = cells
    if tday != "כל השבוע":
        sel = sel[sel["day_type"] == tday]
    if tblock != "כל היום":
        sel = sel[sel["block"] == tblock]
    rank_col = "expected" if trank == "כל התאונות" else "severe"
    top = (sel.groupby(["road", "segment_start_km"], as_index=False)
              .agg(expected=("expected_per_year", "sum"), severe=("expected_severe", "sum"),
                   past=("past_accidents", "first"), junction=("junction_share", "first"))
              .sort_values(rank_col, ascending=False).head(20))
    share = top[rank_col].sum() / sel["expected_per_year" if rank_col == "expected" else "expected_severe"].sum()
    what = "מהתאונות הצפויות" if rank_col == "expected" else "מהתאונות הקשות והקטלניות הצפויות"
    st.markdown(f"**20 הקטעים האלה (פחות מ-1% מ-{len(seg_year):,} הקטעים) מרכזים כ-{share:.0%} "
                f"{what} בחלון שנבחר.**")
    table = pd.DataFrame({
        "כביש": top["road"], "ק\"מ": [f"{k}–{k + 2}" for k in top["segment_start_km"]],
        "תאונות צפויות בשנה": top["expected"].round(2),
        "מהן קשות או קטלניות": top["severe"].round(2),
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

    ceiling = metrics.get("pr_auc_ceiling_2024")
    if ceiling:
        st.subheader("כמה גבוה אפשר בכלל להגיע?")
        st.markdown("""
תאונה היא אירוע מקרי במידה רבה. גם בתא מסוכן, ברוב השנים לא קורית תאונה.
לכן גם מודל מושלם לא יגיע ל-PR-AUC קרוב ל-1. סימולציה על 2024 מראה איפה נמצאת התקרה:
""")
        st.dataframe(pd.DataFrame({
            "תרחיש": ["ניחוש אקראי",
                      "המודל שלנו (בפועל)",
                      "מודל מושלם, אם הסיכון האמיתי הוא מה שהמודל רואה",
                      "מודל מושלם, אם הסיכון האמיתי משתנה יותר (סטיית תקן 0.5)",
                      "מודל מושלם, אם הסיכון האמיתי משתנה הרבה יותר (סטיית תקן 1.0)",
                      "\"מודל רמאי\" שמשתמש בתאונות של 2024 עצמה"],
            "PR-AUC": [round(v, 3) for v in (
                ceiling["random_guess"], test[best]["pr_auc"],
                ceiling["if_model_rates_were_true"], ceiling["if_true_risk_varies_more_sd_0.5"],
                ceiling["if_true_risk_varies_more_sd_1.0"],
                ceiling["cheating_oracle_cell_rate_incl_test_year"])],
        }), hide_index=True, width="stretch")
        st.caption("המסקנה: המודל קרוב לתקרה שההיסטוריה מאפשרת. כדי לעלות משמעותית צריך מידע בזמן אמת "
                   "(חיישני תנועה, מהירויות), שאין בדאטה הציבורי.")

    st.subheader("מודל שני: האם התאונה תהיה קשה?")
    sbest = sev_metrics["chosen_on_validation_2023"]
    stest = sev_metrics["test_2024"]
    sgain = sev_metrics["pr_auc_gain_vs_baseline_2024"]
    by_year = sev_metrics["severe_share_by_year"]
    st.markdown(f"""
- **מה הוא חוזה:** בהינתן שקרתה תאונה בקטע, בשעות ובסוג היום שנבחרו, מה הסיכוי שהיא קטלנית או קשה (סיווג).
  כפול מספר התאונות הצפוי, זה נותן את מספר התאונות הקשות הצפוי.
- **ממה הוא לומד:** רק ממה שידוע לפני תאונה: חלק התאונות הקשות בקטע, בשכנים ובכביש בשנים קודמות,
  חלק התאונות בצומת, השעה, סוג היום ורמת השנה הקודמת. לא מסוג התאונה, ממזג האוויר או ממצב הכביש שנרשמו בה.
- **האלגוריתם:** {sbest}. נבחר מתוך שניים לפי 2023, ונבדק על 2024.
- **מבחן על 2024:** PR-AUC של {stest[sbest]['pr_auc']:.3f}, לעומת {stest[SEV_BASELINE]['pr_auc']:.3f} ל-baseline
  (חלק התאונות הקשות בקטע בעבר). בניחוש מקבלים {stest[sbest]['actual_share']:.3f}, שזה חלק התאונות הקשות.
  רווח הסמך של 95% לשיפור: {sgain['ci95'][0]:+.3f} עד {sgain['ci95'][1]:+.3f}.
- **הסיגנל חלש:** ROC-AUC של {stest[sbest]['roc_auc']:.2f}. המודל מבחין בין קטעים, אבל לא יודע לחזות תאונה בודדת.
- **רמה:** חלק התאונות הקשות עלה כל שנה, מ-{by_year['2020']:.0%} ב-2020 ל-{by_year['2024']:.0%} ב-2024.
  המודל ממשיך את המגמה: על 2024 הוא חזה {stest[sbest]['mean_predicted']:.0%}. לכן באפליקציה הרמה הכללית מכוילת
  ל-{by_year['2024']:.0%}, הרמה של 2024, והמודל קובע רק איזה קטע ושעה גבוהים או נמוכים יותר. ההחלטה הזו התקבלה אחרי
  שראינו את תוצאת המבחן.
""")
    snames = [SEV_BASELINE, "Logistic regression", "Gradient boosting"]
    st.dataframe(pd.DataFrame({
        "model": [n.replace(SEV_BASELINE, "Baseline (segment's past share)") for n in snames],
        "PR-AUC": [round(stest[n]["pr_auc"], 3) for n in snames],
        "ROC-AUC": [round(stest[n]["roc_auc"], 3) for n in snames],
        "Brier": [round(stest[n]["brier"], 4) for n in snames],
        "mean predicted": [f"{stest[n]['mean_predicted']:.0%}" for n in snames],
        "actual": [f"{stest[n]['actual_share']:.0%}" for n in snames],
    }), hide_index=True, width="stretch")
    st.subheader("מגבלות")
    st.markdown("""
- **אין נפח תנועה:** המודל חוזה תאונות מדווחות, לא סיכון אישי לנהג.
- **רק דרכים בין-עירוניות.** אין מזג אוויר, אין עבודות בכביש, ואין אירועים בזמן אמת.
- **שנים חריגות:** 2020 הייתה שנת סגרים, ו-2023–2024 היו שנות מלחמה. מספר התאונות ירד בשנים האחרונות, והמודל עדיין חזה ל-2024 כ-11% יותר תאונות מאשר היו בפועל.
- **דיוק מוגבל:** תאונה היא אירוע מקרי במידה רבה, ולכן גם מודל מושלם לא היה מגיע הרבה מעל PR-AUC של כ-0.27–0.32 (ראו "כמה גבוה אפשר בכלל להגיע?" למעלה).
""")
    st.caption(f"מקור: הלשכה המרכזית לסטטיסטיקה, \"תאונות דרכים עם נפגעים – PUF\", {years[0]}–{years[-1]}, "
               f"data.gov.il. המודל אומן ב-{metrics['trained_on']}. פרויקט אקדמי, קורס Vibe Coding with Claude, "
               "אוניברסיטת אריאל.")
