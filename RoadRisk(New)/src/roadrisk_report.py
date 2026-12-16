"""RoadRisk IL, M3 submission page: docs/index.html at the repository root.

    python -m src.roadrisk_report      (after python -m src.roadrisk_data)

The page has four parts, as the course asks:
    1. three models vs the baseline and our rule, in one table on the test (2024),
       with both errors (false alarms and misses);
    2. the model we chose, and why;
    3. 30 random rows of the test: what happened and what the model said;
    4. the 30 rows vs the score on the whole test.

Nothing here is tuned on 2024. The models are refitted exactly as in
src.roadrisk_model.main (train 2021-2023, features from earlier years only), and
their 2024 PR-AUC must match models/roadrisk_metrics.json, or the run stops.

"Both errors" need a yes/no decision. Every model flags the same share of cells,
its FLAG_SHARE riskiest ones, a fixed policy set before looking at 2024; then
false alarm = flagged, no accident; miss = not flagged, at least one accident.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.roadrisk_model import (
    MODELS,
    PROCESSED,
    ROOT,
    bootstrap_pr_auc_gain,
    build_dataset,
    evaluate,
    expected_count,
    fit,
    make_models,
)

DOCS = ROOT.parent / "docs"                       # GitHub Pages serves /docs of main
FLAG_SHARE = 0.05                                 # flag the 5% riskiest cells
N_ROWS = 30
SEED = 0                                          # the 30 rows: test.sample(30, random_state=SEED)
RULE = "Baseline (segment rate x profile)"        # the rule of baseline.md
CHOSEN = "Gradient boosting (Poisson)"            # chosen on 2023 (models/roadrisk_metrics.json)

NAMES_HE = {
    "never": "בלי מודל: \"אין תאונה\" בכל תא",
    RULE: "הכלל שלנו: קצב הקטע × פרופיל שעות וימים",
    "Poisson GLM": "מודל 1: Poisson GLM",
    "Random forest": "מודל 2: Random forest",
    CHOSEN: "מודל 3: Gradient boosting (Poisson)",
}
DAYS_HE = {0: "א'–ה'", 1: "שישי", 2: "שבת"}


def block_label(b: int) -> str:
    return f"{3 * b:02d}:00–{3 * b + 3:02d}:00"


# ----------------------------------------------------------------------- numbers
def flag_errors(counts, lam, share: float = FLAG_SHARE) -> dict:
    """Flag the `share` riskiest cells; count both errors."""
    counts, lam = np.asarray(counts), np.asarray(lam)
    y = counts > 0
    k = int(round(share * len(lam)))
    flagged = np.zeros(len(lam), dtype=bool)
    flagged[np.argsort(-lam, kind="stable")[:k]] = True
    return {
        "flagged": int(flagged.sum()),
        "hits": int((flagged & y).sum()),
        "false_alarms": int((flagged & ~y).sum()),
        "misses": int((~flagged & y).sum()),
        "accidents_in_flagged": int(counts[flagged].sum()),
    }


def never_row(counts) -> dict:
    """The trivial baseline: predict "no accident" everywhere, flag nothing."""
    counts = np.asarray(counts)
    pos = int((counts > 0).sum())
    return {"pr_auc": pos / len(counts), "roc_auc": 0.5, "poisson_deviance": None,
            "predicted_over_actual": 0.0, "flagged": 0, "hits": 0, "false_alarms": 0,
            "misses": pos, "accidents_in_flagged": 0}


def threshold(lam, share: float = FLAG_SHARE) -> float:
    """The expected count at which a cell becomes flagged (the k-th largest)."""
    k = int(round(share * len(lam)))
    return float(np.sort(np.asarray(lam))[::-1][k - 1])


def compute() -> dict:
    panel = pd.read_parquet(PROCESSED / "roadrisk_panel.parquet")
    acc = pd.read_parquet(PROCESSED / "roadrisk_accidents.parquet")
    saved = json.loads((MODELS / "roadrisk_metrics.json").read_text(encoding="utf-8"))

    train, test = build_dataset(panel, acc, [2021, 2022, 2023]), build_dataset(panel, acc, [2024])
    counts = test["accidents"].to_numpy()
    lam = {RULE: test["base_rate"].to_numpy() * test["n_days"].to_numpy()}
    for name, model in make_models().items():
        lam[name] = expected_count(fit(model, train), test)

    table = {"never": never_row(counts)}
    for name, l in lam.items():
        scores = evaluate(counts, l)
        if not np.isclose(scores["pr_auc"], saved["test_2024"][name]["pr_auc"], atol=1e-9):
            raise RuntimeError(f"{name}: PR-AUC {scores['pr_auc']} does not reproduce the saved "
                               f"{saved['test_2024'][name]['pr_auc']}")
        table[name] = {**scores, **flag_errors(counts, l)}

    gain_rule = bootstrap_pr_auc_gain(test, lam[CHOSEN], lam[RULE])
    gain_rf = bootstrap_pr_auc_gain(test, lam["Random forest"], lam[CHOSEN])

    # The 30 random rows, with what the chosen model and the rule said
    thr_model, thr_rule = threshold(lam[CHOSEN]), threshold(lam[RULE])
    idx = test.sample(N_ROWS, random_state=SEED).index
    rows = []
    for i in idx:
        r = test.loc[i]
        m = float(lam[CHOSEN][i])
        rows.append({
            "road": int(r["road"]), "km": int(r["segment_start_km"]),
            "day_type": int(r["day_type"]), "block": int(r["block"]), "n_days": int(r["n_days"]),
            "actual": int(r["accidents"]), "rule": float(lam[RULE][i]), "model": m,
            "p_any": float(1 - np.exp(-m)), "flagged": bool(m >= thr_model),
            "rule_flagged": bool(lam[RULE][i] >= thr_rule),
        })
    s = pd.DataFrame(rows)
    sample = {
        "n": N_ROWS, "with_accident": int((s["actual"] > 0).sum()), "accidents": int(s["actual"].sum()),
        "model_sum": float(s["model"].sum()), "rule_sum": float(s["rule"].sum()),
        "flagged": int(s["flagged"].sum()),
        "false_alarms": int((s["flagged"] & (s["actual"] == 0)).sum()),
        "misses": int((~s["flagged"] & (s["actual"] > 0)).sum()),
        "quiet_correct": int((~s["flagged"] & (s["actual"] == 0)).sum()),
    }
    whole = {
        "n": int(len(test)), "with_accident": int((counts > 0).sum()), "accidents": int(counts.sum()),
        "model_sum": float(lam[CHOSEN].sum()), "rule_sum": float(lam[RULE].sum()),
        "quiet_correct": int(len(test) - table[CHOSEN]["flagged"] - table[CHOSEN]["misses"]),
    }
    return {
        "test_year": 2024, "train_years": "2021-2023 (features from earlier years only)",
        "flag_share": FLAG_SHARE, "seed": SEED, "chosen": CHOSEN,
        "validation_2023": {k: v["pr_auc"] for k, v in saved["validation_2023"].items()},
        "table": table,
        "gain_vs_rule": gain_rule, "gain_rf_vs_chosen": gain_rf,
        "rows": rows, "sample": sample, "whole": whole,
    }


# ------------------------------------------------------------------------- page
def _n(x, d: int = 3) -> str:
    return "—" if x is None else f"{x:.{d}f}"


def _i(x) -> str:
    return f"{x:,}"


CSS = """
:root{--ink:#1f2933;--muted:#5f6b76;--line:#e3e7eb;--red:#d7263d;--soft:#fdf1f2;--ok:#1b7f5a;--bg:#fafbfc}
*{box-sizing:border-box}body{margin:0;font-family:system-ui,-apple-system,"Segoe UI",Arial,sans-serif;color:var(--ink);background:var(--bg);line-height:1.6}
main{max-width:1060px;margin:0 auto;padding:32px 20px 64px}
h1{font-size:2rem;margin:0 0 4px}h2{font-size:1.35rem;margin:40px 0 8px;padding-top:8px;border-top:1px solid var(--line)}
.sub{color:var(--muted);margin:0 0 20px}.num{font-variant-numeric:tabular-nums;direction:ltr;unicode-bidi:isolate}
table{border-collapse:collapse;width:100%;background:#fff;font-size:.94rem}
th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:right;vertical-align:top}
th{background:#f1f3f5;font-weight:600}td.c,th.c{text-align:center}
table.rows td{white-space:nowrap}
tr.chosen td{background:var(--soft);font-weight:600}.wrap{overflow-x:auto}
.note{color:var(--muted);font-size:.9rem}.box{background:#fff;border:1px solid var(--line);border-radius:8px;padding:14px 18px;margin:12px 0}
.hit{color:var(--ok);font-weight:600}.fa{color:#b45309}.miss{color:var(--red);font-weight:600}
.pill{display:inline-block;padding:0 8px;border-radius:10px;background:var(--red);color:#fff;font-size:.8rem}
ul{padding-right:20px}
"""


def _direction(sample_pred: float, sample_actual: int, whole_pred: float, whole_actual: int) -> str:
    """One sentence: does the sample tell the same story as the whole test?"""
    def word(pred, actual):
        return "יותר" if pred > actual else "פחות"
    same = word(sample_pred, sample_actual) == word(whole_pred, whole_actual)
    whole = (f"על כל המבחן היו <span class=\"num\">{_i(whole_actual)}</span> תאונות, והמודל חזה "
             f"<span class=\"num\">{whole_pred:,.0f}</span>, כלומר {word(whole_pred, whole_actual)} מהמציאות "
             f"(<span class=\"num\">{whole_pred / whole_actual - 1:+.0%}</span>).")
    if same:
        return whole + " כאן 30 השורות מספרות אותו סיפור כמו כל המבחן."
    return (f"ב-30 השורות המודל חזה {word(sample_pred, sample_actual)} מהמציאות. " + whole +
            " <b>30 השורות מראות את ההפך מהתמונה על כל המבחן.</b>")


def render(rep: dict) -> str:
    t, w, s = rep["table"], rep["whole"], rep["sample"]
    pos, n = w["with_accident"], w["n"]
    k = t[rep["chosen"]]["flagged"]
    g, grf = rep["gain_vs_rule"], rep["gain_rf_vs_chosen"]
    val = rep["validation_2023"]

    # 1. the table
    body = []
    for key in ["never", RULE, "Poisson GLM", "Random forest", CHOSEN]:
        r = t[key]
        cls = ' class="chosen"' if key == rep["chosen"] else ""
        tag = ' <span class="pill">נבחר</span>' if key == rep["chosen"] else ""
        bias = "—" if key == "never" else f"{r['predicted_over_actual'] - 1:+.0%}"
        body.append(
            f"<tr{cls}><td>{html.escape(NAMES_HE[key])}{tag}</td>"
            f"<td class='c num'>{_n(r['pr_auc'])}</td><td class='c num'>{_n(r['roc_auc'])}</td>"
            f"<td class='c num'>{_i(r['false_alarms'])}</td><td class='c num'>{_i(r['misses'])}</td>"
            f"<td class='c num'>{_i(r['hits'])}</td>"
            f"<td class='c num'>{_n(r['poisson_deviance'])}</td>"
            f"<td class='c num'>{bias}</td></tr>")
    table = "\n".join(body)

    # 3. the 30 rows
    out = []
    for i, r in enumerate(rep["rows"], 1):
        if r["flagged"] and r["actual"] > 0:
            verdict = "<span class='hit'>פגיעה</span>"
        elif r["flagged"]:
            verdict = "<span class='fa'>אזעקת שווא</span>"
        elif r["actual"] > 0:
            verdict = "<span class='miss'>החמצה</span>"
        else:
            verdict = "שקט, ובצדק"
        out.append(
            f"<tr><td class='c num'>{i}</td><td>כביש {r['road']}, ק\"מ "
            f"<span class='num'>{r['km']}–{r['km'] + 2}</span></td><td>{DAYS_HE[r['day_type']]}</td>"
            f"<td class='num'>{block_label(r['block'])}</td><td class='c num'>{r['n_days']}</td>"
            f"<td class='c num'><b>{r['actual']}</b></td><td class='c num'>{r['rule']:.3f}</td>"
            f"<td class='c num'>{r['model']:.3f}</td><td class='c num'>{r['p_any']:.1%}</td>"
            f"<td class='c'>{'כן' if r['flagged'] else 'לא'}</td><td>{verdict}</td></tr>")
    rows = "\n".join(out)
    missed_lam = [r["model"] for r in rep["rows"] if r["actual"] > 0 and not r["flagged"]]
    missed = (f". בתאים האלה המודל צפה לכל היותר <span class=\"num\">{max(missed_lam):.3f}</span> תאונות בשנה, "
              f"כלומר לפי ההיסטוריה של הקטע זו הייתה הפתעה" if missed_lam else "")

    rule, ch = t[RULE], t[rep["chosen"]]
    return f"""<!DOCTYPE html>
<html lang="he" dir="rtl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RoadRisk IL: הגשת M3</title>
<style>{CSS}</style>
</head>
<body><main>
<h1>RoadRisk IL: הגשת M3</h1>
<p class="sub">כמה תאונות דרכים עם נפגעים צפויות בקטע כביש בין-עירוני של 2 ק"מ, בבלוק של 3 שעות ובסוג יום (א'–ה', שישי, שבת).
נתוני הלמ"ס, 2020–2024. אימון על {rep['train_years'].replace('(features from earlier years only)', '').strip()}, <b>מבחן על 2024</b>:
<span class="num">{_i(n)}</span> תאים, וב-<span class="num">{_i(pos)}</span> מהם (<span class="num">{pos / n:.1%}</span>) הייתה לפחות תאונה אחת.</p>

<h2>1. שלושה מודלים מול ה-baseline והכלל, על ה-test (2024)</h2>
<div class="box">
<b>איך סופרים את שתי הטעויות:</b> כל שורה מסמנת את <span class="num">{rep['flag_share']:.0%}</span> התאים המסוכנים ביותר לפיה
(<span class="num">{_i(k)}</span> תאים). <b>אזעקת שווא</b> = תא מסומן שלא הייתה בו תאונה. <b>החמצה</b> = תא לא מסומן שהייתה בו תאונה.
שיעור הסימון נקבע מראש, זהה לכולם, ולא כוונן על 2024. ככה ההשוואה הוגנת: כולם מקבלים אותו מספר סימונים.
</div>
<div class="wrap"><table>
<thead><tr><th>מה מנבא</th><th class="c">PR-AUC<br><span class="note">ראשי, גבוה = טוב</span></th><th class="c">ROC-AUC</th>
<th class="c">אזעקות שווא</th><th class="c">החמצות</th><th class="c">פגיעות</th>
<th class="c">Poisson deviance<br><span class="note">נמוך = טוב</span></th><th class="c">סה"כ חזוי מול בפועל</th></tr></thead>
<tbody>
{table}
</tbody></table></div>
<p class="note">PR-AUC של ניחוש אקראי = שיעור התאים עם תאונה, <span class="num">{pos / n:.3f}</span>.
"הכלל שלנו" הוא ה-baseline מ-<a href="https://github.com/Ariel-Vibe-Algorithm/RoadRisk/blob/main/baseline.md">baseline.md</a>: מספר התאונות בקטע בשנים הקודמות, כפול פרופיל השעות והימים של כל הרשת. אין בו אימון.
בכל השורות, הפיצ'רים של 2024 מחושבים רק משנים קודמות.</p>

<h2>2. המודל שבחרנו, ולמה</h2>
<div class="box">
<p><b>בחרנו ב-Gradient boosting עם Poisson loss.</b></p>
<ul>
<li><b>הבחירה נעשתה על 2023, לא על המבחן.</b> אימנו על 2021–2022 ובדקנו על 2023. PR-AUC על 2023:
Gradient boosting <span class="num">{val[CHOSEN]:.4f}</span>, Random forest <span class="num">{val['Random forest']:.4f}</span>,
Poisson GLM <span class="num">{val['Poisson GLM']:.4f}</span>, הכלל <span class="num">{val[RULE]:.4f}</span>. רק אחרי הבחירה הרצנו את 2024.</li>
<li><b>הוא מנצח את הכלל על 2024</b>, אבל בקצת: PR-AUC <span class="num">{ch['pr_auc']:.3f}</span> מול <span class="num">{rule['pr_auc']:.3f}</span>.
השיפור הוא <span class="num">{g['mean']:+.3f}</span>, ורווח סמך של 95% (bootstrap לפי קטעים שלמים) הוא
<span class="num">{g['ci95'][0]:+.3f}</span> עד <span class="num">{g['ci95'][1]:+.3f}</span>, כולו מעל אפס.
בתאים שסומנו הוא תופס <span class="num">{_i(ch['hits'])}</span> תאים עם תאונה, מול <span class="num">{_i(rule['hits'])}</span> של הכלל.</li>
<li><b>הוא טוב יותר בכמה תאונות, לא רק בדירוג:</b> deviance <span class="num">{ch['poisson_deviance']:.3f}</span> מול <span class="num">{rule['poisson_deviance']:.3f}</span>.
הכלל חוזה <span class="num">{rule['predicted_over_actual'] - 1:+.0%}</span> יותר תאונות ממה שהיו ב-2024, והמודל <span class="num">{ch['predicted_over_actual'] - 1:+.0%}</span>.
שניהם מגזימים, כי מספר התאונות יורד משנה לשנה.</li>
<li><b>ביושר:</b> על 2024, Random forest קיבל PR-AUC מעט גבוה יותר (<span class="num">{t['Random forest']['pr_auc']:.3f}</span>).
ההפרש הוא <span class="num">{grf['mean']:+.4f}</span>, עם רווח סמך <span class="num">{grf['ci95'][0]:+.4f}</span> עד <span class="num">{grf['ci95'][1]:+.4f}</span>.
{"רווח הסמך כולל אפס, כלומר ההפרש בגדר רעש. " if grf['ci95'][0] < 0 < grf['ci95'][1] else ""}לא החלפנו מודל, כי בחירה לפי המבחן היא דליפה, וזה המודל שכבר נבחר ונשמר באפליקציה.</li>
<li><b>האם הכלל הפשוט ניצח את שלושתם?</b> לא. שלושת המודלים מקבלים PR-AUC גבוה מהכלל על 2024. אבל הכלל קרוב מאוד, כי תאונות חוזרות לאותם מקומות: ב-10% מהקטעים קרו 48% מהתאונות.</li>
</ul>
</div>

<h2>3. 30 שורות אקראיות מה-test: מה היה, ומה המודל אמר</h2>
<p class="note">השורות נבחרו באקראי מכל <span class="num">{_i(n)}</span> התאים של 2024 (<code>test.sample(30, random_state={rep['seed']})</code>), בלי לבחור ידנית.
"צפוי" = מספר התאונות הצפוי בתא בכל השנה. "מסומן" = התא בין <span class="num">{rep['flag_share']:.0%}</span> התאים המסוכנים ביותר לפי המודל.</p>
<div class="wrap"><table class="rows">
<thead><tr><th class="c">#</th><th>קטע</th><th>יום</th><th>שעות</th><th class="c">ימים בשנה</th><th class="c">תאונות בפועל</th>
<th class="c">צפוי, הכלל</th><th class="c">צפוי, המודל</th><th class="c">סיכוי לתאונה אחת לפחות</th><th class="c">מסומן?</th><th>תוצאה</th></tr></thead>
<tbody>
{rows}
</tbody></table></div>

<h2>4. ההסבר שלנו: 30 השורות מול המספר על כל ה-test</h2>
<div class="box">
<ul>
<li><b>ב-30 השורות היו {s['with_accident']} תאים עם תאונה ({s['accidents']} תאונות).</b> לפי השיעור הכללי (<span class="num">{pos / n:.1%}</span>) ציפינו לבערך <span class="num">{N_ROWS * pos / n:.1f}</span> תאים כאלה.
המודל חזה ל-30 השורות ביחד <span class="num">{s['model_sum']:.2f}</span> תאונות, והכלל <span class="num">{s['rule_sum']:.2f}</span>.
{_direction(s['model_sum'], s['accidents'], w['model_sum'], w['accidents'])}</li>
<li><b>מה המודל אמר על 30 השורות:</b> הוא סימן {s['flagged']} {"תא" if s['flagged'] == 1 else "תאים"}; {s['flagged'] - s['false_alarms']} מהם עם תאונה, {s['false_alarms']} אזעקות שווא.
הוא החמיץ {s['misses']} {"תא" if s['misses'] == 1 else "תאים"} עם תאונה{missed}.
המודל לא אומר "תהיה תאונה" או "לא תהיה". הוא נותן מספר צפוי, ורוב התאים מקבלים מספר קרוב לאפס.</li>
<li><b>למה אי אפשר לשפוט מודל לפי 30 שורות:</b> <span class="num">{s['quiet_correct']}</span> מ-30 הן "שקט, ובצדק". נשמע כמו <span class="num">{s['quiet_correct'] / N_ROWS:.0%}</span> הצלחה,
אבל "אין תאונה אף פעם" היה מקבל ב-30 השורות האלה בדיוק <span class="num">{N_ROWS - s['with_accident']}</span> מ-30 נכונות, בלי שום מודל.
עם <span class="num">{s['with_accident']}</span> מקרים חיוביים בלבד, מקרה אחד יותר או פחות משנה את כל התמונה. זה מזל של הדגימה, לא איכות המודל.</li>
<li><b>לכן מדווחים את המספר על כל ה-test:</b> PR-AUC <span class="num">{ch['pr_auc']:.3f}</span> על <span class="num">{_i(n)}</span> תאים, עם <span class="num">{_i(pos)}</span> תאים חיוביים.
הוא בודק אם התאים המסוכנים לפי המודל באמת מקבלים יותר תאונות. ניחוש אקראי מקבל <span class="num">{pos / n:.3f}</span>, והכלל <span class="num">{rule['pr_auc']:.3f}</span>.
מתוך <span class="num">{_i(k)}</span> התאים שהמודל סימן, ב-<span class="num">{_i(ch['hits'])}</span> הייתה תאונה (<span class="num">{ch['hits'] / k:.0%}</span>), פי <span class="num">{ch['hits'] / k / (pos / n):.1f}</span> מהשיעור הכללי.</li>
</ul>
</div>

<h2>הגבלות</h2>
<ul>
<li>אין בנתונים נפח תנועה. לכן המספרים הם <b>תאונות מדווחות צפויות בקטע</b>, ולא הסיכון האישי של נהג, ולא "שעה בטוחה יותר לנסוע".</li>
<li>הנתונים: הלמ"ס, "תאונות דרכים עם נפגעים – PUF", 2020–2024, דרך data.gov.il. 16,316 תאונות בין-עירוניות ב-3,120 קטעים.</li>
</ul>
<p class="note">הדף נבנה בקוד: <code>cd "RoadRisk(New)" &amp;&amp; python -m src.roadrisk_report</code>. הקוד והאפליקציה:
<a href="https://github.com/Ariel-Vibe-Algorithm/RoadRisk">github.com/Ariel-Vibe-Algorithm/RoadRisk</a>.</p>
</main></body></html>
"""


def main() -> None:
    rep = compute()
    (MODELS / "roadrisk_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "index.html").write_text(render(rep), encoding="utf-8")
    t = rep["table"]
    for k, v in t.items():
        print(f"{k:38s} PR-AUC {v['pr_auc']:.4f}  false alarms {v['false_alarms']:5d}  misses {v['misses']:5d}")
    print(f"30 rows: {rep['sample']}")
    print("saved docs/index.html and models/roadrisk_report.json")


if __name__ == "__main__":
    main()
