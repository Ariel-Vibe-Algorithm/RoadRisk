"""RoadRisk IL, M3 submission page: docs/index.html at the repository root.

    python -m src.roadrisk_report
    (after python -m src.roadrisk_data and python -m src.roadrisk_anyway)

The page is about the app's model: severe and fatal accidents (src.roadrisk_severe_model,
decision of 1.12, in the app since 9.12). It has four parts, as the course asks:
    1. three models vs the baseline and our rule, in one table on the test (2024),
       with both errors (false alarms and misses);
    2. the model we chose, and why;
    3. 30 random rows of the test: what happened and what the model said;
    4. the 30 rows vs the score on the whole test.

Nothing here is tuned on 2024. The models are refitted exactly as in
src.roadrisk_severe_model.main (train 2016-2023, features from earlier years only, history
placed through CBS points of earlier years only), and their 2024 PR-AUC must match
models/roadrisk_severe_metrics.json, or the run stops.

"Both errors" need a yes/no decision. Every model flags the same share of cells,
its FLAG_SHARE riskiest ones, a fixed policy set before looking at 2024; then
false alarm = flagged, no accident; miss = not flagged, at least one accident.
"""
from __future__ import annotations

import html
import json

import numpy as np
import pandas as pd

from src import roadrisk_severe_model as sev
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
TOP_SEGMENTS = 0.10                               # "10% of segments hold X% of accidents"
RULE = sev.BASELINE                               # the rule of baseline.md
MODEL_NAMES = ["Poisson GLM", "Random forest", "Gradient boosting (Poisson)"]

NAMES_HE = {
    "never": "בלי מודל: \"אין תאונה\" בכל תא",
    RULE: "הכלל שלנו: קצב הקטע × פרופיל שעות וימים",
    "Poisson GLM": "מודל 1: Poisson GLM",
    "Random forest": "מודל 2: Random forest",
    "Gradient boosting (Poisson)": "מודל 3: Gradient boosting (Poisson)",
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


def top_share(per_segment: pd.Series, share: float = TOP_SEGMENTS) -> float:
    """Share of all accidents that happened on the `share` busiest segments."""
    s = per_segment.sort_values(ascending=False)
    return float(s.iloc[:int(round(share * len(s)))].sum() / s.sum())


def compute() -> dict:
    saved = json.loads((MODELS / sev.METRICS_FILE).read_text(encoding="utf-8"))
    all_injury = json.loads((MODELS / "roadrisk_metrics.json").read_text(encoding="utf-8"))
    chosen, year = saved["chosen_algorithm"], sev.TEST_YEAR

    # Exactly the test of src.roadrisk_severe_model.main
    acc, panel = sev.load_inputs()
    cbs = pd.read_parquet(PROCESSED / "roadrisk_accidents.parquet",
                          columns=["pk_teuna_fikt", "road", "X", "Y", "segment", "year"])
    segments = panel[["segment", "road", "segment_start_km"]].drop_duplicates("segment")
    acc_t, panel_t = sev.evaluation_inputs(acc, cbs, segments, year)
    train_years = list(range(sev.FIRST_YEAR + 1, year))
    train = build_dataset(panel_t, acc_t, train_years)
    test = build_dataset(panel_t, acc_t, [year])

    counts = test["accidents"].to_numpy()
    lam = {RULE: test["base_rate"].to_numpy() * test["n_days"].to_numpy()}
    for name, model in make_models().items():
        lam[name] = expected_count(fit(model, train), test)

    table = {"never": never_row(counts)}
    for name, l in lam.items():
        scores = evaluate(counts, l)
        if not np.isclose(scores["pr_auc"], saved["test"][name]["pr_auc"], atol=1e-9):
            raise RuntimeError(f"{name}: PR-AUC {scores['pr_auc']} does not reproduce the saved "
                               f"{saved['test'][name]['pr_auc']}")
        table[name] = {**scores, **flag_errors(counts, l)}

    gain_rule = bootstrap_pr_auc_gain(test, lam[chosen], lam[RULE])
    best = max(MODEL_NAMES, key=lambda m: table[m]["pr_auc"])
    best_on_test = None
    if best != chosen:
        best_on_test = {"name": best, "gain_vs_chosen": bootstrap_pr_auc_gain(test, lam[best], lam[chosen])}

    hist = panel_t[panel_t["year"] < year]
    concentration = {"share_of_segments": TOP_SEGMENTS,
                     "share_of_accidents": top_share(hist.groupby("segment")["accidents"].sum()),
                     "years": f"{int(hist['year'].min())}-{int(hist['year'].max())}"}

    # The 30 random rows, with what the chosen model and the rule said
    thr_model, thr_rule = threshold(lam[chosen]), threshold(lam[RULE])
    idx = test.sample(N_ROWS, random_state=SEED).index
    rows = []
    for i in idx:
        r = test.loc[i]
        m = float(lam[chosen][i])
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
        "n": int(len(test)), "segments": int(test["segment"].nunique()),
        "with_accident": int((counts > 0).sum()), "accidents": int(counts.sum()),
        "model_sum": float(lam[chosen].sum()), "rule_sum": float(lam[RULE].sum()),
        "quiet_correct": int(len(test) - table[chosen]["flagged"] - table[chosen]["misses"]),
    }
    return {
        "target": "severe or fatal accidents (ANYWAY safety-data on CBS 2-km segments)",
        "test_year": year, "first_year": sev.FIRST_YEAR,
        "train_years": f"{train_years[0]}-{train_years[-1]}",
        "validation_year": saved["chosen_on_validation"],
        "flag_share": FLAG_SHARE, "seed": SEED, "chosen": chosen,
        "validation": {k: v["pr_auc"] for k, v in saved["validation"].items()},
        "accidents_per_year": saved["accidents_per_year"],
        "all_injury_rule": {"pr_auc": all_injury["test_2024"][RULE]["pr_auc"],
                            "random": all_injury["pr_auc_ceiling_2024"]["random_guess"]},
        "table": table, "gain_vs_rule": gain_rule, "best_on_test": best_on_test,
        "concentration": concentration,
        "rows": rows, "sample": sample, "whole": whole,
    }


# ------------------------------------------------------------------------- page
def _n(x, d: int = 3) -> str:
    return "—" if x is None else f"{x:.{d}f}"


def _i(x) -> str:
    return f"{x:,}"


def _num(text) -> str:
    return f'<span class="num">{text}</span>'


def _ci_words(ci) -> str:
    lo, hi = ci
    if lo > 0:
        return "כולו מעל אפס"
    if hi < 0:
        return "כולו מתחת לאפס"
    return "כולל אפס, כלומר ההפרש בגדר רעש"


CSS = """
:root{--ink:#1f2933;--muted:#5f6b76;--line:#e3e7eb;--red:#d7263d;--soft:#fdf1f2;--ok:#1b7f5a;--bg:#fafbfc}
*{box-sizing:border-box}body{margin:0;font-family:system-ui,-apple-system,"Segoe UI",Arial,sans-serif;color:var(--ink);background:var(--bg);line-height:1.6}
main{max-width:1100px;margin:0 auto;padding:32px 20px 64px}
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
    whole = (f"על כל המבחן היו {_num(_i(whole_actual))} תאונות, והמודל חזה "
             f"{_num(format(whole_pred, ',.0f'))}, כלומר {word(whole_pred, whole_actual)} מהמציאות "
             f"({_num(format(whole_pred / whole_actual - 1, '+.0%'))}).")
    if same:
        return whole + " כאן 30 השורות מספרות אותו סיפור כמו כל המבחן."
    return (f"ב-30 השורות המודל חזה {word(sample_pred, sample_actual)} מהמציאות. " + whole +
            " <b>30 השורות מראות את ההפך מהתמונה על כל המבחן.</b>")


def _bias_sentence(rule_bias: float, model_bias: float, per_year: dict, year: int) -> str:
    """Both totals vs reality, with the trend of the yearly counts that explains them."""
    last = [y for y in sorted(per_year, key=int) if int(y) <= year][-4:]
    trend = ", ".join(f"{y}: {_num(_i(per_year[y]))}" for y in last)
    both = (f"הכלל חוזה {_num(format(rule_bias, '+.0%'))} ביחס למספר התאונות שהיו ב-{year}, "
            f"והמודל {_num(format(model_bias, '+.0%'))}.")
    if rule_bias < 0 and model_bias < 0:
        return (both + f" שניהם חוזים פחות מדי, כי מספר התאונות הקשות והקטלניות עולה ({trend}), "
                "וההיסטוריה של כל קטע מגיעה משנים שבהן היו פחות תאונות.")
    if rule_bias > 0 and model_bias > 0:
        return both + f" שניהם חוזים יותר מדי, כי מספר התאונות יורד ({trend})."
    return both + f" מספר התאונות בשנים האחרונות: {trend}."


def _honest(rep: dict) -> str:
    """Was the chosen model also the best on the test? If not, say so, with the interval."""
    t, chosen, best, year = rep["table"], rep["chosen"], rep["best_on_test"], rep["test_year"]
    if best is None:
        return f"{html.escape(chosen)} הוא גם הטוב מבין שלושת המודלים על {year}."
    gb, b_auc, c_auc = best["gain_vs_chosen"], t[best["name"]]["pr_auc"], t[chosen]["pr_auc"]
    return (f"על {year}, {html.escape(best['name'])} קיבל PR-AUC מעט גבוה יותר "
            f"({_num(format(b_auc, '.3f'))} מול {_num(format(c_auc, '.3f'))}). "
            f"ההפרש הוא {_num(format(gb['mean'], '+.4f'))}, עם רווח סמך {_num(format(gb['ci95'][0], '+.4f'))} "
            f"עד {_num(format(gb['ci95'][1], '+.4f'))}, {_ci_words(gb['ci95'])}. "
            "לא החלפנו מודל, כי בחירה לפי המבחן היא דליפה, וזה המודל שכבר נבחר ונשמר באפליקציה.")


def _rule_won(rep: dict) -> str:
    """The course's question: did the simple rule beat all three models?"""
    t, year, conc = rep["table"], rep["test_year"], rep["concentration"]
    n_beat = sum(t[m]["pr_auc"] > t[RULE]["pr_auc"] for m in MODEL_NAMES)
    where = (f"ב-{_num(format(conc['share_of_segments'], '.0%'))} מהקטעים קרו "
             f"{_num(format(conc['share_of_accidents'], '.0%'))} מהתאונות הקשות והקטלניות של "
             f"{_num(conc['years'].replace('-', '–'))}")
    if n_beat == 0:
        return (f"<b>כן.</b> אף מודל לא מקבל PR-AUC גבוה מהכלל על {year}, ולכן לפי ההנחיות מגישים את הכלל. "
                f"תאונות חוזרות לאותם מקומות: {where}.")
    who = "שלושת המודלים" if n_beat == 3 else f"{n_beat} מתוך 3 המודלים"
    return (f"<b>לא.</b> {who} מקבלים PR-AUC גבוה מהכלל על {year}. אבל הכלל קרוב, "
            f"כי תאונות חוזרות לאותם מקומות: {where}.")


def render(rep: dict) -> str:
    t, w, s = rep["table"], rep["whole"], rep["sample"]
    chosen, year = rep["chosen"], rep["test_year"]
    pos, n = w["with_accident"], w["n"]
    rand = pos / n
    k = t[chosen]["flagged"]
    g, ai = rep["gain_vs_rule"], rep["all_injury_rule"]
    rule, ch = t[RULE], t[chosen]
    train0, train1 = rep["train_years"].split("-")
    val_year, val = rep["validation_year"], rep["validation"]

    # 1. the table
    body = []
    for key in ["never", RULE, *MODEL_NAMES]:
        r = t[key]
        cls = ' class="chosen"' if key == chosen else ""
        tag = ' <span class="pill">נבחר</span>' if key == chosen else ""
        bias = "—" if key == "never" else f"{r['predicted_over_actual'] - 1:+.0%}"
        body.append(
            f"<tr{cls}><td>{html.escape(NAMES_HE[key])}{tag}</td>"
            f"<td class='c num'>{_n(r['pr_auc'])}</td><td class='c num'>{r['pr_auc'] / rand:.1f}×</td>"
            f"<td class='c num'>{_n(r['roc_auc'])}</td>"
            f"<td class='c num'>{_i(r['false_alarms'])}</td><td class='c num'>{_i(r['misses'])}</td>"
            f"<td class='c num'>{_i(r['hits'])}</td>"
            f"<td class='c num'>{_n(r['poisson_deviance'])}</td>"
            f"<td class='c num'>{bias}</td></tr>")
    table = "\n".join(body)

    # 2. the choice, every claim computed
    val_list = "; ".join(_num(f"{html.escape(m)}: {val[m]:.4f}")          # isolated: no bidi mix-up
                         for m in sorted(MODEL_NAMES, key=lambda m: -val[m]))
    beats = "הוא מנצח את הכלל" if ch["pr_auc"] > rule["pr_auc"] else "הוא לא מנצח את הכלל"
    dev = ("הוא גם מעריך טוב יותר כמה תאונות יהיו" if ch["poisson_deviance"] < rule["poisson_deviance"]
           else "בכמה תאונות יהיו, הוא לא טוב יותר מהכלל")
    bias = _bias_sentence(rule["predicted_over_actual"] - 1, ch["predicted_over_actual"] - 1,
                          rep["accidents_per_year"], year)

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
    missed = (f". בתאים האלה המודל צפה לכל היותר {_num(format(max(missed_lam), '.3f'))} תאונות בשנה, "
              f"כלומר לפי ההיסטוריה של הקטע זו הייתה הפתעה" if missed_lam else "")
    hits_in_sample = s["flagged"] - s["false_alarms"]
    years = _num(f"{rep['first_year']}–{year}")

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
<p class="sub">כמה <b>תאונות דרכים קשות וקטלניות</b> צפויות בקטע כביש בין-עירוני של 2 ק"מ, בבלוק של 3 שעות ובסוג יום (א'–ה', שישי, שבת).
נתוני ANYWAY (הרוגים ופצועים קשה), {years}. אימון על {_num(f'{train0}–{train1}')}, <b>מבחן על {year}</b>:
{_num(_i(n))} תאים, וב-{_num(_i(pos))} מהם ({_num(f'{rand:.1%}')}) הייתה לפחות תאונה קשה או קטלנית אחת.</p>

<h2>1. שלושה מודלים מול ה-baseline והכלל, על ה-test ({year})</h2>
<div class="box">
<b>איך סופרים את שתי הטעויות:</b> כל שורה מסמנת את {_num(f"{rep['flag_share']:.0%}")} התאים המסוכנים ביותר לפיה
({_num(_i(k))} תאים). <b>אזעקת שווא</b> = תא מסומן שלא הייתה בו תאונה. <b>החמצה</b> = תא לא מסומן שהייתה בו תאונה.
שיעור הסימון נקבע מראש, זהה לכולם, ולא כוונן על {year}. ככה ההשוואה הוגנת: כולם מקבלים אותו מספר סימונים.
</div>
<div class="wrap"><table>
<thead><tr><th>מה מנבא</th><th class="c">PR-AUC<br><span class="note">ראשי, גבוה = טוב</span></th>
<th class="c">פי כמה<br>מניחוש אקראי</th><th class="c">ROC-AUC</th>
<th class="c">אזעקות שווא</th><th class="c">החמצות</th><th class="c">פגיעות</th>
<th class="c">Poisson deviance<br><span class="note">נמוך = טוב</span></th><th class="c">סה"כ חזוי מול בפועל</th></tr></thead>
<tbody>
{table}
</tbody></table></div>
<p class="note">PR-AUC של ניחוש אקראי = שיעור התאים עם תאונה, {_num(f'{rand:.3f}')}. השורה "בלי מודל" מקבלת בדיוק את המספר הזה.
"הכלל שלנו" הוא ה-baseline מ-<a href="https://github.com/Ariel-Vibe-Algorithm/RoadRisk/blob/main/baseline.md">baseline.md</a>: מספר התאונות בקטע בשנים הקודמות, כפול פרופיל השעות והימים של כל הרשת. אין בו אימון.
בכל השורות, הפיצ'רים של {year} מחושבים רק משנים קודמות.</p>
<div class="box">
<b>למה המספרים נמוכים מאלה של baseline.md:</b> ב-baseline.md הכלל נמדד על <b>כל</b> התאונות עם נפגעים: PR-AUC {_num(f"{ai['pr_auc']:.3f}")},
כשניחוש אקראי מקבל {_num(f"{ai['random']:.3f}")}, כלומר פי {_num(f"{ai['pr_auc'] / ai['random']:.1f}")}.
כאן אותו כלל בדיוק, על תאונות קשות וקטלניות: {_num(f"{rule['pr_auc']:.3f}")}, כשניחוש אקראי מקבל {_num(f'{rand:.3f}')}, כלומר פי {_num(f"{rule['pr_auc'] / rand:.1f}")}.
PR-AUC תלוי בכמה האירוע נדיר, ותא עם תאונה קשה נדיר בערך פי {_num(f"{ai['random'] / rand:.1f}")}. לכן משווים את העמודה "פי כמה מניחוש אקראי", ולא את ה-PR-AUC עצמו.
</div>

<h2>2. המודל שבחרנו, ולמה</h2>
<div class="box">
<p><b>בחרנו ב-{html.escape(chosen)}, על תאונות קשות וקטלניות.</b></p>
<ul>
<li><b>למה תאונות קשות וקטלניות ולא כל התאונות:</b> זה מה שחשוב למי שנוסע. בנוסף, תאונות קלות נרשמות פחות כל שנה:
בכבישים הבין-עירוניים התאונות הקלות ירדו ב-38% בין 2021 ל-2024, והקשות והקטלניות עלו ב-19% (בדיקה שלנו על נתוני הלמ"ס; הסיבה עוד לא אומתה מול מקור רשמי).
ספירה שכוללת את הקלות משתנה מסיבות שאינן בטיחות בדרכים.</li>
<li><b>הבחירה נעשתה על {val_year}, לא על המבחן.</b> אימנו על {_num(f'{train0}–{val_year - 1}')} ובדקנו על {val_year}. PR-AUC על {val_year}:
{val_list}; הכלל {_num(format(val[RULE], '.4f'))}. רק אחרי הבחירה הרצנו את {year}.</li>
<li><b>{beats} על {year}</b>: PR-AUC {_num(f"{ch['pr_auc']:.3f}")} מול {_num(f"{rule['pr_auc']:.3f}")}.
ההפרש הוא {_num(format(g['mean'], '+.4f'))}, ורווח סמך של 95% (bootstrap לפי קטעים שלמים) הוא
{_num(format(g['ci95'][0], '+.4f'))} עד {_num(format(g['ci95'][1], '+.4f'))}, {_ci_words(g['ci95'])}.
בתאים שסומנו הוא תופס {_num(_i(ch['hits']))} תאים עם תאונה, מול {_num(_i(rule['hits']))} של הכלל.</li>
<li><b>{dev}:</b> deviance {_num(f"{ch['poisson_deviance']:.3f}")} מול {_num(f"{rule['poisson_deviance']:.3f}")}.
{bias}</li>
<li><b>ביושר:</b> {_honest(rep)}</li>
<li><b>האם הכלל הפשוט ניצח את שלושתם?</b> {_rule_won(rep)}</li>
</ul>
</div>

<h2>3. 30 שורות אקראיות מה-test: מה היה, ומה המודל אמר</h2>
<p class="note">השורות נבחרו באקראי מכל {_num(_i(n))} התאים של {year} (<code>test.sample(30, random_state={rep['seed']})</code>), בלי לבחור ידנית.
"צפוי" = מספר התאונות הקשות והקטלניות הצפוי בתא בכל השנה. "מסומן" = התא בין {_num(f"{rep['flag_share']:.0%}")} התאים המסוכנים ביותר לפי המודל.</p>
<div class="wrap"><table class="rows">
<thead><tr><th class="c">#</th><th>קטע</th><th>יום</th><th>שעות</th><th class="c">ימים בשנה</th><th class="c">תאונות בפועל</th>
<th class="c">צפוי, הכלל</th><th class="c">צפוי, המודל</th><th class="c">סיכוי לתאונה אחת לפחות</th><th class="c">מסומן?</th><th>תוצאה</th></tr></thead>
<tbody>
{rows}
</tbody></table></div>

<h2>4. ההסבר שלנו: 30 השורות מול המספר על כל ה-test</h2>
<div class="box">
<ul>
<li><b>ב-30 השורות היו {s['with_accident']} תאים עם תאונה ({s['accidents']} תאונות).</b> לפי השיעור הכללי ({_num(f'{rand:.1%}')}) ציפינו לבערך {_num(f'{N_ROWS * rand:.1f}')} תאים כאלה.
המודל חזה ל-30 השורות ביחד {_num(f"{s['model_sum']:.2f}")} תאונות, והכלל {_num(f"{s['rule_sum']:.2f}")}.
{_direction(s['model_sum'], s['accidents'], w['model_sum'], w['accidents'])}</li>
<li><b>מה המודל אמר על 30 השורות:</b> הוא סימן {s['flagged']} {"תא" if s['flagged'] == 1 else "תאים"}; {hits_in_sample} מהם עם תאונה, {s['false_alarms']} אזעקות שווא.
הוא החמיץ {s['misses']} {"תא" if s['misses'] == 1 else "תאים"} עם תאונה{missed}.
המודל לא אומר "תהיה תאונה" או "לא תהיה". הוא נותן מספר צפוי, ורוב התאים מקבלים מספר קרוב לאפס.</li>
<li><b>למה אי אפשר לשפוט מודל לפי 30 שורות:</b> {_num(s['quiet_correct'])} מ-30 הן "שקט, ובצדק". נשמע כמו {_num(f"{s['quiet_correct'] / N_ROWS:.0%}")} הצלחה,
אבל "אין תאונה אף פעם" היה מקבל ב-30 השורות האלה בדיוק {_num(N_ROWS - s['with_accident'])} מ-30 נכונות, בלי שום מודל.
עם {_num(s['with_accident'])} מקרים חיוביים בלבד, מקרה אחד יותר או פחות משנה את כל התמונה. זה מזל של הדגימה, לא איכות המודל.</li>
<li><b>לכן מדווחים את המספר על כל ה-test:</b> PR-AUC {_num(f"{ch['pr_auc']:.3f}")} על {_num(_i(n))} תאים, עם {_num(_i(pos))} תאים חיוביים.
הוא בודק אם התאים המסוכנים לפי המודל באמת מקבלים יותר תאונות. ניחוש אקראי מקבל {_num(f'{rand:.3f}')}, והכלל {_num(f"{rule['pr_auc']:.3f}")}.
מתוך {_num(_i(k))} התאים שהמודל סימן, ב-{_num(_i(ch['hits']))} הייתה תאונה ({_num(f"{ch['hits'] / k:.0%}")}), פי {_num(f"{ch['hits'] / k / rand:.1f}")} מהשיעור הכללי.</li>
</ul>
</div>

<h2>הגבלות</h2>
<ul>
<li>אין בנתונים נפח תנועה. לכן המספרים הם <b>תאונות מדווחות צפויות בקטע</b>, ולא הסיכון האישי של נהג, ולא "שעה בטוחה יותר לנסוע".</li>
<li>הנתונים: <a href="https://safety-data.anyway.co.il/">ANYWAY safety-data</a> (Data for Change), הרוגים ופצועים קשה, {years}.
ל-ANYWAY אין ק"מ, ולכן כל תאונה משובצת לקטע של 2 ק"מ דרך תאונת הלמ"ס הקרובה ביותר באותו כביש. בבדיקה ובמבחן, ההיסטוריה משובצת רק דרך נקודות הלמ"ס משנים שלפני שנת היעד.
הקטעים ({_num(_i(w['segments']))} קטעים בין-עירוניים) באים מנתוני הלמ"ס, "תאונות דרכים עם נפגעים – PUF", 2020–2024.</li>
<li>2025–2026 לא נטענו בכלל: הן נשמרות כסט מבחן סגור.</li>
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
    for k, v in rep["table"].items():
        print(f"{k:38s} PR-AUC {v['pr_auc']:.4f}  false alarms {v['false_alarms']:5d}  misses {v['misses']:5d}")
    print(f"30 rows: {rep['sample']}")
    print("saved docs/index.html and models/roadrisk_report.json")


if __name__ == "__main__":
    main()
