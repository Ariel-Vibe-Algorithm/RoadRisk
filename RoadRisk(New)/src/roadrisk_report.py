"""RoadRisk IL, M3 submission page: docs/index.html at the repository root.

    python -m src.roadrisk_report
    (after python -m src.roadrisk_data and python -m src.roadrisk_anyway)

    python -m src.roadrisk_report --render-only
    (no data needed: rebuilds the page from models/roadrisk_report.json and the team's texts)

The team writes the choice (part 2), the explanation (part 4) and the one row the model got
wrong in plain text files under docs/m3/ (TEAM_FILES), as the course asks: Claude trains and
builds the page, the students write the choice and the explanation. Next to each text the
page shows the numbers it rests on, computed here.

The page is about the app's model: severe and fatal accidents (src.roadrisk_severe_model,
decision of 1.12, in the app since 9.12). It has four parts, as the course asks:
    1. three models vs the baseline and our rule, in one table on the test (2024),
       with both errors (false alarms and misses);
    2. the model we chose, and why;
    3. 30 random rows of the test: what happened and what the model said. An accident cell
       is rare (about 1.5% in 2024), so the rows are stratified: 15 random cells with an
       accident and 15 without (sample_rows), as version 3 of the M3 instructions (16.12) asks;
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

import argparse
import html
import itertools
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src import roadrisk_severe_model as sev
from src.roadrisk_map import MAP_CSS, load_map_data, map_section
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
N_EACH = 15                                       # the rows: 15 cells with an accident, 15 without
N_ROWS = 2 * N_EACH
SEED = 0                                          # the rows: sample_rows(test, N_EACH, SEED), drawn once
TOP_SEGMENTS = 0.10                               # "10% of segments hold X% of accidents"
RULE = sev.BASELINE                               # the rule of baseline.md
MODEL_NAMES = ["Poisson GLM", "Random forest", "Gradient boosting (Poisson)"]

NAMES_HE = {
    "never": "Baseline: \"אין תאונה\" בכל תא",
    RULE: "הכלל שלנו: קצב הקטע × פרופיל שעות וימים",
    "Poisson GLM": "מודל 1: Poisson GLM",
    "Random forest": "מודל 2: Random forest",
    "Gradient boosting (Poisson)": "מודל 3: Gradient boosting (Poisson)",
}
DAYS_HE = {0: "א'–ה'", 1: "שישי", 2: "שבת"}

# The team's own words. key: (file under TEXTS, who writes it, what goes in it)
TEXTS = ROOT / "docs" / "m3"
TEAM_FILES = {
    "choice": ("choice.md", "נועם", "סעיף 2, המודל שבחרנו ולמה, במילים שלנו"),
    "explanation": ("explanation.md", "טל", "סעיף 4, מה רואים ב-30 השורות מול המספר על כל ה-test"),
    "error_row": ("error_row.md", "נועם", "שורה אחת מ-30 השורות שהמודל טעה בה, ולמה"),
}


def block_label(b: int) -> str:
    return f"{3 * b:02d}:00–{3 * b + 3:02d}:00"


# ------------------------------------------------------------------ team texts
_COMMENT = re.compile(r"<!--.*?-->", re.S)
_BOLD = re.compile(r"\*\*(.+?)\*\*")
_ROW = re.compile(r"^\s*(?:שורה|row)\s*[:：]?\s*(\d+)\s*$", re.I | re.M)


def clean_text(raw: str | None) -> str | None:
    """Drop <!-- comments --> (the instructions in each file); None when nothing is left."""
    if raw is None:
        return None
    text = _COMMENT.sub("", raw).strip()
    return text or None


def load_team_texts(folder: Path = TEXTS) -> dict:
    """{key: text or None} for every file of TEAM_FILES."""
    out = {}
    for key, (name, _, _) in TEAM_FILES.items():
        path = folder / name
        out[key] = clean_text(path.read_text(encoding="utf-8")) if path.exists() else None
    return out


def md_to_html(text: str) -> str:
    """Plain text as HTML: a blank line starts a paragraph, "- " starts a bullet, **x** is bold."""
    def inline(s: str) -> str:
        return _BOLD.sub(r"<b>\1</b>", html.escape(s))

    out = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        for is_item, group in itertools.groupby(lines, key=lambda s: s[:2] in ("- ", "* ")):
            group = list(group)
            if is_item:
                out.append("<ul>" + "".join(f"<li>{inline(s[2:])}</li>" for s in group) + "</ul>")
            else:
                out.append("<p>" + " ".join(inline(s) for s in group) + "</p>")
    return "\n".join(out)


def parse_error_row(text: str | None) -> tuple[int | None, str | None]:
    """A line "שורה: 7" (or "row: 7") picks row 7 of the 30; returns (7, the rest of the text)."""
    if not text:
        return None, text
    m = _ROW.search(text)
    if not m:
        return None, text
    rest = (text[:m.start()] + text[m.end():]).strip()
    return int(m.group(1)), rest or None


def verdict(r: dict) -> str:
    """hit, false_alarm, miss or quiet: what the chosen model's flag did in one row."""
    if r["flagged"]:
        return "hit" if r["actual"] > 0 else "false_alarm"
    return "miss" if r["actual"] > 0 else "quiet"


def text_warnings(rep: dict, texts: dict) -> list[str]:
    """What is still missing or wrong in the team's texts (printed after every run)."""
    warn = [f"missing team text: docs/m3/{name} ({who})"
            for key, (name, who, _) in TEAM_FILES.items() if not texts.get(key)]
    n, _ = parse_error_row(texts.get("error_row"))
    if texts.get("error_row") and n is None:
        warn.append("docs/m3/error_row.md has no line 'שורה: <n>', so no row is highlighted")
    if n is not None:
        if not 1 <= n <= len(rep["rows"]):
            warn.append(f"docs/m3/error_row.md: row {n} is not in the table (1-{len(rep['rows'])})")
        elif verdict(rep["rows"][n - 1]) in ("hit", "quiet"):
            warn.append(f"docs/m3/error_row.md: the model was right on row {n}")
    return warn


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


def sample_rows(test: pd.DataFrame, n_each: int = N_EACH, seed: int = SEED) -> pd.Index:
    """n_each random cells with an accident and n_each without, in one shuffled order.

    The answer is rare, so a plain random sample shows almost no accident cells (2 of 30 in
    the first draw). The draw is fixed by the seed and is not repeated after seeing it.
    """
    has = test["accidents"] > 0
    picked = pd.concat([test[has].sample(n_each, random_state=seed),
                        test[~has].sample(n_each, random_state=seed)])
    return picked.sample(frac=1, random_state=seed).index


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

    # The 30 random rows (15 with an accident, 15 without), with what the chosen model and the rule said
    thr_model, thr_rule = threshold(lam[chosen]), threshold(lam[RULE])
    idx = sample_rows(test)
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
        "sampling": {"method": "stratified", "n_each": N_EACH, "seed": SEED},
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
ul{padding-right:20px}h3{font-size:1.1rem;margin:24px 0 6px}
.todo{background:#fff8e6;border:2px dashed #d97706;border-radius:8px;padding:12px 16px;margin:12px 0;color:#7c2d12}
.team p{margin:8px 0}.facts{background:#f7f9fb}.facts-title{margin:0 0 6px;font-weight:600}
table.facts-table{width:auto;min-width:50%}
.answer{background:#fff;border:1px solid var(--line);border-right:5px solid var(--red);border-radius:8px;padding:14px 18px;margin:16px 0;font-size:1.08rem}
.answer b:first-child{display:block;font-size:.85rem;color:var(--muted);font-weight:600;margin-bottom:2px}
details.glossary{background:#fff;border:1px solid var(--line);border-radius:8px;padding:10px 18px;margin:12px 0}
details.glossary summary{cursor:pointer;font-weight:600}
dl.terms{margin:8px 0 4px;display:grid;grid-template-columns:max-content 1fr;gap:6px 16px}
dl.terms dt{font-weight:600}dl.terms dd{margin:0;color:var(--ink)}
dl.terms dt:target,dl.terms dt:target+dd{background:#fff3cd}
a.term{color:inherit;text-decoration:underline dotted;text-underline-offset:3px}
.v{display:inline-block;padding:1px 9px;border-radius:10px;font-size:.88rem;white-space:nowrap}
.v.hit{background:#e3f4ec;color:var(--ok)}.v.fa{background:#fdf0e1;color:#b45309;font-weight:600}
.v.miss{background:#fde4e7;color:var(--red)}.v.quiet{background:#eef1f4;color:var(--muted)}
.legend{display:flex;flex-wrap:wrap;gap:8px 18px;align-items:center;margin:10px 0;font-size:.9rem}
.legend span.v{margin-left:6px}
tr.picked td{background:#fff3cd;font-weight:600}tr.picked td:first-child{box-shadow:inset -4px 0 0 #d97706}
tr.picked .pill{background:#d97706}
.scroll-hint{display:none;color:var(--muted);font-size:.85rem;margin:4px 0}
@media (max-width:700px){
main{padding:20px 12px 48px}h1{font-size:1.5rem}h2{font-size:1.15rem}
table{font-size:.85rem}th,td{padding:6px 7px}
.scroll-hint{display:block}
dl.terms{grid-template-columns:1fr;gap:2px}dl.terms dd{margin-bottom:8px}
.answer{font-size:1rem}
}
"""

# Facts only in the computed sentences below: the reasons and the interpretation are the team's.


def _bias_sentence(rule_bias: float, model_bias: float, per_year: dict, year: int) -> str:
    """Both totals vs reality, and the yearly counts of the last four years."""
    last = [y for y in sorted(per_year, key=int) if int(y) <= year][-4:]
    trend = ", ".join(f"{y}: {_num(_i(per_year[y]))}" for y in last)
    first, final = per_year[last[0]], per_year[last[-1]]
    direction = "עולה" if final > first else "יורד" if final < first else "לא משתנה"
    both = (f"הכלל חוזה {_num(format(rule_bias, '+.0%'))} ביחס למספר התאונות שהיו ב-{year}, "
            f"והמודל {_num(format(model_bias, '+.0%'))}.")
    if rule_bias < 0 and model_bias < 0:
        both += " שניהם חוזים פחות מדי."
    elif rule_bias > 0 and model_bias > 0:
        both += " שניהם חוזים יותר מדי."
    return both + f" מספר התאונות הקשות והקטלניות בשנים האחרונות {direction}: {trend}."


def _honest(rep: dict) -> str:
    """Was the chosen model also the best on the test? If not, say so, with the interval."""
    t, chosen, best, year = rep["table"], rep["chosen"], rep["best_on_test"], rep["test_year"]
    if best is None:
        return f"{html.escape(chosen)} הוא גם הטוב מבין שלושת המודלים על {year}."
    gb, b_auc, c_auc = best["gain_vs_chosen"], t[best["name"]]["pr_auc"], t[chosen]["pr_auc"]
    return (f"על {year}, {html.escape(best['name'])} קיבל PR-AUC מעט גבוה יותר "
            f"({_num(format(b_auc, '.3f'))} מול {_num(format(c_auc, '.3f'))}). "
            f"ההפרש הוא {_num(format(gb['mean'], '+.4f'))}, עם רווח סמך {_num(format(gb['ci95'][0], '+.4f'))} "
            f"עד {_num(format(gb['ci95'][1], '+.4f'))}, {_ci_words(gb['ci95'])}.")


def _rule_won(rep: dict) -> str:
    """The course's question: did the simple rule beat all three models?"""
    t, year, conc = rep["table"], rep["test_year"], rep["concentration"]
    n_beat = sum(t[m]["pr_auc"] > t[RULE]["pr_auc"] for m in MODEL_NAMES)
    where = (f"ב-{_num(format(conc['share_of_segments'], '.0%'))} מהקטעים קרו "
             f"{_num(format(conc['share_of_accidents'], '.0%'))} מהתאונות הקשות והקטלניות של "
             f"{_num(conc['years'].replace('-', '–'))}")
    if n_beat == 0:
        return (f"<b>כן.</b> אף מודל לא מקבל PR-AUC גבוה מהכלל על {year}. לפי ההנחיות, במקרה כזה מגישים את הכלל. "
                f"{where}.")
    who = "שלושת המודלים" if n_beat == 3 else f"{n_beat} מתוך 3 המודלים"
    return f"<b>לא.</b> {who} מקבלים PR-AUC גבוה מהכלל על {year}. {where}."


def _answer(rep: dict) -> str:
    """One sentence at the top: which model was chosen, and by how much it beats the rule (computed)."""
    t, chosen, year, g = rep["table"], rep["chosen"], rep["test_year"], rep["gain_vs_rule"]
    rand = rep["whole"]["with_accident"] / rep["whole"]["n"]
    ch, rule = t[chosen]["pr_auc"], t[RULE]["pr_auc"]
    rel = ch / rule - 1
    better = "טוב מהכלל" if rel > 0 else "לא טוב מהכלל"
    sure = ("והיתרון לא מקרי: רווח הסמך של ההפרש כולו מעל אפס" if g["ci95"][0] > 0
            else "אבל ההפרש בגדר רעש: רווח הסמך כולל אפס" if g["ci95"][1] > 0
            else "והכלל טוב ממנו: רווח הסמך כולו מתחת לאפס")
    return (f'<p class="answer"><b>התשובה בקצרה</b>בחרנו ב-<b>{html.escape(chosen)}</b>. '
            f'על {year} הוא {better} ב-{_num(format(abs(rel), ".0%"))}: '
            f'{_num("PR-AUC " + format(ch, ".3f"))} מול {_num(format(rule, ".3f"))} של הכלל, '
            f'כלומר פי {_num(format(ch / rand, ".1f"))} מניחוש אקראי מול פי {_num(format(rule / rand, ".1f"))}, {sure}.</p>')


def _glossary(rep: dict) -> str:
    """One line per term a reader without machine learning would not know. Anchors: #g-<key>."""
    year, flag = rep["test_year"], rep["flag_share"]
    terms = [
        ("cell", "תא", "קטע כביש של 2 ק\"מ, בבלוק של 3 שעות ובסוג יום (א'–ה', שישי, שבת), בשנה אחת. על כל תא המודל אומר כמה תאונות צפויות בו."),
        ("test", "test (מבחן)", f"שנת {year}. המודלים לא ראו אותה באימון ולא בבחירה, ולכן היא מראה איך הם יעבדו על שנה חדשה."),
        ("pr-auc", "PR-AUC", "המדד הראשי: כמה טוב המודל מדרג את התאים שבהם הייתה תאונה מעל התאים שבלעדיה, כשתאונה היא אירוע נדיר. בין 0 ל-1, גבוה = טוב."),
        ("times", "פי כמה מניחוש אקראי", "ה-PR-AUC של השורה חלקי ה-PR-AUC של ניחוש אקראי. ×1 = לא טוב מניחוש, ×6 = טוב פי 6. כך אפשר להשוות בין אירועים נדירים יותר ופחות."),
        ("roc-auc", "ROC-AUC", "הסיכוי שתא אקראי עם תאונה יקבל ציון גבוה יותר מתא אקראי בלי תאונה. 0.5 = ניחוש, 1 = מושלם."),
        ("errors", "פגיעה, החמצה, אזעקת שווא", f"כל שורה מסמנת את {flag:.0%} התאים המסוכנים ביותר. פגיעה = מסומן והייתה תאונה. החמצה = לא מסומן והייתה תאונה. אזעקת שווא = מסומן ולא הייתה."),
        ("deviance", "Poisson deviance", "כמה רחוק מספר התאונות שהמודל חזה בכל תא מהמספר שהיה בפועל. נמוך = טוב."),
        ("bias", "סה\"כ חזוי מול בפועל", "כמה תאונות חזו בסך הכול, ביחס למה שקרה. מינוס 8% = חזה 8% פחות מדי."),
        ("ci", "רווח סמך 95% (bootstrap)", "מגרילים שוב ושוב קטעי כביש מה-test ומחשבים את ההפרש מחדש. הטווח הוא היכן שההפרש נמצא ב-95% מההגרלות. אם כולו מעל אפס, היתרון לא מקרי."),
        ("seed", "seed", "מספר קבוע שקובע את ההגרלה, כך שכל הרצה מגרילה בדיוק את אותן שורות."),
    ]
    items = "\n".join(f'<dt id="g-{k}">{html.escape(name)}</dt><dd>{html.escape(text)}</dd>' for k, name, text in terms)
    return (f'<details class="glossary" open><summary>מילון מונחים: הסבר בשורה אחת לכל מונח בעמוד</summary>'
            f'<dl class="terms">\n{items}\n</dl></details>')


def _t(key: str, label: str) -> str:
    """A term in the page, linked to its line in the glossary."""
    return f'<a class="term" href="#g-{key}">{label}</a>'


LEGEND = ('<div class="legend"><b>מקרא:</b>'
          '<span><span class="v hit">פגיעה</span>המודל סימן, והייתה תאונה</span>'
          '<span><span class="v miss">החמצה</span>המודל לא סימן, והייתה תאונה</span>'
          '<span><span class="v fa">אזעקת שווא</span>המודל סימן, ולא הייתה תאונה</span>'
          '<span><span class="v quiet">שקט, ובצדק</span>לא סומן, ולא הייתה</span>'
          '<span><span class="v" style="background:#fff3cd;color:#7c2d12">רקע צהוב</span>השורה שבחרנו להסביר (סעיף 4)</span></div>')
SCROLL_HINT = '<p class="scroll-hint">הטבלה רחבה: גוללים אותה הצידה.</p>'


def _todo(key: str) -> str:
    """A visible box where a team text is still missing."""
    name, who, what = TEAM_FILES[key]
    return (f'<div class="todo"><b>להשלים ({who}):</b> {what}. '
            f'כותבים בקובץ <code>RoadRisk(New)/docs/m3/{name}</code>.</div>')


def _team(texts: dict, key: str) -> str:
    text = texts.get(key)
    return f'<div class="team">{md_to_html(text)}</div>' if text else _todo(key)


def _error_row(rep: dict, texts: dict) -> str:
    """The row the team picked (computed facts of that row), then their text."""
    n, text = parse_error_row(texts.get("error_row"))
    if n is None:
        return _team({"error_row": text}, "error_row")
    if not 1 <= n <= len(rep["rows"]):
        return (f'<div class="todo"><b>להשלים (נועם):</b> שורה {n} לא קיימת בטבלה '
                f'(יש שורות 1–{len(rep["rows"])}). מתקנים בקובץ <code>RoadRisk(New)/docs/m3/error_row.md</code>.</div>')
    r = rep["rows"][n - 1]
    facts = (f'<p class="note"><a href="#picked-row">שורה {n} בטבלה</a>: כביש {r["road"]}, ק"מ <span class="num">{r["km"]}–{r["km"] + 2}</span>, '
             f'{DAYS_HE[r["day_type"]]}, <span class="num">{block_label(r["block"])}</span>. '
             f'תאונות בפועל: {r["actual"]}. המודל צפה {_num(format(r["model"], ".3f"))} תאונות בשנה, '
             f'והתא {"סומן" if r["flagged"] else "לא סומן"}: {VERDICT_HE[verdict(r)]}.</p>')
    return facts + (_team({"error_row": text}, "error_row") if text else _todo("error_row"))


VERDICT_HE = {"hit": "פגיעה", "false_alarm": "אזעקת שווא", "miss": "החמצה", "quiet": "שקט, ובצדק"}
VERDICT_CLASS = {"hit": "hit", "false_alarm": "fa", "miss": "miss", "quiet": "quiet"}


def render(rep: dict, texts: dict | None = None, risk_map: dict | None = None) -> str:
    """The page. texts: the team's texts (load_team_texts); None shows every one as missing.
    risk_map: roadrisk_map.load_map_data(); None leaves the map out."""
    texts = texts or {}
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

    # 2. the numbers behind the choice (the reasons are the team's text)
    val_list = "; ".join(_num(f"{html.escape(m)}: {val[m]:.4f}")          # isolated: no bidi mix-up
                         for m in sorted(MODEL_NAMES, key=lambda m: -val[m]))
    beats = "מקבל PR-AUC גבוה מהכלל" if ch["pr_auc"] > rule["pr_auc"] else "לא מקבל PR-AUC גבוה מהכלל"
    bias = _bias_sentence(rule["predicted_over_actual"] - 1, ch["predicted_over_actual"] - 1,
                          rep["accidents_per_year"], year)

    # 3. the 30 rows (the team's error row is highlighted)
    picked, _ = parse_error_row(texts.get("error_row"))
    out = []
    for i, r in enumerate(rep["rows"], 1):
        v = verdict(r)
        word = f"<span class='v {VERDICT_CLASS[v]}'>{VERDICT_HE[v]}</span>"
        tr = ""
        if i == picked:
            word += ' <span class="pill">השורה שבחרנו</span>'
            tr = ' class="picked" id="picked-row"'
        out.append(
            f"<tr{tr}><td class='c num'>{i}</td><td>כביש {r['road']}, ק\"מ "
            f"<span class='num'>{r['km']}–{r['km'] + 2}</span></td><td>{DAYS_HE[r['day_type']]}</td>"
            f"<td class='num'>{block_label(r['block'])}</td><td class='c num'>{r['n_days']}</td>"
            f"<td class='c num'><b>{r['actual']}</b></td><td class='c num'>{r['rule']:.3f}</td>"
            f"<td class='c num'>{r['model']:.3f}</td><td class='c num'>{r['p_any']:.1%}</td>"
            f"<td class='c'>{'כן' if r['flagged'] else 'לא'}</td><td>{word}</td></tr>")
    rows = "\n".join(out)
    years = _num(f"{rep['first_year']}–{year}")

    # 4. the 30 rows next to the whole test, numbers only (the explanation is the team's text)
    hits_in_sample = s["flagged"] - s["false_alarms"]
    n_rows = len(rep["rows"])
    strat = rep.get("sampling")                     # None: a report.json from before 15+15
    in_sample = f"{s['with_accident']} ({s['with_accident'] / n_rows:.1%})"
    if strat:
        in_sample += f"<br><span class='note'>לפי התכנון: {strat['n_each']} מכל סוג</span>"
    compare = [
        ("תאים", _i(n_rows), _i(n)),
        ("תאים עם תאונה", in_sample, f"{_i(pos)} ({rand:.1%})"),
        ("תאונות בפועל", _i(s["accidents"]), _i(w["accidents"])),
        ("תאונות שהמודל חזה", f"{s['model_sum']:.2f}", f"{w['model_sum']:,.0f}"),
        ("תאונות שהכלל חזה", f"{s['rule_sum']:.2f}", f"{w['rule_sum']:,.0f}"),
        ("תאים שהמודל סימן", _i(s["flagged"]), _i(ch["flagged"])),
        ("פגיעות", _i(hits_in_sample), _i(ch["hits"])),
        ("אזעקות שווא", _i(s["false_alarms"]), _i(ch["false_alarms"])),
        ("החמצות", _i(s["misses"]), _i(ch["misses"])),
        ("\"שקט, ובצדק\"", _i(s["quiet_correct"]), _i(w["quiet_correct"])),
        ("PR-AUC של המודל", "—", f"{ch['pr_auc']:.3f}"),
    ]
    compare = "\n".join(f"<tr><td>{a}</td><td class='c num'>{b}</td><td class='c num'>{c}</td></tr>"
                        for a, b, c in compare)
    if strat:
        k_each = strat["n_each"]
        sample_note = (
            f"רק ב-{_num(f'{rand:.1%}')} מהתאים של {year} הייתה תאונה, ולכן מגרילים {_num(k_each)} מכל סוג: "
            f"{_num(k_each)} תאים עם תאונה ו-{_num(k_each)} תאים בלי, מתוך כל {_num(_i(n))} התאים, בלי לבחור ידנית "
            f"(<code>sample_rows(test, {k_each}, seed={strat['seed']})</code>). "
            "השינוי מדגימה רגילה נעשה בעקבות גרסה 3 של ההנחיות (16/12), ולא בגלל התוצאה של ההגרלה הקודמת. "
            "ההגרלה נעשית פעם אחת עם seed קבוע, ולא חוזרים עליה אחרי שרואים את התוצאה.")
        compare_note = (f"<p class=\"note\">ב-30 השורות חצי מהתאים הם עם תאונה לפי התכנון, לעומת {_num(f'{rand:.1%}')} "
                        "בכל ה-test. לכן הספירות בעמודה של 30 השורות לא מייצגות את השיעורים בכל ה-test.</p>")
    else:
        sample_note = (f"השורות נבחרו באקראי מכל {_num(_i(n))} התאים של {year} "
                       f"(<code>test.sample(30, random_state={rep['seed']})</code>), בלי לבחור ידנית.")
        compare_note = ""

    return f"""<!DOCTYPE html>
<html lang="he" dir="rtl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RoadRisk IL: הגשת M3</title>
<style>{CSS}{MAP_CSS if risk_map else ""}</style>
</head>
<body><main>
<h1>RoadRisk IL: הגשת M3</h1>
<p class="sub">כמה <b>תאונות דרכים קשות וקטלניות</b> צפויות בקטע כביש בין-עירוני של 2 ק"מ, בבלוק של 3 שעות ובסוג יום (א'–ה', שישי, שבת).
נתוני ANYWAY (הרוגים ופצועים קשה), {years}. אימון על {_num(f'{train0}–{train1}')}, <b>מבחן על {year}</b>:
{_num(_i(n))} {_t("cell", "תאים")}, וב-{_num(_i(pos))} מהם ({_num(f'{rand:.1%}')}) הייתה לפחות תאונה קשה או קטלנית אחת.</p>
{_answer(rep)}
{_glossary(rep)}
{map_section(risk_map, years)}

<h2>1. שלושה מודלים מול ה-baseline והכלל, על ה-test ({year})</h2>
<div class="box">
<b>איך סופרים את שתי הטעויות:</b> כל שורה מסמנת את {_num(f"{rep['flag_share']:.0%}")} התאים המסוכנים ביותר לפיה
({_num(_i(k))} תאים). <b>אזעקת שווא</b> = תא מסומן שלא הייתה בו תאונה. <b>החמצה</b> = תא לא מסומן שהייתה בו תאונה.
שיעור הסימון נקבע מראש, זהה לכולם, ולא כוונן על {year}. ככה ההשוואה הוגנת: כולם מקבלים אותו מספר סימונים.
</div>
{SCROLL_HINT}
<div class="wrap"><table>
<thead><tr><th>מה מנבא</th><th class="c">{_t("pr-auc", "PR-AUC")}<br><span class="note">ראשי, גבוה = טוב</span></th>
<th class="c">{_t("times", "פי כמה<br>מניחוש אקראי")}</th><th class="c">{_t("roc-auc", "ROC-AUC")}</th>
<th class="c">{_t("errors", "אזעקות שווא")}</th><th class="c">{_t("errors", "החמצות")}</th><th class="c">{_t("errors", "פגיעות")}</th>
<th class="c">{_t("deviance", "Poisson deviance")}<br><span class="note">נמוך = טוב</span></th><th class="c">{_t("bias", 'סה"כ חזוי מול בפועל')}</th></tr></thead>
<tbody>
{table}
</tbody></table></div>
<p class="note">PR-AUC של ניחוש אקראי = שיעור התאים עם תאונה, {_num(f'{rand:.3f}')}. השורה "Baseline" מקבלת בדיוק את המספר הזה.
<b>Baseline</b> = בלי מודל: "אין תאונה" בכל תא. <b>"הכלל שלנו"</b> = מספר התאונות בקטע בשנים הקודמות, כפול פרופיל השעות והימים של כל הרשת. אין בו אימון.
ב-<a href="https://github.com/Ariel-Vibe-Algorithm/RoadRisk/blob/main/baseline.md">baseline.md</a> הכלל הזה נקרא baseline; בעמוד הזה ה-baseline הוא "אין תאונה", והכלל הוא שורה נפרדת.
בכל השורות, הפיצ'רים של {year} מחושבים רק משנים קודמות.</p>
<div class="box">
<b>למה המספרים נמוכים מאלה של baseline.md:</b> ב-baseline.md הכלל נמדד על <b>כל</b> התאונות עם נפגעים: PR-AUC {_num(f"{ai['pr_auc']:.3f}")},
כשניחוש אקראי מקבל {_num(f"{ai['random']:.3f}")}, כלומר פי {_num(f"{ai['pr_auc'] / ai['random']:.1f}")}.
כאן אותו כלל בדיוק, על תאונות קשות וקטלניות: {_num(f"{rule['pr_auc']:.3f}")}, כשניחוש אקראי מקבל {_num(f'{rand:.3f}')}, כלומר פי {_num(f"{rule['pr_auc'] / rand:.1f}")}.
PR-AUC תלוי בכמה האירוע נדיר, ותא עם תאונה קשה נדיר בערך פי {_num(f"{ai['random'] / rand:.1f}")}. לכן משווים את העמודה "פי כמה מניחוש אקראי", ולא את ה-PR-AUC עצמו.
</div>

<h2>2. המודל שבחרנו, ולמה</h2>
{_team(texts, "choice")}
<div class="box facts">
<p class="facts-title">המספרים מאחורי הבחירה <span class="note">(מחושבים בקוד)</span></p>
<ul>
<li><b>המודל שנבחר:</b> {html.escape(chosen)}, על תאונות קשות וקטלניות.</li>
<li><b>הבחירה נעשתה על {val_year}:</b> אימון על {_num(f'{train0}–{val_year - 1}')}, בדיקה על {val_year}. PR-AUC על {val_year}:
{val_list}; הכלל {_num(format(val[RULE], '.4f'))}. את {year} הרצנו רק אחרי הבחירה.</li>
<li><b>על {year} (המבחן) המודל {beats}:</b> PR-AUC {_num(f"{ch['pr_auc']:.3f}")} מול {_num(f"{rule['pr_auc']:.3f}")}.
ההפרש הוא {_num(format(g['mean'], '+.4f'))}, ו{_t("ci", "רווח סמך של 95%")} (bootstrap לפי קטעים שלמים) הוא
{_num(format(g['ci95'][0], '+.4f'))} עד {_num(format(g['ci95'][1], '+.4f'))}, {_ci_words(g['ci95'])}.
בתאים שסומנו: {_num(_i(ch['hits']))} תאים עם תאונה, מול {_num(_i(rule['hits']))} של הכלל.</li>
<li><b>כמה תאונות:</b> Poisson deviance {_num(f"{ch['poisson_deviance']:.3f}")} מול {_num(f"{rule['poisson_deviance']:.3f}")} של הכלל (נמוך = טוב).
{bias}</li>
<li><b>הטוב ביותר על המבחן:</b> {_honest(rep)}</li>
<li><b>האם הכלל הפשוט ניצח את שלושתם?</b> {_rule_won(rep)}</li>
<li><b>רישום התאונות הקלות (בדיקה מ-9.12 על נתוני הלמ"ס):</b> בכבישים הבין-עירוניים התאונות הקלות ירדו ב-38% בין 2021 ל-2024,
והקשות והקטלניות עלו ב-19%. הסיבה לא אומתה מול מקור רשמי.</li>
</ul>
</div>

<h2>3. 30 שורות אקראיות מה-test: מה היה, ומה המודל אמר</h2>
<p class="note">{sample_note}
"צפוי" = מספר התאונות הקשות והקטלניות הצפוי בתא בכל השנה. "מסומן" = התא בין {_num(f"{rep['flag_share']:.0%}")} התאים המסוכנים ביותר לפי המודל.</p>
{LEGEND}
{SCROLL_HINT}
<div class="wrap"><table class="rows">
<thead><tr><th class="c">#</th><th>קטע</th><th>יום</th><th>שעות</th><th class="c">ימים בשנה</th><th class="c">תאונות בפועל</th>
<th class="c">צפוי, הכלל</th><th class="c">צפוי, המודל</th><th class="c">סיכוי לתאונה אחת לפחות</th><th class="c">מסומן?</th><th>תוצאה</th></tr></thead>
<tbody>
{rows}
</tbody></table></div>

<h2>4. ההסבר שלנו: 30 השורות מול המספר על כל ה-test</h2>
{_team(texts, "explanation")}
<h3>שורה אחת שהמודל טעה בה</h3>
{_error_row(rep, texts)}
<div class="box facts">
<p class="facts-title">המספרים: 30 השורות מול כל ה-test <span class="note">(מחושבים בקוד)</span></p>
<div class="wrap"><table class="facts-table">
<thead><tr><th></th><th class="c">30 השורות</th><th class="c">כל ה-test ({year})</th></tr></thead>
<tbody>
{compare}
</tbody></table></div>
<p class="note">"מסומן" = התא בין {_num(f"{rep['flag_share']:.0%}")} התאים המסוכנים ביותר לפי המודל, כמו בטבלה של סעיף 1.</p>
{compare_note}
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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the M3 submission page, docs/index.html.")
    parser.add_argument("--render-only", action="store_true",
                        help="no data needed: rebuild the page from models/roadrisk_report.json "
                             "and the team's texts in docs/m3/")
    args = parser.parse_args(argv)
    report_file = MODELS / "roadrisk_report.json"
    if args.render_only:
        rep = json.loads(report_file.read_text(encoding="utf-8"))
    else:
        rep = compute()
        report_file.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        for k, v in rep["table"].items():
            print(f"{k:38s} PR-AUC {v['pr_auc']:.4f}  false alarms {v['false_alarms']:5d}  misses {v['misses']:5d}")
        print(f"30 rows: {rep['sample']}")
    texts = load_team_texts()
    DOCS.mkdir(parents=True, exist_ok=True)
    risk_map = load_map_data(MODELS / sev.BUNDLE_FILE)
    (DOCS / "index.html").write_text(render(rep, texts, risk_map), encoding="utf-8")
    for w in text_warnings(rep, texts):
        print(f"WARNING: {w}")
    if risk_map is None:
        print("WARNING: no models/segment_centres.csv, the page has no map (python -m src.roadrisk_map)")
    elif risk_map["missing"]:
        print(f"WARNING: {risk_map['missing']} segments have no location and are not on the map")
    print("saved docs/index.html" + ("" if args.render_only else " and models/roadrisk_report.json"))


if __name__ == "__main__":
    main()
