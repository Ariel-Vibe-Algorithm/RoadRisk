"""Tests for src.roadrisk_report: the two errors, the computed sentences, the team's texts and the page."""
import copy
import json

import numpy as np
import pandas as pd

from src.roadrisk_report import (MODEL_NAMES, N_EACH, N_ROWS, RULE, TEAM_FILES, _bias_sentence, _honest,
                                 _rule_won, clean_text, flag_errors, load_team_texts, md_to_html,
                                 never_row, parse_error_row, render, sample_rows, text_warnings, threshold,
                                 top_share)

CHOSEN = "Random forest"


def test_flag_errors_counts_both_errors():
    counts = np.array([2, 0, 1, 0, 0, 0, 0, 0, 0, 1])     # 3 cells with an accident
    lam = np.array([.9, .8, .1, .0, .0, .0, .0, .0, .0, .05])
    e = flag_errors(counts, lam, share=0.2)                  # flag the top 2: cells 0 and 1
    assert e == {"flagged": 2, "hits": 1, "false_alarms": 1, "misses": 2, "accidents_in_flagged": 2}


def test_flag_share_is_the_same_for_every_model():
    rng = np.random.default_rng(0)
    counts = rng.poisson(0.05, 1000)
    a, b = flag_errors(counts, rng.random(1000)), flag_errors(counts, rng.random(1000))
    assert a["flagged"] == b["flagged"] == 50
    assert threshold(np.arange(100.0), share=0.05) == 95.0


def test_never_row_misses_every_accident_cell():
    r = never_row(np.array([0, 0, 3, 0, 1]))
    assert r["misses"] == 2 and r["false_alarms"] == 0 and r["pr_auc"] == 0.4


def _cells(n=1000, seed=1):
    rng = np.random.default_rng(seed)                               # about 3% of cells with an accident
    return pd.DataFrame({"accidents": rng.poisson(0.03, n)}, index=rng.permutation(n) + 5000)


def test_sample_rows_is_15_and_15():
    test = _cells()
    idx = sample_rows(test)
    assert len(idx) == N_ROWS == 2 * N_EACH and idx.is_unique
    acc = test.loc[idx, "accidents"]
    assert (acc > 0).sum() == N_EACH and (acc == 0).sum() == N_EACH
    assert list(idx) == list(sample_rows(test))                      # the seed fixes the draw
    assert set(idx) != set(sample_rows(test, seed=1))
    assert not (acc.iloc[:N_EACH] > 0).all()                         # mixed, not all accidents first


def test_sample_rows_fails_without_enough_accident_cells():
    test = pd.DataFrame({"accidents": [1] * 3 + [0] * 100})
    try:
        sample_rows(test)
    except ValueError:
        return
    raise AssertionError("sampling 15 from 3 accident cells must fail, not repeat cells")


def test_top_share_of_segments():
    per_segment = pd.Series([50, 0, 0, 0, 0, 0, 0, 0, 0, 50])   # 10 segments, the top one holds half
    assert top_share(per_segment, 0.1) == 0.5


def test_bias_sentence_follows_the_sign():
    years = {"2021": 974, "2022": 1022, "2023": 1072, "2024": 1154}
    assert "פחות מדי" in _bias_sentence(-0.26, -0.08, years, 2024)
    assert "עולה" in _bias_sentence(-0.26, -0.08, years, 2024)
    assert "יותר מדי" in _bias_sentence(0.20, 0.11, years, 2024)
    mixed = _bias_sentence(0.05, -0.05, years, 2024)
    assert "מדי" not in mixed and "1,154" in mixed
    falling = {"2021": 1100, "2022": 1050, "2023": 1000, "2024": 900}
    assert "יורד" in _bias_sentence(0.2, 0.1, falling, 2024)      # the trend comes from the counts
    assert "כי" not in _bias_sentence(-0.26, -0.08, years, 2024)   # facts only: the reasons are the team's


def _report():
    row = {"pr_auc": .098, "roc_auc": .81, "poisson_deviance": .107, "predicted_over_actual": .92,
           "flagged": 50, "hits": 20, "false_alarms": 30, "misses": 40, "accidents_in_flagged": 25}
    table = {"never": never_row(np.array([1] * 15 + [0] * 985))}
    table.update({k: dict(row) for k in [RULE, *MODEL_NAMES]})
    table[RULE].update(pr_auc=.092, poisson_deviance=.142, predicted_over_actual=.74)
    table["Gradient boosting (Poisson)"]["pr_auc"] = .099
    rows = [{"road": 1, "km": 0, "day_type": i % 3, "block": i % 8, "n_days": 52, "actual": i % 2,
             "rule": .01, "model": .02, "p_any": .02, "flagged": i == 3, "rule_flagged": False}
            for i in range(N_ROWS)]
    return {"test_year": 2024, "first_year": 2015, "train_years": "2016-2023", "validation_year": 2023,
            "flag_share": .05, "seed": 0, "chosen": CHOSEN,
            "sampling": {"method": "stratified", "n_each": N_EACH, "seed": 0},
            "validation": {RULE: .080, "Poisson GLM": .082, "Random forest": .084,
                           "Gradient boosting (Poisson)": .083},
            "accidents_per_year": {"2021": 974, "2022": 1022, "2023": 1072, "2024": 1154},
            "all_injury_rule": {"pr_auc": .235, "random": .033},
            "table": table, "gain_vs_rule": {"mean": .006, "ci95": [.002, .010]},
            "best_on_test": {"name": "Gradient boosting (Poisson)",
                             "gain_vs_chosen": {"mean": .0008, "ci95": [-.001, .003]}},
            "concentration": {"share_of_segments": .1, "share_of_accidents": .4, "years": "2015-2023"},
            "rows": rows,
            "sample": {"n": N_ROWS, "with_accident": 15, "accidents": 15, "model_sum": .6, "rule_sum": .3,
                       "flagged": 1, "false_alarms": 0, "misses": 14, "quiet_correct": 15},
            "whole": {"n": 1000, "segments": 40, "with_accident": 15, "accidents": 16, "model_sum": 14.7,
                      "rule_sum": 11.8, "quiet_correct": 935}}


def test_honest_names_a_better_model_on_the_test():
    rep = _report()
    assert "Gradient boosting (Poisson)" in _honest(rep) and "בגדר רעש" in _honest(rep)
    rep["best_on_test"] = None
    assert "הוא גם הטוב" in _honest(rep)


def test_rule_won_counts_the_models():
    rep = _report()
    assert _rule_won(rep).startswith("<b>לא.</b> שלושת המודלים")
    for m in MODEL_NAMES:
        rep["table"][m]["pr_auc"] = .05
    assert _rule_won(rep).startswith("<b>כן.</b>")


def test_page_has_the_four_required_parts():
    rep = _report()
    page = render(rep)
    assert page.startswith("<!DOCTYPE html>") and 'dir="rtl"' in page
    for part in ["1. שלושה מודלים", "2. המודל שבחרנו", "3. 30 שורות אקראיות", "4. ההסבר שלנו"]:
        assert part in page
    assert page.count("<tr><td class='c num'>") == N_ROWS          # the 30 rows
    assert "אזעקות שווא" in page and "החמצות" in page                # both errors
    assert "קשות וקטלניות" in page and "המודל שנבחר:</b> Random forest" in page
    assert "6.5×" in page                                           # 0.098 / 0.015, times random
    assert "{" not in page.split("<style>")[1].split("</style>")[1]   # no unformatted placeholder
    assert render(copy.deepcopy(rep)) == page                        # render does not change the report
    assert page.count('<div class="todo">') == len(TEAM_FILES)       # no team text yet: three visible gaps


def test_page_explains_the_15_and_15_draw_and_names_the_baseline():
    page = render(_report())
    assert '<span class="num">1.5%</span> מהתאים' in page           # 15 of 1000 cells, computed
    assert '<span class="num">15</span> מכל סוג' in page and "sample_rows(test, 15, seed=0)" in page
    assert "גרסה 3 של ההנחיות" in page and "לא חוזרים עליה" in page
    assert "test.sample(30" not in page
    assert "לפי התכנון: 15 מכל סוג" in page                          # the 50% in part 4 is by design
    assert "Baseline: &quot;אין תאונה&quot; בכל תא" in page
    assert "בלי מודל: &quot;" not in page


def test_page_from_a_report_before_15_and_15():
    rep = _report()                                                 # an older report.json, no "sampling"
    del rep["sampling"]
    page = render(rep)
    assert "test.sample(30, random_state=0)" in page and "מכל סוג" not in page


def test_page_renders_the_same_from_the_saved_json():
    rep = _report()                                                 # --render-only reads the JSON back
    assert render(json.loads(json.dumps(rep))) == render(rep)


def test_clean_text_drops_the_instructions():
    assert clean_text("<!--\nhow to write\n-->\n") is None
    assert clean_text("<!-- note -->\nשלום\n") == "שלום"
    assert clean_text(None) is None


def test_md_to_html_paragraphs_bullets_bold_and_escaping():
    out = md_to_html("פסקה **חשובה**\nהמשך\n\n- אחת\n- שתיים\n\n<script>")
    assert "<p>פסקה <b>חשובה</b> המשך</p>" in out
    assert "<ul><li>אחת</li><li>שתיים</li></ul>" in out
    assert "<script>" not in out and "&lt;script&gt;" in out


def test_parse_error_row():
    assert parse_error_row("שורה: 7\nהמודל החמיץ") == (7, "המודל החמיץ")
    assert parse_error_row("row 12") == (12, None)
    assert parse_error_row("בלי מספר") == (None, "בלי מספר")
    assert parse_error_row(None) == (None, None)


def test_load_team_texts(tmp_path):
    (tmp_path / "choice.md").write_text("<!-- instructions -->\nבחרנו", encoding="utf-8")
    (tmp_path / "explanation.md").write_text("<!-- only instructions -->", encoding="utf-8")
    assert load_team_texts(tmp_path) == {"choice": "בחרנו", "explanation": None, "error_row": None}


def test_page_shows_the_team_texts_and_the_picked_row():
    rep = _report()                                                 # row 4 (index 3) is the only flagged one
    rep["rows"][5]["actual"] = 1                                    # row 6: an accident, not flagged = a miss
    texts = {"choice": "בחרנו ב-**Random forest**", "explanation": "ההסבר של טל",
             "error_row": "שורה: 6\nהמודל לא סימן את התא"}
    page = render(rep, texts)
    assert "בחרנו ב-<b>Random forest</b>" in page and "ההסבר של טל" in page
    assert 'class="todo"' not in page
    assert page.count('<tr class="picked" id="picked-row">') == 1 and "השורה שבחרנו" in page
    assert 'href="#picked-row">שורה 6 בטבלה' in page                  # part 4 links back to the row
    assert "שורה 6 בטבלה</a>" in page and "המודל לא סימן את התא" in page
    assert text_warnings(rep, texts) == []


def test_text_warnings():
    rep = _report()
    assert len(text_warnings(rep, {})) == len(TEAM_FILES)
    full = {"choice": "x", "explanation": "y"}
    assert "no line" in text_warnings(rep, {**full, "error_row": "בלי מספר"})[0]
    assert "not in the table" in text_warnings(rep, {**full, "error_row": "שורה: 31"})[0]
    assert "was right" in text_warnings(rep, {**full, "error_row": "שורה: 4"})[0]    # row 4 is a hit


def test_page_design_answer_glossary_and_legend():
    page = render(_report())
    answer = page.split('<p class="answer">')[1].split("</p>")[0]   # the answer sentence, computed
    assert "<b>Random forest</b>" in answer and "טוב מהכלל" in answer and "%" in answer
    assert answer.count('<span class="num">') >= 5                  # every number comes from the report
    for key in ["cell", "test", "pr-auc", "times", "roc-auc", "errors", "deviance", "bias", "ci", "seed"]:
        assert f'id="g-{key}"' in page                              # one line per term
    for key in ["pr-auc", "times", "roc-auc", "errors", "deviance", "bias", "ci"]:
        assert f'href="#g-{key}"' in page                           # the terms link to their line
    legend = page.split('<div class="legend">')[1].split("</div>")[0]
    for word in ["פגיעה", "החמצה", "אזעקת שווא", "שקט, ובצדק"]:
        assert word in legend
    assert "<span class='v " in page                                # the 30 rows use the legend's chips
    assert '@media (max-width:700px)' in page and "גוללים אותה הצידה" in page
