"""Tests for src.roadrisk_report: the two errors, the computed sentences and the submission page."""
import copy

import numpy as np
import pandas as pd

from src.roadrisk_report import (MODEL_NAMES, N_ROWS, RULE, _bias_sentence, _honest, _rule_won,
                                 flag_errors, never_row, render, threshold, top_share)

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


def _report():
    row = {"pr_auc": .098, "roc_auc": .81, "poisson_deviance": .107, "predicted_over_actual": .92,
           "flagged": 50, "hits": 20, "false_alarms": 30, "misses": 40, "accidents_in_flagged": 25}
    table = {"never": never_row(np.array([1] * 15 + [0] * 985))}
    table.update({k: dict(row) for k in [RULE, *MODEL_NAMES]})
    table[RULE].update(pr_auc=.092, poisson_deviance=.142, predicted_over_actual=.74)
    table["Gradient boosting (Poisson)"]["pr_auc"] = .099
    rows = [{"road": 1, "km": 0, "day_type": i % 3, "block": i % 8, "n_days": 52, "actual": int(i == 3),
             "rule": .01, "model": .02, "p_any": .02, "flagged": i == 3, "rule_flagged": False}
            for i in range(N_ROWS)]
    return {"test_year": 2024, "first_year": 2015, "train_years": "2016-2023", "validation_year": 2023,
            "flag_share": .05, "seed": 0, "chosen": CHOSEN,
            "validation": {RULE: .080, "Poisson GLM": .082, "Random forest": .084,
                           "Gradient boosting (Poisson)": .083},
            "accidents_per_year": {"2021": 974, "2022": 1022, "2023": 1072, "2024": 1154},
            "all_injury_rule": {"pr_auc": .235, "random": .033},
            "table": table, "gain_vs_rule": {"mean": .006, "ci95": [.002, .010]},
            "best_on_test": {"name": "Gradient boosting (Poisson)",
                             "gain_vs_chosen": {"mean": .0008, "ci95": [-.001, .003]}},
            "concentration": {"share_of_segments": .1, "share_of_accidents": .4, "years": "2015-2023"},
            "rows": rows,
            "sample": {"n": N_ROWS, "with_accident": 1, "accidents": 1, "model_sum": .6, "rule_sum": .3,
                       "flagged": 1, "false_alarms": 0, "misses": 0, "quiet_correct": 29},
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
    assert "קשות וקטלניות" in page and "בחרנו ב-Random forest" in page
    assert "6.5×" in page                                           # 0.098 / 0.015, times random
    assert "{" not in page.split("<style>")[1].split("</style>")[1]   # no unformatted placeholder
    assert render(copy.deepcopy(rep)) == page                        # render does not change the report
