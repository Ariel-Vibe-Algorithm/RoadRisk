"""Tests for src.roadrisk_report: the two errors and the submission page."""
import numpy as np

from src.roadrisk_report import CHOSEN, N_ROWS, RULE, flag_errors, never_row, render, threshold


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


def _report():
    row = {"pr_auc": .24, "roc_auc": .85, "poisson_deviance": .18, "predicted_over_actual": 1.11,
           "flagged": 50, "hits": 20, "false_alarms": 30, "misses": 40, "accidents_in_flagged": 25}
    table = {"never": never_row(np.array([1] * 60 + [0] * 940))}
    table.update({k: dict(row) for k in [RULE, "Poisson GLM", "Random forest", CHOSEN]})
    rows = [{"road": 1, "km": 0, "day_type": i % 3, "block": i % 8, "n_days": 52, "actual": int(i == 3),
             "rule": .01, "model": .02, "p_any": .02, "flagged": i == 3, "rule_flagged": False}
            for i in range(N_ROWS)]
    return {"train_years": "2021-2023", "flag_share": .05, "seed": 0, "chosen": CHOSEN,
            "validation_2023": {RULE: .23, "Poisson GLM": .236, "Random forest": .239, CHOSEN: .241},
            "table": table, "gain_vs_rule": {"mean": .007, "ci95": [.001, .013]},
            "gain_rf_vs_chosen": {"mean": .003, "ci95": [-.001, .006]}, "rows": rows,
            "sample": {"n": N_ROWS, "with_accident": 1, "accidents": 1, "model_sum": .6, "rule_sum": .3,
                       "flagged": 1, "false_alarms": 0, "misses": 0, "quiet_correct": 29},
            "whole": {"n": 1000, "with_accident": 60, "accidents": 70, "model_sum": 77.0, "rule_sum": 84.0,
                      "quiet_correct": 900}}


def test_page_has_the_four_required_parts():
    page = render(_report())
    assert page.startswith("<!DOCTYPE html>") and 'dir="rtl"' in page
    for part in ["1. שלושה מודלים", "2. המודל שבחרנו", "3. 30 שורות אקראיות", "4. ההסבר שלנו"]:
        assert part in page
    assert page.count("<tr><td class='c num'>") == N_ROWS          # the 30 rows
    assert "אזעקות שווא" in page and "החמצות" in page                # both errors
    assert "{" not in page.split("<style>")[1].split("</style>")[1]   # no unformatted placeholder
