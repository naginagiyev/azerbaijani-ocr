import pytest
import numpy as np
from azocr.eval import metrics
from azocr.decode.greedy import ctc_greedy

def test_nfc_makes_decomposed_letters_equal():
    stats = metrics.line_stats("ü", "ü")
    assert stats["char_errors"] == 0

def test_cer_is_micro_averaged():
    stats = [metrics.line_stats("a", "b"), metrics.line_stats("abcd", "abcd")]
    assert metrics.aggregate(stats)["cer"] == pytest.approx(1 / 5)

def test_no_lowercasing():
    assert metrics.line_stats("Ə", "ə")["char_errors"] == 1

def test_wer_on_whitespace_tokens():
    stats = metrics.line_stats("salam  dünya", "salam dunya")
    assert (stats["word_errors"], stats["words"]) == (1, 2)

def test_diacritics_substitution_and_deletion():
    assert metrics.line_stats("əla", "ala")["diacritic_errors"] == 1
    stats = metrics.line_stats("şəkər", "şəkr")
    assert (stats["diacritic_errors"], stats["diacritics"]) == (1, 3)

def test_diacritics_ignore_insertions():
    stats = metrics.line_stats("ə", "əə")
    assert (stats["diacritic_errors"], stats["char_errors"]) == (0, 1)

def test_card_diacritics_exclude_uppercase_except_dotted_i():
    stats = metrics.line_stats("Əİ", "AI")
    assert (stats["diacritics"], stats["card_diacritics"]) == (2, 1)

def test_punctuation_folding():
    ref, hyp = "«Salam» – dünya…", '"Salam" - dünya...'
    assert metrics.line_stats(ref, hyp)["char_errors"] > 0
    assert metrics.line_stats(ref, hyp, fold_punct=True)["char_errors"] == 0

def test_empty_reference():
    result = metrics.aggregate([metrics.line_stats("", "abc")])
    assert result["cer"] == 0.0

def test_bootstrap_ci_contains_estimate():
    refs = ["salam dünya", "əla", "kitab", "şəhər"] * 10
    hyps = ["salam dunya", "ala", "kitab", "şəhər"] * 10
    stats = [metrics.line_stats(r, h) for r, h in zip(refs, hyps)]
    low, high = metrics.bootstrap_ci(stats)
    assert low <= metrics.aggregate(stats)["cer"] <= high
    assert metrics.bootstrap_ci(stats, baseline_stats=stats) == (0.0, 0.0)

def test_score_has_strict_and_folded():
    result = metrics.score(["«a»"], ['"a"'], samples=10)
    assert result["strict"]["cer"] > 0 and result["folded"]["cer"] == 0

def test_confusions_count_substitutions():
    counts = metrics.confusions(["əla", "əl"], ["ala", "al"])
    assert counts[("ə", "a")] == 2

def test_ctc_greedy_collapses_repeats_and_blanks():
    itos = ["<blank>", "a", "b"]
    ids = [1, 1, 0, 1, 2, 2, 0, 0]
    logits = np.eye(3)[ids]
    assert ctc_greedy(logits, itos) == "aab"
