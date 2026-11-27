import pytest

from ocrx import score


def test_recognition_matches_starter_notebook():
    m = score.recog("The cat sat", "The cat")
    assert m["wer"] == pytest.approx(1 / 3)
    assert (m["prec"], m["rec"]) == (1.0, pytest.approx(2 / 3))
    assert m["f1"] == pytest.approx(0.8)


def test_recognition_normalizes_case_and_space():
    assert score.recog("Hello   World", "hello world")["cer"] == 0.0


def test_empty_prediction_scores_zero():
    m = score.recog("a b", "")
    assert (m["prec"], m["rec"], m["f1"], m["wer"]) == (0.0, 0.0, 0.0, 1.0)


def test_empty_reference_raises():
    with pytest.raises(ValueError):
        score.recog("  ", "x")


def test_covered_recall():
    assert score.rcov(["alpha", "beta"], "beta gamma") == 0.5
    assert score.rcov([], "x") is None


def test_loop_detection():
    assert score.looped("a b c d e f g h " * 3, None)
    assert not score.looped("a b c d e f g h " * 2, None)
    assert score.looped("short", 2048)


def test_damage_cost_is_paired_mean():
    assert score.dcost([0.9, 0.8], [0.6, 0.8]) == pytest.approx(0.15)


def test_bootstrap_ci_brackets_mean():
    lo, hi = score.ci95([0.0, 1.0] * 50)
    assert lo < 0.5 < hi
