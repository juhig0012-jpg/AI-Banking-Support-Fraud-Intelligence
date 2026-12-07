import pytest

from config import POLICIES_DIR
from evaluate import EVAL_QUESTIONS, hit_at_k, intent_accuracy


def test_intent_accuracy():
    assert intent_accuracy(["a", "b", "c", "d"], ["X", "Y", "X", "X"], lambda q: "X") == 0.75


def test_hit_at_k():
    r = [["p1", "p2"], ["p3", "p1"], ["p4", "p5"]]
    assert hit_at_k(r, ["p1", "p1", "p1"], 1) == pytest.approx(1 / 3)
    assert hit_at_k(r, ["p1", "p1", "p1"], 2) == pytest.approx(2 / 3)


def test_eval_questions_reference_real_policies():
    names = {p.name for p in POLICIES_DIR.glob("*.txt")}
    assert len(EVAL_QUESTIONS) >= 24 and {f for _, f in EVAL_QUESTIONS} == names
