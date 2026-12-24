"""Bounded mixed replay retains current-P compact semantics, not raw captures."""
import json
import subprocess
import sys
from fractions import Fraction as F

import pytest

from autoeif.ir import (
    Add,
    CondExp,
    Expectation,
    Mul,
    Obs,
    Pow,
    RawBound,
    RawIntegral,
    candidate_hash,
    raw_from_json,
    raw_to_json,
)
from autoeif.numeric import DiscreteLaw, eval_ir


def _law():
    return DiscreteLaw(
        ("X", "Y"), ((F(0), F(1)), (F(0), F(4)), (F(2), F(1)), (F(2), F(4))),
        (F(1, 10), F(2, 10), F(3, 10), F(4, 10)))


def _compact():
    return Add((Obs("X"), Expectation(Pow(CondExp(Obs("Y"), ("X",)), 2))))


def test_compact_average_replays_with_independent_finite_sum():
    law = _law()
    node = _compact()
    saved = raw_to_json(node)
    decoded = raw_from_json(saved)
    assert candidate_hash(decoded) == candidate_hash(node)
    # Direct conditional-cell sums, independent of the IR evaluator.
    expected_scalar = F(3, 10) * F(3) ** 2 + F(7, 10) * F(19, 7) ** 2
    for row in law.support:
        observation = dict(zip(law.coords, row))
        assert eval_ir(decoded, observation, law) == row[0] + expected_scalar


def test_mixed_siblings_replay_without_double_weighting():
    compact = Expectation(Mul((Obs("X"), CondExp(Pow(Obs("Y"), 2), ("X",)))))
    raw = RawIntegral("b", "X", "counting", RawBound("b", "X"),
                      finite_domain=(F(0), F(2)))
    node = Add((compact, raw))
    replayed = raw_from_json(raw_to_json(node))
    law = _law()
    direct = sum((p * x * y ** 2 for (x, y), p in zip(law.support, law.probs)), F(0))
    assert eval_ir(replayed, {"X": F(0), "Y": F(1)}, law) == direct + 2
    assert candidate_hash(replayed) == candidate_hash(node)


def test_compact_replay_survives_fresh_interpreter():
    code = """import sys
from fractions import Fraction as F
from autoeif.ir import raw_from_json, candidate_hash
from autoeif.numeric import DiscreteLaw, eval_ir
n = raw_from_json(sys.stdin.read())
p = DiscreteLaw(('X','Y'), ((F(0),F(1)),(F(0),F(4)),(F(2),F(1)),(F(2),F(4))),
                (F(1,10),F(2,10),F(3,10),F(4,10)))
print(candidate_hash(n))
print(eval_ir(n, {'X':F(2),'Y':F(1)}, p))
"""
    node = _compact()
    completed = subprocess.run(
        [sys.executable, "-c", code], input=raw_to_json(node),
        capture_output=True, text=True, check=True, timeout=60)
    digest, value = completed.stdout.splitlines()
    assert digest == candidate_hash(node)
    assert F(value) == 2 + F(3, 10) * 9 + F(7, 10) * F(19, 7) ** 2


@pytest.mark.parametrize("op", [Expectation, lambda body: CondExp(body, ("X",))])
def test_compact_replay_refuses_outer_raw_captures(op):
    captured = RawIntegral("b", "X", "counting", op(RawBound("b", "X")),
                           finite_domain=(F(0), F(2)))
    with pytest.raises(ValueError, match="closed compact body"):
        raw_to_json(captured)
    # Even a well-bound outer lexical variable must not enter the compact
    # cache contract through a hand-edited replay payload.
    record = json.loads(raw_to_json(RawIntegral(
        "b", "X", "counting", RawBound("b", "X"), finite_domain=(F(0), F(2)))))
    record["node"]["body"] = {
        "op": "expectation", "law": "P", "body": record["node"]["body"]}
    with pytest.raises(ValueError, match="closed compact body"):
        raw_from_json(json.dumps(record))


@pytest.mark.parametrize("mutation", [
    "law", "given_string", "given_bad_name", "given_empty", "given_duplicate",
    "given_digit_leading", "extra", "hash",
])
def test_compact_replay_rejects_changed_semantics(mutation):
    record = json.loads(raw_to_json(CondExp(Obs("Y"), ("X",))))
    if mutation == "law":
        record["node"]["law"] = "Q"
    elif mutation == "given_string":
        record["node"]["given"] = "X"
    elif mutation == "given_bad_name":
        record["node"]["given"] = ["X Y"]
    elif mutation == "given_empty":
        record["node"]["given"] = []
    elif mutation == "given_duplicate":
        record["node"]["given"] = ["X", "X"]
    elif mutation == "given_digit_leading":
        record["node"]["given"] = ["1X"]
    elif mutation == "extra":
        record["node"]["held"] = ["Y"]
    else:
        record["sha256"] = "0" * 64
    with pytest.raises(ValueError):
        raw_from_json(json.dumps(record))
