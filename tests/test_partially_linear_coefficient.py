"""The partially linear coefficient E[Cov(X, Y | Z)] / E[Var(X | Z)] as an `expression` program.

On a nonparametric model it is a functional of P, and it equals theta when E[Y | X, Z] = theta X + g(Z).
Its efficient influence function is

    (X - E[X|Z]) {Y - E[Y|Z] - Psi (X - E[X|Z])} / E[(X - E[X|Z])^2].

The program is the one the translation prompt shows (``nl.EXPRESSION_RECIPES``) and
``docs/causal-examples.md`` prints. No network.
"""
from __future__ import annotations

import copy
import json
from fractions import Fraction as F
from pathlib import Path

import pytest

from autoeif import cli, nl, pipeline
from autoeif.formal.routes import select_route
from autoeif.numeric import DiscreteLaw, eval_ir, psi_evaluator
from autoeif.spec import ProblemSpec

REPO = Path(__file__).resolve().parents[1]
SPEC = nl.EXPRESSION_RECIPES["partially_linear_coefficient"]["spec"]


def _law(rows):
    total = sum(w for *_, w in rows)
    return DiscreteLaw(("Y", "X", "Z"), tuple(tuple(map(F, r[:3])) for r in rows), tuple(F(r[3], total) for r in rows))


#: Laws on which Var(Y | X, Z) varies and E[Y | X, Z] is not of the form theta X + g(Z).
LAWS = [
    _law([(0, 0, 0, 3), (2, 0, 0, 1), (1, 1, 0, 2), (4, 1, 0, 2), (0, 0, 1, 1), (3, 0, 1, 4), (1, 1, 1, 5), (2, 1, 1, 2)]),
    _law([(1, 0, 0, 2), (0, 1, 0, 3), (5, 2, 0, 1), (2, 0, 1, 4), (-1, 2, 1, 2), (3, 2, 1, 1), (0, 1, 1, 1)]),
]


def _mean(law, f, z=None):
    cells = [(row, w) for row, w in zip(law.support, law.probs) if z is None or row[2] == z]
    return sum(w * f(*row) for row, w in cells) / sum(w for _, w in cells)


@pytest.mark.parametrize("law", LAWS, ids=["first", "second"])
def test_the_candidate_is_the_textbook_influence_function(law, tmp_path):
    spec = ProblemSpec.from_dict(copy.deepcopy(SPEC))
    result = pipeline.run(spec, laws=[law], artifact_dir=tmp_path / "plm", skip_formal=True, skip_continuous=True)
    assert result.numerical is not None and result.numerical.status == "PASS", result.error
    assert result.verdict == pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY

    def rx(y, x, z):
        return x - _mean(law, lambda y, x, z: x, z)

    def ry(y, x, z):
        return y - _mean(law, lambda y, x, z: y, z)

    denominator = _mean(law, lambda *o: rx(*o) ** 2)
    psi = _mean(law, lambda *o: rx(*o) * ry(*o)) / denominator
    assert psi_evaluator(spec)(law) == psi != 0
    values = []
    for o in law.support:
        expected = rx(*o) * (ry(*o) - psi * rx(*o)) / denominator
        assert eval_ir(result.candidate_node, dict(zip("YXZ", o)), law) == expected
        values.append(expected)
    assert len(set(values)) > 2 and sum(w * v for w, v in zip(law.probs, values)) == 0
    assert select_route(spec, result.candidate_node) is None  # with Lean on: exit 10, no proof route


def test_a_description_ends_in_a_numerically_verified_report(monkeypatch, tmp_path, capsys):
    """`derive-report --ask`: the reply that follows the prompt's program runs to the verdict."""
    text = ("The slope of Y on X given Z, E[Cov(X, Y | Z)] / E[Var(X | Z)], on a nonparametric model with "
            "i.i.d. observations of (Y, X, Z). Assume E[Var(X | Z)] > 0.")
    monkeypatch.setattr(nl, "make_translator",
                        lambda provider, **kw: (lambda prompt: json.dumps({"status": "ok", "spec": SPEC})))
    code = cli.main(["derive-report", "--ask", text, "--yes", "--accept-semantic-risk", "--no-formal",
                     "--out-dir", str(tmp_path)])
    assert code == 10, capsys.readouterr().err
    report = json.loads((tmp_path / "report.json").read_text("utf-8"))
    check = report["numerical_verification"]
    assert report["verdict"] == "NUMERICALLY_VERIFIED_ONLY" and check["status"] == "PASS"
    assert len(check["laws"]) == 3 and not check.get("law_skips")


def test_the_documented_specification_is_the_one_in_the_prompt():
    page = (REPO / "docs" / "causal-examples.md").read_text("utf-8")
    section = page.split("\n## Partially linear coefficient\n", 1)[1].split("\n## ", 1)[0]
    assert json.loads(section.split("```json\n", 1)[1].split("```", 1)[0]) == SPEC
