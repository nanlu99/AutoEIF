"""A new primitive composition through the public compiler.

Chosen directly from supported arithmetic/definition/conditional/fixed-law
primitives:

  m_P(x) = E_P[Y | X=x], mu_P = E_P[Y],
  Psi(P) = (E_P[m_P(X)^3] + E_Q[(m_P(X)-mu_P)^2]) / (1+mu_P^2).

Q is fixed with masses (1/4, 3/4) on X=(0,1). All checks here are exact
finite-law evidence, not a differentiability or formal proof.
"""
from fractions import Fraction

import sympy as sp

import autoeif
from autoeif import pipeline, target_lower
from autoeif.ir import Add, Const, Expectation, Mul, Obs
from autoeif.numeric import DiscreteLaw, eval_ir, psi_evaluator
from autoeif.spec import ProblemSpec
from autoeif.target_eval import evaluate_target

F = Fraction
Q = {F(0): F(1, 4), F(1): F(3, 4)}


def _ref(name):
    return {"op": "ref", "name": name}


def _power(body, exponent):
    return {"op": "pow", "base": body, "power": exponent}


def _specification(discrete=True):
    assumptions = [{"kind": "iid"}]
    if discrete:
        assumptions.append({"kind": "discrete", "of": "X"})
    definitions = {
        "m": {"op": "conditional_expectation", "law": "P", "given": ["X"],
              "body": {"op": "coord", "name": "Y"}},
        "mu": {"op": "expectation", "law": "P", "over": ["Y"],
               "body": {"op": "coord", "name": "Y"}},
        "cubic": {"op": "expectation", "law": "P", "over": ["X"],
                  "body": _power(_ref("m"), 3)},
        "loss": {"op": "expectation", "law": "Q", "over": ["X"],
                 "body": _power({"op": "sub", "args": [_ref("m"), _ref("mu")]}, 2)},
    }
    return ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": {
            "version": 1, "definitions": definitions,
            "laws": {"Q": {"kind": "fixed_finite", "coordinates": ["X"],
                            "support": [[0], [1]], "weights": ["1/4", "3/4"]}},
            "body": {"op": "div", "args": [
                {"op": "add", "args": [_ref("cubic"), _ref("loss")]},
                {"op": "add", "args": [{"op": "const", "value": 1},
                                          _power(_ref("mu"), 2)]}]}}},
        "model": {"kind": "nonparametric", "observation": ["X", "Y"],
                  "structured_assumptions": assumptions},
    })


def _laws():
    support = tuple((F(x), F(y)) for x, y in ((0, 1), (0, 4), (1, 1), (1, 4)))
    return (
        DiscreteLaw(("X", "Y"), support,
                    (F(1, 10), F(2, 5), F(3, 10), F(1, 5)), "conditional-asymmetry"),
        DiscreteLaw(("X", "Y"), support,
                    (F(1, 5), F(1, 5), F(1, 5), F(2, 5)), "changed-parent-mass"),
        DiscreteLaw(("X", "Y"), support, (F(1, 4),) * 4, "changed-current-mean"),
    )


def _oracle(law):
    """Direct cell sums; no target visitor, symbolic compiler or numeric helper."""
    masses = {x: sum((p for (cell, _), p in zip(law.support, law.probs) if cell == x), F(0))
              for x in Q}
    means = {x: sum((p * y for (cell, y), p in zip(law.support, law.probs) if cell == x), F(0))
             / masses[x] for x in Q}
    mu = sum((p * y for (_, y), p in zip(law.support, law.probs)), F(0))
    cubic = sum((masses[x] * means[x] ** 3 for x in Q), F(0))
    loss = sum((Q[x] * (means[x] - mu) ** 2 for x in Q), F(0))
    offset = sum((Q[x] * (means[x] - mu) for x in Q), F(0))
    numerator, denominator = cubic + loss, 1 + mu**2
    gradient = []
    for x, y in law.support:
        m = means[x]
        # Differentiate the stated cell-sum definition: the cubic has both a
        # conditional-mean derivative and a moving outer P mass. Q masses stay
        # fixed, while the conditional means and shared mu in its loss move.
        dcubic = 3 * m**2 * (y - m) + m**3 - cubic
        dloss = 2 * Q[x] / masses[x] * (m - mu) * (y - m) - 2 * offset * (y - mu)
        ddenominator = 2 * mu * (y - mu)
        gradient.append((dcubic + dloss) / denominator
                        - numerator * ddenominator / denominator**2)
    frozen_coefficient = -2 * offset / denominator - 2 * mu * numerator / denominator**2
    return numerator / denominator, gradient, (mu, cubic, loss, frozen_coefficient)


def test_hand_oracle_is_nonvacuous_and_changes_with_current_law():
    first, second, third = _laws()
    target, gradient, (mu, cubic, loss, frozen_coefficient) = _oracle(first)
    assert (mu, cubic, loss, target) == (F(14, 5), F(3122, 125), F(9, 25), F(3167, 1105))
    assert _oracle(second)[0] == F(9001, 3536)
    assert _oracle(third)[0] == F(125, 58)
    assert sum((p * g for p, g in zip(first.probs, gradient)), F(0)) == 0
    frozen = [frozen_coefficient * (y - mu) for _, y in first.support]
    assert frozen != gradient and any(gradient)
    assert sum((p * g for p, g in zip(first.probs, frozen)), F(0)) == 0


def test_new_composition_traverses_real_lowering_and_matches_independent_oracle(
    monkeypatch, tmp_path,
):
    lowered, differentiated = [], []
    real_lower, real_diff = target_lower.lower, autoeif._diff

    def record_lower(node):
        expression = real_lower(node)
        lowered.append(expression)
        return expression

    def record_diff(expression):
        differentiated.append(expression)
        return real_diff(expression)

    # Wrappers record actual compiler traversal and call the real functions.
    monkeypatch.setattr(target_lower, "lower", record_lower)
    monkeypatch.setattr(autoeif, "_diff", record_diff)
    spec, laws = _specification(), _laws()
    result = pipeline.run(spec, laws=list(laws), artifact_dir=tmp_path,
                          skip_formal=True, skip_continuous=True)
    assert spec.estimand.kind == "expression"
    assert result.numerical is not None, result.error
    assert result.numerical.status == "PASS", result.numerical.to_dict()
    assert result.verdict == pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY
    assert result.candidate_node is not None and result.candidate_sha
    assert result.derivative_node is not None and result.derivative_sha
    assert lowered and any(expression.has(sp.Integral) for expression in lowered)
    assert differentiated and any(expression.has(sp.Integral) for expression in differentiated)
    program = spec.estimand.params["program"]
    for law in laws:
        value, gradient, _ = _oracle(law)
        assert evaluate_target(program, law) == value
        assert psi_evaluator(spec)(law) == value
        cache = {}
        actual = [eval_ir(result.candidate_node, {"X": x, "Y": y}, law, cache=cache)
                  for x, y in law.support]
        assert actual == gradient, law.label


def test_freezing_conditional_definition_is_refuted_without_a_centring_failure(tmp_path):
    law = _laws()[0]
    _, good, (mu, _, _, coefficient) = _oracle(law)
    frozen = Mul((Const(coefficient), Add((Obs("Y"),
                  Mul((Const(F(-1)), Expectation(Obs("Y"))))))))
    wrong = [coefficient * (y - mu) for _, y in law.support]
    assert wrong != good
    assert sum((p * g for p, g in zip(law.probs, wrong)), F(0)) == 0
    result = pipeline.run(_specification(), laws=[law], artifact_dir=tmp_path,
                          skip_formal=True, skip_continuous=True, candidate_override=frozen)
    assert result.numerical is not None, result.error
    assert result.numerical.status == "FAIL", result.numerical.to_dict()
    assert result.verdict != pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY


def test_fixed_conditional_point_values_require_declared_discrete_semantics(tmp_path):
    spec = _specification(discrete=False)
    result = pipeline.run(spec, laws=[_laws()[0]], artifact_dir=tmp_path,
                          skip_formal=True, skip_continuous=True)
    assert result.verdict not in {pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY,
                                  pipeline.Verdict.FORMALLY_VERIFIED}
    assert "discrete" in result.error.lower(), result.to_dict()
    assert "Q" in spec.estimand.params["program"].describe()
