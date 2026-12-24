"""Constant-under-redraw folding preserves held values and marginal laws."""
from fractions import Fraction as F

import pytest
import sympy as sp

from autoeif import RV, pipeline
from autoeif.identities.expectation_recognition import _collapse_scalar_expectations
from autoeif.ir import UnsupportedConstruct, from_sympy
from autoeif.numeric import DiscreteLaw, eval_ir, psi_evaluator
from autoeif.spec import ProblemSpec
from autoeif.symbols import Expectation, Held, reset_registry


@pytest.fixture(autouse=True)
def _isolated_registry():
    reset_registry()
    yield
    reset_registry()


def _spec(x_name, y_name, reverse, power):
    x, y = ({"op": "coord", "name": name} for name in (x_name, y_name))
    held = y if power == 1 else {"op": "pow", "base": y, "power": power}
    inner = {"op": "expectation", "law": "P", "over": [x_name],
             "body": {"op": "add", "args": [x, held]}}
    observation = [y_name, x_name] if reverse else [x_name, y_name]
    return ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": {
            "version": 1, "definitions": {}, "body": {
                "op": "expectation", "law": "P", "over": observation,
                "body": {"op": "mul", "args": [x, inner]}}}},
        "model": {"kind": "nonparametric", "observation": observation,
                  "structured_assumptions": [{"kind": "iid"}, *[
                      {"kind": "discrete", "of": name} for name in observation]]},
    })


def _laws(x_name, y_name, reverse):
    points = tuple((F(x), F(y)) for x, y in ((-1, 1), (-1, 4), (2, 1), (2, 4)))
    coords = (x_name, y_name)
    if reverse:
        coords, points = (y_name, x_name), tuple((y, x) for x, y in points)
    return [DiscreteLaw(coords, points, tuple(F(w, 11) for w in weights))
            for weights in ((3, 1, 5, 2), (2, 5, 3, 1))]


@pytest.mark.parametrize("x_name,y_name,reverse,power", [
    ("X", "Y", False, 1), ("H", "W", True, 2),
], ids=["nested-marginal-redraw", "renamed-reordered-held-square"])
@pytest.mark.parametrize("refold", [True, False], ids=["compact", "raw"])
def test_public_marginal_redraw_matches_independent_oracle(
        tmp_path, x_name, y_name, reverse, power, refold):
    spec = _spec(x_name, y_name, reverse, power)
    laws = _laws(x_name, y_name, reverse)
    result = pipeline.run(spec, refold=refold, laws=laws, artifact_dir=tmp_path,
                          skip_formal=True, skip_continuous=True)
    assert result.candidate_node is not None and result.derivative_node is not None, result.error
    assert result.numerical is not None and result.numerical.status == "PASS", result.error
    assert result.verdict == pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY
    target = psi_evaluator(spec)
    for law in laws:
        rows = [dict(zip(law.coords, point)) for point in law.support]
        mx = sum((p * row[x_name] for row, p in zip(rows, law.probs)), F(0))
        cross = sum((p * row[x_name] * row[y_name] ** power
                     for row, p in zip(rows, law.probs)), F(0))
        assert target(law) == mx ** 2 + cross
        expected = [2 * mx * (row[x_name] - mx) + row[x_name] * row[y_name] ** power - cross
                    for row in rows]
        candidate = [eval_ir(result.candidate_node, row, law) for row in rows]
        derivative = [eval_ir(result.derivative_node, row, law) for row in rows]
        assert candidate == expected
        assert sum((p * value for p, value in zip(law.probs, candidate)), F(0)) == 0
        # A derivative representer is defined up to constants on mean-zero
        # directions; compare its pairings rather than imposing centering.
        for index in range(len(rows) - 1):
            assert derivative[index] - derivative[-1] == expected[index] - expected[-1]
        # Conditioning instead of holding changes this target on these laws.
        conditional_square = F(0)
        for level in {row[y_name] for row in rows}:
            mass = sum((p for row, p in zip(rows, law.probs) if row[y_name] == level), F(0))
            mean = sum((p * row[x_name] for row, p in zip(rows, law.probs)
                        if row[y_name] == level), F(0)) / mass
            conditional_square += mass * mean ** 2
        assert conditional_square != mx ** 2


def test_held_only_body_collapses_but_mixed_redraw_body_keeps_its_law():
    x, y = (RV(name, continuous=False).symbol() for name in ("X", "Y"))
    constant = Expectation(y ** 2 + 3, Held(y))
    assert _collapse_scalar_expectations(constant) == y ** 2 + 3
    mixed = Expectation(x * y, Held(y))
    assert _collapse_scalar_expectations(mixed) == mixed
    nested = Expectation(mixed)
    assert _collapse_scalar_expectations(nested) == nested
    with pytest.raises(UnsupportedConstruct, match="held parameter"):
        from_sympy(mixed)


def test_live_alias_keeps_its_envelope_and_avoids_inner_coordinate_capture():
    x, y = (RV(name, continuous=False).symbol() for name in ("X", "Y"))
    alias = sp.Dummy("held_value", real=True)
    inner = Expectation(alias * x)
    outer = Expectation(inner, Held(alias, y))
    # Removing Held and replacing alias by Y would turn E[alias*X] into
    # E[Y*X], redrawing the enclosing Y and changing the marginal product.
    assert _collapse_scalar_expectations(outer) == outer
    assert _collapse_scalar_expectations(Expectation(alias, Held(alias, y))) == (
        Expectation(alias, Held(alias, y)))
