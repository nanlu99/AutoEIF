"""Support-relative rational identities beyond the benchmark corpora.

Independent exact oracles use polynomial cancellation and dense matrix inversion;
acceptance still goes through the production support comparator and RationalDAG.
These are comparator examples, not claims of compiler or statistical coverage.
"""
from __future__ import annotations

import itertools

import pytest
import sympy as sp

from autoeif.rational_dag import RationalDAGLimits
from benchmarks.literature_eif.harness import compare as cmp


def interpolation():
    """A rational interpolant on a nonconsecutive, signed coordinate support."""
    z = sp.Symbol("Dose_star")
    levels = (-2, 1, 4)
    numerators = sp.symbols("n0:3")
    denominators = sp.symbols("d0:3", nonzero=True)
    basis = [sp.prod((z - w) / sp.Integer(v - w) for w in levels if w != v)
             for v in levels]
    auto = sum(n * p for n, p in zip(numerators, basis)) / sum(
        d * p for d, p in zip(denominators, basis))
    reference = sum(sp.KroneckerDelta(z, v) * n / d
                    for v, n, d in zip(levels, numerators, denominators))
    return auto, reference, {"Dose": levels}


def rank_one_solve(dimension):
    """Sherman--Morrison versus independent per-support dense inversion."""
    site, phase = sp.symbols("Site_star Phase_star")
    support = {"Phase": (0, 3, 5), "Site": (-1, 2)}  # deliberate coordinate order
    b = sp.Matrix(sp.symbols(f"b0:{dimension}"))
    diagonal = sp.diag(*(i + 2 for i in range(dimension)))
    u = sp.Matrix([site + i + 2 for i in range(dimension)])
    v = sp.Matrix([phase + i + 1 for i in range(dimension)])
    inverse_diagonal = sp.diag(*(sp.Rational(1, i + 2) for i in range(dimension)))
    db, du = inverse_diagonal * b, inverse_diagonal * u
    # Vary the output coordinate as well as the matrix dimension.
    index = dimension - 1
    auto = db[index] - du[index] * (v.dot(db)) / (1 + v.dot(du))
    reference = 0
    for phase_value, site_value in itertools.product(*support.values()):
        assignment = {phase: phase_value, site: site_value}
        matrix = (diagonal + u * v.T).subs(assignment)
        assert matrix.det() != 0
        oracle = (matrix.inv() * b)[index]
        reference += (sp.KroneckerDelta(phase, phase_value)
                      * sp.KroneckerDelta(site, site_value) * oracle)
    return auto, reference, support


BUILDERS = [interpolation, lambda: rank_one_solve(2), lambda: rank_one_solve(3)]
IDS = ["rational-interpolation", "rank-one-dimension-two", "rank-one-dimension-three"]


def exact_differences(auto, reference, support):
    """Oracle independent of atomisation, RationalDAG and comparator decisions."""
    coordinates = [sp.Symbol(f"{name}_star") for name in support]
    return [sp.cancel(sp.together((auto - reference).subs(dict(zip(coordinates, values)))))
            for values in itertools.product(*support.values())]


def compare(auto, reference, support, monkeypatch):
    # Route small examples through the SAME oversized-support fallback used by
    # larger outputs. Only the route selector changes, never arithmetic limits.
    monkeypatch.setattr(cmp, "_size", lambda _: 1_000_001)
    return cmp.compare_symbolic(auto, reference, discrete_support=support, deadline=1e12)


@pytest.mark.parametrize("builder", BUILDERS, ids=IDS)
def test_new_families_use_the_production_exact_support_path(builder, monkeypatch):
    auto, reference, support = builder()
    assert all(diff == 0 for diff in exact_differences(auto, reference, support))
    result = compare(auto, reference, support, monkeypatch)
    assert result.level.value == "B", result.detail
    assert result.stage == cmp.SUPPORT_CASE_SPLIT
    certificate = result.certificate
    assert certificate["method"] == cmp.RATIONAL_DAG_METHOD
    cases = len(list(itertools.product(*support.values())))
    assert certificate["cases"] == certificate["zero_differences"] == cases
    assert "all denominators in the original compared expressions are nonzero" in (
        " ".join(result.assumptions_used))


@pytest.mark.parametrize("builder", BUILDERS, ids=IDS)
@pytest.mark.parametrize("mutation", ["coefficient", "denominator"])
def test_independent_oracle_and_comparator_reject_wrong_rationals(
    builder, mutation, monkeypatch
):
    auto, reference, support = builder()
    wrong = (sp.Rational(1001, 1000) * reference if mutation == "coefficient"
             else reference / (sp.Symbol(f"{next(iter(support))}_star")**2 + 2))
    assert any(diff != 0 for diff in exact_differences(auto, wrong, support))
    result = compare(auto, wrong, support, monkeypatch)
    assert result.level.value == "E", result.detail
    assert not result.certificate
    assert "nonzero rational function" in result.detail


@pytest.mark.parametrize("builder", BUILDERS, ids=IDS)
def test_opaque_observation_and_work_budget_never_certify(builder, monkeypatch):
    auto, reference, support = builder()
    coordinate = sp.Symbol(f"{next(iter(support))}_star")
    opaque = sp.Function("UnknownConditionalMoment")(coordinate)
    result = compare(auto + opaque, reference + opaque, support, monkeypatch)
    assert result.level.value == "E" and not result.certificate
    assert "not an exact rational" in result.detail
    monkeypatch.setattr(cmp, "RATIONAL_DAG_LIMITS", RationalDAGLimits(nodes=1))
    result = compare(auto, reference, support, monkeypatch)
    assert result.level.value == "E" and not result.certificate
    assert "DAG node limit" in result.detail


def test_a_support_pole_never_certifies(monkeypatch):
    auto, reference, support = interpolation()
    coordinate = sp.Symbol("Dose_star")
    pole = sp.Pow(coordinate + 2, -1, evaluate=False)
    result = compare(auto + pole, reference, support, monkeypatch)
    assert result.level.value == "E" and not result.certificate
