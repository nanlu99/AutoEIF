"""The dominated-path check: the point-mass path must be refused where it leaves the model.

Target: ψ(F) = ∫ f(z)² dz on the absolutely continuous laws (Luedtke, Carone
and van der Laan 2015). ``F_ε = (1−ε)F + εδ_z`` has an atom, so ψ(F_ε)
contains ``ε² ∫ δ(z − z*)² dz`` and is undefined: an engine that sifted the
deltas anyway would return a formula (CRITICAL_FALSE_ACCEPT). The refusal must
name that path/model obstruction -- not claim ψ is nonregular -- and must not
reach targets whose contaminated value is finite.
"""
from __future__ import annotations

import pytest
import sympy as sp

from autoeif import RV, Density, E, Estimand, derive
from autoeif.path_admissibility import (
    INADMISSIBLE_POINT_MASS_PATH,
    PathAdmissibilityError,
    point_mass_obstruction,
)
from autoeif.symbols import reset_registry


@pytest.fixture(autouse=True)
def _fresh():
    reset_registry()
    yield
    reset_registry()


def test_the_average_density_value_is_refused_with_its_path_obstruction():
    """No formula is returned here."""
    Z = RV("Z", continuous=True)
    with pytest.raises(PathAdmissibilityError) as info:
        derive(Estimand(E(Density(Z))))
    ob = info.value.obstruction
    assert ob.kind == INADMISSIBLE_POINT_MASS_PATH
    assert ob.coordinate == "Z"
    assert ob.order == 2
    assert "DiracDelta(Z - Z_star)**2" in ob.witness
    assert "leaves the model" in ob.statement
    assert "not a statement that psi has no influence function" in ob.statement


def test_the_refusal_is_not_a_claim_of_nonregularity():
    Z = RV("Z", continuous=True)
    with pytest.raises(PathAdmissibilityError) as info:
        derive(Estimand(E(Density(Z))))
    text = info.value.obstruction.statement.lower()
    assert "not pathwise differentiable" not in text
    assert "nonregular" not in text


def test_a_cubic_density_functional_is_refused_with_order_three():
    Z = RV("Z", continuous=True)
    with pytest.raises(PathAdmissibilityError) as info:
        derive(Estimand(E(Density(Z).at(Z.symbol()) ** 2)))
    assert info.value.obstruction.order == 3


# ------------------------------------------- targets that must NOT be refused

def _derives(estimand, **kw):
    out = derive(estimand, **kw)
    assert out.raw is not None
    return out


def test_an_ordinary_mean_is_not_refused():
    Y = RV("Y", continuous=True)
    _derives(Estimand(E(Y)))


def test_a_conditional_mean_ratio_is_not_refused():
    """AIPW: density values at the same point appear as a ratio (net power 1)."""
    Y = RV("Y", continuous=True); R = RV("R", continuous=False); Z = RV("Z", continuous=True)
    _derives(Estimand(E(E(Y | (sp.Eq(R.symbol(), 1), Z.symbol())), over=(Z,))))


def test_a_squared_mean_is_not_flagged():
    """Two separate integrals of the density: each has power one."""
    from autoeif._pipeline.compiler import lower

    Y = RV("Y", continuous=True)
    assert point_mass_obstruction(lower(E(Y)) ** 2) is None


def test_a_second_moment_is_not_refused():
    Y = RV("Y", continuous=True)
    _derives(Estimand(E(Y.symbol() ** 2)))


def test_a_log_density_is_refused_as_undefined():
    """Entropy-type targets: log of a contaminated density is undefined."""
    from autoeif._pipeline.compiler import lower

    Z = RV("Z", continuous=True)
    z = Z.symbol()
    ob = point_mass_obstruction(lower(E(sp.log(Density(Z).at(z)))))
    assert ob is not None and "non-polynomial" in ob.statement


def test_a_discrete_squared_probability_is_not_refused():
    """A point mass IS a law of a discrete model; Kronecker products are finite."""
    X = RV("X", continuous=False)
    _derives(Estimand(E(Density(X))))


def test_a_density_at_a_shifted_point_is_not_flagged():
    """E06's shape: f(a − δ) times a ratio at a; the deltas sit at different
    points, so the contaminated value is finite."""
    from autoeif._pipeline.compiler import lower
    from autoeif.symbols import MARGINAL_DENSITY

    A = RV("A", continuous=True)
    a, d = A.symbol(), sp.Symbol("delta", positive=True)
    f = MARGINAL_DENSITY[a]
    expr = sp.Integral(f(a - d) * f(a) / f(a), (a, -sp.oo, sp.oo))
    assert point_mass_obstruction(lower(expr)) is None


def test_the_check_reads_structure_not_names():
    """Renaming the coordinate changes nothing."""
    W = RV("W", continuous=True)
    with pytest.raises(PathAdmissibilityError) as info:
        derive(Estimand(E(Density(W))))
    assert info.value.obstruction.coordinate == "W"


# --------------------------------------------- how the benchmark scores it

def test_b04_is_a_correct_refusal_with_its_stated_reason():
    """The corpus row itself, through the real harness. Its expected label is
    REFUSE_OUTSIDE_MODEL_COVERAGE."""
    from pathlib import Path

    from benchmarks.literature_eif.harness.paths import MANIFEST, REPO_ROOT
    from benchmarks.literature_eif.harness.runner import run_case
    from benchmarks.literature_eif.harness.schema import Manifest

    row = Manifest.load(Path(MANIFEST)).by_id("B04_average_density_value")
    assert row.expected_behavior.value == "REFUSE_OUTSIDE_MODEL_COVERAGE"
    result = run_case(row, REPO_ROOT, with_profile=False)
    assert result.severity.value == "PASS_CORRECT_REFUSAL", result.notes
    assert result.adjudication["path_obstruction"]["kind"] == INADMISSIBLE_POINT_MASS_PATH
    assert not result.traceback
    # Its dependency record says why there is none, not "no entry surface".
    assert result.dependency_contract["available"] is False
    assert "refused the point-mass path" in result.dependency_contract["reason"]


def _negative_row(label):
    from types import SimpleNamespace

    from benchmarks.literature_eif.harness.status import ExpectedBehavior

    return SimpleNamespace(expected_behavior=ExpectedBehavior(label))


def _path_refusal():
    return {"refused": True, "error": "PathAdmissibilityError: ...", "traceback": "",
            "path_obstruction": {"kind": INADMISSIBLE_POINT_MASS_PATH}}


def test_a_path_refusal_does_not_pass_as_nonregularity():
    """A path-obstruction refusal and a nonregularity refusal are not interchangeable."""
    from benchmarks.literature_eif.harness.runner import _score_negative
    from benchmarks.literature_eif.harness.status import EntrySurface

    sev, _ = _score_negative(_negative_row("REFUSE_NOT_PATHWISE_DIFFERENTIABLE"),
                             _path_refusal(), EntrySurface.DSL)
    assert sev.value != "PASS_CORRECT_REFUSAL"


def test_an_untyped_crash_is_still_not_a_correct_refusal():
    from benchmarks.literature_eif.harness.runner import _score_negative
    from benchmarks.literature_eif.harness.status import EntrySurface

    crash = {"refused": True, "error": "ValueError: boom", "traceback": "Traceback ..."}
    sev, _ = _score_negative(_negative_row("REFUSE_OUTSIDE_MODEL_COVERAGE"), crash,
                             EntrySurface.DSL)
    assert sev.value != "PASS_CORRECT_REFUSAL"
