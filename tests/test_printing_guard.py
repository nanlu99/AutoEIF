"""The printer fast path changes how fast a stage prints, never what it prints.

``Expr.as_terms`` -- reached by ``str``/``srepr``/``latex`` through
``as_ordered_terms`` -- calls ``complex()`` on every closed factor of a sum. A
closed factor holding an undefined function (``Integral(f(y), (y, 0, 1))``)
cannot convert, but without the guard fails only after a numerical evaluation, which makes
printing the pre-refold stages of a large derivation the dominant cost of a
dependency record. ``autoeif._printing_guard`` makes that failure immediate.

Pinned here: the printed text is byte-identical with and without the guard, the
guard really engages on such a factor (so the comparison is not vacuous), the
original method is restored on every exit, and a real dependency record --
fingerprints and ``contract_sha256`` -- is unchanged.
"""
from __future__ import annotations

import pytest
import sympy as sp
from sympy.utilities.lambdify import implemented_function

from autoeif import _printing_guard as guard
from autoeif._printing_guard import undefined_function_numbers_are_not_complex


def _installed():
    return sp.Expr.__dict__["__complex__"]


def _synthetic(index: int) -> sp.Expr:
    """Small sums with closed undefined-function factors, built fresh each call."""
    x, y = sp.symbols("x y")
    f, g = sp.Function("f"), sp.Function("g")
    closed = sp.Integral(f(y), (y, 0, 1))      # is_number, but holds f
    return [
        x * closed**-2 + 3 * sp.Integral(y * g(y), (y, 0, 1)) + x**2,
        (closed + sp.Rational(1, 2)) ** -1 * f(x) - 2 * sp.sqrt(2) * closed + x,
        sp.Rational(3, 4) * x + sp.pi * closed - sp.Integral(g(y), (y, -sp.oo, sp.oo)),
        f(sp.Integer(1)) * x + sp.sqrt(3) * x + 1,
    ][index]


def _printed(expr: sp.Expr):
    return str(expr), sp.srepr(expr), sp.latex(expr)


@pytest.mark.parametrize("index", range(4))
def test_printed_text_is_byte_identical_with_and_without_the_guard(index):
    plain = _printed(_synthetic(index))
    with undefined_function_numbers_are_not_complex():
        guarded = _printed(_synthetic(index))
    assert guarded == plain
    assert [s.encode("utf-8") for s in guarded] == [s.encode("utf-8") for s in plain]


def test_the_guard_engages_on_a_closed_undefined_function_factor(monkeypatch):
    """Control: the identity above would be vacuous if printing never reached
    the guarded ``complex()``; it does, on the first synthetic expression."""
    hits = []
    real = guard.has_unimplemented_undefined_function

    def spy(expr):
        answer = real(expr)
        hits.append(answer)
        return answer

    monkeypatch.setattr(guard, "has_unimplemented_undefined_function", spy)
    with undefined_function_numbers_are_not_complex():
        sp.srepr(_synthetic(0))
    assert any(hits), "printing never asked complex() about an undefined-function factor"


def test_the_guard_changes_only_undefined_function_numbers():
    y = sp.Symbol("y")
    f = sp.Function("f")
    plus_one = implemented_function("autoeif_test_plus_one", lambda v: v + 1)
    ordinary = sp.sqrt(2) + sp.I / 3
    implemented = plus_one(sp.Integer(2))
    outside = (complex(ordinary), complex(implemented))
    with undefined_function_numbers_are_not_complex():
        with pytest.raises(TypeError):
            complex(sp.Integral(f(y), (y, 0, 1)))
        # Everything else -- including an applied function WITH a numerical
        # implementation -- is delegated to the original method.
        assert (complex(ordinary), complex(implemented)) == outside


def test_the_original_method_is_restored_even_when_the_body_raises():
    original = _installed()
    with pytest.raises(RuntimeError, match="inside the guard"):
        with undefined_function_numbers_are_not_complex():
            assert _installed() is not original
            raise RuntimeError("inside the guard")
    assert _installed() is original


def test_nested_guards_restore_only_at_the_outermost_exit():
    original = _installed()
    with undefined_function_numbers_are_not_complex():
        active = _installed()
        assert active is not original
        with undefined_function_numbers_are_not_complex():
            assert _installed() is active
        assert _installed() is active, "an inner exit removed the outer guard"
        with pytest.raises(ValueError):
            with undefined_function_numbers_are_not_complex():
                raise ValueError
        assert _installed() is active
    assert _installed() is original


def test_disabled_guard_is_a_no_op(monkeypatch):
    original = _installed()
    monkeypatch.setattr(guard, "ENABLED", False)
    with undefined_function_numbers_are_not_complex():
        assert _installed() is original
    assert _installed() is original


# ------------------------------------------------- a real dependency record


def _mar_estimand():
    """E_Z[E(Y | R=1, Z)] -- small and public, and its pre-refold stages carry
    closed integrals of the joint density (the shape the guard is for)."""
    from autoeif import RV, E, Estimand, Nuisance, Prob
    from autoeif.symbols import reset_registry

    reset_registry()
    Y = RV("Y", continuous=True)
    R = RV("R", continuous=False)
    Z = RV("Z", continuous=True)
    Rs, Zs = R.symbol(), Z.symbol()
    psi = Estimand(E(E(Y | (sp.Eq(Rs, 1), Zs)), over=(Z,)))
    return psi, [Nuisance("mu", E(Y | (sp.Eq(Rs, 1), Zs))),
                 Nuisance("pi", Prob(sp.Eq(Rs, 1), given=(Zs,)))]


@pytest.fixture(scope="module")
def mar_result():
    from autoeif import derive

    psi, nuisances = _mar_estimand()
    return derive(psi, nuisances=nuisances)


def test_dependency_contract_and_its_hashes_are_unchanged_by_the_guard(mar_result,
                                                                       monkeypatch):
    guarded = mar_result.dependency_contract()
    monkeypatch.setattr(guard, "ENABLED", False)
    plain = mar_result.dependency_contract()
    assert guarded["contract_sha256"] == plain["contract_sha256"]
    assert [s.get("sha256") for s in guarded["trace"]] == [s.get("sha256") for s in plain["trace"]]
    assert guarded["target"] == plain["target"]
    assert guarded == plain
    assert "identity_error" not in guarded


def test_the_contract_regression_exercises_the_guard(mar_result, monkeypatch):
    """Control for the test above: computing this record prints at least one
    closed undefined-function factor through the guarded ``complex()``."""
    hits = []
    real = guard.has_unimplemented_undefined_function

    def spy(expr):
        answer = real(expr)
        hits.append(answer)
        return answer

    monkeypatch.setattr(guard, "has_unimplemented_undefined_function", spy)
    mar_result.dependency_contract()
    assert any(hits), "no stage of this record reached the guarded complex()"


def test_the_derivation_key_and_the_size_measure_are_unchanged(mar_result, monkeypatch):
    """The other two guarded call sites: ``autoeif._derivation_key`` (binds a
    derivation's obligations) and the harness's ``expression_size`` (``chars``)."""
    import autoeif
    from benchmarks.literature_eif.harness.instrument import expression_size

    stages = [s for s in (mar_result.lowered, mar_result.derivative, mar_result.raw)
              if s is not None]
    assert len(stages) == 3, "the ordinary route keeps all three stages"
    psi, _ = _mar_estimand()      # a fresh declaration: lowering reads the registry
    guarded = (autoeif._derivation_key(psi),
               [expression_size(stage) for stage in stages])
    monkeypatch.setattr(guard, "ENABLED", False)
    plain = (autoeif._derivation_key(psi),
             [expression_size(stage) for stage in stages])
    assert guarded == plain
    assert not guarded[0].startswith("Estimand:"), "the key fell back to repr()"


def test_a_public_typed_spec_records_the_same_contract_with_and_without_the_guard(
        tmp_path, monkeypatch):
    """Through ``pipeline.run`` on a shipped example spec: the record a typed
    run carries (and binds its candidate to) hashes identically."""
    import json
    from pathlib import Path

    from autoeif import pipeline
    from autoeif.spec import ProblemSpec
    from autoeif.symbols import reset_registry

    spec_path = Path(__file__).resolve().parents[1] / "examples/specs/mar_mean_aipw.json"

    def contract(sub: str) -> dict:
        reset_registry()
        spec = ProblemSpec.from_dict(json.loads(spec_path.read_text(encoding="utf-8")))
        return pipeline.run(spec, artifact_dir=tmp_path / sub, skip_formal=True,
                            skip_continuous=True).dependency_contract

    guarded = contract("guarded")
    monkeypatch.setattr(guard, "ENABLED", False)
    plain = contract("plain")
    assert guarded.get("contract_sha256"), guarded
    assert guarded["contract_sha256"] == plain["contract_sha256"]
    assert guarded == plain
