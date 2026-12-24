"""Legal-path agreement: a point-mass derivative on a fixed-measure continuous target
is bound only if it equals the derivative along legal affine density paths.

B01 (continuous fixed reference population) records the fixed-measure
justification gap; B07 (discrete twin) does not. No Lean: the kernel call is
stubbed, so these test the symbolic derivation layer and its gate only.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from run_literature_eif_benchmarks import load_manifest  # noqa: E402

from benchmarks.literature_eif.harness.runner import _derive_dsl, load_case  # noqa: E402


def _no_kernel(monkeypatch):
    from autoeif import pipeline
    from autoeif.formal.runner import LeanResult

    def unavailable(source, theorem, path, **kwargs):
        return LeanResult(status="UNAVAILABLE", theorem=theorem,
                          reason="legal-path agreement wiring only; no kernel run")

    monkeypatch.setattr(pipeline, "check_artifact", unavailable)


def _lifted(prefix, tmp_path):
    from autoeif.lift import lift_dsl_estimand, run_lifted

    row = next(r for r in load_manifest().rows if r.benchmark_id.startswith(prefix))
    derived = _derive_dsl(load_case(row))
    res = derived["eif_result"]
    lift = lift_dsl_estimand(derived["bundle"].estimand,
                             density_bindings=dict(res.density_bindings or {}))
    return derived, run_lifted(lift, skip_formal=False, artifact_dir=tmp_path,
                               skip_continuous=True)


def test_requires_legal_path_only_for_a_fixed_measure_gap():
    from types import SimpleNamespace

    from autoeif._pipeline.engine import JUSTIFICATION_GAP, OPEN_CONDITION
    from autoeif.legal_path_agreement import requires_legal_path

    gap = SimpleNamespace(origin="fixed_measure_provenance", kind=JUSTIFICATION_GAP)
    assert requires_legal_path([gap])
    assert not requires_legal_path([SimpleNamespace(origin="fixed_measure_provenance",
                                                    kind=OPEN_CONDITION)])
    assert not requires_legal_path([])


def test_b01_point_mass_derivative_agrees_with_the_legal_path_derivative(monkeypatch, tmp_path):
    _no_kernel(monkeypatch)
    derived, pres = _lifted("B01_", tmp_path)
    legality = pres.path_legality
    assert legality["status"] == "AGREES", legality
    assert legality["trusted_symbolic_step"] is True and legality["lean_proved"] is False
    binding = pres.retained_derivative_binding
    assert binding["bound"], binding
    assert any("legal affine density paths" in c for c in binding["conditions"])
    assert pres.proof_scope.retained_derivative_binding == "BOUND"


def test_b07_discrete_twin_needs_no_legal_path_check(monkeypatch, tmp_path):
    _no_kernel(monkeypatch)
    _, pres = _lifted("B07_", tmp_path)
    assert pres.path_legality == {}
    assert pres.retained_derivative_binding["bound"]


def test_a_disagreeing_legal_path_derivative_refuses_the_binding(monkeypatch, tmp_path):
    import autoeif.compositional_path as cp

    real = cp.legal_path_action

    def doubled(source, *, context):
        representer, obligations = real(source, context=context)
        return 2 * representer, obligations

    monkeypatch.setattr(cp, "legal_path_action", doubled)
    _no_kernel(monkeypatch)
    _, pres = _lifted("B01_", tmp_path)
    assert pres.path_legality["status"] == "NOT_SHOWN"
    binding = pres.retained_derivative_binding
    assert binding["status"] == "REFUSED"
    assert "not legal" in binding["reason"]
    assert pres.proof_scope.retained_derivative_binding == "REFUSED"
    assert not pres.proof_scope.certified_eif_relative_to_compiled_derivative


def test_raw_ir_still_refuses_a_fixed_object():
    from autoeif._pipeline import compiler
    from autoeif.compositional_path import (
        CompositionalPathUnsupported,
        derive_compositional_dominated,
    )
    from autoeif.density_binding import raw_binding_scope, raw_context

    row = next(r for r in load_manifest().rows if r.benchmark_id.startswith("B01_"))
    with raw_binding_scope():
        bundle = load_case(row).build()
        lowered = compiler.lower(bundle.estimand.expr)
        with pytest.raises(CompositionalPathUnsupported, match="no captured density definition"):
            derive_compositional_dominated(lowered, context=raw_context())


# ------------------------------------------------ legal-path transforms

def _patch_legal(monkeypatch, transform):
    import autoeif.compositional_path as cp

    real = cp.legal_path_action

    def patched(source, *, context):
        representer, obligations = real(source, context=context)
        return transform(representer), obligations

    monkeypatch.setattr(cp, "legal_path_action", patched)


def test_a_mutated_point_mass_side_is_not_shown(monkeypatch, tmp_path):
    import autoeif

    real_derive = autoeif.derive

    def mutated(*args, **kwargs):
        result = real_derive(*args, **kwargs)
        if kwargs.get("refold") is False:
            result.raw = 3 * result.raw
        return result

    _no_kernel(monkeypatch)
    _, pres = _lifted("B01_", tmp_path)          # derive the case normally first
    monkeypatch.setattr(autoeif, "derive", mutated)
    from autoeif.legal_path_agreement import check

    row = next(r for r in load_manifest().rows if r.benchmark_id.startswith("B01_"))
    derived = _derive_dsl(load_case(row))
    bundle = derived["bundle"]
    assert check(bundle.estimand, bundle.nuisances).status == "NOT_SHOWN"


def test_a_constant_difference_agrees_up_to_a_p_constant(monkeypatch, tmp_path):
    import sympy as sp

    _patch_legal(monkeypatch, lambda r: r + sp.Symbol("c0"))
    _no_kernel(monkeypatch)
    _, pres = _lifted("B01_", tmp_path)
    assert pres.path_legality["status"] == "AGREES"
    assert "P-constant" in pres.path_legality["reason"]


def test_a_stray_free_coordinate_is_not_a_constant(monkeypatch, tmp_path):
    import sympy as sp

    _patch_legal(monkeypatch, lambda r: r + sp.Symbol("X", real=True))
    _no_kernel(monkeypatch)
    _, pres = _lifted("B01_", tmp_path)
    assert pres.path_legality["status"] == "NOT_SHOWN"
    assert pres.retained_derivative_binding["status"] == "REFUSED"


def test_an_exception_inside_the_check_fails_closed_without_crashing(monkeypatch, tmp_path):
    import autoeif.compositional_path as cp

    def broken(source, *, context):
        raise RuntimeError("engine blew up")

    monkeypatch.setattr(cp, "legal_path_action", broken)
    _no_kernel(monkeypatch)
    _, pres = _lifted("B01_", tmp_path)
    assert pres.path_legality["status"] == "UNSUPPORTED"
    assert "engine blew up" in pres.path_legality["reason"]
    assert pres.retained_derivative_binding["status"] == "REFUSED"
    assert pres.proof_scope.retained_derivative_binding == "REFUSED"


def test_a_restricted_model_is_not_covered_by_ambient_paths():
    from autoeif.legal_path_agreement import check

    result = check(object(), model_kind="factorized")
    assert result.status == "UNSUPPORTED" and "restricts the tangent set" in result.reason


def test_the_engine_refuses_an_undeclared_function():
    import sympy as sp

    from autoeif.compositional_path import CompositionalPathUnsupported, legal_path_representer
    from autoeif.density_binding import raw_binding_scope, raw_context

    with raw_binding_scope():
        x = sp.Symbol("X_undeclared_probe", real=True)
        with pytest.raises(CompositionalPathUnsupported):
            legal_path_representer(sp.Integral(sp.Function("g_undeclared")(x), (x, -sp.oo, sp.oo)),
                                   context=raw_context())


def test_registered_names_include_only_this_targets_fixed_objects():
    from types import SimpleNamespace

    import sympy as sp

    from autoeif import provenance
    from autoeif.pipeline import _registered_atom_names
    from autoeif.spec import ProblemSpec

    spec = ProblemSpec.from_dict({"estimand": {"kind": "mean", "of": "Y"},
                                  "model": {"kind": "nonparametric", "observation": ["Y"]}})
    head = provenance.register_fixed_atom("zz_unrelated_fixed", 1)
    try:
        y = sp.Symbol("Y")
        absent = SimpleNamespace(nuisances=(), density_bindings={}, lowered=y)
        present = SimpleNamespace(nuisances=(), density_bindings={}, lowered=head(y))
        assert "zz_unrelated_fixed" not in _registered_atom_names(absent, spec)
        assert "zz_unrelated_fixed" in _registered_atom_names(present, spec)
    finally:
        provenance.fixed_atoms().pop(head, None)
