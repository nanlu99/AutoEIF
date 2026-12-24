"""The explicit dominated result keeps source, density and derivative separate."""
import json
from dataclasses import FrozenInstanceError, replace
from fractions import Fraction

import numpy as np
import pytest

from autoeif import RV, Density, E, Estimand, derive
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.lean_codegen import LeanRenderError, lean_expr
from autoeif.formal.runner import STANDARD_AXIOMS, check_artifact
from autoeif.ir import Add, Const, Mul, Obs, Pow, candidate_hash
from autoeif.ir import Density as IRDensity
from autoeif.numeric_continuous import build_law, eval_ir_continuous
from autoeif.path_admissibility import PathAdmissibilityError
from autoeif.symbols import reset_registry


def _derive(power=2):
    reset_registry()
    z = RV("Z", continuous=True)
    target = Density(z) if power == 2 else Density(z).at(z.symbol()) ** (power - 1)
    return derive(Estimand(E(target)), path="dominated")


@pytest.mark.parametrize("power", [2, 3])
def test_actual_public_derivation_retains_typed_source_and_representer(power):
    result = _derive(power)
    bridge = getattr(result, "density_functional", None)
    assert bridge is not None, "dominated derivation has no typed density-functional bridge"
    assert bridge.coordinate == "Z"
    assert bridge.source.reference_measure == "Lebesgue"
    density = IRDensity("Z", Obs("Z"))
    # Lowering retains separate joint/marginal aliases; both are the same
    # true univariate density, without erasing that source structure.
    expected_source = Mul((density, density if power == 2 else Pow(density, power - 1)))
    assert bridge.integrand in (expected_source, Pow(density, power))
    kernel = density if power == 2 else Pow(density, power - 1)
    assert bridge.representer == Mul((Const(Fraction(power)), kernel))
    assert bridge.input_srepr
    assert json.loads(json.dumps(bridge.to_dict()))["source"]["canonical_ir"] == bridge.source.serialize()
    with pytest.raises((FrozenInstanceError, AttributeError)):
        bridge.representer = Const(Fraction(0))


def test_density_binding_mutation_is_rejected_structurally():
    bridge = getattr(_derive(), "density_functional", None)
    assert bridge is not None, "dominated derivation has no typed density-functional bridge"
    with pytest.raises(ValueError, match="coordinate|density|measure"):
        replace(bridge, coordinate="W")
    with pytest.raises(ValueError, match="source|integrand"):
        replace(bridge, integrand=Const(Fraction(0)))


def test_candidate_override_never_changes_the_compiled_representer():
    from autoeif.formal.density_functional import DensityFunctionalFullTangent
    from autoeif.spec import ModelSpec

    bridge = _derive().density_functional
    model = ModelSpec.from_dict({"kind": "nonparametric", "observation": ["Z"]})
    route = DensityFunctionalFullTangent()
    good = route.generate_density(bridge, model)
    bad = route.generate_density(bridge, model, candidate=Mul((Const(Fraction(-1)), bridge.candidate)))
    assert good.candidate_binding[0] != bad.candidate_binding[0]
    assert good.candidate_binding[1:] == bad.candidate_binding[1:]
    assert good.scope.functional_derivative_lean == "NONE"
    assert good.scope.symbolic_derivative == "TRUSTED_COMPILER"
    assert "withDensity" in good.expected_type
    assert "sourceFunctional" in "\n".join(good.candidate_binding)
    assert len(good.candidate_binding) >= 5


def test_default_path_and_default_density_renderer_remain_refusals():
    reset_registry()
    z = RV("Z", continuous=True)
    estimand = Estimand(E(Density(z)))
    for kwargs in ({}, {"path": "point_mass"}):
        with pytest.raises(PathAdmissibilityError):
            derive(estimand, **kwargs)
    with pytest.raises(LeanRenderError, match="density"):
        lean_expr(IRDensity("Z", Obs("Z")))


def test_density_route_requires_its_explicit_typed_bridge():
    from autoeif.formal.density_functional import DensityFunctionalFullTangent
    from autoeif.formal.routes import ALL_ROUTES, RepresenterFullTangent
    from autoeif.spec import ProblemSpec

    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "mean", "of": "Z"},
        "model": {"kind": "nonparametric", "observation": ["Z"]}})
    route = DensityFunctionalFullTangent()
    assert not route.applies(spec, Obs("Z"))
    assert all(item.name != route.name for item in ALL_ROUTES)
    with pytest.raises(ValueError, match="explicit dominated source bridge"):
        route.generate(spec, Obs("Z"))
    assert route.proof_latex != RepresenterFullTangent.proof_latex
    assert "does not prove" in route.proof_latex


def test_wrong_centering_is_not_an_admission_test():
    from autoeif.formal.density_functional import DensityFunctionalFullTangent
    from autoeif.spec import ModelSpec

    bridge = _derive().density_functional
    model = ModelSpec.from_dict({"kind": "nonparametric", "observation": ["Z"]})
    wrong = Add((bridge.candidate, Const(Fraction(1, 10))))
    artifact = DensityFunctionalFullTangent().generate_density(bridge, model, candidate=wrong)
    assert "ring" in artifact.source
    assert artifact.candidate_sha != candidate_hash(bridge.candidate)


@pytest.mark.parametrize("power", [2, 3])
def test_actual_emitted_candidate_against_independent_continuous_paths(power):
    bridge = _derive(power).density_functional
    # f(z)=2z on [0,1], s(z)=z-2/3; exact polynomial quadrature.
    law = build_law(("Z",), ((0.0, 1.0),), lambda pts: 2 * pts[:, 0], nodes=40)
    phi = eval_ir_continuous(bridge.candidate, law)
    k = eval_ir_continuous(bridge.representer, law)
    score = law.points[:, 0] - 2 / 3
    assert np.dot(law.weights, phi) == pytest.approx(0, abs=1e-12)
    assert np.dot(law.weights, phi ** 2) > 0
    assert np.dot(law.weights, phi * score) == pytest.approx(
        np.dot(law.weights, k * score), abs=1e-12)
    # Independent original-target integral; no compiler G or K is evaluated.
    def psi(t):
        z, w = np.polynomial.legendre.leggauss(40)
        z, w = (z + 1) / 2, w / 2
        return np.dot(w, (2 * z * (1 + t * (z - 2 / 3))) ** power)
    slope = (psi(1e-4) - psi(-1e-4)) / 2e-4
    assert np.dot(law.weights, phi * score) == pytest.approx(slope, abs=1e-8)


def test_unavailable_kernel_and_override_are_reported_honestly(tmp_path):
    from autoeif.formal.config import LeanConfig
    from autoeif.formal.density_functional import certify_dominated
    from autoeif.spec import ModelSpec

    result = _derive()
    model = ModelSpec.from_dict({"kind": "nonparametric", "observation": ["Z"]})
    wrong = Mul((Const(Fraction(-1)), result.density_functional.candidate))
    missing = LeanConfig(lean_bin=tmp_path / "absent", prebuilt_root=tmp_path / "absent",
                         statlean_src=tmp_path / "absent")
    checked = certify_dominated(result, model, artifact_dir=tmp_path / "artifacts",
                                lean_config=missing, candidate_override=wrong)
    report = checked.to_dict()
    assert checked.formal.status == "UNAVAILABLE"
    assert not checked.proof_scope.certified_eif_relative_to_compiled_derivative
    assert checked.proof_scope.candidate_representation == "UNVERIFIED"
    assert report["checked_candidate"]["canonical_ir"] == wrong.serialize()
    assert report["checked_candidate"]["sha256"] != report["density_functional"]["candidate"]["sha256"]
    assert report["density_functional"]["representer"]["sha256"] == candidate_hash(
        result.density_functional.representer)


lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here")


def _check(artifact, path):
    checked = check_artifact(
        artifact.source, artifact.theorem_name, path,
        expected_type=artifact.expected_type, candidate_binding=artifact.candidate_binding,
        required_modules=("StatLean.AsymptoticStatistics.Core.EIF",),
        prelude_pins=artifact.prelude_pins)
    path.with_suffix(".json").write_text(json.dumps({
        "formal": checked.to_dict(), "expected_type": artifact.expected_type,
        "bindings": artifact.candidate_binding,
        "stdout": checked.stdout, "stderr": checked.stderr}, indent=2))
    return checked


@lean_available
@pytest.mark.parametrize("power", [2, 3])
def test_real_lean_public_dominated_certificate(power, tmp_path):
    from autoeif.formal.density_functional import certify_dominated
    from autoeif.spec import ModelSpec

    result = _derive(power)
    model = ModelSpec.from_dict({"kind": "nonparametric", "observation": ["Z"]})
    checked = certify_dominated(result, model, artifact_dir=tmp_path)
    (tmp_path / "proof.json").write_text(json.dumps({
        "result": checked.to_dict(), "expected_type": checked.artifact.expected_type,
        "bindings": checked.artifact.candidate_binding}, indent=2))
    assert checked.formal.status == "VERIFIED", checked.to_dict()
    assert checked.formal.candidate_bound and checked.formal.derivative_bound
    assert checked.formal.type_checked
    assert set(checked.formal.axioms) <= STANDARD_AXIOMS
    assert checked.proof_scope.certified_eif_relative_to_compiled_derivative
    assert checked.proof_scope.functional_derivative_lean == "NONE"


@lean_available
@pytest.mark.parametrize("mutation", ["coefficient", "sign", "centering"])
def test_real_lean_wrong_candidate_fixed_derivative(mutation, tmp_path):
    from autoeif.formal.density_functional import DensityFunctionalFullTangent
    from autoeif.spec import ModelSpec

    bridge = _derive().density_functional
    model = ModelSpec.from_dict({"kind": "nonparametric", "observation": ["Z"]})
    mutants = {
        "coefficient": Mul((Const(Fraction(1, 2)), bridge.candidate)),
        "sign": Mul((Const(Fraction(-1)), bridge.candidate)),
        "centering": Add((bridge.candidate, Const(Fraction(1, 10)))),
    }
    route = DensityFunctionalFullTangent()
    honest = route.generate_density(bridge, model)
    wrong = route.generate_density(bridge, model, candidate=mutants[mutation])
    assert honest.candidate_binding[1:3] == wrong.candidate_binding[1:3]
    checked = _check(wrong, tmp_path / "wrong.lean")
    assert checked.status == "PROOF_FAILED", checked.to_dict()
    assert checked.returncode != 0


@lean_available
@pytest.mark.parametrize("mutation", ["density", "source"])
def test_real_lean_density_and_source_bindings_reject_forgery(mutation, tmp_path):
    from autoeif.formal.density_functional import DensityFunctionalFullTangent
    from autoeif.spec import ModelSpec

    bridge = _derive().density_functional
    model = ModelSpec.from_dict({"kind": "nonparametric", "observation": ["Z"]})
    honest = DensityFunctionalFullTangent().generate_density(bridge, model)
    attacks = {
        "density": honest.source.replace(
            "volume.withDensity (fun z => ENNReal.ofReal (f z))",
            "volume.withDensity (fun z => ENNReal.ofReal (2 * f z))"),
        "source": honest.source.replace(
            "∫ z, sourceIntegrand f z ∂volume", "(2 : ℝ) * ∫ z, sourceIntegrand f z ∂volume"),
    }
    source = attacks[mutation]
    assert source != honest.source
    checked = _check(replace(honest, source=source), tmp_path / mutation / "attack.lean")
    if mutation == "density":
        # The honest headline requires withDensity f. Changing densityLaw to
        # withDensity (2*f) already breaks the appended expected-type witness,
        # before the outside rfl binding audit can run.
        assert checked.status == "PROOF_FAILED", checked.to_dict()
        assert checked.returncode != 0
        assert "Type mismatch" in checked.stdout, checked.stdout
        assert "densityLaw" in checked.stdout and "withDensity" in checked.stdout
        assert not checked.type_checked
    else:
        # sourceFunctional is not the derivative. Its mutation must compile
        # but fail its separate structural binding in the hardened replay.
        assert checked.status == "REJECTED", checked.to_dict()
        assert checked.returncode == 0
        assert "BINDS-ERROR" in checked.reason, checked.reason
    assert not checked.candidate_bound
