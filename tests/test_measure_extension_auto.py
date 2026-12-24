"""Extension, transfer and model applicability are separate source contracts."""
from dataclasses import replace

import pytest
import sympy as sp

from autoeif import RV, Density, E, Estimand, derive
from autoeif.dsl_report import NONPARAMETRIC_JOINT, RESTRICTED, DSLModelDeclaration, DSLVariable
from autoeif.path_admissibility import PathAdmissibilityError
from autoeif.symbols import MARGINAL_DENSITY, reset_registry


def _input(power=1):
    reset_registry()
    z = RV("Z", continuous=True)
    model = DSLModelDeclaration(
        observation=(DSLVariable("Z", True),),
        description="locally unrestricted absolutely continuous laws",
        tangent=NONPARAMETRIC_JOINT)
    return z, model, Estimand(E(z.symbol() ** power))


@pytest.mark.parametrize("power", [1, 2])
def test_linear_measure_semantics_keep_the_point_mass_engine(power):
    z, model, target = _input(power)
    old = derive(target)
    new = derive(target, path="auto", model=model)
    assert sp.expand(old.raw - new.raw) == 0
    record = new.path_assessment.to_dict()
    assert record["extension"] == "CANONICAL_EXTENSION_SUPPORTED"
    assert record["transfer"] == "TRANSFER_CONDITIONAL"
    assert record["selected_path"] == "point_mass"
    assert record["source_sha256"]
    assert record["obligations"]
    assert "TRANSFER_PROVED" not in record.values()


@pytest.mark.parametrize("power", [2, 3])
def test_auto_density_functional_reuses_the_existing_symbolic_fallback(power):
    z, model, _ = _input()
    integrand = Density(z) if power == 2 else Density(z).at(z.symbol()) ** (power - 1)
    target = Estimand(E(integrand))
    expected = derive(target, path="dominated")
    actual = derive(target, path="auto", model=model)
    assert sp.expand(actual.raw - expected.raw) == 0
    assessment = actual.path_assessment.to_dict()
    assert assessment["extension"] == "NO_SUPPORTED_CANONICAL_EXTENSION"
    assert assessment["transfer"] == "TRANSFER_UNSUPPORTED"
    assert assessment["selected_path"] == "dominated"
    assert actual.path == "dominated"
    assert actual.conditions
    with pytest.raises(PathAdmissibilityError):
        derive(target, path="point_mass")


def test_equivalent_density_weighted_mean_has_measure_linear_semantics():
    from autoeif.path_semantics import assess

    z, model, target = _input()
    # Actual compiler-registered marginal, not a function guessed by its name.
    explicit = Estimand(sp.Integral(
        z.symbol() * MARGINAL_DENSITY[z.symbol()](z.symbol()),
        (z.symbol(), -sp.oo, sp.oo)))
    left, right = assess(target, model=model), assess(explicit, model=model)
    assert left.extension == right.extension == "CANONICAL_EXTENSION_SUPPORTED"
    assert left.transfer == right.transfer == "TRANSFER_CONDITIONAL"
    assert left.selected_path == right.selected_path == "point_mass"


def test_restricted_model_is_not_given_an_unrestricted_affine_path():
    from autoeif.path_semantics import AutomaticPathUnsupported

    z, model, _ = _input()
    with pytest.raises(AutomaticPathUnsupported, match="model"):
        derive(Estimand(E(Density(z))), path="auto",
               model=replace(model, tangent=RESTRICTED))


def test_unknown_dependency_is_not_a_transfer_proof_or_fixed_function():
    from autoeif.path_semantics import AutomaticPathUnsupported

    z, model, _ = _input()
    target = Estimand(E(sp.Function("undeclared_kernel")(z.symbol())))
    with pytest.raises(AutomaticPathUnsupported, match="unknown|undeclared"):
        derive(target, path="auto", model=model)


def test_auto_requires_a_structured_model_declaration():
    from autoeif.path_semantics import AutomaticPathUnsupported

    _, _, target = _input()
    with pytest.raises(AutomaticPathUnsupported, match="model"):
        derive(target, path="auto")


def test_candidate_mutation_cannot_rewrite_the_source_assessment():
    _, model, target = _input()
    result = derive(target, path="auto", model=model)
    before = result.path_assessment.to_dict()
    result.raw = sp.Integer(0)
    assert result.path_assessment.to_dict() == before
    assert result.path_assessment.transfer != "TRANSFER_PROVED"


def test_density_coordinate_binding_is_not_inferred_from_integration_symbol():
    from autoeif.path_semantics import AutomaticPathUnsupported

    reset_registry()
    x, y = RV("X", continuous=True), RV("Y", continuous=True)
    model = DSLModelDeclaration(
        observation=(DSLVariable("X", True), DSLVariable("Y", True)),
        description="unrestricted joint model", tangent=NONPARAMETRIC_JOINT)
    # This denotes the Y marginal's density square, using X as a dummy.
    # A narrow fallback would substitute f_X for f_Y. Refuse until
    # that multi-coordinate adapter preserves the actual density binding.
    source = Estimand(sp.Integral(MARGINAL_DENSITY[y.symbol()](x.symbol()) ** 2,
                                 (x.symbol(), -sp.oo, sp.oo)))
    with pytest.raises(AutomaticPathUnsupported, match="density|coordinate"):
        derive(source, path="auto", model=model)


def test_density_spatial_derivative_is_not_an_ordinary_density_value():
    from autoeif.path_semantics import AutomaticPathUnsupported

    z, model, _ = _input()
    density = MARGINAL_DENSITY[z.symbol()](z.symbol())
    source = Estimand(sp.Integral(sp.Derivative(density, z.symbol()) ** 2,
                                 (z.symbol(), -sp.oo, sp.oo)))
    with pytest.raises(AutomaticPathUnsupported, match="density|derivative"):
        derive(source, path="auto", model=model)


@pytest.mark.parametrize("operation", ["variance", "quotient"])
def test_closed_moment_algebra_uses_existing_engine(operation):
    z, model, _ = _input()
    variable = z.symbol()
    density = MARGINAL_DENSITY[variable](variable)
    mean = sp.Integral(variable * density, (variable, -sp.oo, sp.oo))
    second = sp.Integral(variable ** 2 * density, (variable, -sp.oo, sp.oo))
    source = Estimand(second - mean ** 2 if operation == "variance" else
                      second / (1 + mean ** 2))
    old, new = derive(source), derive(source, path="auto", model=model)
    assert sp.expand(old.raw - new.raw) == 0
    assert new.path_assessment.selected_path == "point_mass"
    assert "scalar_algebra" in new.path_assessment.rules


def test_fixed_weight_density_functional_preserves_symbolic_weight():
    z, model, _ = _input()
    variable = z.symbol()
    source = Estimand(sp.Integral((1 + variable ** 2)
                                 * MARGINAL_DENSITY[variable](variable) ** 2,
                                 (variable, -sp.oo, sp.oo)))
    expected = derive(source, path="dominated")
    actual = derive(source, path="auto", model=model)
    assert sp.expand(actual.raw - expected.raw) == 0
    assert actual.path_assessment.selected_path == "dominated"


def test_model_modality_mismatch_is_not_a_supported_extension():
    from autoeif.path_semantics import AutomaticPathUnsupported

    _, model, source = _input()
    with pytest.raises(AutomaticPathUnsupported, match="reference measures"):
        derive(source, path="auto", model=replace(
            model, observation=(DSLVariable("Z", False),)))


def test_fixed_reference_conditional_target_never_accepts_zero_from_extension_alone():
    from autoeif import Fixed, Nuisance
    from autoeif.path_semantics import AutomaticPathUnsupported

    reset_registry()
    x, r, y = RV("X", continuous=True), RV("R", continuous=False), RV("Y", continuous=True)
    conditional = Nuisance("conditional", E(y | (sp.Eq(r.symbol(), 1), x.symbol())))
    reference = Fixed("reference", description="fixed external population density")
    target = Estimand(E(reference(x.symbol()) / Density(x).at(x.symbol())
                        * conditional(x.symbol()), over=[x]))
    model = DSLModelDeclaration(
        observation=(DSLVariable("X", True), DSLVariable("R", False), DSLVariable("Y", True)),
        description="unrestricted joint model with fixed external averaging population",
        tangent=NONPARAMETRIC_JOINT)
    with pytest.raises(AutomaticPathUnsupported) as error:
        derive(target, path="auto", model=model)
    assert error.value.assessment.selected_path is None
    assert error.value.assessment.transfer == "TRANSFER_UNSUPPORTED"
    assert "extension existence alone" in str(error.value)


def test_auto_semantics_are_recorded_only_on_opt_in_contract():
    _, model, target = _input()
    explicit = derive(target).dependency_contract()
    automatic = derive(target, path="auto", model=model).dependency_contract()
    assert "path_semantics" not in explicit
    assert automatic["path_semantics"]["transfer"] == "TRANSFER_CONDITIONAL"
    assert automatic["path_semantics"]["functional_derivative_lean"] == "NONE"

