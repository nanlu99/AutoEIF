"""Exact finite-law evaluation of creation-time marginal-density bindings."""
from dataclasses import replace
from fractions import Fraction as F

import pytest

from autoeif.density_binding import JOINT, PARTIAL_MARGINAL, RV_MARGINAL, DensityBinding
from autoeif.ir import Const, Density, Nuisance
from autoeif.numeric import DiscreteLaw, DiscreteLayerInapplicable, eval_ir


def _law(coords=("Y", "X", "Z"), weights=(1, 2, 1, 2, 4)):
    return DiscreteLaw(coords, tuple(tuple(map(F, row)) for row in (
        (0, 0, 0), (1, 0, 0), (2, 0, 1), (3, 1, 0), (4, 1, 1))),
        tuple(F(w, sum(weights)) for w in weights), "correlated joint law")


def _binding(coords=("Y", "X", "Z"), retained=("X", "Z")):
    return DensityBinding(
        name="joint_margin", coordinates=retained,
        modality=("discrete",) * len(retained),
        integrated_out=tuple(c for c in coords if c not in retained),
        role=PARTIAL_MARGINAL if len(retained) > 1 else RV_MARGINAL,
        base="f", perturbed=True, definition_srepr="recorded at creation",
        definition_str="recorded at creation")


def _source(coords=("Y", "X", "Z"), modality=None):
    return DensityBinding(
        name="f", coordinates=coords, modality=modality or ("discrete",) * len(coords),
        integrated_out=(), role=JOINT, base="f", perturbed=True,
        definition_srepr="recorded at creation", definition_str="recorded at creation")


def test_correlated_joint_margin_sums_omitted_coordinate_and_tracks_current_law():
    binding = _binding()
    node = Nuisance(binding.name, (Const(F(0)), Const(F(0))))
    law = _law()
    table = {binding.name: binding}
    assert eval_ir(node, {}, law, density_bindings=table, density_source=_source()) == F(3, 10)
    assert eval_ir(node, {}, _law(weights=(2, 1, 1, 2, 4)),
                   density_bindings=table, density_source=_source()) == F(3, 10)
    assert eval_ir(node, {}, _law(weights=(1, 1, 1, 2, 5)),
                   density_bindings=table, density_source=_source()) == F(1, 5)
    # Correlation makes a product of separate marginals incorrect.
    assert F(3, 10) != F(4, 10) * F(5, 10)


def test_renamed_coordinate_and_single_coordinate_density_use_recorded_binding():
    coords = ("Outcome", "Arm", "Stratum")
    law = _law(coords)
    joint = _binding(coords, ("Arm", "Stratum"))
    single = _binding(coords, ("Stratum",))
    single = replace(single, name="f_Stratum")
    assert eval_ir(Nuisance(joint.name, (Const(F(1)), Const(F(1)))), {}, law,
                   density_bindings={joint.name: joint}, density_source=_source(coords)) == F(2, 5)
    assert eval_ir(Density("Stratum", Const(F(0))), {}, law,
                   density_bindings={single.name: single}, density_source=_source(coords)) == F(1, 2)


@pytest.mark.parametrize("change", (
    {"perturbed": False}, {"base": "fixed_q"},
    {"coordinates": ("Z", "X")}, {"coordinates": ("X", "Absent")},
    {"modality": ("discrete", "continuous")},
))
def test_wrong_law_coordinate_or_lebesgue_binding_refuses(change):
    binding = replace(_binding(), **change)
    node = Nuisance(binding.name, (Const(F(0)), Const(F(0))))
    with pytest.raises(DiscreteLayerInapplicable):
        eval_ir(node, {}, _law(), density_bindings={binding.name: binding},
                density_source=_source())


def test_missing_binding_and_wrong_law_coordinates_refuse():
    binding = _binding()
    node = Nuisance(binding.name, (Const(F(0)), Const(F(0))))
    with pytest.raises(KeyError, match="not supplied"):
        eval_ir(node, {}, _law())
    with pytest.raises(DiscreteLayerInapplicable):
        eval_ir(node, {}, _law(coords=("Y", "X", "Other")),
                density_bindings={binding.name: binding}, density_source=_source())
    with pytest.raises(DiscreteLayerInapplicable):
        eval_ir(node, {}, _law(), density_bindings={binding.name: binding},
                density_source=_source(modality=("continuous", "discrete", "discrete")))
    with pytest.raises(DiscreteLayerInapplicable):
        eval_ir(node, {}, _law(), density_bindings={binding.name: binding},
                density_source=replace(_source(), integrated_out=("Y",)))
    with pytest.raises(DiscreteLayerInapplicable):
        eval_ir(node, {}, _law(), density_bindings={binding.name:
                replace(binding, integrated_out=("Y", "Y"))}, density_source=_source())
