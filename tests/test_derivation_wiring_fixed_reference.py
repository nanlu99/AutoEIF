"""The derived candidate and density-binding boundary of the fixed-reference selected mean, not a new certificate.

Both reference measures must derive the exact IR hash of the preserved Lean
artifacts. No benchmark constructor is imported: the public DSL dispatch is
exercised under the same explicit-provenance mode as pipeline.run. Numerical
support and successful Lean execution remain separate obligations.
"""
from __future__ import annotations

from dataclasses import replace

import pytest

from autoeif import pipeline, provenance
from autoeif.formal.routes import fixed_reference_representer_for
from autoeif.ir import candidate_hash, from_sympy, serialize
from autoeif.spec import ProblemSpec

CERTIFIED_CANDIDATE_SHA = (
    "2eb68de47451f270eba22fbb90e9a010d0dc8c2d9016c5eae9be4e13709f58dd")


def _spec(measure="lebesgue", **overrides):
    estimand = {
        "kind": "fixed_reference_selected_mean",
        "outcome": "Y",
        "indicator": "R",
        "covariate": "X",
        "reference_measure": measure,
    }
    estimand.update(overrides)
    spec = ProblemSpec.from_dict({
        "estimand": estimand,
        "model": {"kind": "nonparametric", "observation": [
            estimand["covariate"], estimand["indicator"], estimand["outcome"]]},
    })
    spec.validate()
    return spec


def _derive(spec):
    with provenance.mode(provenance.FORMAL):
        raw, nuisances, params, result = pipeline._build_and_derive(spec)
    node = from_sympy(raw, nuisance_names=nuisances, param_names=params,
                      density_bindings=result.density_bindings)
    return node, raw, nuisances, result


@pytest.mark.parametrize("measure,modality", [
    ("lebesgue", ("continuous", "discrete")),
    ("counting", ("discrete", "discrete")),
])
def test_b01_and_b07_derive_the_exact_certificate_bound_hash(measure, modality):
    spec = _spec(measure)
    node, raw, nuisances, result = _derive(spec)
    assert candidate_hash(node) == CERTIFIED_CANDIDATE_SHA
    assert serialize(node) == serialize(fixed_reference_representer_for(spec))
    assert "p_0" in provenance.analyse(raw).fixed_names
    assert nuisances == {"p_0", "y"}
    # A generated density is admitted through its definition, NOT an opaque
    # nuisance whitelist; the declared reference measure reaches that record.
    binding = result.density_bindings["f_X_R"]
    assert binding.coordinates == ("X", "R")
    assert binding.integrated_out == ("Y",)
    assert binding.modality == modality
    assert binding.reference_measure() == (
        ("Lebesgue", "counting") if measure == "lebesgue"
        else ("counting", "counting"))
    assert binding.perturbed is True
    assert binding.base == "f"


def test_symbol_renaming_uses_the_spec_not_a_benchmark_formula():
    spec = _spec(covariate="W", selected_density="f_W_R",
                 reference_density="g0", regression="mu")
    node, raw, nuisances, result = _derive(spec)
    assert serialize(node) == serialize(fixed_reference_representer_for(spec))
    assert candidate_hash(node) != CERTIFIED_CANDIDATE_SHA
    assert nuisances == {"g0", "mu"}
    assert "g0" in provenance.analyse(raw).fixed_names
    assert result.density_bindings["f_W_R"].coordinates == ("W", "R")


@pytest.mark.parametrize("selected_density", ["unrecorded", "f_X"])
def test_a_different_density_head_cannot_be_whitelisted(selected_density):
    with pytest.raises(ValueError, match=(
            "no density binding|does not denote what this estimand declares")):
        _derive(_spec(selected_density=selected_density))


@pytest.mark.parametrize("mutation", [
    {"coordinates": ("R", "X")},
    {"integrated_out": ()},
    {"modality": ("discrete", "discrete")},
    {"role": "rv_marginal_of_joint"},
    {"base": "another_density"},
    {"perturbed": False},
])
def test_the_real_derivation_rejects_a_misbound_selected_density(
        mutation, monkeypatch):
    """Wrap the real call; do not reconstruct or reorder the derivation."""
    derive = pipeline._derive

    def corrupt_binding(estimand):
        result = derive(estimand)
        binding = result.density_bindings["f_X_R"]
        result.density_bindings["f_X_R"] = replace(binding, **mutation)
        return result

    monkeypatch.setattr(pipeline, "_derive", corrupt_binding)
    with pytest.raises(ValueError, match="does not denote what this estimand declares"):
        _derive(_spec())
