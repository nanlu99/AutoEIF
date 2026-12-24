"""Arbitrary-version weighted conditional source component.

No derivative, candidate, overlap or original DSL binding claim is made.
Whole forall propositions allow a false nuisance premise to be tested without
manufacturing an ill-typed application of a correctly stated library theorem.
"""
from __future__ import annotations

import copy
import json
import os
import re
import shutil
from fractions import Fraction as F
from pathlib import Path

import pytest
from _artifact_dir import artifact_dir
from test_joined_condexp_integrable_path import _compile, _digest, _save
from test_joined_conditional_weighted_support import _conditional, _total_divide

from autoeif.formal import containment
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import (
    STANDARD_AXIOMS,
    parse_axioms,
    strip_comments_and_literals,
)

_REPO = Path(__file__).resolve().parents[1]
_LIB = "AutoEIF.WeightedConditionalSource"
_NS = "AutoEIF.WeightedConditionalSourceIndependentContract"
_PINS = {
    "ConditionalWeightedSupport": "f8771171bc62cade858e742380fa3593659d6de5e0589b8ee2f839597329e0d4",
    "ComplementaryConditionalBranches": "d1e665026abd7f6e1428cd6c6fdd19026a1c55f3651a67104524ecd7942bde65",
    "WeightedConditionalSource": "f04d8e24060a73e16e6fee550926abcd8ee1322d0c328066932cd5fc458613a6",
}
_IMPORTS = {
    "ConditionalWeightedSupport": (
        "Mathlib.MeasureTheory.Function.ConditionalExpectation.Indicator", "Mathlib.Tactic",
    ),
    "ComplementaryConditionalBranches": ("AutoEIF.ConditionalWeightedSupport",),
    "WeightedConditionalSource": (
        "AutoEIF.ComplementaryConditionalBranches",
        "Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut",
    ),
}
_SUPPORT_PINS = {
    "test_joined_condexp_integrable_path.py":
        "0e70f6cb5a3d73a060797f56ec9ac31eef84ccca960d4fd6aea9ff438fb11107",
    "test_joined_conditional_weighted_support.py":
        "c24c5667b456dbe4863c9669ce1bcda22ee802b9a26fed872b0231fb16e9d604",
}
_HEADER = r"""import AutoEIF.WeightedConditionalSource

open MeasureTheory

namespace @@NS@@

variable {Ω : Type*} {m n m₀ : MeasurableSpace Ω}
"""
_LAW = r"""(hmn : m ≤ n) (hn : n ≤ m₀)
      (Q : Measure[m₀] Ω) [IsFiniteMeasure Q]"""
_HREG1 = r"""(hreg₁ : Q[fun x => I x * g x | n] =ᵐ[Q] fun x => I x * u₁ x)"""
_BRANCH_PREMISES = (
    r"""(hI : Integrable I Q)
      (hIbinary : ∀ᵐ x ∂Q, I x = 0 ∨ I x = 1)
      (hIg : Integrable (fun x => I x * g x) Q)
      (hJg : Integrable (fun x => (1 - I x) * g x) Q)
      (hu₁ : StronglyMeasurable[m] u₁)
      (hu₀ : StronglyMeasurable[m] u₀)
      (hp : Q[I | m] =ᵐ[Q] p)
      """ + _HREG1 + r"""
      (hreg₀ : Q[fun x => (1 - I x) * g x | n] =ᵐ[Q]
        fun x => (1 - I x) * u₀ x)"""
)
_BRANCH_BINDERS = (
    _LAW + "\n      (I g p u₁ u₀ : Ω → ℝ) (δ : ℝ) (hδ : 0 < δ)\n      "
    + _BRANCH_PREMISES
)


def _mixture(delta):
    denominator = f"({delta} * p x + (1 - p x))"
    return (f"u₁ x * ({delta} * p x / {denominator}) +\n"
            f"        u₀ x * ((1 - p x) / {denominator})")


_MIXTURE = _mixture("δ")
_RATIO = (
    "(Q[fun y => (δ * I y + (1 - I y)) * g y | m]) x /\n"
    "        (Q[fun y => δ * I y + (1 - I y) | m]) x"
)
_DECLARATIONS = {
    "selected_conditional_moment": (
        _LAW + r"""
      (I g u : Ω → ℝ) (hI : Integrable I Q)
      (hIg : Integrable (fun x => I x * g x) Q)
      (hu : StronglyMeasurable[m] u)
      (hreg : Q[fun x => I x * g x | n] =ᵐ[Q] fun x => I x * u x)""",
        "Q[fun x => I x * g x | m] =ᵐ[Q] fun x => (Q[I | m]) x * u x",
        f"{_LIB}.selected_moment_of_nested_regression",
    ),
    "arbitrary_version_branch_identity": (
        _BRANCH_BINDERS,
        "∀ᵐ x ∂Q,\n      " + _MIXTURE + " =\n      " + _RATIO,
        f"{_LIB}.branch_mixture_eq_weighted_condExp",
    ),
    "same_law_ambient_source_identity": (
        _BRANCH_BINDERS,
        "(∫ x, " + _MIXTURE + " ∂Q) =\n      ∫ x, " + _RATIO + " ∂Q",
        f"{_LIB}.integral_branch_mixture_eq_weighted_condExp",
    ),
    "same_original_source_at_unit_tilt": (
        _LAW + "\n      (I g p u₁ u₀ : Ω → ℝ)\n      " + _BRANCH_PREMISES,
        "(∫ x, " + _mixture("1") + " ∂Q) =\n      ∫ x, g x ∂Q",
        f"{_LIB}.integral_branch_mixture_at_one",
    ),
}
_MUTATIONS = {
    "selected_moment_conditioned_on_finer_sigma": (
        "selected_conditional_moment", "statement",
        "Q[fun x => I x * g x | m] =ᵐ[Q]", "Q[fun x => I x * g x | n] =ᵐ[Q]",
    ),
    "selected_arm_delta_coefficient_lost": (
        "arbitrary_version_branch_identity", "statement",
        "u₁ x * (δ * p x /", "u₁ x * (p x /",
    ),
    "weighted_outcome_shifted": (
        "same_law_ambient_source_identity", "statement",
        "(δ * I y + (1 - I y)) * g y | m]",
        "(δ * I y + (1 - I y)) * (g y + 1) | m]",
    ),
    "selected_nuisance_equation_tautological": (
        "arbitrary_version_branch_identity", "binders", _HREG1,
        "(hreg₁ : Q[fun x => I x * g x | n] =ᵐ[Q] Q[fun x => I x * g x | n])",
    ),
    "unit_tilt_mean_drops_unselected_arm": (
        "same_original_source_at_unit_tilt", "statement",
        "∫ x, g x ∂Q", "∫ x, I x * g x ∂Q",
    ),
}


def _forall(binders, statement):
    return "∀ " + binders + ",\n      " + statement


def _render(namespace=_NS, mutation=None, *, propositions_only=False):
    lines = _HEADER.replace("@@NS@@", namespace).splitlines()
    witness_lines = {}
    for name, (binders, statement, proof) in _DECLARATIONS.items():
        original = _forall(binders, statement)
        if mutation and _MUTATIONS[mutation][0] == name:
            _, component, before, after = _MUTATIONS[mutation]
            if component == "binders":
                assert binders.count(before) == 1
                binders = binders.replace(before, after)
            else:
                assert statement.count(before) == 1
                statement = statement.replace(before, after)
        proposition = _forall(binders, statement)
        target = "    (" + proposition.replace("\n", "\n    ") + ")"
        original_target = "    (" + original.replace("\n", "\n    ") + ")"
        if propositions_only:
            lines.extend(["", f"noncomputable def {name} : Prop :=", target])
        else:
            lines.extend(["", f"theorem {name} :", target + " := by"])
            lines.extend(["  have library_witness :", original_target + " := by"])
            lines.append("    exact " + proof)
            lines.append("  with_reducible exact library_witness")
            witness_lines[name] = len("\n".join(lines).splitlines())
    lines.extend(["", "end " + namespace, ""])
    return "\n".join(lines), witness_lines


_CONTRACT, _ = _render()
_THEOREMS = tuple(f"{_LIB}.{name}" for name in (
    "selected_moment_of_nested_regression", "branch_mixture_eq_weighted_condExp",
    "integral_branch_mixture_eq_weighted_condExp", "integral_branch_mixture_at_one",
)) + tuple(f"{_NS}.{name}" for name in _DECLARATIONS)
_AUDIT = "import WeightedConditionalIndependentContract\n" + "\n".join(
    f"#print axioms {name}" for name in _THEOREMS) + "\n"


def _imports(name, source):
    observed = tuple(re.findall(
        r"^\s*import\s+(\S+)", strip_comments_and_literals(source), re.M))
    assert observed == _IMPORTS[name], (name, observed, _IMPORTS[name])
    return observed


def test_weighted_source_contracts_imports_and_real_comment_control():
    assert len(_DECLARATIONS) == 4 and len(_MUTATIONS) == 5 and len(_PINS) == 3
    assert len({_render(mutation=name)[0] for name in _MUTATIONS}) == 5
    names = tuple(_PINS)
    for index, name in enumerate(names):
        source = (_REPO / "lean/proofs" / f"{name}.lean").read_text()
        for imported in _imports(name, source):
            if imported.startswith("AutoEIF."):
                assert imported.removeprefix("AutoEIF.") in names[:index]
            else:
                assert imported.startswith("Mathlib.")
    for name, (gate, component, before, after) in _MUTATIONS.items():
        binders, statement, _ = _DECLARATIONS[gate]
        target = binders if component == "binders" else statement
        assert target.count(before) == 1 and before != after
        probe, _ = _render(mutation=name, propositions_only=True)
        assert "\naxiom " not in probe and "sorry" not in probe
    for binders, statement, _ in _DECLARATIONS.values():
        assert "Integrable u" not in binders and "0 < p" not in binders
        assert "branchSource" not in statement and "weightedMean" not in statement
    source = "/- Outer /-\nimport Unknown.Nested\n-/ -/\nimport AutoEIF.ConditionalWeightedSupport\n"
    _imports("ComplementaryConditionalBranches", source)
    with pytest.raises(AssertionError):
        _imports("ComplementaryConditionalBranches", source + "import Unknown.Actual\n")


def _fixtures(total_mass):
    # Endpoint versions are supplied directly, not chosen as canonical ratios.
    endpoint = {
        "law": (total_mass * F(2, 5), total_mass * F(3, 5)),
        "m": (0, 1), "n": (0, 1), "I": (F(0), F(1)),
        "g": (F(2), F(5)), "u1": (F(37), F(5)), "u0": (F(2), F(-11)),
    }
    # Two outer cells, two arms in each, and two varying outcomes per arm.
    outer = (0, 0, 0, 0, 1, 1, 1, 1)
    arm = tuple(map(F, (0, 0, 1, 1, 0, 0, 1, 1)))
    fine = tuple(zip(outer, arm))
    law = tuple(total_mass * F(k, 18) for k in (1, 3, 2, 2, 3, 1, 1, 5))
    g = tuple(map(F, (-2, 4, 5, 9, 1, 7, -3, 11)))
    versions = {}
    for selected in (F(0), F(1)):
        versions[selected] = tuple(
            sum((mass * value for mass, cell, a, value in zip(law, outer, arm, g)
                 if cell == x and a == selected), F(0))
            / sum((mass for mass, cell, a in zip(law, outer, arm)
                   if cell == x and a == selected), F(0)) for x in outer)
    interior = {"law": law, "m": outer, "n": fine, "I": arm, "g": g,
                "u1": versions[F(1)], "u0": versions[F(0)]}
    return endpoint, interior


def _check_model(model):
    law, m, n, arm, g, u1, u0 = (model[key] for key in (
        "law", "m", "n", "I", "g", "u1", "u0"))
    assert all(p > 0 for p in law) and all(a in (0, 1) for a in arm)
    for i in range(len(law)):
        for j in range(len(law)):
            if n[i] == n[j]:
                assert m[i] == m[j]
            if m[i] == m[j]:
                assert u1[i] == u1[j] and u0[i] == u0[j]
    ig = tuple(a * y for a, y in zip(arm, g))
    jg = tuple((1-a) * y for a, y in zip(arm, g))
    assert _conditional(law, n, ig) == tuple(a*u for a, u in zip(arm, u1))
    assert _conditional(law, n, jg) == tuple((1-a)*u for a, u in zip(arm, u0))
    p = _conditional(law, m, arm)
    selected = _conditional(law, m, ig)
    unselected = _conditional(law, m, jg)
    assert selected == tuple(b*u for b, u in zip(p, u1))
    assert unselected == tuple((1-b)*u for b, u in zip(p, u0))
    return p, selected, unselected


@pytest.mark.parametrize("total_mass", (F(1), F(3)))
def test_exact_endpoint_versions_two_level_sigmas_and_five_false_contracts(total_mass):
    discriminated = set()
    endpoint, interior = _fixtures(total_mass)
    assert endpoint["u1"][0] == 37 and endpoint["u0"][1] == -11
    assert len(set(interior["m"])) == 2 < len(set(interior["n"])) == 4 < len(interior["law"])
    for model in (endpoint, interior):
        law, m, n, arm, g, u1, u0 = (model[key] for key in (
            "law", "m", "n", "I", "g", "u1", "u0"))
        assert sum(law, F(0)) == total_mass
        p, selected, unselected = _check_model(model)
        if model is endpoint:
            assert p == (F(0), F(1))
            canonical1 = tuple(_total_divide(a, b) for a, b in zip(selected, p))
            canonical0 = tuple(_total_divide(a, 1-b) for a, b in zip(unselected, p))
            assert u1[0] != canonical1[0] == 0 and u0[1] != canonical0[1] == 0
        finer = _conditional(law, n, tuple(a*y for a, y in zip(arm, g)))
        if finer != selected:
            discriminated.add("selected_moment_conditioned_on_finer_sigma")
        for delta in (F(1, 2), F(1), F(2), F(5)):
            weight = tuple(delta*a + 1-a for a in arm)
            denominator = _conditional(law, m, weight)
            numerator = _conditional(law, m, tuple(w*y for w, y in zip(weight, g)))
            ratio = tuple(a/b for a, b in zip(numerator, denominator))
            assert all(d > 0 for d in denominator)
            mixture = tuple(u*delta*b/(delta*b+1-b) + v*(1-b)/(delta*b+1-b)
                            for u, v, b in zip(u1, u0, p))
            assert mixture == ratio
            aggregate = sum((mass * value for mass, value in zip(law, mixture)), F(0))
            assert aggregate == sum((mass * value for mass, value in zip(law, ratio)), F(0))
            lost_delta = tuple(u*b/(delta*b+1-b) + v*(1-b)/(delta*b+1-b)
                               for u, v, b in zip(u1, u0, p))
            if lost_delta != ratio:
                discriminated.add("selected_arm_delta_coefficient_lost")
            shifted_numerator = _conditional(law, m, tuple(w*(y+1) for w, y in zip(weight, g)))
            shifted_source = sum((mass * a/b for mass, a, b in
                                  zip(law, shifted_numerator, denominator)), F(0))
            assert shifted_source == aggregate + total_mass != aggregate
            discriminated.add("weighted_outcome_shifted")
            # A tautological selected regression constrains no u1 at all.
            # Shift the selected version, preserving m-measurability, both
            # arm-integrability requirements, hp, hreg0 and binary I.
            bad_u1 = tuple(u+1 for u in u1)
            taut_left = _conditional(law, n, tuple(a*y for a, y in zip(arm, g)))
            assert taut_left != tuple(a*u for a, u in zip(arm, bad_u1))
            assert all(bad_u1[i] == bad_u1[j] for i in range(len(law))
                       for j in range(len(law)) if m[i] == m[j])
            bad_mixture = tuple(u*delta*b/(delta*b+1-b) + v*(1-b)/(delta*b+1-b)
                                for u, v, b in zip(bad_u1, u0, p))
            assert bad_mixture != ratio
            discriminated.add("selected_nuisance_equation_tautological")
            if delta == 1:
                outcome_mean = sum((mass*y for mass, y in zip(law, g)), F(0))
                selected_mean = sum((mass*a*y for mass, a, y in zip(law, arm, g)), F(0))
                assert aggregate == outcome_mean != selected_mean
                discriminated.add("unit_tilt_mean_drops_unselected_arm")
    assert discriminated == set(_MUTATIONS)


@pytest.fixture(scope="module")
def weighted_conditional_kernel(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("weighted_conditional_source").resolve()
    report = {"scope": "ARBITRARY_VERSION_WEIGHTED_CONDITIONAL_SOURCE_ONLY",
              "source_revision": os.environ.get("AUTOEIF_FROZEN_SOURCE_SHA", "UNKNOWN"),
              "compiled_external_dependencies_authenticated": False,
              "complete": False, "positive_status": "NOT_RUN", "stages": {}}
    _save(root, report)
    configured = artifact_dir(__file__)
    if configured:
        destination = Path(configured)
        assert destination.is_absolute() and ".." not in destination.parts
        assert destination != Path("/") and destination.parent.is_dir()
        assert all(not p.is_symlink() for p in (destination, *destination.parents))
        destination.mkdir()

        def retain():
            files = {}
            for source in sorted(root.rglob("*")):
                assert not source.is_symlink()
                if source.is_file() and source.suffix in (".lean", ".json", ".txt"):
                    relative = source.relative_to(root)
                    target = destination / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, target)
                    files[str(relative)] = _digest(target)
            (destination / "retention.json").write_text(json.dumps(files, indent=2) + "\n")

        request.addfinalizer(retain)
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 requires pinned Lean dependencies"
    for name, pin in _SUPPORT_PINS.items():
        assert _digest(_REPO / "tests" / name) == pin, f"{name}: support source drift"
    (root / "AutoEIF").mkdir()
    sources = []
    for name, pin in _PINS.items():
        source = root / "AutoEIF" / f"{name}.lean"
        source.write_bytes((_REPO / "lean/proofs" / source.name).read_bytes())
        assert _digest(source) == pin, f"{name}: source pin drift"
        sources.append(source)
    contract = root / "WeightedConditionalIndependentContract.lean"
    contract.write_text(_CONTRACT, encoding="utf-8")
    audit = root / "WeightedConditionalIndependentAudit.lean"
    audit.write_text(_AUDIT, encoding="utf-8")
    external = DEFAULT_CONFIG.lean_path()
    path = str(root) + os.pathsep + external
    boundary = containment.probe(containment.lean_ro_paths(DEFAULT_CONFIG.lean_exe, external))
    report.update(source_sha256={p.name: _digest(p) for p in sources},
                  test_source_sha256=_digest(Path(__file__).resolve()),
                  support_source_sha256=_SUPPORT_PINS,
                  contract_source_sha256=_digest(contract), audit_source_sha256=_digest(audit),
                  witness_transparency="normal_original_forall_then_reducible_final_exact",
                  lean_executable=str(DEFAULT_CONFIG.lean_exe), lean_path=path,
                  contained=boundary.available, containment=boundary.mechanism,
                  containment_reason=boundary.reason)
    _save(root, report)
    assert boundary.available or boundary.allowed_uncontained, boundary.reason
    for entry in DEFAULT_CONFIG.lean_path_entries():
        for name in _PINS:
            assert not (entry / "AutoEIF" / f"{name}.olean").exists(), (
                f"external AutoEIF cache shadows local source: {entry}/{name}")
    opts = {"lean_path": path, "boundary": boundary, "report": report}
    for source in sources:
        _compile(root, source, label=source.stem, timeout=1800, **opts)
    _compile(root, contract, label="positive_contract", timeout=1200, **opts)
    audited = _compile(root, audit, label="axiom_audit", timeout=900, **opts)
    report["axioms"] = {}
    for theorem in _THEOREMS:
        axioms = parse_axioms(audited.stdout + "\n" + audited.stderr, theorem)
        report["axioms"][theorem] = axioms
        _save(root, report)
        assert axioms is not None and set(axioms) <= STANDARD_AXIOMS, theorem
    report.update(complete=True, positive_status="PASS")
    _save(root, report)
    shutil.copyfile(root / "receipt.json", root / "positive_receipt.json")
    return root, report, opts


_MALFORMED = (
    "application type mismatch", "unknown identifier", "unknown constant",
    "unknown module", "invalid field", "unexpected token", "expected token",
    "failed to synthesize", "function expected", "don't know how to synthesize",
    "unsolved goals", "sorryax", "?m.", "maximum recursion depth",
    "maximum number of heartbeats", "(deterministic) timeout",
)


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("REQUIRE_LEAN") != "1",
                    reason="explicit REQUIRE_LEAN=1 kernel gate; pinned Lean required")
@pytest.mark.parametrize("mutation", (None, *_MUTATIONS))
def test_real_lean_weighted_conditional_source(weighted_conditional_kernel, mutation):
    root, positive, original_opts = weighted_conditional_kernel
    assert positive["complete"] and positive["positive_status"] == "PASS"
    if mutation is None:
        return
    gate = _MUTATIONS[mutation][0]
    namespace = f"{_NS}_{mutation}"
    probe_text, _ = _render(namespace + "_Statement", mutation, propositions_only=True)
    text, witness_lines = _render(namespace, mutation)
    probe = root / f"WeightedConditionalStatement_{mutation}.lean"
    probe.write_text(probe_text, encoding="utf-8")
    source = root / f"WeightedConditionalMutation_{mutation}.lean"
    source.write_text(text, encoding="utf-8")
    report = copy.deepcopy(positive)
    report.update(complete=False, mutation=mutation, gate=gate,
                  statement_status="NOT_RUN", mutation_status="NOT_RUN")
    opts = {**original_opts, "report": report}
    label = f"mutation_{mutation}"
    try:
        _compile(root, probe, label=f"statement_{mutation}", timeout=900, **opts)
        report["statement_status"] = "WELL_TYPED"
        _save(root, report)
        with pytest.raises(AssertionError, match=f"{label}: Lean exit 1"):
            _compile(root, source, label=label, timeout=1200, **opts)
        stage = report["stages"][label]
        assert stage["returncode"] == 1 and stage["olean_sha256"] is None
        transcript = "\n".join((root / f"{label}.{stream}.txt").read_text()
                               for stream in ("stdout", "stderr"))
        lowered = transcript.lower()
        assert not any(token in lowered for token in _MALFORMED), transcript
        errors = re.findall(re.escape(source.name) + r":(\d+):(\d+): error:([^\n]*)", transcript)
        assert len(errors) == 1, transcript
        line, _, message = errors[0]
        assert int(line) == witness_lines[gate], transcript
        assert message.strip().lower() == "type mismatch", transcript
        assert "has type" in lowered and "but is expected to have type" in lowered
        report.update(complete=True, mutation_status="REJECTED_AT_EXPECTED_THEOREM_BINDING",
                      diagnostic_line=int(line), diagnostic_theorem=gate,
                      bound_library_term=_DECLARATIONS[gate][2])
        _save(root, report)
    finally:
        shutil.copyfile(root / "receipt.json", root / f"{label}.receipt.json")
