"""Independent moving-law branch-source component checks.

This checks the generic bounded-affine
path lemma, not an original DSL binding, retained derivative, candidate,
efficiency, overlap assumption, binary authentication, or all-QMD claim.

The exact finite oracle starts only from atom masses, binary arms, outcomes,
partitions and a centered score. It recomputes every nuisance under P_t.
Its derivative at ZERO is the first coefficient of the direct finite-cell
rational source m(t)*(delta*c(t)+d(t))/(delta*a(t)+b(t)). It imports no compiler,
candidate or reference EIF and does not infer derivative sensitivity merely
from unequal nonzero-t source values. The literal Lean rate is evaluated
separately using finite conditional sums and compared to that direct slope.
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
from test_joined_conditional_weighted_support import _conditional

from autoeif.formal import containment
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import (
    STANDARD_AXIOMS,
    parse_axioms,
    strip_comments_and_literals,
)

_REPO = Path(__file__).resolve().parents[1]
_LIB = "AutoEIF.WeightedBranchSourcePath"
_NS = "AutoEIF.WeightedBranchSourcePathIndependentContract"
_PINS = {
    "CondExpPath": "6f103081a724f04297d3df4c61604909c71c602feed67659d0cd8ffd232d083f",
    "CondExpIntegrablePath": "e63cf6d6761504bd6c96766f5d7d6bba386e49db03ebc5c3c5a414386687240c",
    "SelectedRatioIntegral": "3caf82e3170e160bf6730462d216e6d1afef88b136b406d2132380ec536a7b09",
    "SelectedMeanPath": "66d2519478aabdb1341c4610159ceabe6c40daaa8ae27c8376d09e54204b7fae",
    "PositiveWeightedMeanSource": "dde7452af30a92d60544ab005ae891e9c10f0dac013c91cf3fbd127aa2b08688",
    "ConditionalWeightedSupport": "f8771171bc62cade858e742380fa3593659d6de5e0589b8ee2f839597329e0d4",
    "ComplementaryConditionalBranches": "d1e665026abd7f6e1428cd6c6fdd19026a1c55f3651a67104524ecd7942bde65",
    "WeightedConditionalSource": "f04d8e24060a73e16e6fee550926abcd8ee1322d0c328066932cd5fc458613a6",
    "WeightedBranchSourcePath": "2567f27cee52018466e6e54c34a8039991ff0a89a23349fdfa594aaea49696a2",
}
_IMPORTS = {
    "CondExpPath": (
        "Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic",
        "Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut",
        "Mathlib.MeasureTheory.Function.ConditionalExpectation.Real",
        "Mathlib.MeasureTheory.Integral.Bochner.ContinuousLinearMap",
        "Mathlib.Analysis.Calculus.Deriv.Mul",
        "Mathlib.Analysis.Calculus.Deriv.Add",
        "Mathlib.Analysis.Calculus.Deriv.Inv",
        "Mathlib.Analysis.Calculus.Deriv.Pow",
        "Mathlib.Analysis.Calculus.ParametricIntegral",
    ),
    "CondExpIntegrablePath": ("AutoEIF.CondExpPath",),
    "SelectedRatioIntegral": ("AutoEIF.CondExpPath",),
    "SelectedMeanPath": ("AutoEIF.CondExpIntegrablePath", "AutoEIF.SelectedRatioIntegral"),
    "PositiveWeightedMeanSource": ("AutoEIF.SelectedMeanPath",),
    "ConditionalWeightedSupport": (
        "Mathlib.MeasureTheory.Function.ConditionalExpectation.Indicator", "Mathlib.Tactic",
    ),
    "ComplementaryConditionalBranches": ("AutoEIF.ConditionalWeightedSupport",),
    "WeightedConditionalSource": (
        "AutoEIF.ComplementaryConditionalBranches",
        "Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut",
    ),
    "WeightedBranchSourcePath": (
        "AutoEIF.PositiveWeightedMeanSource", "AutoEIF.WeightedConditionalSource",
    ),
}
_SUPPORT_PINS = {
    "test_joined_condexp_integrable_path.py":
        "0e70f6cb5a3d73a060797f56ec9ac31eef84ccca960d4fd6aea9ff438fb11107",
    "test_joined_conditional_weighted_support.py":
        "c24c5667b456dbe4863c9669ce1bcda22ee802b9a26fed872b0231fb16e9d604",
}
_HEADER = r"""import AutoEIF.WeightedBranchSourcePath

open MeasureTheory
open scoped ENNReal Topology
open AutoEIF.CondExpPath

namespace @@NS@@

universe u
"""
# The expected proposition and local witness must share the same universe.
# Repeated Type* binders otherwise introduce independent rigid levels.
_GLOBAL_BINDERS = "{Ω : Type u} {m₀ : MeasurableSpace Ω}\n      "
_TRANSFER_BINDERS = r"""(P : Measure[m₀] Ω) (s f : Ω → ℝ) (t : ℝ) {M : ℝ}
      (hs : Measurable[m₀] s) (hsb : ∀ x, |s x| ≤ M)
      (hpos : ∀ x, 0 ≤ 1 + t * s x) (hf : Integrable f P)"""
_MAIN_BINDERS = r"""{m n : MeasurableSpace Ω} (hmn : m ≤ n) (hn : n ≤ m₀)
      (P : Measure[m₀] Ω) [IsProbabilityMeasure P]
      (I g s : Ω → ℝ) (δ : ℝ) (hδ : 0 < δ)
      (hI : Measurable[m₀] I) (hIbinary : ∀ x, I x = 0 ∨ I x = 1)
      (hIg : Integrable (fun x => I x * g x) P)
      (hJg : Integrable (fun x => (1 - I x) * g x) P)
      {M : ℝ} (hM : 0 < M)
      (hs : Measurable[m₀] s) (hsb : ∀ x, |s x| ≤ M)
      (hsmean : ∫ x, s x ∂P = 0)
      (p u₁ u₀ : Measure[m₀] Ω → Ω → ℝ)
      (hversions : ∀ᶠ t : ℝ in 𝓝 0,
        StronglyMeasurable[m] (u₁ (affinePath P s t)) ∧
        StronglyMeasurable[m] (u₀ (affinePath P s t)) ∧
        ((affinePath P s t)[I | m] =ᵐ[affinePath P s t] p (affinePath P s t)) ∧
        ((affinePath P s t)[fun x => I x * g x | n] =ᵐ[affinePath P s t]
          fun x => I x * u₁ (affinePath P s t) x) ∧
        ((affinePath P s t)[fun x => (1 - I x) * g x | n] =ᵐ[affinePath P s t]
          fun x => (1 - I x) * u₀ (affinePath P s t) x))"""


def _curve(*, propensity="(affinePath P s t)", selected="(affinePath P s t)",
           unselected="(affinePath P s t)", outer="(affinePath P s t)"):
    p = f"(p {propensity} x)"
    u1, u0 = f"(u₁ {selected} x)", f"(u₀ {unselected} x)"
    denominator = f"(δ * {p} + (1 - {p}))"
    return ("(fun t : ℝ => ∫ x,\n"
            f"        {u1} * (δ * {p} / {denominator}) +\n"
            f"        {u0} * ((1 - {p}) / {denominator}) ∂{outer})")


_W = "(δ * I y + (1 - I y))"
_N = f"(P[fun y => {_W} * g y | m]) x"
_B = f"(P[fun y => {_W} * g y * s y | m]) x"
_D = f"(P[fun y => {_W} | m]) x"
_C = f"(P[fun y => {_W} * s y | m]) x"
_CORRECTION = f"{_N} * {_C} / ({_D})^2"
_RATE = f"(∫ x, s x * {_N} / {_D} + {_B} / {_D} -\n        {_CORRECTION} ∂P)"
_RATE_WITHOUT_CORRECTION = f"(∫ x, s x * {_N} / {_D} + {_B} / {_D} ∂P)"
_CURVE = _curve()
_DECLARATIONS = {
    "integrability_under_affine_density": (
        _GLOBAL_BINDERS + _TRANSFER_BINDERS,
        "Integrable f (affinePath P s t)",
        f"@{_LIB}.integrable_affinePath_of_integrable",
    ),
    "law_indexed_branch_source_derivative": (
        _GLOBAL_BINDERS + _MAIN_BINDERS,
        f"HasDerivAt\n      {_CURVE}\n      {_RATE} 0",
        f"@{_LIB}.hasDerivAt_branchSource_affine",
    ),
}
# Every mutation changes only the conclusion. Eventual version equations,
# pointwise binary I, fixed I/g/delta and the full legal-score block stay fixed.
_MUTATIONS = {
    "frozen_propensity": (
        "law_indexed_branch_source_derivative", "statement",
        _CURVE, _curve(propensity="P"),
    ),
    "frozen_selected_arm": (
        "law_indexed_branch_source_derivative", "statement",
        _CURVE, _curve(selected="P"),
    ),
    "frozen_outer_law": (
        "law_indexed_branch_source_derivative", "statement",
        _CURVE, _curve(outer="P"),
    ),
    "missing_denominator_correction": (
        "law_indexed_branch_source_derivative", "statement",
        _RATE, _RATE_WITHOUT_CORRECTION,
    ),
    "wrong_rate_sign": (
        "law_indexed_branch_source_derivative", "statement",
        _RATE, f"((-1 : ℝ) * {_RATE})",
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
            lines.append("  with_reducible exact @library_witness")
            witness_lines[name] = len("\n".join(lines).splitlines())
    lines.extend(["", "end " + namespace, ""])
    return "\n".join(lines), witness_lines


_CONTRACT, _ = _render()
_THEOREMS = tuple(f"{_LIB}.{name}" for name in (
    "integrable_affinePath_of_integrable", "hasDerivAt_branchSource_affine",
)) + tuple(f"{_NS}.{name}" for name in _DECLARATIONS)
_AUDIT = "import WeightedBranchPathIndependentContract\n" + "\n".join(
    f"#print axioms {name}" for name in _THEOREMS) + "\n"


def _imports(name, source):
    observed = tuple(re.findall(
        r"^\s*import\s+(\S+)", strip_comments_and_literals(source), re.M))
    assert observed == _IMPORTS[name], (name, observed, _IMPORTS[name])
    return observed


def test_branch_path_contracts_closure_and_comment_control():
    assert len(_DECLARATIONS) == 2 and len(_MUTATIONS) == 5 and len(_PINS) == 9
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
        assert component == "statement" and before != after
        assert _DECLARATIONS[gate][1].count(before) == 1
        probe, lines = _render(mutation=name, propositions_only=True)
        assert not lines and "\naxiom " not in probe and "sorry" not in probe
        assert _MAIN_BINDERS in probe.replace("\n    ", "\n")
    assert "hversions : ∀ᶠ t : ℝ in 𝓝 0" in _MAIN_BINDERS
    assert "(p u₁ u₀ : Measure[m₀] Ω → Ω → ℝ)" in _MAIN_BINDERS
    assert "(hIbinary : ∀ x, I x = 0 ∨ I x = 1)" in _MAIN_BINDERS
    assert "Integrable u" not in _MAIN_BINDERS and "0 < p" not in _MAIN_BINDERS
    assert "let w" not in _CONTRACT and "let N" not in _CONTRACT
    commented = (
        "/- Outer /-\nimport Unknown.Nested\n-/ -/\n"
        "import AutoEIF.PositiveWeightedMeanSource\nimport AutoEIF.WeightedConditionalSource\n"
    )
    _imports("WeightedBranchSourcePath", commented)
    with pytest.raises(AssertionError):
        _imports("WeightedBranchSourcePath", commented + "import Unknown.Actual\n")


# Same independent eight-atom witness law as the single-law source tests.
# No compiler or source-gradient construction enters these finite data.
_P = tuple(F(k, 18) for k in (1, 3, 2, 2, 3, 1, 1, 5))
_OUTER = (0, 0, 0, 0, 1, 1, 1, 1)
_ARM = tuple(map(F, (0, 0, 1, 1, 0, 0, 1, 1)))
_G = tuple(map(F, (-2, 4, 5, 9, 1, 7, -3, 11)))
_S = tuple(F(i) - F(71, 18) for i in range(8))
_M = F(4)
_TIMES = (F(-1, 8), F(-1, 16), F(0), F(1, 16), F(1, 8))
_DELTAS = (F(1, 2), F(1), F(2), F(5))


def _tilted(law, score, t):
    assert abs(t) < 1 / _M
    result = tuple(p * (1 + t*s) for p, s in zip(law, score))
    assert all(p > 0 for p in result) and sum(result, F(0)) == 1
    return result


def _versions(law, outer, arm, outcome, *, off_shift=F(0)):
    # Off-arm versions depend on the current law but are not forced to zero.
    off1 = 37 + 11*law[0] + off_shift
    off0 = -11 - 13*law[-1] - off_shift
    propensity, selected, unselected = {}, {}, {}
    for cell in set(outer):
        indices = [i for i, x in enumerate(outer) if x == cell]
        mass = sum((law[i] for i in indices), F(0))
        a = sum((law[i]*arm[i] for i in indices), F(0))
        b = sum((law[i]*(1-arm[i]) for i in indices), F(0))
        c = sum((law[i]*arm[i]*outcome[i] for i in indices), F(0))
        d = sum((law[i]*(1-arm[i])*outcome[i] for i in indices), F(0))
        propensity[cell] = a / mass
        selected[cell] = c / a if a else off1
        unselected[cell] = d / b if b else off0
    return tuple(tuple(table[x] for x in outer)
                 for table in (propensity, selected, unselected))


def _check_versions(law, outer, arm, outcome, versions):
    p, u1, u0 = versions
    fine = tuple(zip(outer, arm))
    assert all(a in (0, 1) for a in arm)
    for i in range(len(law)):
        for j in range(len(law)):
            if fine[i] == fine[j]:
                assert outer[i] == outer[j]
            if outer[i] == outer[j]:
                assert u1[i] == u1[j] and u0[i] == u0[j]
    assert _conditional(law, outer, arm) == p
    assert _conditional(law, fine, tuple(a*y for a, y in zip(arm, outcome))) == tuple(
        a*u for a, u in zip(arm, u1))
    assert _conditional(law, fine, tuple((1-a)*y for a, y in zip(arm, outcome))) == tuple(
        (1-a)*u for a, u in zip(arm, u0))


def _branch_source(law, baseline, outer, arm, outcome, delta, *, freeze=None,
                   off_shift=F(0)):
    p, u1, u0 = _versions(law, outer, arm, outcome, off_shift=off_shift)
    p0, v1, v0 = _versions(baseline, outer, arm, outcome, off_shift=off_shift)
    if freeze == "propensity":
        p = p0
    if freeze == "selected":
        u1 = v1
    if freeze == "unselected":
        u0 = v0
    measure = baseline if freeze == "outer" else law
    values = tuple(
        a*delta*b/(delta*b+1-b) + c*(1-b)/(delta*b+1-b)
        for a, b, c in zip(u1, p, u0))
    return sum((q*v for q, v in zip(measure, values)), F(0))


def _cell_affine_coefficients(baseline, outer, arm, outcome, score):
    # m,a,b,c,d are literal finite cell sums of affine atom masses.
    # The pairs are polynomial coefficients (constant, coefficient of t),
    # not coefficients taken from any theorem rate or symbolic compiler.
    cells = []
    for cell in sorted(set(outer)):
        indices = [i for i, x in enumerate(outer) if x == cell]

        def pair(values):
            return (sum((baseline[i]*values[i] for i in indices), F(0)),
                    sum((baseline[i]*score[i]*values[i] for i in indices), F(0)))

        cells.append(tuple(pair(values) for values in (
            (F(1),)*len(baseline), arm, tuple(1-a for a in arm),
            tuple(a*y for a, y in zip(arm, outcome)),
            tuple((1-a)*y for a, y in zip(arm, outcome)),
        )))
    return cells


def _product_ratio_first_coefficient(m, a, d):
    # For affine m,a,d, expand m(t)*a(t) through degree 1 and solve
    # d(t)*result(t)=m(t)*a(t) at degrees 0 and 1. d(0)>0.
    # This is exact rational coefficient extraction, not a finite-difference
    # estimate or a derivative engine used by AutoEIF.
    assert d[0] > 0
    numerator0 = m[0]*a[0]
    numerator1 = m[1]*a[0] + m[0]*a[1]
    return (numerator1*d[0] - numerator0*d[1]) / d[0]**2


def _direct_finite_rate(delta, *, freeze=None):
    total = F(0)
    for mass, a, b, c, d in _cell_affine_coefficients(_P, _OUTER, _ARM, _G, _S):
        denominator = tuple(delta*x+y for x, y in zip(a, b))
        numerator = tuple(delta*x+y for x, y in zip(c, d))
        if freeze == "propensity":
            # Freeze decision probabilities only. Both arm means and outer
            # law still move, so differentiate m*c/a and m*d/b separately.
            if a[0]:
                total += delta*a[0]/denominator[0] * _product_ratio_first_coefficient(
                    mass, c, a)
            if b[0]:
                total += b[0]/denominator[0] * _product_ratio_first_coefficient(mass, d, b)
            continue
        if freeze == "selected":
            u1 = c[0]/a[0]
            numerator = tuple(delta*u1*x+y for x, y in zip(a, d))
        if freeze == "unselected":
            u0 = d[0]/b[0]
            numerator = tuple(delta*x+u0*y for x, y in zip(c, b))
        outer = (mass[0], F(0)) if freeze == "outer" else mass
        total += _product_ratio_first_coefficient(outer, numerator, denominator)
    return total


def _literal_moment_terms(law, outer, arm, outcome, score, delta):
    # Separately evaluate the explicitly stated Lean rate by finite CE sums.
    weight = tuple(delta*a + 1-a for a in arm)
    n = _conditional(law, outer, tuple(w*y for w, y in zip(weight, outcome)))
    d = _conditional(law, outer, weight)
    b = _conditional(law, outer, tuple(w*y*s for w, y, s in zip(weight, outcome, score)))
    c = _conditional(law, outer, tuple(w*s for w, s in zip(weight, score)))
    assert all(x > 0 for x in d)
    outer_term = sum((q*s*a/e for q, s, a, e in zip(law, score, n, d)), F(0))
    numerator = sum((q*a/e for q, a, e in zip(law, b, d)), F(0))
    correction = sum((q*a*f/e**2 for q, a, f, e in zip(law, n, c, d)), F(0))
    return outer_term, numerator, correction


def _finite_oracle_checks():
    assert sum(_P, F(0)) == 1
    assert sum((p*s for p, s in zip(_P, _S)), F(0)) == 0
    assert max(map(abs, _S)) < _M
    assert len(set(_OUTER)) == 2 < len(set(zip(_OUTER, _ARM))) == 4 < len(_P)
    receipts = {}
    for t in _TIMES:
        law = _tilted(_P, _S, t)
        versions = _versions(law, _OUTER, _ARM, _G)
        _check_versions(law, _OUTER, _ARM, _G, versions)
        for delta in _DELTAS:
            direct_value = F(0)
            for mass, a, b, c, d in _cell_affine_coefficients(_P, _OUTER, _ARM, _G, _S):
                m, av, bv, cv, dv = tuple(x[0]+t*x[1] for x in (mass, a, b, c, d))
                direct_value += m*(delta*cv+dv)/(delta*av+bv)
            assert _branch_source(law, _P, _OUTER, _ARM, _G, delta) == direct_value
            if delta == 1:
                assert direct_value == sum((q*y for q, y in zip(law, _G)), F(0))
    for delta in _DELTAS:
        direct = _direct_finite_rate(delta)
        outer, numerator, correction = _literal_moment_terms(
            _P, _OUTER, _ARM, _G, _S, delta)
        assert direct == outer + numerator - correction
        rates = {name: _direct_finite_rate(delta, freeze=name)
                 for name in ("propensity", "selected", "unselected", "outer")}
        receipts[str(delta)] = {
            "direct_derivative_at_zero": str(direct),
            "literal_rate": str(outer+numerator-correction),
            "frozen_source_derivatives_at_zero": {k: str(v) for k, v in rates.items()},
            "outer": str(outer), "numerator": str(numerator), "correction": str(correction),
        }
        if delta == 1:
            assert direct == sum((q*s*y for q, s, y in zip(_P, _S, _G)), F(0))
        if delta == 2:
            # These are derivative discrepancies AT ZERO, not just unequal
            # source values at some nonzero t, which could differ by O(t²).
            for name, rate in rates.items():
                assert direct != rate, (name, direct, rate)
            assert direct != 0 and correction != 0 and outer != 0
            assert direct != outer + numerator
            assert direct != -direct
            assert set(_MUTATIONS) == {
                "frozen_propensity", "frozen_selected_arm", "frozen_outer_law",
                "missing_denominator_correction", "wrong_rate_sign",
            }
    return {
        "method": "exact first coefficient of direct finite-cell rational source at zero",
        "not_finite_difference_or_EIF_or_compiler": True,
        "delta_rates": receipts,
    }


def test_branch_path_exact_finite_derivatives_at_zero():
    _finite_oracle_checks()


def _endpoint_checks():
    baseline = (F(2, 5), F(3, 5))
    outer, arm, outcome, score = (0, 1), (F(0), F(1)), (F(2), F(5)), (F(-3), F(2))
    assert sum((p*s for p, s in zip(baseline, score)), F(0)) == 0
    assert max(map(abs, score)) < _M
    for t in _TIMES:
        law = _tilted(baseline, score, t)
        versions = _versions(law, outer, arm, outcome)
        other_versions = _versions(law, outer, arm, outcome, off_shift=F(19))
        _check_versions(law, outer, arm, outcome, versions)
        _check_versions(law, outer, arm, outcome, other_versions)
        p, u1, u0 = versions
        assert p == (F(0), F(1))
        assert u1[0] != 0 and u0[1] != 0
        assert u1[0] != other_versions[1][0] and u0[1] != other_versions[2][1]
        for delta in _DELTAS:
            source = _branch_source(law, baseline, outer, arm, outcome, delta)
            alternative = _branch_source(
                law, baseline, outer, arm, outcome, delta, off_shift=F(19))
            assert source == alternative == sum(
                (q*y for q, y in zip(law, outcome)), F(0))
    # Both endpoint-cell sources simplify identically to Q_t[g]. Its exact
    # coefficient at zero is this direct atom sum, for every positive delta.
    derivative = sum((p*s*y for p, s, y in zip(baseline, score, outcome)), F(0))
    for delta in _DELTAS:
        outer_term, numerator, correction = _literal_moment_terms(
            baseline, outer, arm, outcome, score, delta)
        assert derivative == outer_term+numerator-correction
    return {"endpoint_source": "same Q_t[g] for arbitrary impossible-arm versions",
            "direct_derivative_at_zero": str(derivative),
            "deltas": [str(delta) for delta in _DELTAS]}


def test_endpoint_versions_and_same_source_unit_tilt_derivative():
    _endpoint_checks()


@pytest.fixture(scope="module")
def weighted_branch_path_kernel(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("weighted_branch_source_path").resolve()
    report = {"scope": "LAW_INDEXED_BRANCH_SOURCE_BOUNDED_AFFINE_COMPONENT_ONLY",
              "source_revision": os.environ.get("AUTOEIF_FROZEN_SOURCE_SHA", "UNKNOWN"),
              "original_source_cases_accepted": [],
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
    contract = root / "WeightedBranchPathIndependentContract.lean"
    contract.write_text(_CONTRACT, encoding="utf-8")
    audit = root / "WeightedBranchPathIndependentAudit.lean"
    audit.write_text(_AUDIT, encoding="utf-8")
    external = DEFAULT_CONFIG.lean_path()
    path = str(root) + os.pathsep + external
    boundary = containment.probe(containment.lean_ro_paths(DEFAULT_CONFIG.lean_exe, external))
    report["finite_oracle"] = _finite_oracle_checks()
    report["endpoint_oracle"] = _endpoint_checks()
    (root / "finite_oracle.json").write_text(json.dumps(
        {"interior": report["finite_oracle"], "endpoints": report["endpoint_oracle"]},
        indent=2) + "\n", encoding="utf-8")
    report.update(source_sha256={p.name: _digest(p) for p in sources},
                  test_source_sha256=_digest(Path(__file__).resolve()),
                  support_source_sha256=_SUPPORT_PINS,
                  contract_source_sha256=_digest(contract), audit_source_sha256=_digest(audit),
                  witness_transparency="normal_original_forall_then_reducible_final_exact",
                  lean_executable=str(DEFAULT_CONFIG.lean_exe), lean_path=path,
                  contained=boundary.available, containment=boundary.mechanism,
                  containment_reason=boundary.reason)
    _save(root, report)
    assert boundary.available, boundary.reason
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
    "failed to synthesize", "could not synthesize", "function expected",
    "don't know how to synthesize",
    "unsolved goals", "sorryax", "?m.", "maximum recursion depth",
    "maximum number of heartbeats", "(deterministic) timeout",
)
_RESOURCE_ERRORS = (
    "timeout", "timed out", "heartbeats", "stack overflow", "out of memory",
    "killed", "interrupted", "allocation failed", "setup error", "no such file",
    "permission denied", "failed to load", "unknown package", "cannot find",
)


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("REQUIRE_LEAN") != "1",
                    reason="explicit REQUIRE_LEAN=1 kernel gate; pinned Lean required")
@pytest.mark.parametrize("mutation", (None, *_MUTATIONS))
def test_real_lean_weighted_branch_source_path(weighted_branch_path_kernel, mutation):
    root, positive, original_opts = weighted_branch_path_kernel
    assert positive["complete"] and positive["positive_status"] == "PASS"
    if mutation is None:
        return
    gate = _MUTATIONS[mutation][0]
    namespace = f"{_NS}_{mutation}"
    probe_text, _ = _render(namespace + "_Statement", mutation, propositions_only=True)
    text, witness_lines = _render(namespace, mutation)
    probe = root / f"WeightedBranchPathStatement_{mutation}.lean"
    probe.write_text(probe_text, encoding="utf-8")
    source = root / f"WeightedBranchPathMutation_{mutation}.lean"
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
        assert not any(token in lowered for token in _MALFORMED + _RESOURCE_ERRORS), transcript
        errors = re.findall(
            re.escape(source.name) + r":(\d+):(\d+): error(?:\([^)]*\))?:([^\n]*)",
            transcript)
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
