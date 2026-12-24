"""One-law static tilted-mixture identity only; no source/derivative/EIF claim.

Total division is an algebraic convention, not a statistical domain extension.
The general lemma is proved for a [0,1]-valued selection; only the corollaries
assume an almost-surely binary selection, and the fractional controls below
exist to keep that distinction visible rather than to stand in for a binary
model.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
from fractions import Fraction as F
from pathlib import Path

import pytest
from _artifact_dir import artifact_dir
from test_joined_condexp_integrable_path import _compile, _digest, _save

from autoeif.formal import containment
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import STANDARD_AXIOMS, parse_axioms

_REPO = Path(__file__).resolve().parents[1]
_H = "ComplementaryConditionalBranches"
_N = "AutoEIF.ComplementaryBranchesContract"
#: SHA-256 of each Lean module the contract depends on, including
#: lean/proofs/ComplementaryConditionalBranches.lean. A change to a module must change
#: its pin; an unexplained move means drift. An unfilled placeholder fails loudly.
_PINS = {
    "ConditionalWeightedSupport":
        "f8771171bc62cade858e742380fa3593659d6de5e0589b8ee2f839597329e0d4",
    _H: "d1e665026abd7f6e1428cd6c6fdd19026a1c55f3651a67104524ecd7942bde65",
}


def _layer(point: str, bound: str) -> dict:
    """Literal Lean text for one independent restatement of the identity.

    Each restatement uses its own point and bound variable names, so every
    mutation anchor below occurs exactly once in the contract file even though
    the conditional propensity term itself occurs five times per restatement.
    """
    p = f"(Q[I | m]) {point}"
    n1 = f"(Q[fun {bound} => I {bound} * g {bound} | m]) {point}"
    n0 = f"(Q[fun {bound} => (1 - I {bound}) * g {bound} | m]) {point}"
    d = f"(δ * {p} + (1 - {p}))"
    w = f"δ * I {bound} + (1 - I {bound})"
    a1 = f"({n1} / {p}) * (δ * {p} / {d})"
    a0 = f"({n0} / (1 - {p})) * ((1 - {p}) / {d})"
    return {
        "p": p, "n1": n1, "n0": n0, "d": d, "w": w, "a1": a1, "a0": a0,
        "sum": a1 + " +\n      " + a0,
        "rhs": (f"(Q[fun {bound} => ({w}) * g {bound} | m]) {point} /\n"
                f"      (Q[fun {bound} => {w} | m]) {point}"),
    }


_L = _layer("x", "y")
_B = _layer("z", "u")
_O = _layer("a", "b")
_OUTER_RHS = f"∫ a, {_O['rhs']} ∂Q"

_CONTRACT = r"""import AutoEIF.ComplementaryConditionalBranches
open MeasureTheory
namespace AutoEIF.ComplementaryBranchesContract
variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

/-- Independent restatement of the GENERAL [0,1]-selection identity. -/
theorem exact_contract {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (Q : Measure[m₀] Ω) [IsFiniteMeasure Q] (R : Measure[m₀] Ω)
    (m₁ : MeasurableSpace Ω)
    (I g : Ω → ℝ) (δ : ℝ) (hδ : 0 < δ) (hI : Integrable I Q)
    (hIbounds : ∀ᵐ x ∂Q, 0 ≤ I x ∧ I x ≤ 1)
    (hIg : Integrable (fun x => I x * g x) Q)
    (hJg : Integrable (fun x => (1 - I x) * g x) Q) :
    ∀ᵐ x ∂Q,
      """ + _L["sum"] + " =\n      " + _L["rhs"] + r""" := by
  exact AutoEIF.ComplementaryConditionalBranches.selected_mixture_eq_weighted_condExp
    hm Q I g δ hδ hI hIbounds hIg hJg

/-- Independent restatement of the EARNED branch identity: the selection is
almost surely binary, which the general lemma does not assume. -/
theorem branch_contract {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (Q : Measure[m₀] Ω) [IsFiniteMeasure Q] (R : Measure[m₀] Ω)
    (I g : Ω → ℝ) (δ : ℝ) (hδ : 0 < δ) (hI : Integrable I Q)
    (hIbinary : ∀ᵐ z ∂Q, I z = 0 ∨ I z = 1)
    (hIg : Integrable (fun z => I z * g z) Q)
    (hJg : Integrable (fun z => (1 - I z) * g z) Q) :
    ∀ᵐ z ∂Q,
      """ + _B["sum"] + " =\n      " + _B["rhs"] + r""" := by
  exact AutoEIF.ComplementaryConditionalBranches.complementary_branch_eq_weighted_condExp
    hm Q I g δ hδ hI hIbinary hIg hJg

/-- Independent restatement of the outer aggregation against the SAME law. -/
theorem outer_contract {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (Q : Measure[m₀] Ω) [IsFiniteMeasure Q] (R : Measure[m₀] Ω)
    (I g : Ω → ℝ) (δ : ℝ) (hδ : 0 < δ) (hI : Integrable I Q)
    (hIbounds : ∀ᵐ a ∂Q, 0 ≤ I a ∧ I a ≤ 1)
    (hIg : Integrable (fun a => I a * g a) Q)
    (hJg : Integrable (fun a => (1 - I a) * g a) Q) :
    (∫ a, """ + _O["sum"] + " ∂Q) =\n      " + _OUTER_RHS + r""" := by
  exact
    AutoEIF.ComplementaryConditionalBranches.integral_selected_mixture_eq_integral_weighted_condExp
      hm Q I g δ hδ hI hIbounds hIg hJg

end AutoEIF.ComplementaryBranchesContract
"""

_THEOREMS = (
    "AutoEIF.ConditionalWeightedSupport.condExp_mul_eq_zero_on_condExp_zero",
    "AutoEIF.ConditionalWeightedSupport.condExp_mul_eq_condExp_mul_div",
) + tuple(f"AutoEIF.{_H}.{name}" for name in (
    "mixture_eq_weighted_ratio",
    "integrable_of_arms",
    "selected_mixture_eq_weighted_condExp",
    "bounds_of_binary",
    "branch_weight_two_point",
    "weight_pos",
    "indicator_binary",
    "complementary_branch_eq_weighted_condExp",
    "event_branch_eq_weighted_condExp",
    "integral_selected_mixture_eq_integral_weighted_condExp",
    "integral_complementary_branch_eq_integral_weighted_condExp",
)) + tuple(f"{_N}.{name}" for name in
           ("exact_contract", "branch_contract", "outer_contract"))
_AUDIT = "import ComplementaryBranchesContract\n" + "\n".join(
    f"#print axioms {t}" for t in _THEOREMS) + "\n"

# Each mutation keeps the file well formed and changes the intended mechanism,
# so the kernel must reject it on a type mismatch. The last four reach the
# LEFT-hand branch table and the outer law, which the earlier five never touch.
_MUTATIONS = {
    "incorrect_complement": (_L["n0"], _L["n1"]),
    "wrong_delta_weight": (
        _L["rhs"], _L["rhs"].replace(_L["w"], "I y + δ * (1 - I y)")),
    "wrong_arm_sign": (_L["sum"], _L["a1"] + " -\n      " + _L["a0"]),
    "omitted_arm": (_L["sum"], _L["a1"]),
    "wrong_argument_law": (_L["rhs"], _L["rhs"].replace("Q[", "R[")),
    # Freeze the nuisance propensity at a different law on the LEFT.
    "frozen_left_propensity": (
        f"({_L['n1']} / {_L['p']})", f"({_L['n1']} / (R[I | m]) x)"),
    # Condition the LEFT arm numerator on an unrelated sigma-algebra.
    "wrong_conditioning_sigma": (
        _L["n1"], _L["n1"].replace("| m]", "| m₁]")),
    # Freeze the complementary arm's law on the LEFT of the binary layer.
    "frozen_left_arm_law": (
        f"({_B['n0']} / (1 - {_B['p']}))",
        f"({_B['n0'].replace('Q[', 'R[')} / (1 - {_B['p']}))"),
    # Freeze the outer aggregation law.
    "frozen_outer_law": (_OUTER_RHS, _OUTER_RHS.replace(" ∂Q", " ∂R")),
}

# ---------------------------------------------------------------------------
# Independent finite oracle. Exact rationals, no AutoEIF code, no floats, and
# no shared helper with the Lean proof. Three cells: zero conditional
# selection mass, full conditional selection mass, and a mixed cell.
# ---------------------------------------------------------------------------
_CELLS = (0, 0, 1, 1, 2, 2)
_G = tuple(map(F, (-3, 5, -4, 8, -2, 6)))
_BINARY = tuple(map(F, (0, 0, 1, 1, 0, 1)))
_FRACTIONAL = (F(0), F(0), F(1), F(1), F(1, 4), F(3, 4))
_BASE = tuple(F(v, 12) for v in (1, 3, 2, 1, 1, 4))
_CHANGED = tuple(F(v, 12) for v in (2, 1, 1, 3, 4, 1))
_LAWS = {"baseline": _BASE, "changed": _CHANGED,
         "finite_nonprobability": tuple(3 * p for p in _BASE)}
#: The D-row tilt grid, including a tilt BELOW one.
_DELTAS = (F(1, 2), F(1), F(2), F(5))
#: Hand-computed cell-2 values of the identity, by family and selection.
#: Endpoint cells are tilt-free: cell 0 gives the plain conditional outcome
#: mean (3 and -1/3), cell 1 gives the other one (0 and 5).
_ENDPOINTS = {"baseline": (F(3), F(0)), "changed": (F(-1, 3), F(5))}
_MIXED = {
    ("baseline", "binary"): {
        F(1, 2): F(10, 3), F(1): F(22, 5), F(2): F(46, 9), F(5): F(118, 21)},
    ("baseline", "fractional"): {
        F(1, 2): F(106, 27), F(1): F(22, 5), F(2): F(158, 33), F(5): F(46, 9)},
    ("changed", "binary"): {
        F(1, 2): F(-10, 9), F(1): F(-2, 5), F(2): F(2, 3), F(5): F(22, 9)},
    ("changed", "fractional"): {
        F(1, 2): F(-26, 33), F(1): F(-2, 5), F(2): F(2, 27), F(5): F(2, 3)},
}


def _div(a, b):
    return a / b if b else F(0)


def _values(law, indicator, delta):
    result = []
    for cell in (0, 1, 2):
        rows = [(q, i, g) for c, q, i, g in zip(_CELLS, law, indicator, _G)
                if c == cell]
        mass = sum((q for q, _, _ in rows), F(0))
        p = sum((q * i for q, i, _ in rows), F(0)) / mass
        n1 = sum((q * i * g for q, i, g in rows), F(0)) / mass
        n0 = sum((q * (1 - i) * g for q, i, g in rows), F(0)) / mass
        d = delta * p + 1 - p
        a1 = _div(n1, p) * _div(delta * p, d)
        a0 = _div(n0, 1 - p) * _div(1 - p, d)
        # Independently sum raw weighted observations; no conditional moments.
        weighted = _div(sum((q * (delta * i + 1 - i) * g
                             for q, i, g in rows), F(0)),
                        sum((q * (delta * i + 1 - i) for q, i, _ in rows), F(0)))
        swapped = _div(sum((q * (i + delta * (1 - i)) * g
                            for q, i, g in rows), F(0)),
                       sum((q * (i + delta * (1 - i)) for q, i, _ in rows), F(0)))
        wrong_complement = a1 + _div(n1, 1 - p) * _div(1 - p, d)
        result.append((p, a1 + a0, weighted, wrong_complement,
                       swapped, a1 - a0, a1))
    return tuple(zip(*result))


@pytest.mark.parametrize("law_name", tuple(_LAWS))
@pytest.mark.parametrize("delta", _DELTAS)
def test_exact_finite_endpoint_and_mixed_cells(law_name, delta):
    law = _LAWS[law_name]
    assert all(q > 0 for q in law) and min(_G) < 0 < max(_G)
    assert sum(law) == (3 if law_name == "finite_nonprobability" else 1)
    family = "changed" if law_name == "changed" else "baseline"
    endpoints = _ENDPOINTS[family]
    for name, indicator in (("binary", _BINARY), ("fractional", _FRACTIONAL)):
        p, branch, weighted, bad_comp, swapped, bad_sign, omitted = _values(
            law, indicator, delta)
        assert p[0] == 0 and p[1] == 1 and 0 < p[2] < 1
        # The identity itself, by two independent routes.
        assert branch == weighted
        assert weighted == (*endpoints, _MIXED[(family, name)][delta])
        # Every discriminator the identity must separate.
        assert all(bad != branch for bad in (bad_comp, bad_sign, omitted))
        if delta == 1:
            # At an untilted weight the arm exchange is inert BY CONSTRUCTION,
            # so this one discriminator carries no information at delta = 1.
            assert swapped == weighted
        else:
            assert swapped != weighted
        other_law = _BASE if law_name == "changed" else _CHANGED
        assert _values(other_law, indicator, delta)[2] != weighted
        # The two-point weight support is what the binary corollary adds and
        # what a strictly fractional selection does not have.
        weights = tuple(delta * i + 1 - i for i in indicator)
        if name == "binary":
            assert all(w in (delta, F(1)) for w in weights)
        elif delta != 1:
            assert any(w not in (delta, F(1)) for w in weights)


@pytest.mark.parametrize("key", tuple(_MIXED))
def test_tilt_actually_moves_the_target(key):
    """A tilt grid that left the target fixed would make the oracle vacuous."""
    values = tuple(_MIXED[key][d] for d in _DELTAS)
    assert len(set(values)) == len(_DELTAS)


@pytest.fixture(scope="module")
def branch_kernel(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("complementary_branches").resolve()
    report = {"scope": "ONE_LAW_STATIC_TILTED_MIXTURE_COMPONENT_ONLY",
              "original_source_cases_accepted": [], "complete": False,
              "compiled_external_dependencies_authenticated": False, "stages": {}}
    _save(root, report)
    configured = artifact_dir(__file__)
    if configured:
        dest = Path(configured)
        assert dest.is_absolute() and ".." not in dest.parts
        assert dest != Path("/") and dest.parent.is_dir()
        assert all(not p.is_symlink() for p in (dest, *dest.parents))
        dest.mkdir()

        def retain():
            files = {}
            for source in sorted(root.rglob("*")):
                assert not source.is_symlink()
                if source.is_file() and source.suffix in (".lean", ".json", ".txt"):
                    rel = source.relative_to(root)
                    target = dest / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, target)
                    files[str(rel)] = _digest(target)
            (dest / "retention.json").write_text(json.dumps(files, indent=2) + "\n")
        request.addfinalizer(retain)
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs pinned dependencies"
    (root / "AutoEIF").mkdir()
    sources = []
    for name, expected in _PINS.items():
        assert "@@" not in expected, f"unfilled pin placeholder: {name}"
        target = root / "AutoEIF" / f"{name}.lean"
        target.write_bytes((_REPO / "lean/proofs" / target.name).read_bytes())
        assert _digest(target) == expected, f"source drift: {name}"
        sources.append(target)
    contract = root / "ComplementaryBranchesContract.lean"
    contract.write_text(_CONTRACT, encoding="utf-8")
    audit = root / "ComplementaryBranchesAudit.lean"
    audit.write_text(_AUDIT, encoding="utf-8")
    external = DEFAULT_CONFIG.lean_path()
    path = str(root) + os.pathsep + external
    boundary = containment.probe(containment.lean_ro_paths(DEFAULT_CONFIG.lean_exe, external))
    report.update(source_sha256={p.name: _digest(p) for p in sources},
                  test_source_sha256=_digest(Path(__file__).resolve()),
                  lean_path=path, lean_executable=str(DEFAULT_CONFIG.lean_exe),
                  contained=boundary.available, containment=boundary.mechanism,
                  containment_reason=boundary.reason)
    _save(root, report)
    assert boundary.available or boundary.allowed_uncontained, boundary.reason
    for entry in DEFAULT_CONFIG.lean_path_entries():
        for name in _PINS:
            assert not (entry / "AutoEIF" / f"{name}.olean").exists()
    opts = {"lean_path": path, "boundary": boundary, "report": report}
    for source in sources:
        _compile(root, source, label=source.stem, timeout=1200, **opts)
    _compile(root, contract, label="contract", timeout=300, **opts)
    audited = _compile(root, audit, label="audit", timeout=300, **opts)
    report["axioms"] = {}
    for theorem in _THEOREMS:
        axioms = parse_axioms(audited.stdout + "\n" + audited.stderr, theorem)
        report["axioms"][theorem] = axioms
        _save(root, report)
        assert axioms is not None and set(axioms) <= STANDARD_AXIOMS
    report.update(complete=True, positive_passed=True, phase="COMPLETE")
    _save(root, report)
    shutil.copyfile(root / "receipt.json", root / "positive_receipt.json")
    return root, report, opts


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("REQUIRE_LEAN") != "1", reason="needs the pinned Lean environment; set REQUIRE_LEAN=1 to run")
@pytest.mark.parametrize("mutation", (None, *_MUTATIONS))
def test_real_lean_complementary_branches_contract(branch_kernel, mutation):
    root, positive, original_opts = branch_kernel
    assert positive["complete"] and positive["positive_passed"]
    if mutation is None:
        return
    before, after = _MUTATIONS[mutation]
    assert _CONTRACT.count(before) == 1, f"ambiguous mutation anchor: {mutation}"
    assert after != before
    text = _CONTRACT.replace(before, after).replace(_N, f"{_N}_{mutation}")
    source = root / f"ComplementaryBranchesMutation_{mutation}.lean"
    source.write_text(text, encoding="utf-8")
    report = copy.deepcopy(positive)
    opts = {**original_opts, "report": report}
    label = f"mutation_{mutation}"
    report.update(complete=False, mutation=mutation)
    try:
        with pytest.raises(AssertionError, match=f"{label}: Lean exit 1"):
            _compile(root, source, label=label, timeout=300, **opts)
        stage = report["stages"][label]
        assert stage["returncode"] == 1 and stage["olean_sha256"] is None
        transcript = "".join((root / f"{label}.{s}.txt").read_text()
                             for s in ("stdout", "stderr")).lower()
        assert "type mismatch" in transcript
        assert not any(s in transcript for s in (
            "unknown identifier", "unknown module", "does not exist",
            "unexpected token", "unsolved goals", "sorryax"))
        report.update(complete=True, phase="EXPECTED_MUTATION_REJECTION",
                      mutation_status="REJECTED_TYPE_MISMATCH")
        _save(root, report)
    finally:
        shutil.copyfile(root / "receipt.json", root / f"{label}.receipt.json")
