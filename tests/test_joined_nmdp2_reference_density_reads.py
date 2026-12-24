"""Independent baseline density reads and W1 ratio.

The proof lean/proofs/NMDP2ReferenceDensityReads.lean keeps its declarations inside
AutoEIF.NMDP2BaselineDensityMatch. This accepts a baseline component only,
not a moving-source equality, source derivative, candidate, or the original two-stage-policy input.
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
from test_joined_nmdp2_baseline_density_match import (
    _CELLS,
    _INT_BINDER,
    _LAW_BINDER,
    _MU,
    _oracle,
)
from test_joined_nmdp2_baseline_density_match import (
    _HEADER as _BASE_HEADER,
)
from test_joined_nmdp2_baseline_density_match import (
    test_exact_rational_law_and_five_false_statements as _check_base_oracle,
)

from autoeif.formal import containment
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import (
    STANDARD_AXIOMS,
    parse_axioms,
    strip_comments_and_literals,
)

_REPO = Path(__file__).resolve().parents[1]
_NS = "AutoEIF.NMDP2ReferenceDensityReadsIndependentContract"
_LIB = "AutoEIF.NMDP2BaselineDensityMatch"
_PINS = {
    "NMDP2Value": "7f498c76d56a8b73a116808e3da05038796003d5567e7413cdd666dd71bf1d5d",
    "NMDP2BaselineDensityMatch": "1f9a4a2cb563149c33a4ec9b833c3a5851b68b418e05b9b27951c3a13d55d465",
    "CondExpPath": "6f103081a724f04297d3df4c61604909c71c602feed67659d0cd8ffd232d083f",
    "FinitePolicySourcePath": "becd9af182a141ed2f9b2a089305f4036949715251203776a88f690c82d029cf",
    "CoordinateDensityBridge": "076401e6e8cd7f21fdcd33c6d134b351f197e6e294d29a4522cddf0c591be720",
    "TrajectoryCoordinateSource": "498cbb2500046ba6c8708d0768d0021649f80039201a1753e3da054ca20652ba",
    "TrajectoryReferenceDensityBridge": "063a836d824d640fc7404572dcf296d26660749620fbd0da753bd9d067ff721b",
    "NMDP2ReferenceDensityReads": "dabbae19575c3b6d25f58ccfe20f2f85a9c36723291c438afc8814a1095fb077",
}
# SHA-256 of the support test modules this file imports. A change to either must change
# its pin; an unexplained move means drift.
_SUPPORT_PINS = {
    "test_joined_condexp_integrable_path.py":
        "0e70f6cb5a3d73a060797f56ec9ac31eef84ccca960d4fd6aea9ff438fb11107",
    "test_joined_nmdp2_baseline_density_match.py":
        "80af53a79a2770e0b23e8450975258ded1e641c95824e35422aeddbb9a2e605b",
}
# Exact executable imports, in source order; comments and literals are masked
# by the existing runner lexer before the inventory is checked.
_IMPORTS = {
    "NMDP2Value": (
        "StatLean.AsymptoticStatistics.Core.EIF",
        "Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic",
        "Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut",
        "Mathlib.MeasureTheory.Function.ConditionalExpectation.Real",
    ),
    "NMDP2BaselineDensityMatch": ("AutoEIF.NMDP2Value",),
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
    "FinitePolicySourcePath": (
        "AutoEIF.CondExpPath",
        "Mathlib.MeasureTheory.Measure.Decomposition.RadonNikodym",
    ),
    "CoordinateDensityBridge": (
        "AutoEIF.CondExpPath",
        "Mathlib.MeasureTheory.Measure.Decomposition.RadonNikodym",
    ),
    "TrajectoryCoordinateSource": (
        "AutoEIF.FinitePolicySourcePath", "AutoEIF.CoordinateDensityBridge",
    ),
    "TrajectoryReferenceDensityBridge": ("AutoEIF.TrajectoryCoordinateSource",),
    "NMDP2ReferenceDensityReads": (
        "AutoEIF.NMDP2BaselineDensityMatch", "AutoEIF.TrajectoryReferenceDensityBridge",
    ),
}
_HEADER = _BASE_HEADER.replace(
    "import AutoEIF.NMDP2BaselineDensityMatch", "import AutoEIF.NMDP2ReferenceDensityReads")
_SIDE = _LAW_BINDER + "\n    [SigmaFinite ν] [SigmaFinite μA]"
_SIDE_INT = _SIDE + "\n    " + _INT_BINDER
_GENERIC_READ = "((P.map X).rnDeriv ref (X ω)).toReal"
_JOINT_READ = (
    "((P.map (fun x => (((S0 x, A0 x), S1 x), A1 x))).rnDeriv\n"
    "        (((ν.prod μA).prod ν).prod μA) (((S0 ω, A0 ω), S1 ω), A1 ω)).toReal")
_PREFIX_READ = (
    "((P.map (fun y => ((S0 y, A0 y), S1 y))).rnDeriv\n"
    "        ((ν.prod μA).prod ν) ((S0 ω, A0 ω), S1 ω)).toReal")
_POLICY = "pe1 (A1 ω) (S0 ω) (A0 ω) (S1 ω)"
_JOINT_VALUE = "f0123 (S0 ω) (A0 ω) (S1 ω) (A1 ω)"
_PREFIX_VALUE = "f012 (S0 ω) (A0 ω) (S1 ω)"
_RATIO = "(" + _PREFIX_READ + ") / (" + _JOINT_READ + ")"
_WEIGHT = _POLICY + " * " + _PREFIX_VALUE + " / " + _JOINT_VALUE

# No proposition names referenceDensity, hist4, hist012 or W1. Only the proof
# terms refer to those definitions through the four exact library declarations.
_DECLARATIONS = {
    "generic_coordinate_read": (
        r"""{C : Type*} [MeasurableSpace C] {X : Ω → C} {f : C → ℝ}
    (hX : Measurable[m₀] X) (ref : Measure C) [SigmaFinite ref]
    (hf : Measurable f) (hnonneg : ∀ c, 0 ≤ f c)
    (hlaw : P.map X = ref.withDensity (fun c => ENNReal.ofReal (f c)))""",
        "(fun ω => " + _GENERIC_READ + ") =ᵐ[P] fun ω => f (X ω)",
        f"{_LIB}.referenceDensity_eq_of_map_withDensity hX ref hf hnonneg hlaw",
    ),
    "observed_joint_read": (
        _SIDE,
        "(fun ω => " + _JOINT_READ + ") =ᵐ[P] fun ω => " + _JOINT_VALUE,
        f"{_LIB}.referenceDensity_hist4_eq h",
    ),
    "observed_prefix_read": (
        _SIDE_INT,
        "(fun ω => " + _PREFIX_READ + ") =ᵐ[P] fun ω => " + _PREFIX_VALUE,
        f"{_LIB}.referenceDensity_hist012_eq h hint",
    ),
    "stage1_weight_ratio": (
        _SIDE_INT,
        "(fun ω => " + _WEIGHT + ")\n"
        "      =ᵐ[P] fun ω => " + _POLICY + " * " + _RATIO,
        f"{_LIB}.W1_eq_policy_times_referenceRatio h hint",
    ),
}

_MUTATIONS = {
    "scaled_reference": (
        "generic_coordinate_read", _GENERIC_READ,
        "((P.map X).rnDeriv ((2 : ℝ≥0∞) • ref) (X ω)).toReal",
    ),
    "joint_read_is_prefix": (
        "observed_joint_read", "fun ω => " + _JOINT_VALUE,
        "fun ω => " + _PREFIX_VALUE,
    ),
    "weight_ratio_inverted": (
        "stage1_weight_ratio", _RATIO,
        "(" + _JOINT_READ + ") / (" + _PREFIX_READ + ")",
    ),
    "weight_policy_action_order": (
        "stage1_weight_ratio", "=ᵐ[P] fun ω => " + _POLICY,
        "=ᵐ[P] fun ω => pe1 (A0 ω) (S0 ω) (A1 ω) (S1 ω)",
    ),
}


def _render(namespace=_NS, mutation=None, *, propositions_only=False):
    lines = _HEADER.replace("@@NS@@", namespace).splitlines()
    witness_lines = {}
    for name, (binders, statement, proof) in _DECLARATIONS.items():
        original_statement = statement
        if mutation and _MUTATIONS[mutation][0] == name:
            _, before, after = _MUTATIONS[mutation]
            assert statement.count(before) == 1
            statement = statement.replace(before, after)
        kind = "noncomputable def" if propositions_only else "theorem"
        lines.extend(["", f"{kind} {name}", "    " + binders])
        if propositions_only:
            lines.extend(("    : Prop :=\n    " + statement).splitlines())
        else:
            lines.extend(("    :\n    " + statement + " := by").splitlines())
            # Establish the unchanged, expanded proposition at the normal
            # transparency first. Only the final false-target comparison is
            # reducible, so measure definitions are not unfolded in a doomed
            # equality search. Default heartbeats remain unchanged.
            lines.extend(("  have library_witness :\n    "
                          + original_statement + " := by").splitlines())
            lines.append("    exact " + proof)
            lines.append("  with_reducible exact library_witness")
            # binders contains newlines; calculate the actual source line.
            witness_lines[name] = len("\n".join(lines).splitlines())
    lines.extend(["", "end " + namespace, ""])
    return "\n".join(lines), witness_lines


_CONTRACT, _ = _render()
_THEOREMS = tuple(f"{_LIB}.{name}" for name in (
    "referenceDensity_eq_of_map_withDensity", "referenceDensity_hist4_eq",
    "referenceDensity_hist012_eq", "W1_eq_policy_times_referenceRatio",
)) + tuple(f"{_NS}.{name}" for name in _DECLARATIONS)
_AUDIT = "import NMDP2ReadsContract\n" + "\n".join(
    f"#print axioms {name}" for name in _THEOREMS) + "\n"


def _assert_exact_imports(name, source):
    imports = tuple(re.findall(
        r"^\s*import\s+(\S+)", strip_comments_and_literals(source), re.M))
    assert imports == _IMPORTS[name], (name, imports, _IMPORTS[name])
    return imports


def test_import_inventory_ignores_comments_and_rejects_real_imports():
    source = """import AutoEIF.NMDP2BaselineDensityMatch
/- Outer comment:
import the original.
/- Nested comment:
import Unknown.Nested
-/
-/
-- import Unknown.LineComment
import AutoEIF.TrajectoryReferenceDensityBridge
"""
    _assert_exact_imports("NMDP2ReferenceDensityReads", source)
    with pytest.raises(AssertionError):
        _assert_exact_imports(
            "NMDP2ReferenceDensityReads", source + "import Unknown.Actual\n")


def test_expected_types_and_actual_import_closure():
    assert len(_MUTATIONS) == 4
    assert len({_render(mutation=name)[0] for name in _MUTATIONS}) == 4
    modules = tuple(_PINS)
    for index, name in enumerate(modules):
        source = (_REPO / "lean/proofs" / f"{name}.lean").read_text()
        for imported in _assert_exact_imports(name, source):
            if imported.startswith("AutoEIF."):
                assert imported.removeprefix("AutoEIF.") in modules[:index]
            elif not imported.startswith("Mathlib."):
                assert name == "NMDP2Value"
                assert imported == "StatLean.AsymptoticStatistics.Core.EIF"
    for _, statement, _ in _DECLARATIONS.values():
        assert all(alias not in statement for alias in (
            "referenceDensity", "hist4", "hist012", "W1", "candidate", "hRepr"))
    for name, (gate, before, after) in _MUTATIONS.items():
        assert _DECLARATIONS[gate][1].count(before) == 1
        assert after != before
        statement, _ = _render(mutation=name, propositions_only=True)
        assert "\naxiom " not in statement and "sorry" not in statement


def _divide(numerator, denominator):
    return numerator / denominator if denominator else F(0)


def _policy1(action, state0, action0, state1):
    # A genuinely history-reading normalized policy. Uniform policies cannot
    # discriminate swapping the two action arguments, so do not use one here.
    p0 = F(1 + state0 + action0 + 2 * state1, 16)
    return {0: p0, 1: (1 - p0) / 3, 2: F(0)}[action]


def test_exact_reference_reads_weight_and_four_false_bindings():
    # Reuse the independent mass-based oracle, including its full
    # NMDP2Law completion with zero reward/regressions and prefix filtrations.
    _check_base_oracle()
    (masses, m012, _, _, jref, pref,
     joint, prefix, pair, initial) = _oracle()
    active = [c for c in _CELLS if masses[c] > 0]
    assert active and sum(masses.values(), F(0)) == 1
    read_joint = {c: masses[c] / jref[c] for c in _CELLS}
    read_prefix = {c: m012[c[:3]] / pref[c[:3]] for c in _CELLS}
    for c in _CELLS:
        assert read_joint[c] == joint[c]
        assert read_prefix[c] == prefix[c[:3]]
    for s, a, t in prefix:
        assert sum((_policy1(b, s, a, t) * _MU[b] for b in _MU), F(0)) == 1
    weights = {}
    ratios = []
    for s, a, t, b in _CELLS:
        c = s, a, t, b
        policy = _policy1(b, s, a, t)
        assert policy >= 0
        weights[c] = _divide(policy * prefix[c[:3]], joint[c])
        assert weights[c] == _divide(policy * read_prefix[c], read_joint[c])
        if joint[c] > 0:
            ratios.append(weights[c])
    # The new policy still supplies the full law bundle's stage-1 overlap;
    # stage-0 policy and zero nuisance completion remain as in the base oracle.
    ratios.extend(F(1, 4) * initial[s] / pair[s, a]
                  for s, a in pair if pair[s, a] > 0)
    bound = max([F(1), *ratios])
    for s, a in pair:
        policy0 = F(1, 4) if a < 2 else F(0)
        assert 0 <= policy0 * initial[s] <= bound * pair[s, a]
    for s, a, t, b in _CELLS:
        assert 0 <= _policy1(b, s, a, t) * prefix[s, a, t] <= (
            bound * joint[s, a, t, b])
    # First control instantiates the generic helper with X=joint history and
    # ref=joint product reference. Scaling reference masses by two halves the
    # actual density. Every counterexample below carries positive baseline mass.
    false_values = {
        "scaled_reference": {c: masses[c] / (2 * jref[c]) for c in _CELLS},
        "joint_read_is_prefix": read_prefix,
        "weight_ratio_inverted": {
            c: _divide(_policy1(c[3], c[0], c[1], c[2]) * read_joint[c],
                       read_prefix[c]) for c in _CELLS},
        "weight_policy_action_order": {
            c: _divide(_policy1(c[1], c[0], c[3], c[2]) * read_prefix[c],
                       read_joint[c]) for c in _CELLS},
    }
    assert set(false_values) == set(_MUTATIONS)
    for name, wrong in false_values.items():
        expected = read_joint if name in (
            "scaled_reference", "joint_read_is_prefix") else weights
        witnesses = [c for c in active if wrong[c] != expected[c]]
        assert witnesses, f"{name}: no independent positive-law-mass witness"
        assert sum((masses[c] for c in witnesses), F(0)) > 0
    # Support is explicit: reference charges action2, while law and pe1 do not.
    assert _MU[2] > 0
    for s, a, t, b in _CELLS:
        if a == 2 or b == 2:
            assert masses[s, a, t, b] == 0
            assert weights[s, a, t, b] == 0


@pytest.fixture(scope="module")
def reference_density_reads_kernel(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("nmdp2_reads").resolve()
    report = {"scope": "BASELINE_REFERENCE_DENSITY_READS_AND_W1_ONLY",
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
    contract = root / "NMDP2ReadsContract.lean"
    contract.write_text(_CONTRACT, encoding="utf-8")
    audit = root / "NMDP2ReadsAudit.lean"
    audit.write_text(_AUDIT, encoding="utf-8")
    external = DEFAULT_CONFIG.lean_path()
    path = str(root) + os.pathsep + external
    boundary = containment.probe(containment.lean_ro_paths(DEFAULT_CONFIG.lean_exe, external))
    report.update(source_sha256={p.name: _digest(p) for p in sources},
                  test_source_sha256=_digest(Path(__file__).resolve()),
                  support_source_sha256=_SUPPORT_PINS,
                  contract_source_sha256=_digest(contract), audit_source_sha256=_digest(audit),
                  witness_transparency="reducible_final_exact_only",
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
def test_real_lean_nmdp2_reference_reads_contract(reference_density_reads_kernel, mutation):
    root, positive, original_opts = reference_density_reads_kernel
    assert positive["complete"] and positive["positive_status"] == "PASS"
    if mutation is None:
        return
    gate = _MUTATIONS[mutation][0]
    namespace = f"{_NS}_{mutation}"
    probe_text, _ = _render(namespace + "_Statement", mutation, propositions_only=True)
    text, witness_lines = _render(namespace, mutation)
    probe = root / f"NMDP2ReadStatement_{mutation}.lean"
    probe.write_text(probe_text, encoding="utf-8")
    source = root / f"NMDP2ReadMutation_{mutation}.lean"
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
        errors = re.findall(re.escape(source.name) + r":(\d+):(\d+): error:([^\n]*)",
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
