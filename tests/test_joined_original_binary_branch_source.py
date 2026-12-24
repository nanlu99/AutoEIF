"""Independent literal binary-arm source adapter contracts.

These are bounded-affine SOURCE component
checks, not original D01/D03 IR/candidate bindings or original-row acceptance.
The oracle differentiates the original unsimplified event-quotient mixture
using exact rational first-order arithmetic, independently of the Lean rate.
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
from test_joined_weighted_branch_source_path import (
    _ARM,
    _DELTAS,
    _G,
    _IMPORTS,
    _M,
    _MALFORMED,
    _OUTER,
    _P,
    _PINS,
    _RESOURCE_ERRORS,
    _S,
    _SUPPORT_PINS,
    _TIMES,
)

from autoeif.formal import containment
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import STANDARD_AXIOMS, parse_axioms, strip_comments_and_literals

_REPO = Path(__file__).resolve().parents[1]
_LIB = "AutoEIF.OriginalBinaryBranchSource"
_NS = "AutoEIF.OriginalBinaryBranchSourceIndependentContract"
_SOURCE_PINS = {**_PINS, "OriginalBinaryBranchSource":
                "7af967bffe1349fc73076ac01e751b333be2e1f2ad2a9ee0864c57e3dffd278a"}
_TEST_PINS = {**_SUPPORT_PINS, "test_joined_weighted_branch_source_path.py":
              "3b2a6818f607dadecb2158655833dac22bf62802b6c5b4397f69484f1b035b88"}
_SOURCE_IMPORTS = {**_IMPORTS, "OriginalBinaryBranchSource":
                   ("AutoEIF.WeightedBranchSourcePath",)}
_SIGMA = "(MeasurableSpace.comap X (inferInstance : MeasurableSpace ℝ))"
_HEADER = """import AutoEIF.OriginalBinaryBranchSource

open MeasureTheory
open scoped ENNReal Topology
open AutoEIF.CondExpPath

universe u

namespace @@NS@@
"""
# A theorem and its local witness must quantify over the same universe.
_GLOBAL = "{Ω : Type u} {m₀ : MeasurableSpace Ω}\n      "
_PLAIN = "(Q : Measure[m₀] Ω) (X A Y : Ω → ℝ) (δ : ℝ)"
_FINITE = "(Q : Measure[m₀] Ω) [IsFiniteMeasure Q] (X A Y : Ω → ℝ)"
_REGULAR = r"""(hX : Measurable X) (hA : Integrable A Q)
      (hAb : ∀ x, A x = 0 ∨ A x = 1)
      (hAY : Integrable (fun x => A x * Y x) Q)
      (hJY : Integrable (fun x => (1 - A x) * Y x) Q)"""
_PATH_BINDERS = r"""(P : Measure[m₀] Ω) [IsProbabilityMeasure P]
      (X A Y s : Ω → ℝ) (δ : ℝ)
      (hX : Measurable X) (hA : Measurable A)
      (hAb : ∀ x, A x = 0 ∨ A x = 1) (hδ : 0 < δ)
      (hAY : Integrable (fun x => A x * Y x) P)
      (hJY : Integrable (fun x => (1 - A x) * Y x) P)
      {M : ℝ} (hM : 0 < M) (hs : Measurable s)
      (hsb : ∀ x, |s x| ≤ M) (hsmean : ∫ x, s x ∂P = 0)"""


def _event(a):
    return f"(fun y => if A y = {a} then (1 : ℝ) else 0)"


def _ce(law, body, sigma=_SIGMA):
    return f"({law}[{body} | {sigma}]) x"


def _literal_source(law="Q", *, outer=None, selected=None, event="1", sigma=_SIGMA):
    """Literal input expression: both event quotients share the SAME law."""
    p = _ce(law, "A", sigma)
    den = f"(δ * ({p}) + (1 - ({p})))"
    selected_law = selected or law
    one = f"({_ce(selected_law, f'fun y => (if A y = {event} then (1 : ℝ) else 0) * Y y', sigma)}) / ({_ce(selected_law, _event(event), sigma)})"
    zero = f"({_ce(law, 'fun y => (if A y = 0 then (1 : ℝ) else 0) * Y y', sigma)}) / ({_ce(law, _event('0'), sigma)})"
    return (f"(∫ x, ({one}) * (δ * ({p}) / {den}) +\n"
            f"        ({zero}) * ((1 - ({p})) / {den}) ∂{outer or law})")


_WEIGHT = "(δ * A y + (1 - A y))"
_N = _ce("P", f"fun y => {_WEIGHT} * Y y")
_D = _ce("P", f"fun y => {_WEIGHT}")
_B = _ce("P", f"fun y => {_WEIGHT} * Y y * s y")
_C = _ce("P", f"fun y => {_WEIGHT} * s y")
_RATE = f"(∫ x, s x * ({_N}) / ({_D}) + ({_B}) / ({_D}) -\n        ({_N}) * ({_C}) / ({_D})^2 ∂P)"
_NO_CORRECTION = f"(∫ x, s x * ({_N}) / ({_D}) + ({_B}) / ({_D}) ∂P)"
_CURVE = "(fun t : ℝ => " + _literal_source("(affinePath P s t)") + ")"
_WEIGHTED = (f"(∫ x, ({_ce('Q', f'fun y => {_WEIGHT} * Y y')}) /\n"
             f"        ({_ce('Q', f'fun y => {_WEIGHT}')}) ∂Q)")
_DECLARATIONS = {
    "source_definition": (_GLOBAL + _PLAIN,
        f"{_LIB}.source Q X A Y δ = " + _literal_source(),
        "intro Ω m₀ Q X A Y δ; rfl"),
    "source_eq_weighted": (_GLOBAL + _FINITE + " (δ : ℝ)\n      "
        + _REGULAR.replace("(hX : Measurable X)", "(hX : Measurable X) (hδ : 0 < δ)"),
        _literal_source() + " = " + _WEIGHTED, f"exact @{_LIB}.source_eq_weighted"),
    "source_at_one": (_GLOBAL + _FINITE + "\n      " + _REGULAR,
        _literal_source().replace("δ", "(1 : ℝ)") + " = ∫ x, Y x ∂Q",
        f"exact @{_LIB}.source_at_one"),
    "hasDerivAt_source": (_GLOBAL + _PATH_BINDERS,
        f"HasDerivAt {_CURVE}\n      {_RATE} 0",
        f"exact @{_LIB}.hasDerivAt_source_affine"),
}
_MUTATIONS = {
    "frozen_outer_law": ("hasDerivAt_source", _CURVE,
        "(fun t : ℝ => " + _literal_source("(affinePath P s t)", outer="P") + ")"),
    "frozen_selected_event_quotient": ("hasDerivAt_source", _CURVE,
        "(fun t : ℝ => " + _literal_source("(affinePath P s t)", selected="P") + ")"),
    "missing_denominator_correction": ("hasDerivAt_source", _RATE, _NO_CORRECTION),
    "wrong_selected_event": ("source_eq_weighted", _literal_source(),
        _literal_source(event="0")),
    "wrong_conditioning_coordinate": ("source_eq_weighted", _literal_source(),
        _literal_source(sigma=_SIGMA.replace("comap X", "comap A"))),
}


def _render(namespace=_NS, mutation=None, *, propositions_only=False):
    lines = _HEADER.replace("@@NS@@", namespace).splitlines()
    witness_lines = {}
    for name, (binders, statement, proof) in _DECLARATIONS.items():
        original = "∀ " + binders + ",\n      " + statement
        if mutation and _MUTATIONS[mutation][0] == name:
            _, before, after = _MUTATIONS[mutation]
            assert statement.count(before) == 1
            statement = statement.replace(before, after)
        proposition = "∀ " + binders + ",\n      " + statement
        target = "    (" + proposition.replace("\n", "\n    ") + ")"
        if propositions_only:
            lines.extend(["", f"noncomputable def {name} : Prop :=", target])
        else:
            original_target = "    (" + original.replace("\n", "\n    ") + ")"
            lines.extend(["", f"theorem {name} :", target + " := by",
                          "  have library_witness :", original_target + " := by",
                          "    " + proof, "  with_reducible exact @library_witness"])
            witness_lines[name] = len("\n".join(lines).splitlines())
    lines.extend(["", "end " + namespace, ""])
    return "\n".join(lines), witness_lines


_CONTRACT, _ = _render()
_THEOREMS = tuple(f"{_LIB}.{name}" for name in (
    "source_eq_weighted", "source_at_one", "hasDerivAt_source_affine",
    "event_one_eq", "event_zero_eq", "weighted_representer_eq_branch",
)) + tuple(f"{_NS}.{name}" for name in _DECLARATIONS)
_AUDIT = "import OriginalBinaryBranchIndependentContract\n" + "\n".join(
    f"#print axioms {name}" for name in _THEOREMS) + "\n"


def test_original_source_contract_closure_and_mutation_inventory():
    assert len(_DECLARATIONS) == 4 and len(_MUTATIONS) == 5
    names = tuple(_SOURCE_PINS)
    for index, name in enumerate(names):
        source = (_REPO / "lean/proofs" / f"{name}.lean").read_text()
        observed = tuple(re.findall(r"^\s*import\s+(\S+)",
                                   strip_comments_and_literals(source), re.M))
        assert observed == _SOURCE_IMPORTS[name], (name, observed)
        for imported in observed:
            assert (imported.removeprefix("AutoEIF.") in names[:index]
                    if imported.startswith("AutoEIF.") else imported.startswith("Mathlib."))
    for mutation, (gate, before, after) in _MUTATIONS.items():
        assert before != after and _DECLARATIONS[gate][1].count(before) == 1
        probe, witnesses = _render(mutation=mutation, propositions_only=True)
        assert not witnesses and "\naxiom " not in probe and "sorry" not in probe
        assert _PATH_BINDERS in probe.replace("\n    ", "\n")
    assert "let " not in _CONTRACT
    assert "hversions" not in _CONTRACT and "0 < p" not in _CONTRACT
    assert len({_render(mutation=m)[0] for m in _MUTATIONS}) == 5


# Jets are (value at zero, coefficient of t). All operations are exact and
# derive only from finite atom weights and the ORIGINAL event quotient source.
def _add(a, b):
    return a[0] + b[0], a[1] + b[1]


def _neg(a):
    return -a[0], -a[1]


def _mul(a, b):
    return a[0]*b[0], a[0]*b[1] + a[1]*b[0]


def _div(a, b):
    if b[0] == 0:
        # On positive finite atom paths, a zero event mass stays identically
        # zero; no singular/nonconstant 0-denominator jet receives a derivative.
        assert a == b == (F(0), F(0))
        return F(0), F(0)  # Lean real total division, not an overlap assumption.
    q = a[0] / b[0]
    return q, (a[1] - q*b[1]) / b[0]


def _sum(values):
    result = F(0), F(0)
    for value in values:
        result = _add(result, value)
    return result


def _constant(x):
    return F(x), F(0)


def _finite_original(law, outer, arm, outcome, delta, *, freeze=None,
                     wrong_event=False, wrong_conditioning=False, off_version=None):
    cells = arm if wrong_conditioning else outer
    values, unknown_version_values = [], []
    for i, cell in enumerate(cells):
        indices = [j for j, z in enumerate(cells) if z == cell]
        mass = _sum(law[j] for j in indices)
        p = _div(_sum(_mul(law[j], _constant(arm[j])) for j in indices), mass)
        means, arbitrary = [], []
        for a in (0 if wrong_event else 1, 0):
            event_mass = _sum(law[j] for j in indices if arm[j] == a)
            event_outcome = _sum(_mul(law[j], _constant(outcome[j]))
                                 for j in indices if arm[j] == a)
            # Both CEs have the SAME current law and conditioning cell.
            event_ce = _div(event_mass, mass)
            outcome_ce = _div(event_outcome, mass)
            mean = _div(outcome_ce, event_ce)
            means.append(mean)
            arbitrary.append(_constant(off_version) if event_ce[0] == 0
                             and off_version is not None else mean)
        if freeze == "selected":
            means[0] = _constant(means[0][0])
        den = _add(_mul(_constant(delta), p), _add(_constant(1), _neg(p)))
        one_weight = _div(_mul(_constant(delta), p), den)
        zero_weight = _div(_add(_constant(1), _neg(p)), den)
        values.append(_add(_mul(means[0], one_weight), _mul(means[1], zero_weight)))
        unknown_version_values.append(_add(_mul(arbitrary[0], one_weight),
                                          _mul(arbitrary[1], zero_weight)))
    measure = tuple(_constant(q[0]) for q in law) if freeze == "outer" else law
    result = _sum(_mul(q, v) for q, v in zip(measure, values))
    if off_version is not None:
        assert result == _sum(_mul(q, v) for q, v in zip(measure, unknown_version_values))
    return result


def _literal_rate(law, outer, arm, outcome, score, delta):
    # Separately read the FULL expanded Lean rate as ordinary finite CE sums;
    # this code never calls the jet arithmetic or source evaluator above.
    terms = [F(0), F(0), F(0)]
    for i, cell in enumerate(outer):
        indices = [j for j, z in enumerate(outer) if z == cell]
        mass = sum((law[j] for j in indices), F(0))
        w = [delta*a + (1-a) for a in arm]
        n = sum((law[j]*w[j]*outcome[j] for j in indices), F(0)) / mass
        b = sum((law[j]*w[j]*outcome[j]*score[j] for j in indices), F(0)) / mass
        d = sum((law[j]*w[j] for j in indices), F(0)) / mass
        c = sum((law[j]*w[j]*score[j] for j in indices), F(0)) / mass
        assert d > 0
        terms[0] += law[i]*score[i]*n/d
        terms[1] += law[i]*b/d
        terms[2] += law[i]*n*c/d**2
    return tuple(terms)


def _finite_oracle():
    assert sum(_P, F(0)) == 1
    assert sum((p*s for p, s in zip(_P, _S)), F(0)) == 0
    assert max(map(abs, _S)) < _M
    cases = {
        "interior": (_P, _OUTER, _ARM, _G, _S),
        "endpoints": ((F(2, 5), F(3, 5)), (0, 1), (F(0), F(1)),
                      (F(2), F(5)), (F(-3), F(2))),
    }
    receipt = {}
    for name, (baseline, outer, arm, outcome, score) in cases.items():
        assert sum((p*s for p, s in zip(baseline, score)), F(0)) == 0
        assert max(map(abs, score)) < _M
        jets = tuple((p, p*s) for p, s in zip(baseline, score))
        results = {}
        for delta in _DELTAS:
            original = _finite_original(jets, outer, arm, outcome, delta, off_version=37)
            # Vary impossible-arm versions; canonical source remains total /0=0.
            assert original == _finite_original(
                jets, outer, arm, outcome, delta, off_version=-91)
            terms = _literal_rate(baseline, outer, arm, outcome, score, delta)
            assert original[1] == terms[0] + terms[1] - terms[2]
            if delta == 1:
                assert original == _sum(_mul(q, _constant(y)) for q, y in zip(jets, outcome))
            for t in _TIMES:
                assert abs(t) < 1 / _M
                law = tuple(p*(1+t*s) for p, s in zip(baseline, score))
                assert all(p > 0 for p in law) and sum(law, F(0)) == 1
                value = _finite_original(tuple(map(_constant, law)), outer, arm, outcome, delta)
                # Independent literal finite-cell weighted quotient value.
                weighted = F(0)
                for cell in set(outer):
                    indices = [j for j, z in enumerate(outer) if z == cell]
                    m = sum((law[j] for j in indices), F(0))
                    n = sum((law[j]*(delta*arm[j]+1-arm[j])*outcome[j]
                             for j in indices), F(0))
                    d = sum((law[j]*(delta*arm[j]+1-arm[j]) for j in indices), F(0))
                    weighted += m*n/d
                assert value == (weighted, F(0))
                if delta == 1:
                    assert value[0] == sum((q*y for q, y in zip(law, outcome)), F(0))
            results[str(delta)] = {"source": str(original[0]), "direct_slope_at_zero": str(original[1]),
                                   "literal_rate": str(terms[0]+terms[1]-terms[2])}
            if name == "interior" and delta == 2:
                mutants = {
                    "frozen_outer_law": _finite_original(jets, outer, arm, outcome, delta, freeze="outer")[1],
                    "frozen_selected_event_quotient": _finite_original(jets, outer, arm, outcome, delta, freeze="selected")[1],
                    "missing_denominator_correction": terms[0]+terms[1],
                    "wrong_selected_event": _finite_original(jets, outer, arm, outcome, delta, wrong_event=True)[1],
                    "wrong_conditioning_coordinate": _finite_original(jets, outer, arm, outcome, delta, wrong_conditioning=True)[1],
                }
                assert set(mutants) == set(_MUTATIONS)
                for mutant, slope in mutants.items():
                    assert original[1] != slope, (mutant, original[1], slope)
                # Equality mutants must also fail in their actual baseline contracts.
                for kwargs in ({"wrong_event": True}, {"wrong_conditioning": True}):
                    assert original[0] != _finite_original(jets, outer, arm, outcome, delta, **kwargs)[0]
                results[str(delta)]["mutant_slopes"] = {k: str(v) for k, v in mutants.items()}
        receipt[name] = results
    return {"method": "exact jets of literal original event-quotient source at zero",
            "compiler_candidate_reference_used": False, "cases": receipt}


def test_original_event_quotient_finite_oracle_at_zero():
    _finite_oracle()


@pytest.fixture(scope="module")
def original_binary_kernel(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("original_binary_source").resolve()
    report = {"scope": "ORIGINAL_BINARY_SOURCE_BOUNDED_AFFINE_COMPONENT_ONLY",
              "source_revision": os.environ.get("AUTOEIF_FROZEN_SOURCE_SHA", "UNKNOWN"),
              "original_source_cases_accepted": [], "compiled_external_dependencies_authenticated": False,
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
    for name, pin in _TEST_PINS.items():
        assert _digest(_REPO / "tests" / name) == pin, f"{name}: support source drift"
    (root / "AutoEIF").mkdir()
    sources = []
    for name, pin in _SOURCE_PINS.items():
        source = root / "AutoEIF" / f"{name}.lean"
        source.write_bytes((_REPO / "lean/proofs" / source.name).read_bytes())
        assert _digest(source) == pin, f"{name}: source pin drift"
        sources.append(source)
    contract = root / "OriginalBinaryBranchIndependentContract.lean"
    contract.write_text(_CONTRACT, encoding="utf-8")
    audit = root / "OriginalBinaryBranchIndependentAudit.lean"
    audit.write_text(_AUDIT, encoding="utf-8")
    external = DEFAULT_CONFIG.lean_path()
    path = str(root) + os.pathsep + external
    boundary = containment.probe(containment.lean_ro_paths(DEFAULT_CONFIG.lean_exe, external))
    report.update(finite_oracle=_finite_oracle(), source_sha256={p.name: _digest(p) for p in sources},
                  test_source_sha256=_digest(Path(__file__).resolve()), support_source_sha256=_TEST_PINS,
                  contract_source_sha256=_digest(contract), audit_source_sha256=_digest(audit),
                  lean_executable=str(DEFAULT_CONFIG.lean_exe), lean_path=path,
                  contained=boundary.available, containment=boundary.mechanism,
                  containment_reason=boundary.reason)
    _save(root, report)
    assert boundary.available, boundary.reason
    for entry in DEFAULT_CONFIG.lean_path_entries():
        for name in _SOURCE_PINS:
            assert not (entry / "AutoEIF" / f"{name}.olean").exists(), (
                f"external AutoEIF cache shadows local source: {entry}/{name}")
    opts = {"lean_path": path, "boundary": boundary, "report": report}
    for source in sources:
        _compile(root, source, label=source.stem, timeout=900, **opts)
    _compile(root, contract, label="positive_contract", timeout=300, **opts)
    audited = _compile(root, audit, label="axiom_audit", timeout=300, **opts)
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


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("REQUIRE_LEAN") != "1",
                    reason="explicit REQUIRE_LEAN=1 pinned contained source gate")
@pytest.mark.parametrize("mutation", (None, *_MUTATIONS))
def test_real_lean_original_binary_source(original_binary_kernel, mutation):
    root, positive, original_opts = original_binary_kernel
    assert positive["complete"] and positive["positive_status"] == "PASS"
    if mutation is None:
        return
    gate = _MUTATIONS[mutation][0]
    namespace = f"{_NS}_{mutation}"
    probe_text, _ = _render(namespace + "_Statement", mutation, propositions_only=True)
    text, witness_lines = _render(namespace, mutation)
    probe = root / f"OriginalBinaryStatement_{mutation}.lean"
    probe.write_text(probe_text, encoding="utf-8")
    source = root / f"OriginalBinaryMutation_{mutation}.lean"
    source.write_text(text, encoding="utf-8")
    report = copy.deepcopy(positive)
    report.update(complete=False, mutation=mutation, gate=gate,
                  statement_status="NOT_RUN", mutation_status="NOT_RUN")
    opts = {**original_opts, "report": report}
    label = f"mutation_{mutation}"
    try:
        _compile(root, probe, label=f"statement_{mutation}", timeout=180, **opts)
        report["statement_status"] = "WELL_TYPED"
        _save(root, report)
        with pytest.raises(AssertionError, match=f"{label}: Lean exit 1"):
            _compile(root, source, label=label, timeout=180, **opts)
        stage = report["stages"][label]
        assert stage["returncode"] == 1 and stage["olean_sha256"] is None
        transcript = "\n".join((root / f"{label}.{stream}.txt").read_text()
                               for stream in ("stdout", "stderr"))
        lowered = transcript.lower()
        assert not any(token in lowered for token in _MALFORMED + _RESOURCE_ERRORS), transcript
        errors = re.findall(re.escape(source.name) +
                            r":(\d+):(\d+): error(?:\([^)]*\))?:([^\n]*)", transcript)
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
