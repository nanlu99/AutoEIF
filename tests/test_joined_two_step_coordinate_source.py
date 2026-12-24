"""Generic two-step source identities only.

The expanded contracts assert equality of scalar integrals at an actual Q.
They assert no derivative, candidate, model-path legality, or original corpus row.
The third positive constructs baseline weights and discharges their identities.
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
from test_joined_nmdp2_baseline_density_match import _CELLS, _MU, _NU, _oracle
from test_joined_nmdp2_reference_density_reads import (
    _IMPORTS as _READ_IMPORTS,
)
from test_joined_nmdp2_reference_density_reads import (
    _MALFORMED,
    _divide,
    _policy1,
)
from test_joined_nmdp2_reference_density_reads import (
    _PINS as _READ_PINS,
)

from autoeif.formal import containment
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import (
    STANDARD_AXIOMS,
    parse_axioms,
    strip_comments_and_literals,
)

_REPO = Path(__file__).resolve().parents[1]
_LIB = "AutoEIF.TwoStepCoordinateSource"
_NS = "AutoEIF.TwoStepCoordinateSourceIndependentContract"
_DEPENDENCIES = (
    "CondExpPath", "FinitePolicySourcePath", "CoordinateDensityBridge",
    "TrajectoryCoordinateSource", "TrajectoryReferenceDensityBridge",
)
_PINS = {name: _READ_PINS[name] for name in _DEPENDENCIES}
_PINS["TwoStepCoordinateSource"] = "20dec6679d4286054cf10b62b52a3cfaa2a971e980c2d68cae3d15cb36c303ae"
_IMPORTS = {name: _READ_IMPORTS[name] for name in _DEPENDENCIES}
_IMPORTS["TwoStepCoordinateSource"] = ("AutoEIF.TrajectoryReferenceDensityBridge",)
_SUPPORT_PINS = {
    "test_joined_condexp_integrable_path.py":
        "0e70f6cb5a3d73a060797f56ec9ac31eef84ccca960d4fd6aea9ff438fb11107",
    "test_joined_nmdp2_baseline_density_match.py":
        "80af53a79a2770e0b23e8450975258ded1e641c95824e35422aeddbb9a2e605b",
    "test_joined_nmdp2_reference_density_reads.py":
        "13b7624c7f8636bf12e5b14e670ae3e238f908f765f5f1499ccbc64e0779dea3",
}
_HEADER = r"""import AutoEIF.TwoStepCoordinateSource

open MeasureTheory
open AutoEIF.CoordinateDensityBridge

namespace @@NS@@

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}
  {CB₀ CA₀ CB₁ CA₁ : Type*}
  [MeasurableSpace CB₀] [MeasurableSpace CA₀]
  [MeasurableSpace CB₁] [MeasurableSpace CA₁]
  {XB₀ : Ω → CB₀} {XA₀ : Ω → CA₀} {XB₁ : Ω → CB₁} {XA₁ : Ω → CA₁}
"""
_MEAS = r"""(hXB₀ : Measurable[m₀] XB₀) (hXA₀ : Measurable[m₀] XA₀)
    (hXB₁ : Measurable[m₀] XB₁) (hXA₁ : Measurable[m₀] XA₁)"""
_COORDINATES = ("XB₀", "XA₀", "XB₁", "XA₁")
_MEAS_ARGUMENTS = "hXB₀ hXA₀ hXB₁ hXA₁"


def _instances(q_kind):
    return "\n    ".join(
        f"[{q_kind} (Q.map {x})] [SigmaFinite (P.map {x})]\n"
        f"    [SigmaFinite (P.trim (comap_le h{x}))]" for x in _COORDINATES)


def _trim_read(x):
    return f"((Q.trim (comap_le h{x})).rnDeriv (P.trim (comap_le h{x})) ω).toReal"


def _coordinate_read(x):
    return f"((Q.map {x}).rnDeriv (P.map {x}) ({x} ω)).toReal"


def _reference_read(x, ref, law):
    return f"(({law}.map {x}).rnDeriv {ref} ({x} ω)).toReal"


def _factor(weight, before, after):
    return f"({weight} * ({before}) / ({after}))"


def _integral(stage0, stage1, law="Q"):
    return f"(∫ ω, R ω * {stage0} * {stage1} ∂{law})"


_TRIM0 = _factor("W₀ ω", _trim_read("XB₀"), _trim_read("XA₀"))
_TRIM1 = _factor("W₁ ω", _trim_read("XB₁"), _trim_read("XA₁"))
_COORD0 = _factor("W₀ ω", _coordinate_read("XB₀"), _coordinate_read("XA₀"))
_COORD1 = _factor("W₁ ω", _coordinate_read("XB₁"), _coordinate_read("XA₁"))
_TRIM_INTEGRAL = _integral(_TRIM0, _TRIM1)
_COORD_INTEGRAL = _integral(_COORD0, _COORD1)
_BASE0 = _factor("π₀ ω", _reference_read("XB₀", "refB₀", "P"),
                 _reference_read("XA₀", "refA₀", "P"))
_BASE1 = _factor("π₁ ω", _reference_read("XB₁", "refB₁", "P"),
                 _reference_read("XA₁", "refA₁", "P"))
_REF0 = _factor("π₀ ω", _reference_read("XB₀", "refB₀", "Q"),
                _reference_read("XA₀", "refA₀", "Q"))
_REF1 = _factor("π₁ ω", _reference_read("XB₁", "refB₁", "Q"),
                _reference_read("XA₁", "refA₁", "Q"))
_REF_INTEGRAL = _integral(_REF0, _REF1)
_DERIVED_TRIM = _TRIM_INTEGRAL.replace("W₀ ω", _BASE0).replace("W₁ ω", _BASE1)
_REF_MEASURES = r"""(refB₀ : Measure CB₀) (refA₀ : Measure CA₀)
    (refB₁ : Measure CB₁) (refA₁ : Measure CA₁)"""
_REF_INSTANCES = r"""[SigmaFinite refB₀] [SigmaFinite refA₀]
    [SigmaFinite refB₁] [SigmaFinite refA₁]"""
_REFERENCE_PREMISES = (
    "(hQP : Q ≪ P)\n"
    "    (hPrefB₀ : P.map XB₀ ≪ refB₀) (hPrefA₀ : P.map XA₀ ≪ refA₀)\n"
    "    (hPrefB₁ : P.map XB₁ ≪ refB₁) (hPrefA₁ : P.map XA₁ ≪ refA₁)\n"
    "    (hposA₀ : ∀ᵐ ω ∂P, " + _reference_read("XA₀", "refA₀", "P") + " ≠ 0)\n"
    "    (hposA₁ : ∀ᵐ ω ∂P, " + _reference_read("XA₁", "refA₁", "P") + " ≠ 0)\n"
    "    (hposQA₀ : ∀ᵐ ω ∂P, " + _coordinate_read("XA₀") + " ≠ 0)\n"
    "    (hposQA₁ : ∀ᵐ ω ∂P, " + _coordinate_read("XA₁") + " ≠ 0)"
)
_W_PREMISES = (
    "(hW₀ : W₀ =ᵐ[P] fun ω => " + _BASE0 + ")\n"
    "    (hW₁ : W₁ =ᵐ[P] fun ω => " + _BASE1 + ")"
)
_REF_ARGS = "hQP hPrefB₀ hPrefA₀ hPrefB₁ hPrefA₁ hposA₀ hposA₁ hposQA₀ hposQA₁"
_REF_BINDER_TAIL = _REF_INSTANCES + "\n    " + _instances("SigmaFinite") + "\n    " + _REFERENCE_PREMISES
_DECLARATIONS = {
    "actual_outer_and_two_moving_weights": (
        _MEAS + "\n    (P Q : Measure[m₀] Ω) (W₀ W₁ R : Ω → ℝ)\n    "
        + _instances("SFinite") + "\n    (hQP : Q ≪ P)",
        _TRIM_INTEGRAL + " =\n      " + _COORD_INTEGRAL,
        f"{_LIB}.twoStepSource_eq_coordinateSource {_MEAS_ARGUMENTS} P Q W₀ W₁ R hQP",
    ),
    "reference_and_restricted_sources": (
        _MEAS + "\n    " + _REF_MEASURES
        + "\n    (P Q : Measure[m₀] Ω) (W₀ W₁ R π₀ π₁ : Ω → ℝ)\n    "
        + _REF_BINDER_TAIL + "\n    " + _W_PREMISES,
        _REF_INTEGRAL + " =\n      " + _TRIM_INTEGRAL,
        f"{_LIB}.referenceSource_eq_twoStepSource {_MEAS_ARGUMENTS}\n"
        f"      refB₀ refA₀ refB₁ refA₁ P Q W₀ W₁ R π₀ π₁ {_REF_ARGS} hW₀ hW₁",
    ),
    "reference_source_with_discharged_baseline_weights": (
        _MEAS + "\n    " + _REF_MEASURES
        + "\n    (P Q : Measure[m₀] Ω) (R π₀ π₁ : Ω → ℝ)\n    " + _REF_BINDER_TAIL,
        _REF_INTEGRAL + " =\n      " + _DERIVED_TRIM,
        f"{_LIB}.referenceSource_eq_twoStepSource {_MEAS_ARGUMENTS}\n"
        "      refB₀ refA₀ refB₁ refA₁ P Q\n"
        f"      (fun ω => {_BASE0}) (fun ω => {_BASE1}) R π₀ π₁ {_REF_ARGS}\n"
        "      (Filter.Eventually.of_forall (fun _ => rfl))\n"
        "      (Filter.Eventually.of_forall (fun _ => rfl))",
    ),
}
_MUTATIONS = {
    "outer_law_frozen": (
        _COORD_INTEGRAL, _integral(_COORD0, _COORD1, "P")),
    "stage1_update_frozen": (_COORD1, "(W₁ ω)"),
    "stage1_factor_omitted": (" * " + _COORD1 + " ∂Q", " ∂Q"),
    # Complete scalar RN reads have type ℝ even when their coordinate codomains
    # differ. No malformed cross-type coordinate argument is introduced.
    "stage1_after_scope_replaced_by_stage0": (
        _coordinate_read("XA₁"), _coordinate_read("XA₀")),
}
_MUTANT_GATE = "actual_outer_and_two_moving_weights"


def _render(namespace=_NS, mutation=None, *, propositions_only=False):
    lines = _HEADER.replace("@@NS@@", namespace).splitlines()
    witness_lines = {}
    for name, (binders, statement, proof) in _DECLARATIONS.items():
        original = statement
        if mutation and name == _MUTANT_GATE:
            before, after = _MUTATIONS[mutation]
            assert statement.count(before) == 1
            statement = statement.replace(before, after)
        kind = "noncomputable def" if propositions_only else "theorem"
        lines.extend(["", f"{kind} {name}", "    " + binders])
        if propositions_only:
            lines.extend(("    : Prop :=\n    " + statement).splitlines())
        else:
            lines.extend(("    :\n    " + statement + " := by").splitlines())
            lines.extend(("  have library_witness :\n    " + original + " := by").splitlines())
            lines.extend(("    exact " + proof).splitlines())
            lines.append("  with_reducible exact library_witness")
            witness_lines[name] = len("\n".join(lines).splitlines())
    lines.extend(["", "end " + namespace, ""])
    return "\n".join(lines), witness_lines


_CONTRACT, _ = _render()
_THEOREMS = tuple(f"{_LIB}.{name}" for name in (
    "twoStepSource_eq_coordinateSource", "referenceSource_eq_twoStepSource",
)) + tuple(f"{_NS}.{name}" for name in _DECLARATIONS)
_AUDIT = "import TwoStepIndependentContract\n" + "\n".join(
    f"#print axioms {name}" for name in _THEOREMS) + "\n"


def _assert_exact_imports(name, source):
    imports = tuple(re.findall(
        r"^\s*import\s+(\S+)", strip_comments_and_literals(source), re.M))
    assert imports == _IMPORTS[name], (name, imports, _IMPORTS[name])
    return imports


def test_two_step_source_contract_and_import_inventory():
    assert len(_PINS) == 6 and len(_MUTATIONS) == 4 and len(_DECLARATIONS) == 3
    assert len({_render(mutation=name)[0] for name in _MUTATIONS}) == 4
    modules = tuple(_PINS)
    for index, name in enumerate(modules):
        source = (_REPO / "lean/proofs" / f"{name}.lean").read_text()
        for imported in _assert_exact_imports(name, source):
            if imported.startswith("AutoEIF."):
                assert imported.removeprefix("AutoEIF.") in modules[:index]
            else:
                assert imported.startswith("Mathlib."), imported
    for _, statement, _ in _DECLARATIONS.values():
        assert all(alias not in statement for alias in (
            "twoStepSource", "updatedWeight", "marginalDensity",
            "coordinateDensity", "referenceDensity", "candidate", "hRepr"))
    for name, (before, after) in _MUTATIONS.items():
        assert _DECLARATIONS[_MUTANT_GATE][1].count(before) == 1 and before != after
        probe, _ = _render(mutation=name, propositions_only=True)
        assert "\naxiom " not in probe and "sorry" not in probe
    binders, _, proof = _DECLARATIONS["reference_source_with_discharged_baseline_weights"]
    assert "hW₀" not in binders and "hW₁" not in binders
    assert proof.count("Filter.Eventually.of_forall (fun _ => rfl)") == 2
    comment = "/- Nested: /-\nimport Unknown.Comment\n-/ -/\n"
    _assert_exact_imports("TwoStepCoordinateSource", comment + "import AutoEIF.TrajectoryReferenceDensityBridge\n")
    with pytest.raises(AssertionError):
        _assert_exact_imports("TwoStepCoordinateSource", "import Unknown.Actual\n")


def _policy0(action, state):
    p0 = F(1 + 2 * state, 8)
    return {0: p0, 1: (1 - p0) / 3, 2: F(0)}[action]


def _prefix_marginal(law, length):
    keys = {c[:length] for c in _CELLS}
    return {key: sum((mass for cell, mass in law.items()
                      if cell[:length] == key), F(0)) for key in keys}


def test_two_distinct_laws_nonzero_reward_and_four_source_counterexamples():
    # Only primitive inputs: original atom masses, nonuniform reference masses,
    # fixed normalized policies, reward, bounded mean-zero score, and time.
    p = _oracle()[0]
    raw = {c: F(c[0] + 2*c[1] + 3*c[2] + 5*c[3]) for c in _CELLS}
    mean = sum((p[c] * raw[c] for c in _CELLS), F(0))
    score = {c: raw[c] - mean for c in _CELLS}
    time = F(1, 64)
    # A nonzero/nonconstant reward isolates one positive-mass atom. Therefore
    # distinct mutant integrands cannot cancel after summing over the law.
    reward_atom = (0, 0, 0, 0)
    reward = {c: F(1) if c == reward_atom else F(0) for c in _CELLS}
    q = {c: (1 + time * score[c]) * p[c] for c in _CELLS}
    assert sum(p.values(), F(0)) == sum(q.values(), F(0)) == 1
    assert sum((p[c] * score[c] for c in _CELLS), F(0)) == 0
    assert p != q and len(set(reward.values())) > 1
    assert all(1 + time * score[c] > 0 for c in _CELLS)
    active = [c for c in _CELLS if p[c] > 0]
    assert all((q[c] > 0) == (p[c] > 0) for c in _CELLS)
    pm = {n: _prefix_marginal(p, n) for n in (1, 2, 3, 4)}
    qm = {n: _prefix_marginal(q, n) for n in (1, 2, 3, 4)}
    partitions = [{c[:n] for c in _CELLS} for n in (1, 2, 3, 4)]
    assert [len(partition) for partition in partitions] == [2, 6, 12, 36]
    assert [len([m for m in pm[n].values() if m > 0]) for n in pm] == [2, 4, 8, 16]
    reference = {}
    coordinate = {}
    restricted = {}
    for n in pm:
        reference[n] = {key: _NU[key[0]]
                        * (_MU[key[1]] if n >= 2 else 1)
                        * (_NU[key[2]] if n >= 3 else 1)
                        * (_MU[key[3]] if n >= 4 else 1) for key in pm[n]}
        coordinate[n] = {c: _divide(qm[n][c[:n]], pm[n][c[:n]]) for c in _CELLS}
        # Restricted-law density is independently evaluated as 1+t E_P[s|H].
        restricted[n] = {}
        for c in _CELLS:
            key = c[:n]
            block_score = sum((p[x] * score[x] for x in _CELLS if x[:n] == key), F(0))
            restricted[n][c] = (1 + time * block_score / pm[n][key]
                                 if pm[n][key] else F(0))
            assert restricted[n][c] == coordinate[n][c]
    pref = {n: {c: pm[n][c[:n]] / reference[n][c[:n]] for c in _CELLS} for n in pm}
    qref = {n: {c: qm[n][c[:n]] / reference[n][c[:n]] for c in _CELLS} for n in pm}
    pi0 = {c: _policy0(c[1], c[0]) for c in _CELLS}
    pi1 = {c: _policy1(c[3], c[0], c[1], c[2]) for c in _CELLS}
    for s in _NU:
        assert sum((_policy0(a, s) * _MU[a] for a in _MU), F(0)) == 1
    for s, a, t in pm[3]:
        assert sum((_policy1(b, s, a, t) * _MU[b] for b in _MU), F(0)) == 1
    base0 = {c: _divide(pi0[c] * pref[1][c], pref[2][c]) for c in _CELLS}
    base1 = {c: _divide(pi1[c] * pref[3][c], pref[4][c]) for c in _CELLS}
    updated0 = {c: _divide(base0[c] * restricted[1][c], restricted[2][c]) for c in _CELLS}
    updated1 = {c: _divide(base1[c] * restricted[3][c], restricted[4][c]) for c in _CELLS}
    ref0 = {c: _divide(pi0[c] * qref[1][c], qref[2][c]) for c in _CELLS}
    ref1 = {c: _divide(pi1[c] * qref[3][c], qref[4][c]) for c in _CELLS}
    for c in active:
        assert pref[2][c] > 0 and pref[4][c] > 0
        assert coordinate[2][c] > 0 and coordinate[4][c] > 0
        # Direct current-law action probabilities divided by μA give behavior
        # densities. This computes the weights without either source formula.
        b0 = qm[2][c[:2]] / qm[1][c[:1]] / _MU[c[1]]
        b1 = qm[4][c] / qm[3][c[:3]] / _MU[c[3]]
        assert updated0[c] == ref0[c] == pi0[c] / b0
        assert updated1[c] == ref1[c] == pi1[c] / b1
    def integrate(law, w0, w1):
        return sum((law[c] * reward[c] * w0[c] * w1[c] for c in _CELLS), F(0))

    correct = integrate(q, updated0, updated1)
    assert correct > 0 and correct == integrate(q, ref0, ref1)
    coord0 = {c: _divide(base0[c] * coordinate[1][c], coordinate[2][c]) for c in _CELLS}
    coord1 = {c: _divide(base1[c] * coordinate[3][c], coordinate[4][c]) for c in _CELLS}
    assert correct == integrate(q, coord0, coord1)
    assert p[reward_atom] > 0 and q[reward_atom] != p[reward_atom]
    assert coord1[reward_atom] != base1[reward_atom]
    assert coord1[reward_atom] != 1
    assert coordinate[4][reward_atom] != coordinate[2][reward_atom]
    wrong = {
        "outer_law_frozen": integrate(p, coord0, coord1),
        "stage1_update_frozen": integrate(q, coord0, base1),
        "stage1_factor_omitted": integrate(q, coord0, {c: F(1) for c in _CELLS}),
        "stage1_after_scope_replaced_by_stage0": integrate(q, coord0, {
            c: _divide(base1[c] * coordinate[3][c], coordinate[2][c]) for c in _CELLS}),
    }
    assert set(wrong) == set(_MUTATIONS)
    for name, value in wrong.items():
        assert value != correct, f"{name}: scalar source oracle did not discriminate"
    assert _MU[2] > 0 and all(p[c] == q[c] == 0 for c in _CELLS if c[1] == 2 or c[3] == 2)


@pytest.fixture(scope="module")
def two_step_source_kernel(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("two_step_source").resolve()
    report = {"scope": "GENERIC_TWO_STEP_SOURCE_IDENTITIES_ONLY",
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
    contract = root / "TwoStepIndependentContract.lean"
    contract.write_text(_CONTRACT, encoding="utf-8")
    audit = root / "TwoStepIndependentAudit.lean"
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


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("REQUIRE_LEAN") != "1",
                    reason="explicit REQUIRE_LEAN=1 kernel gate; pinned Lean required")
@pytest.mark.parametrize("mutation", (None, *_MUTATIONS))
def test_real_lean_two_step_coordinate_source(two_step_source_kernel, mutation):
    root, positive, original_opts = two_step_source_kernel
    assert positive["complete"] and positive["positive_status"] == "PASS"
    if mutation is None:
        return
    namespace = f"{_NS}_{mutation}"
    probe_text, _ = _render(namespace + "_Statement", mutation, propositions_only=True)
    text, witness_lines = _render(namespace, mutation)
    probe = root / f"TwoStepStatement_{mutation}.lean"
    probe.write_text(probe_text, encoding="utf-8")
    source = root / f"TwoStepMutation_{mutation}.lean"
    source.write_text(text, encoding="utf-8")
    report = copy.deepcopy(positive)
    report.update(complete=False, mutation=mutation, gate=_MUTANT_GATE,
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
        assert int(line) == witness_lines[_MUTANT_GATE], transcript
        assert message.strip().lower() == "type mismatch", transcript
        assert "has type" in lowered and "but is expected to have type" in lowered
        report.update(complete=True, mutation_status="REJECTED_AT_EXPECTED_THEOREM_BINDING",
                      diagnostic_line=int(line), diagnostic_theorem=_MUTANT_GATE,
                      bound_library_term=_DECLARATIONS[_MUTANT_GATE][2])
        _save(root, report)
    finally:
        shutil.copyfile(root / "receipt.json", root / f"{label}.receipt.json")
