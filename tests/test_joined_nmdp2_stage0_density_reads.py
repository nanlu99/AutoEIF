"""Stage-0 baseline laws/reference reads/W0 only; needs the pinned Lean environment.

The proof is lean/proofs/NMDP2Stage0DensityReads.lean.
No moving-source identity, derivative, candidate or acceptance of the original two-stage-policy input
follows. Section integrability is explicit wherever a Bochner marginal must
determine a measure density. Controls change conclusions, never premises.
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
    _LAW_BINDER,
    _MU,
    _NU,
    _oracle,
)
from test_joined_nmdp2_baseline_density_match import (
    _HEADER as _BASE_HEADER,
)
from test_joined_nmdp2_baseline_density_match import (
    test_exact_rational_law_and_five_false_statements as _check_base_oracle,
)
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
_NS = "AutoEIF.NMDP2Stage0DensityReadsIndependentContract"
_LIB = "AutoEIF.NMDP2Stage0DensityReads"
_PINS = {
    **_READ_PINS,
    "NMDP2Stage0DensityReads": "4506938b6c349dceb960b5979dd8dd5ab6aa5977c15fa903bd36d91d803a910d",
}
_IMPORTS = {
    **_READ_IMPORTS,
    "NMDP2Stage0DensityReads": ("AutoEIF.NMDP2ReferenceDensityReads",),
}
_SUPPORT_PINS = {
    "test_joined_condexp_integrable_path.py":
        "0e70f6cb5a3d73a060797f56ec9ac31eef84ccca960d4fd6aea9ff438fb11107",
    "test_joined_nmdp2_baseline_density_match.py":
        "80af53a79a2770e0b23e8450975258ded1e641c95824e35422aeddbb9a2e605b",
    "test_joined_nmdp2_reference_density_reads.py":
        "13b7624c7f8636bf12e5b14e670ae3e238f908f765f5f1499ccbc64e0779dea3",
}
_HEADER = _BASE_HEADER.replace(
    "import AutoEIF.NMDP2BaselineDensityMatch", "import AutoEIF.NMDP2Stage0DensityReads")
_SIDE = _LAW_BINDER + "\n    [SigmaFinite ν] [SigmaFinite μA]"
_INT0 = "(hint0 : ∀ s, Integrable (fun a => f01 s a) μA)"
_SIDE_INT = _SIDE + "\n    " + _INT0
_STATE_DENSITY = "fun s => ENNReal.ofReal (f0 s)"
_INITIAL_LAW = "P.map S0 = ν.withDensity (" + _STATE_DENSITY + ")"
_STATE_READ = "((P.map S0).rnDeriv ν (S0 ω)).toReal"
_PAIR_READ = (
    "((P.map (fun x => (S0 x, A0 x))).rnDeriv\n"
    "        (ν.prod μA) (S0 ω, A0 ω)).toReal")
_POLICY = "pe0 (A0 ω) (S0 ω)"
_INITIAL_VALUE = "f0 (S0 ω)"
_PAIR_VALUE = "f01 (S0 ω) (A0 ω)"
_RATIO = "(" + _STATE_READ + ") / (" + _PAIR_READ + ")"
_WEIGHT = _POLICY + " * " + _INITIAL_VALUE + " / " + _PAIR_VALUE

# Independently expanded expected conclusions. NMDP2Law is reused only as the
# imported baseline bundle; the law-only contract below has no such bundle.
_DECLARATIONS = {
    "law_only_first_marginal": (
        r"""[SigmaFinite ν] [SigmaFinite μA]
    (hpair : Measurable[m₀] (fun ω => (S0 ω, A0 ω)))
    (hf : Measurable (fun p : σ × α => f01 p.1 p.2))
    (hnonneg : ∀ s a, 0 ≤ f01 s a)
    (hlaw : P.map (fun ω => (S0 ω, A0 ω))
      = (ν.prod μA).withDensity (fun p => ENNReal.ofReal (f01 p.1 p.2)))
    (hmarg : ∀ s, f0 s = ∫ a, f01 s a ∂μA)
    (hint0 : ∀ s, Integrable (fun a => f01 s a) μA)""",
        _INITIAL_LAW,
        f"{_LIB}.map_first_of_joint_density hpair hf hnonneg hlaw hmarg hint0",
    ),
    "baseline_initial_law": (
        _SIDE_INT,
        _INITIAL_LAW,
        f"{_LIB}.map_S0_law_of_integrable h hint0",
    ),
    "observed_initial_density": (
        _SIDE_INT,
        "(fun ω => " + _STATE_READ + ") =ᵐ[P] fun ω => " + _INITIAL_VALUE,
        f"{_LIB}.referenceDensity_S0_eq h hint0",
    ),
    "observed_pair01_density": (
        _SIDE,
        "(fun ω => " + _PAIR_READ + ") =ᵐ[P] fun ω => " + _PAIR_VALUE,
        f"{_LIB}.referenceDensity_pair01_eq h",
    ),
    "stage0_weight_ratio": (
        _SIDE_INT,
        "(fun ω => " + _WEIGHT + ")\n"
        "      =ᵐ[P] fun ω => " + _POLICY + " * " + _RATIO,
        f"{_LIB}.W0_eq_policy_times_referenceRatio h hint0",
    ),
}
_MUTATIONS = {
    "initial_reference_scaled": (
        "observed_initial_density", _STATE_READ,
        "((P.map S0).rnDeriv ((2 : ℝ≥0∞) • ν) (S0 ω)).toReal",
    ),
    "pair_state_swapped": (
        "observed_pair01_density", "fun ω => " + _PAIR_VALUE,
        "fun ω => f01 (S1 ω) (A0 ω)",
    ),
    "weight_ratio_reversed": (
        "stage0_weight_ratio", _RATIO,
        "(" + _PAIR_READ + ") / (" + _STATE_READ + ")",
    ),
    "marginal_density_factor_dropped": (
        "law_only_first_marginal", _STATE_DENSITY,
        "fun _ => ENNReal.ofReal (1 : ℝ)",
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
            # Normal positive binding first; only the final target comparison
            # restricts unfolding. Default heartbeats are unchanged.
            lines.extend(("  have library_witness :\n    "
                          + original_statement + " := by").splitlines())
            lines.append("    exact " + proof)
            lines.append("  with_reducible exact library_witness")
            witness_lines[name] = len("\n".join(lines).splitlines())
    lines.extend(["", "end " + namespace, ""])
    return "\n".join(lines), witness_lines


_CONTRACT, _ = _render()
_THEOREMS = tuple(f"{_LIB}.{name}" for name in (
    "map_first_of_joint_density", "map_S0_law_of_integrable", "referenceDensity_S0_eq",
    "referenceDensity_pair01_eq", "W0_eq_policy_times_referenceRatio",
)) + tuple(f"{_NS}.{name}" for name in _DECLARATIONS)
_AUDIT = "import NMDP2Stage0Contract\n" + "\n".join(
    f"#print axioms {name}" for name in _THEOREMS) + "\n"


def _assert_exact_imports(name, source):
    imports = tuple(re.findall(
        r"^\s*import\s+(\S+)", strip_comments_and_literals(source), re.M))
    assert imports == _IMPORTS[name], (name, imports, _IMPORTS[name])
    return imports


def test_stage0_import_inventory_comment_control():
    source = """/- Prose: import the original
/- Nested:
import Unknown.Nested
-/
-/
-- import Unknown.LineComment
import AutoEIF.NMDP2ReferenceDensityReads
"""
    _assert_exact_imports("NMDP2Stage0DensityReads", source)
    with pytest.raises(AssertionError):
        _assert_exact_imports(
            "NMDP2Stage0DensityReads", source + "import Unknown.Actual\n")


def test_stage0_contracts_and_exact_import_closure():
    assert len(_DECLARATIONS) == 5 and len(_MUTATIONS) == 4
    assert len({_render(mutation=name)[0] for name in _MUTATIONS}) == 4
    assert len(_PINS) == 9 and set(_PINS) == set(_IMPORTS)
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
            "referenceDensity", "W0", "candidate", "hRepr"))
    for name, (gate, before, after) in _MUTATIONS.items():
        assert _DECLARATIONS[gate][1].count(before) == 1
        assert after != before
        statement, _ = _render(mutation=name, propositions_only=True)
        assert "\naxiom " not in statement and "sorry" not in statement
    # The only exchange is between two coordinates of the same state type.
    assert "S1 ω" in _MUTATIONS["pair_state_swapped"][2]
    assert _INT0 in _DECLARATIONS["law_only_first_marginal"][0]
    assert _INT0 in _DECLARATIONS["baseline_initial_law"][0]
    assert _INT0 not in _DECLARATIONS["observed_pair01_density"][0]


def _policy0(action, state):
    # Nonuniform and state-dependent, normalized against μA=(1,3,2).
    p0 = F(1 + 2 * state, 8)
    return {0: p0, 1: (1 - p0) / 3, 2: F(0)}[action]


def test_stage0_exact_mass_oracle_and_four_false_bindings():
    _check_base_oracle()
    (masses, _, m01, m0, _, _, joint, prefix, pair, initial) = _oracle()
    # Re-sum original atom masses directly; never import a candidate or EIF.
    direct_pair = {(s, a): sum((mass for cell, mass in masses.items()
                                if cell[:2] == (s, a)), F(0)) for s, a in pair}
    direct_state = {s: sum((mass for cell, mass in masses.items()
                           if cell[0] == s), F(0)) for s in initial}
    assert direct_pair == m01 and direct_state == m0
    assert sum(masses.values(), F(0)) == sum(m0.values(), F(0)) == 1
    read_pair = {(s, a): direct_pair[s, a] / (_NU[s] * _MU[a]) for s, a in pair}
    read_state = {s: direct_state[s] / _NU[s] for s in initial}
    for s, a in pair:
        assert pair[s, a] == read_pair[s, a]
        assert m01[s, a] == pair[s, a] * _NU[s] * _MU[a]
    for s in initial:
        assert initial[s] == read_state[s]
        assert initial[s] == sum((pair[s, a] * _MU[a] for a in _MU), F(0))
        assert sum((abs(pair[s, a]) * _MU[a] for a in _MU), F(0)) == initial[s]
        assert m0[s] == initial[s] * _NU[s]
        assert sum((_policy0(a, s) * _MU[a] for a in _MU), F(0)) == 1
    assert {_policy0(0, s) for s in initial} == {F(1, 8), F(3, 8)}
    weights = {c: _divide(_policy0(c[1], c[0]) * initial[c[0]], pair[c[:2]])
               for c in _CELLS}
    for s, a, t, b in _CELLS:
        assert weights[s, a, t, b] == _divide(
            _policy0(a, s) * read_state[s], read_pair[s, a])
    # Complete the full NMDP2Law, using the same prefix filtrations and zero
    # reward/regressions as the base oracle, with both new normalized policies.
    ratios = [weights[c] for c in _CELLS if pair[c[:2]] > 0]
    ratios.extend(_policy1(b, s, a, t) * prefix[s, a, t] / joint[s, a, t, b]
                  for s, a, t, b in _CELLS if joint[s, a, t, b] > 0)
    bound = max([F(1), *ratios])
    for s, a in pair:
        assert 0 <= _policy0(a, s) * initial[s] <= bound * pair[s, a]
    for s, a, t, b in _CELLS:
        assert 0 <= _policy1(b, s, a, t) * prefix[s, a, t] <= (
            bound * joint[s, a, t, b])
    active = [c for c in _CELLS if masses[c] > 0]
    wrong_reads = {
        "initial_reference_scaled": (
            {c: m0[c[0]] / (2 * _NU[c[0]]) for c in _CELLS},
            {c: initial[c[0]] for c in _CELLS}),
        "pair_state_swapped": (
            {c: pair[c[2], c[1]] for c in _CELLS},
            {c: pair[c[:2]] for c in _CELLS}),
        "weight_ratio_reversed": (
            {c: _divide(_policy0(c[1], c[0]) * read_pair[c[:2]], read_state[c[0]])
             for c in _CELLS}, weights),
    }
    for name, (wrong, expected) in wrong_reads.items():
        witnesses = [c for c in active if wrong[c] != expected[c]]
        assert witnesses, f"{name}: no positive-law-mass counterexample"
        assert sum((masses[c] for c in witnesses), F(0)) > 0
    # Dropping f0 from the withDensity integrand produces ν itself. Compare
    # singleton masses; all references and both actual state masses are positive.
    marginal_witnesses = [s for s in initial if m0[s] != _NU[s]]
    assert marginal_witnesses and all(_NU[s] > 0 and m0[s] > 0 for s in marginal_witnesses)
    assert set(wrong_reads) | {"marginal_density_factor_dropped"} == set(_MUTATIONS)
    assert _MU[2] > 0
    assert all(pair[s, 2] == 0 and _policy0(2, s) == 0 for s in initial)
    assert all(weights[c] == 0 for c in _CELLS if c[1] == 2)


@pytest.fixture(scope="module")
def stage0_density_kernel(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("nmdp2_stage0").resolve()
    report = {"scope": "BASELINE_STAGE0_LAWS_REFERENCE_READS_AND_W0_ONLY",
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
    contract = root / "NMDP2Stage0Contract.lean"
    contract.write_text(_CONTRACT, encoding="utf-8")
    audit = root / "NMDP2Stage0Audit.lean"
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
def test_real_lean_stage0_density_contract(stage0_density_kernel, mutation):
    root, positive, original_opts = stage0_density_kernel
    assert positive["complete"] and positive["positive_status"] == "PASS"
    if mutation is None:
        return
    gate = _MUTATIONS[mutation][0]
    namespace = f"{_NS}_{mutation}"
    probe_text, _ = _render(namespace + "_Statement", mutation, propositions_only=True)
    text, witness_lines = _render(namespace, mutation)
    probe = root / f"NMDP2Stage0Statement_{mutation}.lean"
    probe.write_text(probe_text, encoding="utf-8")
    source = root / f"NMDP2Stage0Mutation_{mutation}.lean"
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
