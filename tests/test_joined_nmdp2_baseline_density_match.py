"""Independent two-stage density component contracts.

The density pin covers the integrated module containing
ae_f012_pos. No source-functional derivative,
compiled candidate, original-row acceptance, or binary authentication follows.

The finite oracle starts from atom masses and nonuniform reference masses;
it does not import a compiler, candidate, EIF, or expected derivative.
The Lean controls have a separate proposition-elaboration gate before their
proof-binding gate. A type mismatch substring alone is never acceptance.
"""
from __future__ import annotations

import copy
import json
import os
import re
import shutil
from fractions import Fraction as F
from itertools import product
from pathlib import Path

import pytest
from _artifact_dir import artifact_dir
from test_joined_condexp_integrable_path import _compile, _digest, _save

from autoeif.formal import containment
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import (
    STANDARD_AXIOMS,
    parse_axioms,
    strip_comments_and_literals,
)

_REPO = Path(__file__).resolve().parents[1]
_BASE_DENSITY_PIN = "68af9c7094c599bcc56598c917a8fd50becf08f8ba7e418038a4f493970f05f5"
_DENSITY_PIN = "1f9a4a2cb563149c33a4ec9b833c3a5851b68b418e05b9b27951c3a13d55d465"
_PINS = {
    "NMDP2Value": "7f498c76d56a8b73a116808e3da05038796003d5567e7413cdd666dd71bf1d5d",
    "NMDP2BaselineDensityMatch": _DENSITY_PIN,
}
_MODULES = tuple(_PINS)
# Actual executable imports, in source order. The baseline module's prose
# contains a line starting "import the original", inside a block comment.
_IMPORTS = {
    "NMDP2Value": (
        "StatLean.AsymptoticStatistics.Core.EIF",
        "Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic",
        "Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut",
        "Mathlib.MeasureTheory.Function.ConditionalExpectation.Real",
    ),
    "NMDP2BaselineDensityMatch": ("AutoEIF.NMDP2Value",),
}
_HELPER_PIN = "0e70f6cb5a3d73a060797f56ec9ac31eef84ccca960d4fd6aea9ff438fb11107"
_NS = "AutoEIF.NMDP2BaselineDensityMatchIndependentContract"
_LIB = "AutoEIF.NMDP2BaselineDensityMatch"
_HEADER = r"""import AutoEIF.NMDP2BaselineDensityMatch

open MeasureTheory
open scoped ENNReal
open AutoEIF.NMDP2Value

namespace @@NS@@

-- Keep the ambient measurable space last, after every history subspace.
variable {Ω : Type*} {sS0 sH0 sS1 sH1 m₀ : MeasurableSpace Ω}
  {P : Measure[m₀] Ω} {σ α : Type*} [MeasurableSpace σ] [MeasurableSpace α]
  {ν : Measure σ} {μA : Measure α}
  {S0 : Ω → σ} {A0 : Ω → α} {S1 : Ω → σ} {A1 : Ω → α} {R : Ω → ℝ}
  {f0 : σ → ℝ} {f01 : σ → α → ℝ} {f012 : σ → α → σ → ℝ}
  {f0123 : σ → α → σ → α → ℝ}
  {pe0 : α → σ → ℝ} {pe1 : α → σ → α → σ → ℝ}
  {q1 : σ → α → σ → α → ℝ} {g1 : σ → α → σ → ℝ}
  {q0 : σ → α → ℝ} {g0 : σ → ℝ}
"""
_LAW_BINDER = r"""(h : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R
      f0 f01 f012 f0123 pe0 pe1 q1 g1 q0 g0)"""
_INT_BINDER = "(hint : ∀ s a t, Integrable (fun b => f0123 s a t b) μA)"
_NESTED_DENSITY = "fun p => ENNReal.ofReal (f0123 p.1.1.1 p.1.1.2 p.1.2 p.2)"
_PREFIX_DENSITY = "fun p => ENNReal.ofReal (f012 p.1.1 p.1.2 p.2)"
_POS = "∀ᵐ ω ∂P, 0 < f012 (S0 ω) (A0 ω) (S1 ω)"

# These propositions spell out every coordinate and reference measure. Only
# NMDP2Law, the hypothesis bundle, is reused; hist4/hist012 are never aliases
# for a proposition here. The proofs bind the independently written statements
# directly to the four exact library declarations, up to definitional equality.
_DECLARATIONS = {
    "reassociation": (
        "",
        r"""(MeasurableEquiv.prodAssoc (α := σ × α) (β := σ) (γ := α))
        ∘ (fun ω => (((S0 ω, A0 ω), S1 ω), A1 ω))
      = fun ω => ((S0 ω, A0 ω), (S1 ω, A1 ω))""",
        f"{_LIB}.prodAssoc_hist4 S0 A0 S1 A1",
    ),
    "nested_joint_law": (
        _LAW_BINDER + "\n    [SFinite ν] [SFinite μA]",
        "P.map (fun ω => (((S0 ω, A0 ω), S1 ω), A1 ω))\n"
        "      = (((ν.prod μA).prod ν).prod μA).withDensity\n"
        "          (" + _NESTED_DENSITY + ")",
        f"{_LIB}.law_nested h",
    ),
    "prefix_marginal_law": (
        _LAW_BINDER + "\n    [SigmaFinite ν] [SigmaFinite μA]\n    " + _INT_BINDER,
        "P.map (fun ω => ((S0 ω, A0 ω), S1 ω))\n"
        "      = ((ν.prod μA).prod ν).withDensity\n"
        "          (" + _PREFIX_DENSITY + ")",
        f"{_LIB}.map_h012_law_of_integrable h hint",
    ),
    "observed_prefix_positive": (
        _LAW_BINDER + "\n    [SigmaFinite ν] [SigmaFinite μA]\n    " + _INT_BINDER,
        _POS,
        f"{_LIB}.ae_f012_pos h hint",
    ),
}

# All five mutations change conclusions, retain all hypotheses, and use only
# already bound terms with the same arity. In particular substituting f012 for
# f0123 uses an explicit three-coordinate application inside a four-cell lambda.
# Removing integrability is deliberately absent: it is true on this finite law.
_MUTATIONS = {
    "joint_state_swap": (
        "nested_joint_law", _NESTED_DENSITY,
        "fun p => ENNReal.ofReal (f0123 p.1.2 p.1.1.2 p.1.1.1 p.2)",
    ),
    "joint_uses_prefix": (
        "nested_joint_law", _NESTED_DENSITY,
        "fun p => ENNReal.ofReal (f012 p.1.1.1 p.1.1.2 p.1.2)",
    ),
    "prefix_state_swap": (
        "prefix_marginal_law", _PREFIX_DENSITY,
        "fun p => ENNReal.ofReal (f012 p.2 p.1.2 p.1.1)",
    ),
    "prefix_doubled": (
        "prefix_marginal_law", _PREFIX_DENSITY,
        "fun p => ENNReal.ofReal (2 * f012 p.1.1 p.1.2 p.2)",
    ),
    "pointwise_prefix_positive": (
        "observed_prefix_positive", _POS,
        "∀ s a t, 0 < f012 s a t",
    ),
}


def _render(namespace=_NS, mutation=None, *, propositions_only=False):
    """Produce source and the exact proof line for each independent binding.

    The proposition-only version uses defs returning Prop, with no proof,
    axiom, sorry, or new assumption. Thus Lean separately checks that the
    mutated target has a type before testing whether the library proves it.
    """
    lines = _HEADER.replace("@@NS@@", namespace).splitlines()
    witness_lines = {}
    for name, (binders, statement, proof) in _DECLARATIONS.items():
        original_statement = statement
        if mutation and _MUTATIONS[mutation][0] == name:
            _, before, after = _MUTATIONS[mutation]
            assert statement.count(before) == 1
            statement = statement.replace(before, after)
        lines.extend(["", ("def" if propositions_only else "theorem") + f" {name}"])
        if binders:
            lines.extend(("    " + binders).splitlines())
        if propositions_only:
            lines.extend(("    : Prop :=\n    " + statement).splitlines())
        else:
            lines.extend(("    :\n    " + statement + " := by").splitlines())
            # First bind the library theorem to the unchanged, explicit
            # proposition. This is the already-passing positive comparison,
            # including the hist4/hist012 definitional coordinate expansion.
            lines.extend(("  have library_witness :\n    "
                          + original_statement + " := by").splitlines())
            lines.append("    exact " + proof)
            # Limit unfolding ONLY in the final comparison with the declared
            # target. The default comparison exhausts whnf/isDefEq heartbeats
            # while searching for a nonexistent equality.
            # Reducible transparency keeps ordinary measure definitions
            # closed. The kernel still checks the same exact proposition.
            # Syntax/semantics: Lean 4.29.1 Init/Tactics.lean:355 and
            # Lean/Elab/Tactic/ElabTerm.lean:314, evalWithReducible.
            lines.append("  with_reducible exact library_witness")
            witness_lines[name] = len(lines)
    lines.extend(["", "end " + namespace, ""])
    return "\n".join(lines), witness_lines


_CONTRACT, _WITNESS_LINES = _render()
_THEOREMS = tuple(f"{_LIB}.{name}" for name in (
    "prodAssoc_hist4", "law_nested", "map_h012_law_of_integrable", "ae_f012_pos",
)) + tuple(f"{_NS}.{name}" for name in _DECLARATIONS)
_AUDIT = "import NMDP2IndependentContract\n" + "\n".join(
    f"#print axioms {name}" for name in _THEOREMS) + "\n"


def _assert_exact_imports(name: str, source: str) -> None:
    # Reuse the runner's nested-comment/string-aware lexer; do not invent a
    # regex comment remover. These frozen modules use one ordinary import
    # per line, and the exact module-source pins independently guard drift.
    imports = tuple(re.findall(
        r"^\s*import\s+(\S+)", strip_comments_and_literals(source), re.M))
    assert imports == _IMPORTS[name], (name, imports, _IMPORTS[name])


def test_import_inventory_ignores_comments_and_rejects_real_unknown_imports():
    source = """/- Outer prose:
import the original.
  /- Nested prose:
import Unknown.Nested
  -/
-/
-- import Unknown.LineComment
import AutoEIF.NMDP2Value
"""
    _assert_exact_imports("NMDP2BaselineDensityMatch", source)
    with pytest.raises(AssertionError):
        _assert_exact_imports(
            "NMDP2BaselineDensityMatch", source + "import Unknown.Actual\n")


def test_contract_and_control_table():
    assert len(_MUTATIONS) == 5
    assert len({_render(mutation=name)[0] for name in _MUTATIONS}) == 5
    assert _MODULES == ("NMDP2Value", "NMDP2BaselineDensityMatch")
    # Assert the exact executable import inventory, with comments masked.
    for name in _MODULES:
        source = (_REPO / "lean/proofs" / f"{name}.lean").read_text()
        _assert_exact_imports(name, source)
    for _, statement, _ in _DECLARATIONS.values():
        assert "hist4" not in statement and "hist012" not in statement
    for name, (gate, before, after) in _MUTATIONS.items():
        assert _DECLARATIONS[gate][1].count(before) == 1
        assert after != before
        probe, proof_lines = _render(mutation=name, propositions_only=True)
        assert not proof_lines
        assert "\naxiom " not in probe and "sorry" not in probe
        assert _render(mutation=name)[1][gate] > 0


_STATES = (0, 1)
_ACTIONS = (0, 1, 2)
_CELLS = tuple(product(_STATES, _ACTIONS, _STATES, _ACTIONS))
_NU = {0: F(1), 1: F(3)}
_MU = {0: F(1), 1: F(3), 2: F(2)}


def _oracle():
    # These atom masses and reference masses are the only numerical inputs.
    masses = {(s, a, t, b): (F(1 + 2*s + 3*a + 5*t + 7*b, 152)
                            if a < 2 and b < 2 else F(0))
              for s, a, t, b in _CELLS}
    prefixes = tuple(product(_STATES, _ACTIONS, _STATES))
    pairs = tuple(product(_STATES, _ACTIONS))
    # Marginals are sums over actual atoms, independently of any density rule.
    m012 = {p: sum((mass for cell, mass in masses.items()
                   if cell[:3] == p), F(0)) for p in prefixes}
    m01 = {p: sum((mass for cell, mass in masses.items()
                  if cell[:2] == p), F(0)) for p in pairs}
    m0 = {s: sum((mass for cell, mass in masses.items()
                 if cell[0] == s), F(0)) for s in _STATES}
    joint_ref = {(s, a, t, b): _NU[s] * _MU[a] * _NU[t] * _MU[b]
                 for s, a, t, b in _CELLS}
    prefix_ref = {(s, a, t): _NU[s] * _MU[a] * _NU[t] for s, a, t in prefixes}
    joint = {c: masses[c] / joint_ref[c] for c in _CELLS}
    prefix = {p: m012[p] / prefix_ref[p] for p in prefixes}
    pair = {(s, a): m01[s, a] / (_NU[s] * _MU[a]) for s, a in pairs}
    initial = {s: m0[s] / _NU[s] for s in _STATES}
    return masses, m012, m01, m0, joint_ref, prefix_ref, joint, prefix, pair, initial


def test_exact_rational_law_and_five_false_statements():
    (masses, m012, m01, m0, jref, pref,
     joint, prefix, pair, initial) = _oracle()
    assert sum(masses.values(), F(0)) == 1
    assert all(m >= 0 for m in masses.values())
    assert set(jref.values()) != {F(1)} and all(m > 0 for m in jref.values())
    assert _MU[2] > 0

    # prodAssoc and law_nested: compare actual nested and pairwise atom keys.
    nested = {}
    pairwise = {}
    for (s, a, t, b), mass in masses.items():
        nested[(((s, a), t), b)] = mass
        pairwise[((s, a), (t, b))] = mass
    transported = {((h[0][0]), (h[0][1], h[1])): mass
                   for h, mass in nested.items()}
    assert transported == pairwise
    for c in _CELLS:
        assert masses[c] == joint[c] * jref[c]
    for s, a, t in prefix:
        p = s, a, t
        assert m012[p] == prefix[p] * pref[p]
        assert prefix[p] == sum((joint[s, a, t, b] * _MU[b]
                                 for b in _ACTIONS), F(0))
        assert sum((abs(joint[s, a, t, b]) * _MU[b]
                    for b in _ACTIONS), F(0)) == prefix[p]
    for s, a in pair:
        assert m01[s, a] == pair[s, a] * _NU[s] * _MU[a]
    for s in _STATES:
        assert initial[s] == sum((pair[s, a] * _MU[a]
                                  for a in _ACTIONS), F(0))
        assert m0[s] == initial[s] * _NU[s]
    assert sum((joint[c] * jref[c] for c in _CELLS), F(0)) == 1
    assert sum((prefix[p] * pref[p] for p in prefix), F(0)) == 1

    # Full NMDP2Law satisfiability, beyond the density fragment: use the
    # prefix-coordinate filtrations, R=q1=g1=q0=g0=0 and discrete σ-algebras.
    # All measurability fields hold on the finite spaces. The four nuisance
    # equations are conditional expectations of zero. These explicit sums
    # also check that statement against every positive-mass conditioning block.
    blocks = [{tuple(c[:n]) for c in _CELLS} for n in (1, 2, 3, 4)]
    for n, histories in enumerate(blocks, start=1):
        for history in histories:
            block = [c for c in _CELLS if c[:n] == history]
            mass = sum((masses[c] for c in block), F(0))
            numerator = sum((masses[c] * F(0) for c in block), F(0))
            assert numerator == 0
            if mass:
                assert numerator / mass == 0
        if n < 4:
            assert all(h[:n] in histories for h in blocks[n])
    # pe0 and pe1: density 1/4 on actions 0,1; zero on reference-positive 2.
    policy = {a: F(1, 4) if a < 2 else F(0) for a in _ACTIONS}
    assert sum((policy[a] * _MU[a] for a in _ACTIONS), F(0)) == 1
    ratios = [policy[a] * initial[s] / pair[s, a]
              for s, a in pair if pair[s, a] > 0]
    ratios += [policy[b] * prefix[s, a, t] / joint[s, a, t, b]
               for s, a, t, b in _CELLS if joint[s, a, t, b] > 0]
    bound = max([F(1), *ratios])
    for s, a in pair:
        assert 0 <= policy[a] * initial[s] <= bound * pair[s, a]
    for s, a, t, b in _CELLS:
        assert 0 <= policy[b] * prefix[s, a, t] <= bound * joint[s, a, t, b]
    # R=0 satisfies 0≤R≤0 and all integrability conditions are finite sums.

    # Almost-sure positivity is the positive control, tested by law mass.
    bad_observed_mass = sum((mass for c, mass in masses.items()
                             if prefix[c[:3]] <= 0), F(0))
    assert bad_observed_mass == 0
    # Each false law differs on a reference-positive atom, not merely on a
    # Python representation. All five explicit witness sets must be nonempty.
    witnesses = {
        "joint_state_swap": [c for c in _CELLS
                             if joint[c] != joint[c[2], c[1], c[0], c[3]]],
        "joint_uses_prefix": [c for c in _CELLS if joint[c] != prefix[c[:3]]],
        "prefix_state_swap": [p for p in prefix
                              if prefix[p] != prefix[p[2], p[1], p[0]]],
        "prefix_doubled": [p for p in prefix if prefix[p] != 2 * prefix[p]],
        "pointwise_prefix_positive": [p for p in prefix if prefix[p] <= 0],
    }
    assert set(witnesses) == set(_MUTATIONS)
    for name, cells in witnesses.items():
        assert cells, f"{name}: no independent finite-law counterexample"
        reference = jref if name.startswith("joint_") else pref
        assert all(reference[c] > 0 for c in cells)
    assert all(prefix[s, 2, t] == 0 for s in _STATES for t in _STATES)
    assert all(masses[c] == 0 for c in _CELLS if c[1] == 2 or c[3] == 2)


@pytest.fixture(scope="module")
def nmdp2_density_kernel(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("nmdp2_density").resolve()
    report = {
        "scope": "TWO_STAGE_BASELINE_DENSITY_COMPONENT_ONLY", "complete": False,
        "source_revision": os.environ.get("AUTOEIF_FROZEN_SOURCE_SHA", "UNKNOWN"),
        "base_density_source_sha256": _BASE_DENSITY_PIN,
        "compiled_external_dependencies_authenticated": False,
        "positive_status": "NOT_RUN", "stages": {},
    }
    _save(root, report)
    configured = artifact_dir(__file__)
    if configured:
        dest = Path(configured)
        assert dest.is_absolute() and ".." not in dest.parts
        assert dest != Path("/") and dest.parent.is_dir()
        assert all(not p.is_symlink() for p in (dest, *dest.parents))
        dest.mkdir()  # Exclusive: preserve earlier evidence.

        def retain():
            files = {}
            for source in sorted(root.rglob("*")):
                assert not source.is_symlink()
                if source.is_file() and source.suffix in (".lean", ".json", ".txt"):
                    relative = source.relative_to(root)
                    target = dest / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, target)
                    files[str(relative)] = _digest(target)
            (dest / "retention.json").write_text(json.dumps(files, indent=2) + "\n")

        request.addfinalizer(retain)
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 requires pinned Lean dependencies"
    assert "@@" not in _DENSITY_PIN, "pin the integrated density module before acceptance"
    assert _digest(_REPO / "tests/test_joined_condexp_integrable_path.py") == _HELPER_PIN
    (root / "AutoEIF").mkdir()
    sources = []
    for name in _MODULES:
        source = root / "AutoEIF" / f"{name}.lean"
        source.write_bytes((_REPO / "lean/proofs" / source.name).read_bytes())
        assert _digest(source) == _PINS[name], f"{name}: frozen source drift"
        sources.append(source)
    contract = root / "NMDP2IndependentContract.lean"
    contract.write_text(_CONTRACT, encoding="utf-8")
    audit = root / "NMDP2IndependentAudit.lean"
    audit.write_text(_AUDIT, encoding="utf-8")
    external = DEFAULT_CONFIG.lean_path()
    lean_path = str(root) + os.pathsep + external
    boundary = containment.probe(containment.lean_ro_paths(DEFAULT_CONFIG.lean_exe, external))
    report.update(
        source_sha256={p.name: _digest(p) for p in sources},
        test_source_sha256=_digest(Path(__file__).resolve()),
        compile_utilities_sha256=_HELPER_PIN,
        contract_source_sha256=_digest(contract), audit_source_sha256=_digest(audit),
        witness_transparency="reducible_final_exact_only",
        lean_executable=str(DEFAULT_CONFIG.lean_exe), lean_path=lean_path,
        contained=boundary.available, containment=boundary.mechanism,
        containment_reason=boundary.reason,
    )
    _save(root, report)
    assert boundary.available or boundary.allowed_uncontained, boundary.reason
    for entry in DEFAULT_CONFIG.lean_path_entries():
        for name in _MODULES:
            assert not (entry / "AutoEIF" / f"{name}.olean").exists(), (
                f"external AutoEIF cache shadows local source: {entry}/{name}")
    opts = {"lean_path": lean_path, "boundary": boundary, "report": report}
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
def test_real_lean_nmdp2_density_contract(nmdp2_density_kernel, mutation):
    root, positive, original_opts = nmdp2_density_kernel
    assert positive["complete"] and positive["positive_status"] == "PASS"
    if mutation is None:
        return
    gate = _MUTATIONS[mutation][0]
    namespace = f"{_NS}_{mutation}"
    probe_text, _ = _render(namespace + "_Statement", mutation, propositions_only=True)
    text, witness_lines = _render(namespace, mutation)
    probe = root / f"NMDP2Statement_{mutation}.lean"
    probe.write_text(probe_text, encoding="utf-8")
    source = root / f"NMDP2Mutation_{mutation}.lean"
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
        # Require precisely one primary error at the intended `exact` term.
        # Do not strip cascades or search a flattened reason for a good token.
        diagnostics = re.findall(
            re.escape(source.name) + r":(\d+):(\d+): error:([^\n]*)", transcript)
        assert len(diagnostics) == 1, transcript
        line, _, message = diagnostics[0]
        assert int(line) == witness_lines[gate], transcript
        assert message.strip().lower() == "type mismatch", transcript
        assert "has type" in lowered and "but is expected to have type" in lowered
        report.update(complete=True, mutation_status="REJECTED_AT_EXPECTED_THEOREM_BINDING",
                      diagnostic_line=int(line), diagnostic_theorem=gate,
                      bound_library_term=_DECLARATIONS[gate][2])
        _save(root, report)
    finally:
        shutil.copyfile(root / "receipt.json", root / f"{label}.receipt.json")

