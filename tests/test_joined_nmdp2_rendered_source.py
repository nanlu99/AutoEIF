"""Actual NMDP2-law source attachment only; needs the pinned Lean environment.

The contract expands all four reference RN reads, the outer Q, both actual
baseline weights, and the restricted-law source. It assumes no final source identity or W binding.
No renderer-text, Markov specialization, filtration identification, path,
derivative, candidate, or acceptance of the original two-stage-policy input is established here.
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
from test_joined_nmdp2_baseline_density_match import _CELLS, _LAW_BINDER, _MU, _NU, _oracle
from test_joined_nmdp2_baseline_density_match import (
    _HEADER as _BASE_HEADER,
)
from test_joined_nmdp2_reference_density_reads import _MALFORMED, _divide, _policy1
from test_joined_nmdp2_stage0_density_reads import (
    _IMPORTS as _STAGE_IMPORTS,
)
from test_joined_nmdp2_stage0_density_reads import (
    _PINS as _STAGE_PINS,
)
from test_joined_nmdp2_stage0_density_reads import _policy0
from test_joined_two_step_coordinate_source import (
    _IMPORTS as _TWO_IMPORTS,
)
from test_joined_two_step_coordinate_source import (
    _PINS as _TWO_PINS,
)
from test_joined_two_step_coordinate_source import _prefix_marginal

from autoeif.formal import containment
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import (
    STANDARD_AXIOMS,
    parse_axioms,
    strip_comments_and_literals,
)

_REPO = Path(__file__).resolve().parents[1]
_LIB = "AutoEIF.NMDP2RenderedSource"
_NS = "AutoEIF.NMDP2RenderedSourceIndependentContract"
_PINS = {
    **_STAGE_PINS,
    "TwoStepCoordinateSource": _TWO_PINS["TwoStepCoordinateSource"],
    "NMDP2RenderedSource": "13d39b59c6e3dbfb9a7ec5b5a62e9274503a20f37b49a5186bc347e785448b37",
}
_IMPORTS = {
    **_STAGE_IMPORTS,
    "TwoStepCoordinateSource": _TWO_IMPORTS["TwoStepCoordinateSource"],
    "NMDP2RenderedSource": (
        "AutoEIF.NMDP2Stage0DensityReads", "AutoEIF.TwoStepCoordinateSource",
    ),
}
_SUPPORT_PINS = {
    "test_joined_condexp_integrable_path.py":
        "0e70f6cb5a3d73a060797f56ec9ac31eef84ccca960d4fd6aea9ff438fb11107",
    "test_joined_nmdp2_baseline_density_match.py":
        "80af53a79a2770e0b23e8450975258ded1e641c95824e35422aeddbb9a2e605b",
    "test_joined_nmdp2_reference_density_reads.py":
        "13b7624c7f8636bf12e5b14e670ae3e238f908f765f5f1499ccbc64e0779dea3",
    "test_joined_nmdp2_stage0_density_reads.py":
        "8df334fb1473ab9d233c6c8cebc1bc80237fe1c4dd8b714ccdaef3c3dbbd32b8",
    "test_joined_two_step_coordinate_source.py":
        "569bd7a0ff15e58e755eecb28f17d17684aa0b93b1ac1ab1eaf26d4141213fac",
}
_HEADER = _BASE_HEADER.replace(
    "import AutoEIF.NMDP2BaselineDensityMatch", "import AutoEIF.NMDP2RenderedSource")
_HEADER = _HEADER.replace("open scoped ENNReal", "open scoped ENNReal\nopen AutoEIF.CoordinateDensityBridge")
_HISTORIES = {
    1: ("S0", "(S0 ω)", "hS0", "ν"),
    2: ("(fun x => (S0 x, A0 x))", "(S0 ω, A0 ω)", "hH0", "(ν.prod μA)"),
    3: ("(fun x => ((S0 x, A0 x), S1 x))", "((S0 ω, A0 ω), S1 ω)",
        "hB1", "((ν.prod μA).prod ν)"),
    4: ("(fun x => (((S0 x, A0 x), S1 x), A1 x))",
        "(((S0 ω, A0 ω), S1 ω), A1 ω)", "hA1", "(((ν.prod μA).prod ν).prod μA)"),
}


def _ref_read(length, law, *, at=None, reference=None):
    coordinate, point, _, ref = _HISTORIES[length]
    return (f"(({law}.map ({coordinate})).rnDeriv {reference or ref} "
            f"{at or point}).toReal")


def _coordinate_read(length):
    coordinate, point, _, _ = _HISTORIES[length]
    return f"((Q.map ({coordinate})).rnDeriv (P.map ({coordinate})) {point}).toReal"


def _trim_read(length):
    proof = _HISTORIES[length][2]
    return f"((Q.trim (comap_le {proof})).rnDeriv (P.trim (comap_le {proof})) ω).toReal"


_POLICY0 = "pe0 (A0 ω) (S0 ω)"
_POLICY1 = "pe1 (A1 ω) (S0 ω) (A0 ω) (S1 ω)"


def _reference_factor(stage, law):
    before, after, policy = (1, 2, _POLICY0) if stage == 0 else (3, 4, _POLICY1)
    return f"({policy} * ({_ref_read(before, law)}) / ({_ref_read(after, law)}))"


_REF0 = _reference_factor(0, "Q")
_REF1 = _reference_factor(1, "Q")
_LEFT = f"(∫ ω, R ω * {_REF0} * {_REF1} ∂Q)"
_W0 = "(pe0 (A0 ω) (S0 ω) * f0 (S0 ω) / f01 (S0 ω) (A0 ω))"
_W1 = "(pe1 (A1 ω) (S0 ω) (A0 ω) (S1 ω) * f012 (S0 ω) (A0 ω) (S1 ω) / f0123 (S0 ω) (A0 ω) (S1 ω) (A1 ω))"
_RIGHT = (
    f"(∫ ω, R ω * ({_W0} * ({_trim_read(1)}) / ({_trim_read(2)}))\n"
    f"        * ({_W1} * ({_trim_read(3)}) / ({_trim_read(4)})) ∂Q)"
)
_MEAS_BINDERS = "\n    ".join(
    f"({proof} : Measurable[m₀] ({coordinate}))"
    for coordinate, _, proof, _ in _HISTORIES.values())
_INSTANCE_BINDERS = "\n    ".join(
    (
        f"[hQMap{length} : SigmaFinite (Q.map ({coordinate}))] "
        f"[hPMap{length} : SigmaFinite (P.map ({coordinate}))]\n"
        f"    [hPTrim{length} : SigmaFinite (P.trim (comap_le {proof}))]"
        if length in (3, 4) else
        f"[SigmaFinite (Q.map ({coordinate}))] [SigmaFinite (P.map ({coordinate}))]\n"
        f"    [SigmaFinite (P.trim (comap_le {proof}))]"
    )
    for length, (coordinate, _, proof, _) in _HISTORIES.items())
_PREMISES = (
    _LAW_BINDER + "\n    " + _MEAS_BINDERS
    + "\n    (Q : Measure[m₀] Ω) [SigmaFinite ν] [SigmaFinite μA]\n    "
    + _INSTANCE_BINDERS + r"""
    (hint0 : ∀ s, Integrable (fun a => f01 s a) μA)
    (hint1 : ∀ s a t, Integrable (fun b => f0123 s a t b) μA)
    (hQP : Q ≪ P)
    """ + f"(hposA0 : ∀ᵐ ω ∂P, {_ref_read(2, 'P')} ≠ 0)\n    "
    + f"(hposA1 : ∀ᵐ ω ∂P, {_ref_read(4, 'P')} ≠ 0)\n    "
    + f"(hposQA0 : ∀ᵐ ω ∂P, {_coordinate_read(2)} ≠ 0)\n    "
    + f"(hposQA1 : ∀ᵐ ω ∂P, {_coordinate_read(4)} ≠ 0)"
)
_GATE = "actual_law_source_identity"
_DECLARATIONS = {
    "definition_has_four_current_reference_reads": (
        "(Q : Measure[m₀] Ω)",
        f"{_LIB}.renderedSource Q ν μA S0 A0 S1 A1 R pe0 pe1 =\n      {_LEFT}",
        "rfl",
    ),
    _GATE: (
        _PREMISES,
        _LEFT + " =\n      " + _RIGHT,
        f"{_LIB}.renderedSource_eq_twoStepSource h hS0 hH0 hB1 hA1 Q\n"
        "      hint0 hint1 hQP hposA0 hposA1 hposQA0 hposQA1",
    ),
}
_MUTATIONS = {
    "outer_Q_frozen_only_on_reference_source": (_LEFT, _LEFT.replace("∂Q)", "∂P)")),
    "stage1_current_Q_reference_reads_frozen": (_REF1, _reference_factor(1, "P")),
    "stage1_joint_read_swaps_same_typed_states": (
        _ref_read(4, "Q"),
        _ref_read(4, "Q", at="(((S1 ω, A0 ω), S0 ω), A1 ω)")),
    "stage1_joint_reference_scaled_only": (
        _ref_read(4, "Q"),
        _ref_read(4, "Q", reference="((2 : ℝ≥0∞) • (((ν.prod μA).prod ν).prod μA))")),
}


def _render(namespace=_NS, mutation=None, *, propositions_only=False):
    lines = _HEADER.replace("@@NS@@", namespace).splitlines()
    witness_lines = {}
    for name, (binders, statement, proof) in _DECLARATIONS.items():
        original = statement
        if mutation and name == _GATE:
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
            if name == _GATE:
                for length, history, measurable in (
                    (3, "hist012 S0 A0 S1", "hB1"),
                    (4, "hist4 S0 A0 S1 A1", "hA1"),
                ):
                    coordinate = f"AutoEIF.NMDP2BaselineDensityMatch.{history}"
                    lines.extend((
                        f"    letI : SigmaFinite (Q.map ({coordinate})) := hQMap{length}",
                        f"    letI : SigmaFinite (P.map ({coordinate})) := hPMap{length}",
                        "    letI : SigmaFinite (P.trim (comap_le",
                        f"      (show Measurable[m₀] ({coordinate}) from {measurable}))) "
                        f":= hPTrim{length}",
                    ))
            lines.extend(("    exact " + proof).splitlines())
            lines.append("  with_reducible exact library_witness")
            witness_lines[name] = len("\n".join(lines).splitlines())
    lines.extend(["", "end " + namespace, ""])
    return "\n".join(lines), witness_lines


_CONTRACT, _ = _render()
_THEOREMS = (f"{_LIB}.renderedSource_eq_twoStepSource",) + tuple(
    f"{_NS}.{name}" for name in _DECLARATIONS)
_AUDIT = "import NMDP2RenderedIndependentContract\n" + "\n".join(
    f"#print axioms {name}" for name in _THEOREMS) + "\n"


def _imports(name, source):
    observed = tuple(re.findall(
        r"^\s*import\s+(\S+)", strip_comments_and_literals(source), re.M))
    assert observed == _IMPORTS[name], (name, observed, _IMPORTS[name])
    return observed


def test_actual_law_contract_reference_reads_and_exact_closure():
    assert len(_PINS) == 11 and len(_MUTATIONS) == 4
    assert len({_render(mutation=name)[0] for name in _MUTATIONS}) == 4
    names = tuple(_PINS)
    for index, name in enumerate(names):
        source = (_REPO / "lean/proofs" / f"{name}.lean").read_text()
        for imported in _imports(name, source):
            if imported.startswith("AutoEIF."):
                assert imported.removeprefix("AutoEIF.") in names[:index]
            elif not imported.startswith("Mathlib."):
                assert name == "NMDP2Value"
                assert imported == "StatLean.AsymptoticStatistics.Core.EIF"
    assert all(alias not in _DECLARATIONS[_GATE][1] for alias in (
        "renderedSource", "twoStepSource", "referenceDensity", "coordinateDensity",
        "updatedWeight", "marginalDensity", "hist012", "hist4", "W0", "W1"))
    assert "hW" not in _PREMISES and "hPref" not in _PREMISES
    for name, (before, after) in _MUTATIONS.items():
        assert _DECLARATIONS[_GATE][1].count(before) == 1 and before != after
        probe, _ = _render(mutation=name, propositions_only=True)
        assert "\naxiom " not in probe and "sorry" not in probe
    comments = "/- /-\nimport Unknown.Comment\n-/ -/\n"
    source = comments + "import AutoEIF.NMDP2Stage0DensityReads\nimport AutoEIF.TwoStepCoordinateSource\n"
    _imports("NMDP2RenderedSource", source)
    with pytest.raises(AssertionError):
        _imports("NMDP2RenderedSource", source + "import Unknown.Actual\n")


def _ce(law, length, values):
    """Conditional sums on actual prefix fibers, with explicit null fibers."""
    mass = _prefix_marginal(law, length)
    moment = _prefix_marginal({c: law[c] * values[c] for c in _CELLS}, length)
    return {key: _divide(moment[key], mass[key]) for key in mass}


def _check_ce_equation(law, length, inputs, outputs):
    # Direct block residual sums are checked separately from the CE constructor.
    for key in {c[:length] for c in _CELLS}:
        block = [c for c in _CELLS if c[:length] == key]
        assert len({outputs[c] for c in block}) == 1
        assert sum((law[c] * (inputs[c] - outputs[c]) for c in block), F(0)) == 0


def _complete_actual_nmdp_law(law, reward):
    """Construct/validate actual density, nuisance and bound fields, not EIFs."""
    marginal = {n: _prefix_marginal(law, n) for n in (1, 2, 3, 4)}
    refs = {n: {key: _NU[key[0]]
                * (_MU[key[1]] if n >= 2 else 1)
                * (_NU[key[2]] if n >= 3 else 1)
                * (_MU[key[3]] if n >= 4 else 1) for key in marginal[n]} for n in marginal}
    density = {n: {key: marginal[n][key] / refs[n][key] for key in marginal[n]}
               for n in marginal}
    pi0 = {c: _policy0(c[1], c[0]) for c in _CELLS}
    pi1 = {c: _policy1(c[3], c[0], c[1], c[2]) for c in _CELLS}
    w0 = {c: _divide(pi0[c] * density[1][c[:1]], density[2][c[:2]]) for c in _CELLS}
    w1 = {c: _divide(pi1[c] * density[3][c[:3]], density[4][c]) for c in _CELLS}
    # These four constructions follow the actual NMDP2Law nuisance fields.
    q1 = _ce(law, 4, reward)
    v1 = _ce(law, 3, {c: w1[c] * reward[c] for c in _CELLS})
    g1 = {key: _divide(v1[key], density[3][key]) for key in v1}
    v1_read = {c: density[3][c[:3]] * g1[c[:3]] for c in _CELLS}
    q0 = _ce(law, 2, v1_read)
    v0 = _ce(law, 1, {c: w0[c] * v1_read[c] for c in _CELLS})
    g0 = {key: _divide(v0[key], density[1][key]) for key in v0}
    v0_read = {c: density[1][c[:1]] * g0[c[:1]] for c in _CELLS}
    _check_ce_equation(law, 4, reward, {c: q1[c] for c in _CELLS})
    _check_ce_equation(law, 3, {c: w1[c] * reward[c] for c in _CELLS}, v1_read)
    _check_ce_equation(law, 2, v1_read, {c: q0[c[:2]] for c in _CELLS})
    _check_ce_equation(law, 1, {c: w0[c] * v1_read[c] for c in _CELLS}, v0_read)
    assert all(any(value != 0 for value in field.values()) for field in (q1, g1, q0, g0))
    assert sum(law.values(), F(0)) == 1 and all(p >= 0 for p in law.values())
    assert all(0 <= reward[c] <= 1 for c in _CELLS)
    for n in marginal:
        for key in marginal[n]:
            assert refs[n][key] > 0 and density[n][key] >= 0
            assert marginal[n][key] == density[n][key] * refs[n][key]
    for s in _NU:
        assert density[1][s,] == sum((density[2][s, a] * _MU[a] for a in _MU), F(0))
        assert sum((_policy0(a, s) * _MU[a] for a in _MU), F(0)) == 1
        assert sum((abs(density[2][s, a]) * _MU[a] for a in _MU), F(0)) >= 0
    for s, a, t in marginal[3]:
        assert density[3][s, a, t] == sum((density[4][s, a, t, b] * _MU[b] for b in _MU), F(0))
        assert sum((_policy1(b, s, a, t) * _MU[b] for b in _MU), F(0)) == 1
        assert sum((abs(density[4][s, a, t, b]) * _MU[b] for b in _MU), F(0)) >= 0
    bound = max([F(1), *w0.values(), *w1.values()])
    for c in _CELLS:
        assert 0 <= pi0[c] * density[1][c[:1]] <= bound * density[2][c[:2]]
        assert 0 <= pi1[c] * density[3][c[:3]] <= bound * density[4][c]
    # Discrete finite spaces make every coordinate, density, regression and
    # policy measurable. Prefix partitions realize the four nested sigmas.
    partitions = [{c[:n] for c in _CELLS} for n in (1, 2, 3, 4)]
    assert [len(partition) for partition in partitions] == [2, 6, 12, 36]
    for n in (1, 2, 3):
        assert all(key[:n] in partitions[n-1] for key in partitions[n])
    return {"marginal": marginal, "reference": refs, "density": density,
            "w0": w0, "w1": w1, "q1": q1, "g1": g1, "q0": q0, "g0": g0}


def test_full_actual_law_nuisances_and_four_source_counterexamples():
    p = _oracle()[0]  # Primitive atom law only; no zero-reward completion.
    raw = {c: F(c[0] + 2*c[1] + 3*c[2] + 5*c[3]) for c in _CELLS}
    mean = sum((p[c] * raw[c] for c in _CELLS), F(0))
    score = {c: raw[c] - mean for c in _CELLS}
    time = F(1, 64)
    q = {c: p[c] * (1 + time * score[c]) for c in _CELLS}
    reward_atom = (0, 0, 1, 0)
    reward = {c: F(1) if c == reward_atom else F(0) for c in _CELLS}
    assert reward_atom[0] != reward_atom[2] and p[reward_atom] > 0
    assert sum((p[c] * score[c] for c in _CELLS), F(0)) == 0
    assert p != q and all(1 + time * score[c] > 0 for c in _CELLS)
    assert all((p[c] > 0) == (q[c] > 0) for c in _CELLS)
    # The theorem needs the P bundle. Completing Q too is only a property of
    # this finite fixture, not an additional premise in the theorem contract.
    baseline = _complete_actual_nmdp_law(p, reward)
    current = _complete_actual_nmdp_law(q, reward)
    pm, qm = baseline["marginal"], current["marginal"]
    coordinate = {n: {c: _divide(qm[n][c[:n]], pm[n][c[:n]]) for c in _CELLS} for n in pm}
    update0 = {c: _divide(baseline["w0"][c] * coordinate[1][c], coordinate[2][c]) for c in _CELLS}
    update1 = {c: _divide(baseline["w1"][c] * coordinate[3][c], coordinate[4][c]) for c in _CELLS}
    for c in _CELLS:
        if p[c] > 0:
            assert baseline["density"][2][c[:2]] > 0 and baseline["density"][4][c] > 0
            assert coordinate[2][c] > 0 and coordinate[4][c] > 0
            behavior0 = qm[2][c[:2]] / qm[1][c[:1]] / _MU[c[1]]
            behavior1 = qm[4][c] / qm[3][c[:3]] / _MU[c[3]]
            assert update0[c] == current["w0"][c] == _policy0(c[1], c[0]) / behavior0
            assert update1[c] == current["w1"][c] == _policy1(c[3], c[0], c[1], c[2]) / behavior1

    def integrate(law, w1):
        return sum((law[c] * reward[c] * current["w0"][c] * w1[c] for c in _CELLS), F(0))

    correct = integrate(q, current["w1"])
    assert correct > 0
    assert correct == sum((q[c] * reward[c] * update0[c] * update1[c] for c in _CELLS), F(0))
    swapped_read = {}
    for s, a, t, b in _CELLS:
        wrong_point = t, a, s, b
        swapped_read[s, a, t, b] = _divide(
            _policy1(b, s, a, t) * current["density"][3][s, a, t],
            current["density"][4][wrong_point])
    wrong = {
        "outer_Q_frozen_only_on_reference_source": integrate(p, current["w1"]),
        "stage1_current_Q_reference_reads_frozen": integrate(q, baseline["w1"]),
        "stage1_joint_read_swaps_same_typed_states": integrate(q, swapped_read),
        "stage1_joint_reference_scaled_only": integrate(q, {c: 2*current["w1"][c] for c in _CELLS}),
    }
    assert set(wrong) == set(_MUTATIONS)
    for name, value in wrong.items():
        assert value != correct, f"{name}: full-law scalar oracle did not discriminate"
    assert wrong["stage1_joint_reference_scaled_only"] == 2 * correct
    assert _MU[2] > 0 and all(p[c] == q[c] == 0 for c in _CELLS if c[1] == 2 or c[3] == 2)


@pytest.fixture(scope="module")
def nmdp2_rendered_source_kernel(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("nmdp2_rendered_source").resolve()
    report = {"scope": "ACTUAL_NMDP2_LAW_BASELINE_SOURCE_ATTACHMENT_ONLY",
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
    contract = root / "NMDP2RenderedIndependentContract.lean"
    contract.write_text(_CONTRACT, encoding="utf-8")
    audit = root / "NMDP2RenderedIndependentAudit.lean"
    audit.write_text(_AUDIT, encoding="utf-8")
    external = DEFAULT_CONFIG.lean_path()
    path = str(root) + os.pathsep + external
    boundary = containment.probe(containment.lean_ro_paths(DEFAULT_CONFIG.lean_exe, external))
    report.update(source_sha256={p.name: _digest(p) for p in sources},
                  test_source_sha256=_digest(Path(__file__).resolve()),
                  support_source_sha256=_SUPPORT_PINS,
                  contract_source_sha256=_digest(contract), audit_source_sha256=_digest(audit),
                  witness_transparency="normal_original_then_reducible_final_exact",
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
def test_real_lean_nmdp2_rendered_source(nmdp2_rendered_source_kernel, mutation):
    root, positive, original_opts = nmdp2_rendered_source_kernel
    assert positive["complete"] and positive["positive_status"] == "PASS"
    if mutation is None:
        return
    namespace = f"{_NS}_{mutation}"
    probe_text, _ = _render(namespace + "_Statement", mutation, propositions_only=True)
    text, witness_lines = _render(namespace, mutation)
    probe = root / f"NMDP2RenderedStatement_{mutation}.lean"
    probe.write_text(probe_text, encoding="utf-8")
    source = root / f"NMDP2RenderedMutation_{mutation}.lean"
    source.write_text(text, encoding="utf-8")
    report = copy.deepcopy(positive)
    report.update(complete=False, mutation=mutation, gate=_GATE,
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
        assert int(line) == witness_lines[_GATE], transcript
        assert message.strip().lower() == "type mismatch", transcript
        assert "has type" in lowered and "but is expected to have type" in lowered
        report.update(complete=True, mutation_status="REJECTED_AT_EXPECTED_THEOREM_BINDING",
                      diagnostic_line=int(line), diagnostic_theorem=_GATE,
                      bound_library_term=_DECLARATIONS[_GATE][2])
        _save(root, report)
    finally:
        shutil.copyfile(root / "receipt.json", root / f"{label}.receipt.json")
