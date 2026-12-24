"""Mandatory core acceptance for the selected-mean product Ψ = A₁(P)·A₀(P).

``A_a(P) = E_P[E_P(Y | X=a, Z)]`` with Y, X and Z declared discrete. The compiler
retains its candidate and compiled derivative as raw counting IR. The core
route renders both through the symbolic selected normalization (not Lean-proved) and Lean must
prove centering, the a.e. identities with the source gradient and EIF
membership relative to the retained derivative. The target-derivative
original-source derivative certificate lives in
``tests/test_joined_selected_composition.py`` and is not required here.

Mutation controls cover the candidate, the retained derivative, the source
density binding, coordinate binding, reference measure, integration domain and
selected levels: none may produce a false certification.
"""
import os
import re
from dataclasses import replace
from fractions import Fraction as F

import pytest
from test_joined_formal_integration import _record_runner
from test_joined_named_source import _capture_unavailable
from test_joined_selected_composition import (
    WEIGHTS,
    _law,
    _leaf_value,
    _product_data,
    _rate,
    _spec,
)

from autoeif import pipeline
from autoeif.formal import routes
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import STANDARD_AXIOMS, check_artifact
from autoeif.formal.selected_raw_normalization import contains_raw, normalize_selected_raw
from autoeif.formal.selected_target_codegen import (
    SelectedSourceUnsupported,
    selected_core_contract,
)
from autoeif.ir import (
    Const,
    Mul,
    Obs,
    RawDensity,
    RawIntegral,
    candidate_hash,
)
from autoeif.numeric import DiscreteLaw, eval_ir
from autoeif.spec import ProblemSpec

CORE = "selected_composition_core"


def _run(spec, destination, laws=None, **kwargs):
    return pipeline.run(spec, laws=laws or [_law(spec)], artifact_dir=destination,
                        skip_continuous=True, **kwargs)


@pytest.fixture(scope="module")
def derived(tmp_path_factory):
    spec = _spec("product")
    result = _run(spec, tmp_path_factory.mktemp("derived"), skip_formal=True)
    assert result.numerical is not None and result.numerical.status == "PASS"
    assert result.raw_candidate_replay and result.derivative_node is not None
    assert contains_raw(result.candidate_node) and contains_raw(result.derivative_node)
    return spec, result


def _wider_law(spec):
    # Twelve atoms, three Z levels, unequal weights: not the frozen fixture's
    # support, and every (X, Z) cell has positive mass.
    rows = ((1, 0, 0), (3, 0, 0), (2, 1, 0), (6, 1, 0),
            (0, 0, 1), (5, 0, 1), (4, 1, 1), (9, 1, 1),
            (2, 0, 2), (7, 0, 2), (1, 1, 2), (3, 1, 2))
    weights = (3, 1, 2, 2, 1, 1, 3, 1, 2, 2, 1, 1)
    total = sum(weights)
    return DiscreteLaw(spec.model.observation,
                       tuple(tuple(map(F, row)) for row in rows),
                       tuple(F(w, total) for w in weights), "wider twelve-atom law")


def _source(node):
    if isinstance(node, RawDensity):
        return node.source_binding
    for child in node.children():
        found = _source(child)
        if found is not None:
            return found
    return None


def _rewrite(node, mutate):
    """Rebuild ``node``, applying ``mutate`` (which returns a node or None)."""
    changed = mutate(node)
    if changed is not None:
        return changed
    if isinstance(node, RawIntegral):
        return replace(node, body=_rewrite(node.body, mutate))
    if isinstance(node, RawDensity):
        return replace(node, args=tuple(_rewrite(a, mutate) for a in node.args))
    if isinstance(node, Mul) or type(node).__name__ == "Add":
        return type(node)(tuple(_rewrite(a, mutate) for a in node.args))
    if type(node).__name__ == "Pow":
        return replace(node, base=_rewrite(node.base, mutate))
    return node


def _first(predicate, new):
    state = {"done": False}

    def mutate(node):
        if not state["done"] and predicate(node):
            state["done"] = True
            return new(node)
        return None
    return mutate


# -- symbolic normalization: fidelity and provenance ----------------------------

def test_normalization_is_pointwise_equal_on_laws_beyond_the_fixture(derived, tmp_path):
    spec, result = derived
    bindings = result.formal_source_bindings
    normalized = normalize_selected_raw(bindings, result.candidate_node)
    assert not contains_raw(normalized.node)
    source = _source(result.candidate_node)
    for law in (_law(spec), _wider_law(spec)):
        for point in law.support:
            obs = dict(zip(law.coords, point))
            raw = eval_ir(result.candidate_node, obs, law, density_source=source)
            assert eval_ir(normalized.node, obs, law) == raw, (law.label, point)
        # And the normalized form is still the EIF: the independent numerical
        # falsifier passes it on the wider law too.
        check = _run(spec, tmp_path / law.label[:5], laws=[law],
                     skip_formal=True, candidate_override=normalized.node)
        assert check.numerical.status == "PASS", check.numerical.failures


def test_normalization_record_is_trusted_provenance_bound_to_actual_hashes(derived):
    _, result = derived
    bindings = result.formal_source_bindings
    for node in (result.candidate_node, result.derivative_node):
        record = normalize_selected_raw(bindings, node).record
        assert record["status"] == "TRUSTED_SYMBOLIC_NORMALIZATION"
        assert record["lean_proved"] is False
        assert record["input_sha256"] == candidate_hash(node)
        assert record["output_sha256"] != record["input_sha256"]
        assert record["joint_density"]["reference_measure"] == ["counting"] * 3
        assert record["selected_scope"] == {"outcome": "Y", "indicator": "X",
                                            "given": "Z", "levels": ["0", "1"]}
        assert any("no finite support" in c.lower() for c in record["conditions"])
    # Deterministic and idempotent on already-normalized selected IR.
    first = normalize_selected_raw(bindings, result.candidate_node)
    again = normalize_selected_raw(bindings, result.candidate_node)
    assert first.node == again.node and first.record == again.record
    assert normalize_selected_raw(bindings, first.node).node == first.node
    assert normalize_selected_raw(bindings, first.node).record == {}


@pytest.mark.parametrize("mutation", (
    "lebesgue_measure", "finite_domain", "continuous_source", "coordinate_slot",
    "level_without_leaf", "foreign_coordinate"))
def test_raw_mutations_are_refused_by_normalization(derived, mutation):
    _, result = derived
    node = result.candidate_node
    if mutation == "lebesgue_measure":
        mutate = _first(lambda n: isinstance(n, RawIntegral),
                        lambda n: replace(n, reference_measure="Lebesgue"))
    elif mutation == "finite_domain":
        mutate = _first(lambda n: isinstance(n, RawIntegral),
                        lambda n: replace(n, finite_domain=(F(0), F(1))))
    elif mutation == "continuous_source":
        joint = _source(node)
        moved = replace(joint, modality=("discrete", "discrete", "continuous"))
        mutate = _first(lambda n: isinstance(n, RawDensity),
                        lambda n: replace(n, binding=moved, source_binding=moved))
    elif mutation == "coordinate_slot":
        mutate = _first(lambda n: isinstance(n, RawDensity) and n.args[2] == Obs("Z"),
                        lambda n: replace(n, args=(n.args[0], n.args[1], Obs("X"))))
    elif mutation == "level_without_leaf":
        mutate = _first(lambda n: isinstance(n, RawDensity) and n.args[1] == Const(1),
                        lambda n: replace(n, args=(n.args[0], Const(2), n.args[2])))
    else:
        mutate = _first(lambda n: isinstance(n, RawIntegral) and n.coordinate == "Y",
                        lambda n: replace(n, coordinate="W"))
    mutant = _rewrite(node, mutate)
    assert mutant != node
    with pytest.raises(SelectedSourceUnsupported):
        normalize_selected_raw(result.formal_source_bindings, mutant)


def test_raw_mutation_routes_refuse_before_the_runner(monkeypatch, derived, tmp_path):
    spec, result = derived
    # A selected level with no source leaf passes raw replay; only the
    # normalization's leaf binding can refuse it.
    mutant = _rewrite(result.candidate_node, _first(
        lambda n: isinstance(n, RawDensity) and n.args[1] == Const(1),
        lambda n: replace(n, args=(n.args[0], Const(2), n.args[2]))))
    seen = _capture_unavailable(monkeypatch)
    out = _run(spec, tmp_path, candidate_override=mutant)
    assert not seen and out.route == "" and out.formal is None
    assert "selected normalization refused" in out.route_unsupported_reason
    assert out.verdict != pipeline.Verdict.FORMALLY_VERIFIED


# -- core route wiring ----------------------------------------------------------

def test_default_run_takes_the_core_route_with_three_independent_bindings(
        monkeypatch, derived, tmp_path):
    spec, result = derived
    seen = _capture_unavailable(monkeypatch)
    out = _run(spec, tmp_path)
    assert out.route == CORE, out.to_dict()
    assert out.candidate_sha == result.candidate_sha
    assert out.derivative_sha == result.derivative_sha
    contract = selected_core_contract(spec, out.candidate_node, out.derivative_node,
                                      out.formal_source_bindings)
    assert seen["expected_type"] == contract.expected_type
    assert tuple(seen["candidate_binding"]) == contract.bindings
    assert len(contract.bindings) == 3 and contract.statement_names == ()
    assert ".raw =" in contract.bindings[0]
    assert "_root_.innerSL" in contract.bindings[1]
    assert "hRepr P X Y Z =" in contract.bindings[2]
    expected = contract.expected_type
    assert "IsEfficientInfluenceFunction" in expected and "(⊤ : Submodule" in expected
    assert "HasDerivAt" not in expected and "psiFun" not in expected
    assert "MemLp (hRepr P X Y Z) 2 P" in expected
    for i in (0, 1):
        assert f"(hD_{i} : ∀ᵐ ω ∂P, ε_{i} ≤" in expected
        assert f"(hIg_{i} : Integrable" in expected
    source = seen["source"]
    assert "theorem eif_clause" in source and "#print axioms eif_clause" in source
    assert "HasDerivAt" not in source.split("namespace AutoEIF.Generated")[-1]
    assert "Selected raw-counting normalization (a symbolic step, not Lean-proved)" in source
    assert seen["theorem"] == "AutoEIF.Generated.eif_clause"
    report = out.to_dict()
    record = report["formal_normalization"]["candidate"]
    assert record["input_sha256"] == out.candidate_sha
    assert report["formal_normalization"]["compiled_derivative"]["input_sha256"] == out.derivative_sha
    assert any("Normalization condition (symbolic, not Lean-proved)" in a for a in out.assumptions)
    scope = out.proof_scope
    assert scope.functional_derivative_lean == "NONE"
    assert not scope.functional_derivative_statement_bound
    assert any("Symbolic step (not Lean-proved)" in note for note in scope.notes)
    assert out.verdict != pipeline.Verdict.FORMALLY_VERIFIED  # no kernel run here


def test_core_bindings_follow_candidate_and_derivative_mutations(derived):
    spec, result = derived
    bindings = result.formal_source_bindings
    base = selected_core_contract(spec, result.candidate_node, result.derivative_node, bindings)
    flipped = Mul((Const(F(-1)), result.candidate_node))
    by_candidate = selected_core_contract(spec, flipped, result.derivative_node, bindings)
    assert by_candidate.bindings[0] != base.bindings[0]
    assert by_candidate.bindings[1:] == base.bindings[1:]
    by_derivative = selected_core_contract(
        spec, result.candidate_node, Mul((Const(F(-1)), result.derivative_node)), bindings)
    assert by_derivative.bindings[2] != base.bindings[2]
    assert by_derivative.bindings[:2] == base.bindings[:2]


def test_core_tampered_binding_is_rejected_before_the_runner(monkeypatch, derived, tmp_path):
    spec, _ = derived
    generate = routes.SelectedCompositionCore.generate_with_derivative

    def tampered(self, *args, **kwargs):
        artifact = generate(self, *args, **kwargs)
        third = artifact.candidate_binding[2]
        wrong = third.replace("(-2 : ℝ)", "(-1 : ℝ)", 1)
        assert wrong != third
        return replace(artifact, candidate_binding=(*artifact.candidate_binding[:2], wrong))

    monkeypatch.setattr(routes.SelectedCompositionCore, "generate_with_derivative", tampered)
    seen = _capture_unavailable(monkeypatch)
    out = _run(spec, tmp_path)
    assert out.route == CORE
    assert out.formal is not None and out.formal.status == "REJECTED", out.to_dict()
    assert not seen


@pytest.mark.parametrize("change", ("fixed_q", "nested_child", "continuous_selector"))
def test_core_unsupported_sources_do_not_reach_the_runner(monkeypatch, tmp_path, change):
    data = _product_data()
    program = data["estimand"]["program"]
    if change == "fixed_q":
        program["laws"]["at0"].update(support=[[0], [1]], weights=["1/2", "1/2"])
    elif change == "nested_child":
        program["definitions"]["m"]["body"] = {
            "op": "conditional_expectation", "body": {"op": "coord", "name": "Y"},
            "given": ["Z"], "law": "P"}
    else:
        data["model"]["structured_assumptions"] = [{"kind": "iid"}]
    seen = _capture_unavailable(monkeypatch)
    out = _run(ProblemSpec.from_dict(data), tmp_path)
    assert not seen and out.route != CORE
    assert out.verdict != pipeline.Verdict.FORMALLY_VERIFIED


# -- mandatory real-kernel core acceptance -------------------------------------

_REQUIRE_LEAN = pytest.mark.skipif(os.environ.get("REQUIRE_LEAN") != "1",
                                  reason="pinned Lean environment required")


def _failing_theorems(stdout, source):
    """Names of the generated theorems whose bodies hold Lean errors."""
    lines = source.splitlines()
    names = set()
    for number in re.findall(r"AutoEIFCert\.lean:(\d+):\d+: error", stdout):
        index = int(number) - 1
        while index > 0 and not lines[index].startswith(("theorem ", "noncomputable def ")):
            index -= 1
        names.add(lines[index].split()[1] if lines[index].startswith("theorem ")
                  else lines[index].split()[2])
    return names


def _missing_term_mutant(tmp_path):
    leaf = _product_data()
    leaf["estimand"]["program"]["body"] = {"op": "ref", "name": "arm0"}
    second = _run(ProblemSpec.from_dict(leaf), tmp_path / "leaf", skip_formal=True)
    assert second.numerical is not None and second.numerical.status == "PASS"
    # Freeze the first factor at its true value 4 and keep only the second
    # leaf's actual compiled candidate: score action 4, not 37/4.
    assert _leaf_value(WEIGHTS, 1) == 4 and _rate("product") == F(37, 4)
    return Mul((Const(_leaf_value(WEIGHTS, 1)), second.candidate_node))


@_REQUIRE_LEAN
@pytest.mark.slow
def test_real_lean_core_product_positive(monkeypatch, tmp_path):
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned environment"
    _record_runner(monkeypatch, tmp_path / "evidence")
    spec = _spec("product")
    out = _run(spec, tmp_path / "positive")
    assert out.route == CORE
    assert out.formal is not None and out.formal.status == "VERIFIED", out.to_dict()
    assert out.formal.type_checked and out.formal.candidate_bound and out.formal.derivative_bound
    assert set(out.formal.axioms) <= STANDARD_AXIOMS and "sorryAx" not in out.formal.axioms
    assert out.verdict == pipeline.Verdict.FORMALLY_VERIFIED, out.to_dict()
    scope = out.proof_scope
    assert scope.candidate_representation == "PROVED"
    assert scope.candidate_membership == "PROVED"
    assert scope.functional_derivative_lean == "NONE"
    assert out.formal_normalization["candidate"]["input_sha256"] == out.candidate_sha


@_REQUIRE_LEAN
@pytest.mark.slow
def test_real_lean_core_product_missing_term_is_rejected(monkeypatch, tmp_path):
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned environment"
    spec = _spec("product")
    wrong = _missing_term_mutant(tmp_path)
    _record_runner(monkeypatch, tmp_path / "evidence")
    out = _run(spec, tmp_path / "mutant", candidate_override=wrong)
    assert out.numerical is not None and out.numerical.status == "FAIL"
    assert out.route == CORE, out.to_dict()  # the SAME formal route, not a refusal
    assert out.formal is not None and out.formal.status == "PROOF_FAILED", out.to_dict()
    assert out.formal.returncode == 1 and not out.formal.missing_modules
    # Substantive: the candidate's a.e. identity with the source gradient fails.
    source = (tmp_path / "evidence" / "source.lean").read_text(encoding="utf-8")
    assert "unsolved goals" in out.formal.stdout
    assert _failing_theorems(out.formal.stdout, source) == {"candidate_raw_ae_source"}
    assert out.verdict != pipeline.Verdict.FORMALLY_VERIFIED


@_REQUIRE_LEAN
@pytest.mark.slow
def test_real_lean_core_wrong_retained_derivative_is_rejected(tmp_path):
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned environment"
    spec = _spec("product")
    result = _run(spec, tmp_path / "derive", skip_formal=True)
    route = routes.SelectedCompositionCore(selected_bindings=result.formal_source_bindings)
    derivative = Mul((Const(F(-1)), result.derivative_node))
    artifact = route.generate_with_derivative(spec, result.candidate_node, derivative)
    contract = route.contract(spec, result.candidate_node, derivative)
    assert tuple(artifact.candidate_binding) == contract.bindings
    lean = check_artifact(artifact.source, artifact.theorem_name,
                          tmp_path / "wrong_derivative.lean",
                          expected_type=contract.expected_type,
                          candidate_binding=contract.bindings,
                          prelude_pins=artifact.prelude_pins, timeout=3600)
    assert lean.status == "PROOF_FAILED", lean.to_dict()
    assert lean.returncode == 1 and not lean.missing_modules
    # Substantive: the retained derivative's a.e. identity with the source fails.
    assert _failing_theorems(lean.stdout, artifact.source) == {"hRepr_ae_source"}, lean.stdout[-4000:]
