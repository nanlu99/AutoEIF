"""A CONDITIONAL (DECLARED-scope) Lean certificate for declared-DAG projections.

The route ``dag_block_projection`` binds the factorisation compiler's blockwise
projection Σ_j (E[h | σ(pa_j, v_j)] − E[h | σ(pa_j)]) and the separately retained
compiled derivative ``h`` to ``AutoEIF.DAGTangent.dag_projection_isEIF``
(``lean/proofs/DAGTangent.lean``). Every declared independence the proof needs is a
hypothesis of the theorem; the tangent is the DECLARED geometric span of the free
blocks; the certificate is never a full-model efficiency claim.

Positive controls (synthetic): P1, the product model
``W ⟂ A`` with ``Ψ = E[AW]``; P2, the three-state Markov chain ``X1 → X2 → X3`` with
``Ψ = P(X1 = 0, X3 = 2)``; and the generalisation-benchmark item H16 (Markov chain mean,
benchmarks/generalisation/dev).
Negative controls: the unprojected influence function, reshaped projections, a
wrong derivative, a removed Markov hypothesis, a library mutation, and declared
independences the factors do not imply. Chain factorisations keep the retained-chain
route and its plan unchanged.

Tests that compile Lean are marked ``formal_resource`` and need REQUIRE_LEAN=1.
"""
from __future__ import annotations

import hashlib
import json
import os
from fractions import Fraction as F
from pathlib import Path

import pytest
import test_dag_models_expression_route as A1
from test_model_compiler import KNOWN_A, factorized, law_xay

from autoeif import pipeline
from autoeif.failure_taxonomy import scalar_certification_scope
from autoeif.formal import routes
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.dag_projection_codegen import (
    ROUTE_NAME,
    DAGBlockProjection,
    _ir_reason,
    dag_artifact,
)
from autoeif.formal.prelude_pin import pin_source, recording
from autoeif.formal.route_planner import plan_routes
from autoeif.formal.runner import STANDARD_AXIOMS, _scan_source, check_artifact, parse_axioms
from autoeif.ir import Add, CondExp, Const, EventCondExp, Mul, Obs
from autoeif.project_symbolic import project_symbolic
from autoeif.spec import ProblemSpec, SpecError

REPO = Path(__file__).resolve().parents[1]
PROOFS = REPO / "lean" / "proofs"
SPECS = REPO / "benchmarks" / "generalisation" / "dev" / "specs"
H16_SPEC = SPECS / "H16_markov_chain_mean.json"
H15_SPEC = SPECS / "H15_dag_ate_efficient_adjustment.json"
LIB = "AutoEIF.DAGTangent"
LIB_THEOREMS = (
    "markovClause_of_eq", "condExp_sup_eq_of_markov", "condExp_eq_of_markov",
    "centred_history_of_markov", "comap_le_comap_of_comp", "comap_pair_le_sup",
    "block_memDAGBlock", "dagCandidate_mem_span", "dag_blocks_orthogonal",
    "block_inner_eq", "dag_projection_normal_equations", "dag_projection_isEIF",
    "dag_projection_residual_orthogonal",
)
#: lean/proofs/MDP2Value.lean: the lifted Markov lemmas are COPIED into
#: DAGTangent.lean, so the decision-process certificates' preludes (and their pins)
#: do not depend on DAGTangent.lean. The embedded copy of NMDP2Value.lean carries the
#: lemmas `condExp_W1_q1` and `condExp_W0_q0`, and MDP2Value.lean carries
#: `sig_pair`, `mu*_of_pair_*` and `q*_markov_pair_*`; DAGTangent.lean does not modify it.
MDP2_VALUE_SHA256 = "bd557a9a5828c3efe68c2d4e4028a3d2bbd1ae8024841efe633afe2bee0ca212"


def _spec_file(path):
    spec = ProblemSpec.from_dict(json.loads(path.read_text(encoding="utf-8")))
    spec.validate()
    return spec


def _h16_spec():
    return _spec_file(H16_SPEC)


def _h15_spec():
    return _spec_file(H15_SPEC)


#: name -> (spec builder, reference laws, retained Markov clauses). H15's candidate and
#: derivative are RAW counting IR (the compact form cannot carry the counting measure).
CASES = {
    "P1": (A1._p1_spec, A1.P1_LAWS, 1),
    "P2": (A1._p2_spec, A1.P2_LAWS, 1),
    "H16": (_h16_spec, (), 1),
    "H15": (_h15_spec, (), 1),
}


def _derived(name, tmp_path):
    build, laws, _ = CASES[name]
    spec = build()
    result = pipeline.run(spec, laws=list(laws), artifact_dir=tmp_path,
                          skip_formal=True, skip_continuous=True)
    assert result.candidate_node is not None and result.derivative_node is not None
    return spec, result


def _artifact(spec, candidate, derivative):
    with recording() as rec:
        artifact = dag_artifact(spec, candidate, derivative)
    from dataclasses import replace

    return replace(artifact, prelude_pins=pin_source(artifact.source, rec))


# ---------------------------------------------------------------------------
# Route selection, scope and statement (no Lean)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(CASES))
def test_declared_dag_controls_select_the_conditional_route(name, tmp_path):
    spec, result = _derived(name, tmp_path)
    candidate, derivative = result.candidate_node, result.derivative_node
    assert result.contract_binding["projected"]
    route = routes.select_route(spec, candidate)
    assert route is not None and route.name == ROUTE_NAME
    plan = plan_routes(spec, candidate).to_dict()
    names = [a["route"] for a in plan["attempts"]]
    assert names[:2] == ["retained_chain_projection_geometry", ROUTE_NAME]
    assert plan["attempts"][0]["applicable"] is False
    assert plan["selected"] == ROUTE_NAME
    assert route.compiled_derivative_unsupported_reason(spec, candidate, derivative) == ""
    artifact = route.generate_with_derivative(spec, candidate, derivative)
    scope = artifact.scope
    assert (scope.tangent_connection, scope.candidate_membership,
            scope.candidate_representation) == ("DECLARED", "PROVED", "PROVED")
    assert scope.functional_derivative_lean == "NONE"
    assert scalar_certification_scope({"tangent_connection": scope.tangent_connection}) \
        == "CONDITIONAL"
    text = " ".join(artifact.assumptions)
    assert "CONDITIONAL" in text and "attainability" in text
    tangent = spec.model.tangent
    for record in tangent.independences:
        assert tangent._independence_text(record) in text
    # One MarkovClause hypothesis per free factor whose parents are a strict subset.
    expected_clauses = sum(1 for j, f in enumerate(tangent.factors)
                           if f.status == "unrestricted"
                           and set(f.given) != set(tangent.order[:j]))
    assert artifact.expected_type.count(f"{LIB}.MarkovClause") == expected_clauses
    assert "IsEfficientInfluenceFunction" in artifact.expected_type
    assert _scan_source(artifact.source) is None


def test_h16_event_conditional_expectation_and_denominators_are_hypotheses(tmp_path):
    spec, result = _derived("H16", tmp_path)
    artifact = DAGBlockProjection().generate_with_derivative(
        spec, result.candidate_node, result.derivative_node)
    hrepr = next(b for b in artifact.candidate_binding if ", hRepr P " in b)
    # E[Y | A = 1] as the elementary ratio over a declared-discrete level.
    assert "/ (∫ ω', (if (c0 ω') = (1 : ℝ) then (1 : ℝ) else (0 : ℝ)) ∂P))" in hrepr
    # The event mass is stated nonzero in the theorem (IR domain obligation).
    assert "(hden0 : (∫ ω', (if (c0 ω') = (1 : ℝ) then (1 : ℝ) else (0 : ℝ)) ∂P) ≠ 0)" \
        in artifact.expected_type
    assert any("denominator" in a for a in artifact.assumptions)


def test_h15_raw_candidate_reaches_the_route_without_normalization(tmp_path):
    spec, result = _derived("H15", tmp_path)
    assert result.raw_candidate_replay, "H15 is expected on the raw counting path"
    candidate, derivative = result.candidate_node, result.derivative_node
    route = pipeline._raw_dag_route(spec, candidate)
    assert route is not None and route.name == ROUTE_NAME and route.renders_raw_ir
    artifact = route.generate_with_derivative(spec, candidate, derivative)
    statement = artifact.expected_type
    # The joint pmf the raw IR reads is a parameter bound to P by a hypothesis.
    assert "(fjoint : ℝ → ℝ → ℝ → ℝ)" in statement
    assert "(hpmf : ∀ x0 x1 x2 : ℝ, fjoint x0 x1 x2 = (P ((fun ω => " in statement
    # The observed cell mass P(Z = z, A = 1) is nonzero almost surely (stated, unused).
    assert "∀ᵐ ω ∂P, (∑' (" in statement
    # Y ⟂ Z | A is the one declared independence a retained block needs.
    assert statement.count(f"{LIB}.MarkovClause") == 1
    hrepr = next(b for b in artifact.candidate_binding if ", hRepr P " in b)
    assert "∑' (" in hrepr and "fjoint (c2 ω)" in hrepr
    text = " ".join(artifact.assumptions)
    assert "No raw-to-compact normalization" in text
    assert "cell masses inside counting sums" in text
    assert "absolute summability of every counting integrand" in text
    assert "not Lean Summable hypotheses or consequences of hh" in text
    assert "observation-dependent denominators are nonzero P-a.e." in text
    assert "No global positivity over off-support real values" in text
    assert "Every denominator" not in text
    assert "integrability already requires" not in text
    assert "Summable" not in statement  # no new theorem hypotheses


def test_target_derivative_mode_keeps_its_raw_refusal(tmp_path):
    # The target-derivative request has its own statement contract; the DAG route is not
    # substituted for it on the raw path (no Lean needed: the route is never selected).
    result = pipeline.run(_h15_spec(), laws=[], artifact_dir=tmp_path,
                          skip_continuous=True, prove_target_derivative=True)
    assert result.route == ""
    assert result.route_unsupported_reason.startswith(
        "raw candidate formal binding is not yet implemented")
    assert "not substituted for the requested target-derivative" in result.route_unsupported_reason


def test_raw_candidates_outside_declared_dags_keep_the_raw_refusal(tmp_path):
    spec = factorized(KNOWN_A)
    result = pipeline.run(spec, laws=[law_xay()], artifact_dir=tmp_path,
                          skip_formal=True, skip_continuous=True)
    assert pipeline._raw_dag_route(spec, result.candidate_node) is None
    assert pipeline._raw_dag_refusal(spec, result.candidate_node) == ""


def test_event_conditioning_on_a_coordinate_not_declared_discrete_is_refused():
    spec = A1._p2_spec()  # no discrete declarations
    node = EventCondExp(Obs("X3"), (("X1", Const(F(0))),), ())
    assert "not declared discrete" in _ir_reason(spec, node, "compiled derivative",
                                                 conditional=False)


def test_chain_factorisations_keep_the_retained_route_and_plan(tmp_path):
    spec = factorized(KNOWN_A)
    result = pipeline.run(spec, laws=[law_xay()], artifact_dir=tmp_path,
                          skip_formal=True, skip_continuous=True)
    assert routes.declared_dag_reason(spec) == ""
    route = routes.select_route(spec, result.candidate_node)
    assert route is not None and route.name == "retained_chain_projection_geometry"
    plan = plan_routes(spec, result.candidate_node).to_dict()
    assert [a["route"] for a in plan["attempts"]] == ["retained_chain_projection_geometry"]
    assert ROUTE_NAME not in routes.unsupported_reason(spec, result.candidate_node)
    assert DAGBlockProjection().why_not(spec, result.candidate_node)
    all_free = factorized({"X": "unrestricted", "A": "unrestricted", "Y": "unrestricted"})
    free = pipeline.run(all_free, artifact_dir=tmp_path / "free", skip_formal=True,
                        skip_continuous=True)
    plan = plan_routes(all_free, free.candidate_node).to_dict()
    assert ROUTE_NAME not in [a["route"] for a in plan["attempts"]]


def test_unprojected_and_reshaped_candidates_are_refused_by_shape():
    spec = A1._p2_spec()
    h = A1._p2_candidate_ir()  # the nonparametric influence function, unprojected
    route = DAGBlockProjection()
    assert "blockwise projection" in route.why_not(spec, h)
    assert routes.select_route(spec, h) is None
    reason = routes.unsupported_reason(spec, h)
    assert reason.startswith("declared conditional-independence (DAG) tangent")
    assert f"{ROUTE_NAME}: the candidate is not" in reason
    two_bodies = Add((h, Mul((Const(F(-1)), CondExp(Obs("X2"), ("X1",))))))
    assert "blockwise-projection form" in route.why_not(spec, Add((two_bodies, CondExp(h, ("X1",)))))
    proj = project_symbolic(spec.model.tangent, h)
    assert route.why_not(spec, proj.node) == ""
    negated = Mul((Const(F(-1)), proj.node))
    dropped = Add(proj.block_nodes[:2])
    swapped = Add((proj.block_nodes[0], proj.block_nodes[1],
                   Add((CondExp(h, ("X1", "X3")), Mul((Const(F(-1)), CondExp(h, ("X2",))))))))
    for mutant in (negated, dropped, swapped):
        why = route.why_not(spec, mutant)
        assert "not exactly the blockwise projection" in why, why


def test_the_candidate_never_defines_the_tangent(tmp_path):
    spec, result = _derived("P2", tmp_path)
    der = result.derivative_node
    proj = result.candidate_node
    unprojected = A1._p2_candidate_ir()
    swapped = Add((CondExp(der, ("X1", "X3")), Mul((Const(F(-1)), CondExp(der, ("X2",))))))
    artifacts = [dag_artifact(spec, cand, der) for cand in (proj, unprojected, swapped)]
    # Statement and every geometry binding come from the spec and the derivative only.
    assert len({a.expected_type for a in artifacts}) == 1
    for index in range(1, len(artifacts[0].candidate_binding)):
        assert len({a.candidate_binding[index] for a in artifacts}) == 1
    assert len({a.candidate_binding[0] for a in artifacts}) == 3
    tangent = spec.model.tangent
    reads = next(b for b in artifacts[0].candidate_binding if ", reads " in b)
    parents = next(b for b in artifacts[0].candidate_binding if ", parents " in b)
    # P2's blocks: X1 | ∅, X2 | X1 (chain), X3 | X2 (declared X3 ⟂ X1 | X2).
    assert [tangent._block_sets(j) for j in range(3)] == [
        (("X1",), ()), (("X1", "X2"), ("X1",)), (("X2", "X3"), ("X2",))]
    assert "if j = 2 then (MeasurableSpace.comap (fun ω => ((c1 ω), (c2 ω)))" in reads
    assert "if j = 2 then (MeasurableSpace.comap (fun ω => (c1 ω))" in parents
    assert "if j = 0 then (⊥ : MeasurableSpace Ω)" in parents


def test_known_factors_drop_blocks_and_their_clauses(tmp_path):
    data = A1._p2_input()
    data["model"]["factors"][2]["status"] = "known"  # the CI factor is known
    spec = ProblemSpec.from_dict(data)
    spec.validate()
    result = pipeline.run(spec, laws=list(A1.P2_LAWS), artifact_dir=tmp_path,
                          skip_formal=True, skip_continuous=True)
    artifact = DAGBlockProjection().generate_with_derivative(
        spec, result.candidate_node, result.derivative_node)
    assert "retainedIndices = ({0, 1} : Finset ℕ)" in artifact.candidate_binding
    assert f"{LIB}.MarkovClause" not in artifact.expected_type


@pytest.mark.parametrize("model, entry, match", [
    ({"factors": [{"of": "W", "given": []}, {"of": "A", "given": ["W"]}]},
     {"kind": "conditional_independence", "left": ["A"], "right": ["W"]}, "does not imply"),
    ("p2", {"kind": "conditional_independence", "left": ["X3"], "right": ["X1"]},
     "does not imply"),
    ({"declared": False},
     {"kind": "conditional_independence", "left": ["A"], "right": ["W"]},
     "requires model.conditional_independence"),
])
def test_a_declared_independence_the_factors_do_not_imply_never_reaches_the_route(
        model, entry, match):
    if model == "p2":
        data = A1._p2_input()
        data["model"]["structured_assumptions"] = [entry]
    else:
        factors = model.get("factors")
        data = A1._p1_input(structured=[entry], declared=model.get("declared", True),
                            factors=([{**f, "status": "unrestricted"} for f in factors]
                                     if factors else None))
    with pytest.raises(SpecError, match=match):
        ProblemSpec.from_dict(data).validate()


def test_parametric_blocks_and_other_estimands_are_outside_the_route():
    data = A1._p1_input()
    data["model"]["factors"][1]["status"] = "parametric"
    data["model"]["factors"][1]["generators"] = [{"name": "s", "monomial": {"A": 1}}]
    with pytest.raises(SpecError):
        ProblemSpec.from_dict(data).validate()


def test_dag_library_declares_its_contract_and_mdp2_is_unchanged():
    source = (PROOFS / "DAGTangent.lean").read_text(encoding="utf-8")
    for name in LIB_THEOREMS:
        assert f"theorem {name}" in source
        assert f"#print axioms {name}" in source
    for dependency in ("isEIF_of_normal_equations", "inner_eq_zero_of_condExp_eq_zero",
                       "inner_eq_on_span", "condExp_eq_of_markov"):
        assert dependency in source
    assert "SCORE ATTAINABILITY IS PARTLY OPEN" in source
    assert "sorry" not in source
    mdp2 = (PROOFS / "MDP2Value.lean").read_bytes()
    assert hashlib.sha256(mdp2).hexdigest() == MDP2_VALUE_SHA256


def test_unprojected_influence_function_is_not_certified_by_the_pipeline(tmp_path):
    # Formal on: the route refuses by shape before any kernel run, so this needs no Lean.
    result = pipeline.run(A1._p2_spec(), laws=list(A1.P2_LAWS), artifact_dir=tmp_path,
                          skip_continuous=True, project_onto_tangent=False)
    assert result.route == ""
    assert result.verdict != pipeline.Verdict.FORMALLY_VERIFIED
    assert f"{ROUTE_NAME}: the candidate is not" in result.route_unsupported_reason


# ---------------------------------------------------------------------------
# Kernel checks (pinned Lean, formal mode)
# ---------------------------------------------------------------------------
def _require_lean():
    requested = any(os.environ.get(name) == "1"
                    for name in ("REQUIRE_LEAN", "AUTOEIF_REQUIRE_LEAN", "ENABLE_LEAN"))
    if not requested:
        pytest.skip("kernel checks run only with REQUIRE_LEAN=1 on a host that has the pinned Lean toolchain and StatLean build")
    assert DEFAULT_CONFIG.available(), "required pinned Lean environment is unavailable"


def _check(artifact, path):
    result = check_artifact(
        artifact.source, artifact.theorem_name, path, timeout=3000,
        expected_type=artifact.expected_type, candidate_binding=artifact.candidate_binding,
        required_modules=("StatLean.AsymptoticStatistics.Core.EIF",),
        prelude_pins=artifact.prelude_pins)
    path.with_suffix(".json").write_text(json.dumps(
        {**result.to_dict(), "stdout": result.stdout, "stderr": result.stderr},
        indent=2, default=str), encoding="utf-8")
    return result


def _diagnostic(result):
    return f"{result.to_dict()}\n{result.stdout}\n{result.stderr}"


def _library_source(dag_source=None):
    sources = [(PROOFS / "Projection.lean").read_text(encoding="utf-8"),
               (PROOFS / "FactorizedTangent.lean").read_text(encoding="utf-8"),
               dag_source or (PROOFS / "DAGTangent.lean").read_text(encoding="utf-8")]
    imports, bodies = [], []
    for source in sources:
        body = []
        for line in source.splitlines():
            if line.startswith("import "):
                if line not in imports:
                    imports.append(line)
            else:
                body.append(line)
        bodies.append("\n".join(body))
    return "\n".join(imports) + "\n\n" + "\n\n".join(bodies) + "\n"


@pytest.mark.formal_resource
def test_dag_library_compiles_with_standard_axioms(tmp_path):
    _require_lean()
    result = check_artifact(_library_source(), f"{LIB}.dag_projection_isEIF",
                            tmp_path / "dag_library.lean", timeout=3000,
                            required_modules=("StatLean.AsymptoticStatistics.Core.EIF",))
    assert result.status == "VERIFIED", _diagnostic(result)
    output = (result.stdout or "") + "\n" + (result.stderr or "")
    for name in LIB_THEOREMS:
        axioms = parse_axioms(output, f"{LIB}.{name}")
        assert axioms is not None and set(axioms) <= STANDARD_AXIOMS, (name, axioms)


@pytest.mark.formal_resource
def test_dag_library_mutation_is_kernel_rejected(tmp_path):
    _require_lean()
    source = (PROOFS / "DAGTangent.lean").read_text(encoding="utf-8")
    old = "raw := fun ω => ∑ j ∈ S, ((P[f | K j]) ω - (P[f | G j]) ω)"
    assert source.count(old) == 1
    mutant = _library_source(source.replace(old, old.replace(" - ", " + ")))
    assert _scan_source(mutant) is None, "the control must reach Lean, not a source ban"
    result = check_artifact(mutant, f"{LIB}.dag_projection_isEIF", tmp_path / "mutant.lean",
                            timeout=3000,
                            required_modules=("StatLean.AsymptoticStatistics.Core.EIF",))
    assert result.status == "PROOF_FAILED", _diagnostic(result)


@pytest.mark.formal_resource
@pytest.mark.parametrize("name", sorted(CASES))
def test_declared_dag_controls_reach_a_completed_conditional_certificate(name, tmp_path):
    _require_lean()
    build, laws, _ = CASES[name]
    spec = build()
    result = pipeline.run(spec, laws=list(laws), artifact_dir=tmp_path, skip_continuous=True)
    (tmp_path / f"{name}_result.json").write_text(json.dumps(result.to_dict(), indent=2,
                                                             default=str), encoding="utf-8")
    assert result.route == ROUTE_NAME, result.route_unsupported_reason
    assert result.formal.status == "VERIFIED", _diagnostic(result.formal)
    assert result.formal.type_checked and result.formal.candidate_bound
    assert result.formal.derivative_bound and result.formal.contained
    assert set(result.formal.axioms) <= STANDARD_AXIOMS
    scope = result.proof_scope
    assert scope.tangent_connection == "DECLARED"
    assert scope.certification_basis == "COMPILED_DERIVATIVE"
    assert scope.retained_derivative_binding == "BOUND"
    assert scalar_certification_scope(scope.to_dict()) == "CONDITIONAL"
    assert result.verdict == pipeline.Verdict.FORMALLY_VERIFIED
    assert result.numerical.status == "PASS"
    # The certificate hashes pin the inspected certificates; reporting changes must not alter them.
    certificate_hashes = {
        "H15": "e661cb4ca15fa1e783340fbe59646a58130f56f96239915579f892b36a66fe22",
        "H16": "1e58e120aa880c08973aea56e98151d307032edc6e14299ccae4f76f3621f88d",
    }
    if name in certificate_hashes:
        assert result.formal.certificate_sha == certificate_hashes[name]
    from autoeif.theorem_pdf import to_theorem_document

    document = to_theorem_document(result)
    (tmp_path / f"{name}_theorem.tex").write_text(document, encoding="utf-8")
    theorem = document.split(r"\begin{theorem}")[1].split(r"\end{theorem}")[0]
    assert "declared span" in theorem and "compiled derivative" in theorem
    assert "does not establish full-model efficiency" in theorem
    assert DAGBlockProjection.proof_latex in document


@pytest.mark.formal_resource
def test_unprojected_influence_function_certificate_is_kernel_rejected(tmp_path):
    _require_lean()
    spec, result = _derived("P2", tmp_path)
    artifact = _artifact(spec, A1._p2_candidate_ir(), result.derivative_node)
    rejection = _check(artifact, tmp_path / "unprojected.lean")
    assert rejection.status == "PROOF_FAILED" and rejection.returncode != 0, \
        _diagnostic(rejection)


@pytest.mark.formal_resource
def test_wrong_derivative_is_kernel_rejected(tmp_path):
    _require_lean()
    spec, result = _derived("P2", tmp_path)
    wrong = Mul((Const(F(-1)), result.derivative_node))
    artifact = _artifact(spec, result.candidate_node, wrong)
    rejection = _check(artifact, tmp_path / "wrong_derivative.lean")
    assert rejection.status == "PROOF_FAILED" and rejection.returncode != 0, \
        _diagnostic(rejection)


@pytest.mark.formal_resource
def test_the_declared_independence_is_used_not_vacuous(tmp_path):
    _require_lean()
    spec, result = _derived("P2", tmp_path)
    artifact = _artifact(spec, result.candidate_node, result.derivative_node)
    used = "  · exact hci2\n"
    assert artifact.source.count(used) == 1
    from dataclasses import replace

    mutant = replace(artifact, source=artifact.source.replace(
        used, f"  · exact ({LIB}.markovClause_of_eq rfl)\n"))
    rejection = _check(mutant, tmp_path / "no_clause.lean")
    assert rejection.status == "PROOF_FAILED" and rejection.returncode != 0, \
        _diagnostic(rejection)
