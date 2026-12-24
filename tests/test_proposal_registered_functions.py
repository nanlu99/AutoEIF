"""Candidate proposals that reference kernel-registered nuisances and densities.

A task whose retained derivative applies named nuisances (``pi1(Z)``) or a
marginal density (``f_Y(q)``) is offered as schema ``autoeif_candidate_task_v2``
with a closed ``registered_functions`` table built by the kernel. A version-3
``candidate_ir`` may only POINT at a row (name, the row's definition hash and
one of its argument lists, exactly); it decodes to the ordinary IR node, so
every downstream check is unchanged. Every provider here is a transport double;
formal checking is skipped except in the opt-in real-Lean gate at the end.
"""
from __future__ import annotations

import json
import os
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from autoeif import execution, proposal_registry
from autoeif.execution import TRACK_MODE, blind_candidate_task, candidate_task, execute
from autoeif.ir import (
    Const,
    FunctionRegistry,
    Nuisance,
    Obs,
    candidate_hash,
    raw_from_json,
    raw_from_json_recomputing,
    raw_to_json,
    serialize,
)
from autoeif.pipeline import run
from autoeif.runtime_providers import ProviderReply
from autoeif.spec import ProblemSpec

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "specs"
REGISTERED = ("ate_aipw", "mar_mean_aipw", "potential_outcome_mean",
              "fixed_reference_selected_mean_discrete", "quantile_estimating_equation")
COX = {"estimand": {"kind": "cox_score_root", "time": "T", "event": "D", "covariate": "X",
                    "parameter": "w"},
       "model": {"kind": "nonparametric", "observation": ["T", "D", "X"]}}


def _spec(name):
    return ProblemSpec.from_dict(json.loads((EXAMPLES / f"{name}.json").read_text()))


def _options(name):
    # The quantile is checked only by the continuous verifier; without it its
    # candidate is withheld by the output gate and no task exists.
    return {"skip_formal": True} if name == "quantile_estimating_equation" else {
        "skip_formal": True, "skip_continuous": True}


_BASE: dict = {}


def _base(name):
    if name not in _BASE:
        _BASE[name] = run(_spec(name), **_options(name))
    return _BASE[name]


# Proposal builders: what a proposer writes from the task's own rows.
def obs(name):
    return {"op": "obs", "name": name}


def param(name):
    return {"op": "param", "name": name}


def const(value):
    return {"op": "const", "value": value}


def add(*args):
    return {"op": "add", "args": list(args)}


def mul(*args):
    return {"op": "mul", "args": list(args)}


def inv(base):
    return {"op": "pow", "base": base, "power": -1}


def ind(name, value):
    return {"op": "indicator", "target": obs(name), "value": value}


def ref(task, name, *args, sha=None):
    row = next((r for r in task["registered_functions"] if r.get("name") == name), None)
    return {"op": "nuisance", "name": name, "args": list(args),
            "definition_sha256": sha if sha is not None else row["definition_sha256"]}


def record(node):
    return {"version": 3, "node": node}


def _ate_aipw(task, *, centred=True):
    """The textbook AIPW form, arms expanded: a different IR from the kernel's."""
    z = obs("Z")
    m1, m0, pi1, pi0 = (ref(task, n, z) for n in ("m1", "m0", "pi1", "pi0"))
    terms = [mul(ind("X", "1"), inv(pi1), add(obs("Y"), mul(const("-1"), m1))),
             mul(const("-1"), ind("X", "0"), inv(pi0), add(obs("Y"), mul(const("-1"), m0))),
             m1, mul(const("-1"), m0)]
    if centred:
        terms += [mul(const("-1"), param("psi_1")), param("psi_0")]
    return record(add(*terms))


def _user(name, tmp_path, candidate_ir, *, task=None):
    task = task or candidate_task(_base(name))
    answer = execute(_spec(name), artifact_dir=tmp_path, candidate_proposal={
        "task_sha256": task["task_sha256"], "candidate_ir": candidate_ir}, **_options(name))
    return answer, answer.attempts[1]


def _returned(text):
    return ProviderReply("test-double", "PROPOSAL_RETURNED", text, requested_model="unit-test-double",
                         latency_s=0.25, usage={"input_tokens": 1, "output_tokens": 1})


class Double:
    def __init__(self, respond):
        self.respond, self.tasks = respond, []

    def request(self, prompt, *, output_schema=None, **kwargs):
        task = json.loads(prompt.split("\n", 1)[1])
        self.tasks.append(task)
        return self.respond(task)


# ---------------------------------------------------------------------------
# Round trip and re-check of AutoEIF's own results
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", REGISTERED)
def test_kernel_candidate_and_derivative_round_trip(name):
    base = _base(name)
    task = candidate_task(base)
    assert task["schema"] == "autoeif_candidate_task_v2"
    assert task["candidate_ir"]["version"] == task["retained_derivative_ir"]["version"] == 3
    registry = FunctionRegistry(task["registered_functions"])
    assert registry.rows() == task["registered_functions"]
    for node, data in ((base.candidate_node, task["candidate_ir"]),
                       (base.derivative_node, task["retained_derivative_ir"])):
        text = json.dumps(data)
        decoded = raw_from_json(text, registry=registry)
        assert decoded == node and type(decoded) is type(node)
        assert serialize(decoded) == serialize(node) and candidate_hash(decoded) == data["sha256"]
        assert json.loads(raw_to_json(decoded, version=3, registry=registry)) == data
        # A registry-free decoder still refuses the record outright.
        with pytest.raises(ValueError):
            raw_from_json(text)
    assert candidate_hash(raw_from_json(json.dumps(task["candidate_ir"]), registry=registry)) \
        == base.candidate_sha
    # The task hash binds the source, the derivative and the registry.
    fixed = {key: task[key] for key in execution._TASK_BOUND_FIELDS_V2}
    assert execution._sha(fixed) == task["task_sha256"]


@pytest.mark.parametrize("name", REGISTERED)
def test_kernel_candidate_fed_back_reproduces_the_baseline(name, tmp_path):
    base = _base(name)
    answer, attempt = _user(name, tmp_path, candidate_task(base)["candidate_ir"])
    checked = attempt["result"]
    assert checked["verdict"] == base.verdict
    assert checked["candidate"]["sha256"] == base.candidate_sha
    assert checked["compiled_derivative"]["sha256"] == base.derivative_sha
    assert answer.user_submissions[0]["candidate_sha256"] == base.candidate_sha


def test_registry_lists_exactly_the_kernel_registrations():
    task = candidate_task(_base("ate_aipw"))
    rows = {r["name"]: r for r in task["registered_functions"]}
    assert set(rows) == {"m0", "m1", "pi0", "pi1"}  # fZ is registered but not in DΨ
    problem = {"source_spec_sha256": task["source_spec_sha256"]}
    assert rows["pi1"]["definition"] == {"kind": "conditional_probability", "event": "Eq(X, 1)",
                                         "given": ["Z"], "law": "P", **problem}
    assert rows["m0"]["definition"] == {"kind": "conditional_expectation", "target": "Y",
                                        "given": ["Eq(X, 0)", "Z"], "law": "P", **problem}
    assert all(r["arguments"] == [[obs("Z")]] for r in rows.values())
    fixed = {r["name"]: r["definition"]["kind"]
             for r in candidate_task(_base("fixed_reference_selected_mean_discrete"))["registered_functions"]}
    assert fixed == {"f_X_R": "density_binding", "p_0": "fixed_known_function",
                     "y": "conditional_expectation"}
    (density,) = candidate_task(_base("quantile_estimating_equation"))["registered_functions"]
    assert density["op"] == "marginal_density" and density["coordinate"] == "Y"
    assert density["arguments"] == [[param("q")]]


def test_blind_v2_task_keeps_the_registry_and_the_hash(tmp_path):
    base = _base("ate_aipw")
    task = candidate_task(base)
    blind = blind_candidate_task(task)
    assert "candidate_ir" not in blind and blind["registered_functions"] == task["registered_functions"]
    with pytest.raises(execution.ProposalError):
        blind_candidate_task(dict(task, registered_functions=task["registered_functions"][:1]))
    # The registry comes from DΨ only: another candidate leaves the task hash
    # unchanged, and one naming an unregistered function cannot be encoded.
    other = candidate_task(replace(base, candidate_node=Const(Fraction(7))))
    assert other["task_sha256"] == task["task_sha256"]
    with pytest.raises(ValueError, match="not a registered application"):
        candidate_task(replace(base, candidate_node=Nuisance("fZ", (Obs("Z"),))))
    with pytest.raises(ValueError, match="not a registered application"):
        candidate_task(replace(base, candidate_node=Nuisance("pi1", (Obs("Y"),))))
    double = Double(lambda received: _returned(json.dumps(
        {"task_sha256": received["task_sha256"], "candidate_ir": task["candidate_ir"]})))
    answer = execute(_spec("ate_aipw"), mode=TRACK_MODE, provider=double, artifact_dir=tmp_path,
                     **_options("ate_aipw"))
    assert double.tasks == [json.loads(execution._json(blind))]
    track = answer.track
    assert track["proposal_status"] == "CHECKED" and track["reproduced_deterministic_candidate"]


def test_withheld_v2_candidate_never_enters_a_task():
    # Without the continuous verifier the quantile's candidate is withheld.
    base = run(_spec("quantile_estimating_equation"), skip_formal=True, skip_continuous=True)
    assert base.candidate_withheld
    with pytest.raises(execution.ProposalError, match="withheld"):
        candidate_task(base)


def test_unreproduced_kernel_registration_offers_no_task(monkeypatch):
    base = _base("ate_aipw")
    stale = replace(base, dependency_contract={**base.dependency_contract, "contract_sha256": "0" * 64})
    with pytest.raises(ValueError, match="not reproduced"):
        candidate_task(stale)


def test_a_task_without_registered_functions_uses_the_v1_encoding():
    base = run(ProblemSpec.from_dict({"estimand": {"kind": "variance", "of": "Y"},
                                      "model": {"kind": "nonparametric", "observation": ["Y"]}}),
               skip_formal=True)
    task = candidate_task(base)
    assert task["schema"] == "autoeif_candidate_task_v1" and "registered_functions" not in task
    from autoeif.bundle import spec_record
    source = spec_record(base.spec)
    fixed = {"source_spec": source, "source_spec_sha256": execution._sha(source),
             "retained_derivative_sha256": base.derivative_sha,
             "retained_derivative_ir": json.loads(raw_to_json(base.derivative_node))}
    assert task == {"schema": "autoeif_candidate_task_v1", "task_sha256": execution._sha(fixed), **fixed,
                    "candidate_ir": json.loads(raw_to_json(base.candidate_node)),
                    "allowed_change": "candidate_ir only; source, support, model and derivative are fixed"}
    # Without a registry a named nuisance is outside the replay vocabulary.
    with pytest.raises(ValueError, match="Nuisance is outside the raw replay vocabulary"):
        raw_to_json(Nuisance("pi", (Obs("Z"),)))


def test_nuisance_family_without_registration_stays_excluded():
    base = run(ProblemSpec.from_dict(COX), skip_formal=True, skip_continuous=True)
    with pytest.raises(ValueError, match="has no registration for this problem"):
        candidate_task(base)


# ---------------------------------------------------------------------------
# Differently written and wrong candidates
# ---------------------------------------------------------------------------
def test_expanded_ate_candidate_is_checked_as_a_different_candidate(tmp_path):
    base = _base("ate_aipw")
    _, attempt = _user("ate_aipw", tmp_path, _ate_aipw(candidate_task(base)))
    checked = attempt["result"]
    assert checked["candidate"]["sha256"] != base.candidate_sha
    assert checked["verdict"] == "NUMERICALLY_VERIFIED_ONLY"


def test_uncentred_ate_candidate_is_refuted(tmp_path):
    _, attempt = _user("ate_aipw", tmp_path, _ate_aipw(candidate_task(_base("ate_aipw")), centred=False))
    assert attempt["result"]["verdict"] == "NUMERICAL_VERIFICATION_FAILED"


# ---------------------------------------------------------------------------
# Adversarial proposals: every one is a recorded refusal, never an exception
# ---------------------------------------------------------------------------
def _sha_of(task, name):
    return next(r["definition_sha256"] for r in task["registered_functions"] if r.get("name") == name)


def _binding_cases():
    def unknown(task):
        return record(ref(task, "pi2", obs("Z"), sha=_sha_of(task, "pi1")))

    def wrong_hash(task):
        return record(ref(task, "pi1", obs("Z"), sha=_sha_of(task, "pi0")))

    def other_problems_hash(task):
        mar = candidate_task(_base("mar_mean_aipw"))
        return record(ref(task, "pi1", obs("Z"), sha=_sha_of(mar, "pi")))

    def wrong_variable(task):
        return record(ref(task, "pi1", obs("Y")))

    def extra_argument(task):
        return record(ref(task, "pi1", obs("Z"), obs("Z")))

    def no_argument(task):
        return record(ref(task, "m1"))

    def nested_reference(task):
        return record(ref(task, "pi1", ref(task, "m1", obs("Z"))))

    def density_without_registration(task):
        return record({"op": "marginal_density", "coordinate": "Y", "definition_sha256": "0" * 64,
                       "at": param("psi_1")})

    return {"unknown_name": (unknown, "UNREGISTERED_NUISANCE"),
            "wrong_definition_hash": (wrong_hash, "NUISANCE_DEFINITION_HASH_MISMATCH"),
            "other_problems_hash": (other_problems_hash, "NUISANCE_DEFINITION_HASH_MISMATCH"),
            "wrong_variable": (wrong_variable, "NUISANCE_ARGUMENTS_MISMATCH"),
            "extra_argument": (extra_argument, "NUISANCE_ARGUMENTS_MISMATCH"),
            "no_argument": (no_argument, "NUISANCE_ARGUMENTS_MISMATCH"),
            "nested_reference": (nested_reference, "NUISANCE_ARGUMENTS_MISMATCH"),
            "density_without_registration": (density_without_registration, "UNREGISTERED_DENSITY")}


@pytest.mark.parametrize("case", sorted(_binding_cases()))
def test_binding_violations_are_model_binding_errors(case, tmp_path):
    build, code = _binding_cases()[case]
    answer, attempt = _user("ate_aipw", tmp_path, build(candidate_task(_base("ate_aipw"))))
    assert attempt["status"] == "REJECTED_PROPOSAL"
    assert attempt["failure_category"] == "MODEL_BINDING_ERROR"
    assert attempt["failure_detail_code"] == code
    assert answer.selected.candidate_sha == _base("ate_aipw").candidate_sha
    assert answer.to_dict()["requested_proposal_accepted"] is False


def _malformed_cases():
    def inline_definition(task):
        node = ref(task, "pi1", obs("Z"))
        node["definition"] = {"kind": "conditional_probability", "event": "Eq(X, 1)", "given": []}
        return record(node)

    def new_function_with_definition(task):
        return record({"op": "nuisance", "name": "e", "args": [obs("Z")],
                       "definition": {"kind": "conditional_probability", "event": "Eq(X, 1)",
                                      "given": ["Z"]}})

    def registry_in_record(task):
        return {**record(ref(task, "pi1", obs("Z"))), "registered_functions": task["registered_functions"]}

    def string_for_node(task):
        return record({"op": "add", "args": ["pi1(Z)", obs("Y")]})

    def string_for_arguments(task):
        node = ref(task, "pi1")
        node["args"] = "Z"
        return record(node)

    def integer_name(task):
        node = ref(task, "pi1", obs("Z"))
        node["name"] = 7
        return record(node)

    def integer_hash(task):
        return record(ref(task, "pi1", obs("Z"), sha=1))

    def candidate_is_text(task):
        return "(nuisance pi1 (obs Z))"

    def version_one_reference(task):
        return {"version": 1, "node": ref(task, "pi1", obs("Z"))}

    def boolean_version(task):
        return {"version": True, "node": ref(task, "pi1", obs("Z"))}

    def nan_literal(task):
        return record({"op": "const", "value": float("nan")})

    def infinite_power(task):
        return record({"op": "pow", "base": ref(task, "pi1", obs("Z")), "power": float("inf")})

    def oversized(task):
        return record(add(*([obs("Y")] * 120_000)))

    def deep_nesting(task):
        node = ref(task, "pi1", obs("Z"))
        for _ in range(5_000):
            node = {"op": "exp", "arg": node}
        return record(node)

    def recursion_bomb(task):
        node = obs("Y")
        for _ in range(200_000):
            node = {"op": "exp", "arg": node}
        return record(node)

    return {name: build for name, build in locals().items() if callable(build)}


@pytest.mark.parametrize("case", sorted(_malformed_cases()))
def test_malformed_proposals_are_refused_without_escaping(case, tmp_path):
    build = _malformed_cases()[case]
    answer, attempt = _user("ate_aipw", tmp_path, build(candidate_task(_base("ate_aipw"))))
    assert attempt["status"] == "REJECTED_PROPOSAL", attempt
    assert attempt["failure_category"] in {"MODEL_MALFORMED", "ADAPTER_NONSEMANTIC_REJECT"}
    assert answer.selected.candidate_sha == _base("ate_aipw").candidate_sha


def _integral(body):
    """A raw integral record that is valid on its own (see the plain-body control)."""
    return {"op": "integral", "binder": "t", "coordinate": "Y", "measure": "Lebesgue",
            "domain": "declared_coordinate_domain", "lower": "0", "upper": "1",
            "finite_domain": None, "body": body}


@pytest.mark.parametrize("where", ["raw_integral", "raw_integral_times_bound", "expectation", "condexp"])
def test_references_are_refused_inside_enclosing_constructs(where, tmp_path):
    task = candidate_task(_base("ate_aipw"))
    pi1 = ref(task, "pi1", obs("Z"))
    # Control: the same integral with a plain body decodes and is checked.
    _, control = _user("ate_aipw", tmp_path / "control", record(_integral(obs("Z"))), task=task)
    assert control.get("status") != "REJECTED_PROPOSAL", control
    node = {"raw_integral": _integral(pi1),
            "raw_integral_times_bound": _integral(mul(pi1, {"op": "bound", "binder": "t", "coordinate": "Y"})),
            "expectation": {"op": "expectation", "law": "P", "body": pi1},
            "condexp": {"op": "condexp", "law": "P", "body": pi1, "given": ["Z"]}}[where]
    _, attempt = _user("ate_aipw", tmp_path / where, record(node), task=task)
    assert attempt["status"] == "REJECTED_PROPOSAL" and attempt["failure_category"] == "MODEL_MALFORMED"
    # Refused by the decoder's own guard, not by a later, unrelated check.
    assert "not admitted inside" in attempt["reason"]


def test_extra_proposal_key_and_v3_record_against_a_v1_task(tmp_path):
    task = candidate_task(_base("ate_aipw"))
    answer = execute(_spec("ate_aipw"), artifact_dir=tmp_path / "a", candidate_proposal={
        "task_sha256": task["task_sha256"], "candidate_ir": task["candidate_ir"],
        "registered_functions": []}, **_options("ate_aipw"))
    assert answer.attempts[1]["failure_detail_code"] == "CANDIDATE_PROPOSAL_KEYS"
    # A v1 task has no registry: a version-3 record is malformed there.
    variance = ProblemSpec.from_dict({"estimand": {"kind": "variance", "of": "Y"},
                                      "model": {"kind": "nonparametric", "observation": ["Y"]}})
    v1 = candidate_task(run(variance, skip_formal=True))
    refused = execute(variance, artifact_dir=tmp_path / "b", skip_formal=True, candidate_proposal={
        "task_sha256": v1["task_sha256"], "candidate_ir": dict(v1["candidate_ir"], version=3)})
    assert refused.attempts[1]["status"] == "REJECTED_PROPOSAL"
    # Only the version tag is wrong, which the diagnostic probe labels as such.
    assert refused.attempts[1]["failure_category"] == "ADAPTER_NONSEMANTIC_REJECT"
    density = record({"op": "marginal_density", "coordinate": "Y", "definition_sha256": "0" * 64,
                      "at": param("q")})
    refused = execute(variance, artifact_dir=tmp_path / "c", skip_formal=True, candidate_proposal={
        "task_sha256": v1["task_sha256"], "candidate_ir": density})
    assert refused.attempts[1]["failure_category"] == "MODEL_MALFORMED"


def test_density_references_bind_only_the_registered_point(tmp_path):
    task = candidate_task(_base("quantile_estimating_equation"))
    (row,) = task["registered_functions"]

    def density(at, coordinate="Y", sha=row["definition_sha256"]):
        return record(mul(const("1/3"), inv({"op": "marginal_density", "coordinate": coordinate,
                                             "definition_sha256": sha, "at": at})))

    for candidate, code in ((density(obs("Y")), "DENSITY_ARGUMENT_MISMATCH"),
                            (density(param("q"), sha="f" * 64), "DENSITY_DEFINITION_HASH_MISMATCH"),
                            (density(param("q"), coordinate="Z"), "UNREGISTERED_DENSITY")):
        _, attempt = _user("quantile_estimating_equation", tmp_path, candidate, task=task)
        assert attempt["failure_category"] == "MODEL_BINDING_ERROR"
        assert attempt["failure_detail_code"] == code
    # A nuisance reference in a density-only problem is unregistered as well.
    _, attempt = _user("quantile_estimating_equation", tmp_path,
                       record({"op": "nuisance", "name": "f_Y", "definition_sha256": "0" * 64,
                               "args": [param("q")]}), task=task)
    assert attempt["failure_detail_code"] == "UNREGISTERED_NUISANCE"


@pytest.mark.parametrize("text_of", [
    lambda task: '{"task_sha256": "%s", "candidate_ir": {"version": 3, "node": {"op": "const", '
                 '"value": "1"}}, "candidate_ir": {}}' % task["task_sha256"],
    lambda task: '{"task_sha256": "%s", "candidate_ir": {"version": 3, "node": {"op": "nuisance", '
                 '"name": "pi1", "name": "pi0", "definition_sha256": "%s", "args": [{"op": "obs", '
                 '"name": "Z"}]}}}' % (task["task_sha256"], _sha_of(task, "pi1")),
    lambda task: '{"task_sha256": "%s", "candidate_ir": {"version": 3, "node": {"op": "const", '
                 '"value": NaN}}}' % task["task_sha256"],
    lambda task: '{"task_sha256": "%s", "candidate_ir": {"version": 3, "node": {"op": "pow", '
                 '"base": {"op": "obs", "name": "Y"}, "power": Infinity}}}' % task["task_sha256"],
    lambda task: json.dumps({"task_sha256": task["task_sha256"],
                             "candidate_ir": record(add(*([obs("Y")] * 20_000)))}),
    lambda task: ('{"task_sha256":"%s","candidate_ir":{"version":3,"node":' % task["task_sha256"]
                  + '{"op":"exp","arg":' * 5_000 + '{"op":"obs","name":"Y"}' + "}" * 5_000 + "}}"),
], ids=["duplicate_top_level_key", "duplicate_node_key", "nan", "infinity", "oversized", "deep_nesting"])
def test_provider_text_attacks_are_malformed_in_the_track(text_of, tmp_path):
    double = Double(lambda task: _returned(text_of(task)))
    answer = execute(_spec("ate_aipw"), mode=TRACK_MODE, provider=double, artifact_dir=tmp_path,
                     **_options("ate_aipw"))
    assert double.tasks and double.tasks[0]["schema"] == "autoeif_candidate_task_v2"
    assert answer.track["proposal_status"] == "MALFORMED"
    assert answer.track["failure_category"] == "MODEL_MALFORMED"
    assert answer.selected.candidate_sha == _base("ate_aipw").candidate_sha


def test_provider_binding_error_is_classified_in_the_track(tmp_path):
    double = Double(lambda task: _returned(json.dumps({
        "task_sha256": task["task_sha256"],
        "candidate_ir": record(ref(task, "pi1", obs("Z"), sha=_sha_of(task, "pi0")))})))
    answer = execute(_spec("ate_aipw"), mode=TRACK_MODE, provider=double, artifact_dir=tmp_path,
                     **_options("ate_aipw"))
    assert answer.track["proposal_status"] == "BINDING_ERROR"
    assert answer.track["failure_detail_code"] == "NUISANCE_DEFINITION_HASH_MISMATCH"


def test_a_registry_is_used_only_for_the_task_that_listed_it(tmp_path):
    ate, mar = candidate_task(_base("ate_aipw")), candidate_task(_base("mar_mean_aipw"))
    # The registry travels with the issued hash; it serialises as the plain hex.
    assert ate["task_sha256"].registry is not None and json.dumps(ate["task_sha256"]) == \
        json.dumps(str(ate["task_sha256"]))
    # MAR's registered pi under ATE's task hash: unknown to ATE's registry.
    _, attempt = _user("ate_aipw", tmp_path, record(ref(mar, "pi", obs("Z"))), task=ate)
    assert attempt["failure_detail_code"] == "UNREGISTERED_NUISANCE"
    # A plain hash string (not issued by candidate_task) with a v3 record: the
    # registry is unavailable, an internal fault, not a model error.
    plain = str(ate["task_sha256"])
    with pytest.raises(execution._ClassifiedRejection) as refused:
        execution._decode_candidate_proposal({"task_sha256": plain, "candidate_ir": ate["candidate_ir"]},
                                             plain)
    assert refused.value.label == {"failure_category": "VERIFIER_INCOMPLETE", "failure_stage": "task_freeze",
                                   "failure_detail_code": "TASK_REGISTRY_UNAVAILABLE"}


def test_definition_hash_is_bound_to_the_problem():
    """Not a semantic identity: the same head in another problem hashes apart."""
    ate = {r["name"]: r["definition_sha256"] for r in candidate_task(_base("ate_aipw"))["registered_functions"]}
    pom = {r["name"]: r["definition_sha256"]
           for r in candidate_task(_base("potential_outcome_mean"))["registered_functions"]}
    assert ate["pi1"] != pom["pi1"] and ate["m1"] != pom["m1"]
    data = json.loads((EXAMPLES / "fixed_reference_selected_mean_discrete.json").read_text())
    data["estimand"]["reference_law"]["weights"] = ["1/3", "1/3", "1/3"]
    other = candidate_task(run(ProblemSpec.from_dict(data), skip_formal=True, skip_continuous=True))
    first = candidate_task(_base("fixed_reference_selected_mean_discrete"))
    p0 = [{r["name"]: r["definition_sha256"] for r in t["registered_functions"]}["p_0"] for t in (first, other)]
    assert p0[0] != p0[1]


def test_concurrent_candidate_tasks_are_consistent():
    import threading

    names = ("ate_aipw", "mar_mean_aipw", "potential_outcome_mean", "fixed_reference_selected_mean_discrete")
    expected = {name: candidate_task(_base(name)) for name in names}
    errors, mismatches = [], []

    def work(name):
        for _ in range(6):
            try:
                task = candidate_task(_base(name))
            except Exception as exc:  # pragma: no cover - the failure being tested
                errors.append(f"{type(exc).__name__}: {exc}")
                continue
            if task != expected[name] or task["task_sha256"].registry is None:
                mismatches.append(name)
            # Decoding AutoEIF's own candidate binds in every thread.
            execution._decode_candidate_proposal(
                {"task_sha256": task["task_sha256"], "candidate_ir": task["candidate_ir"]}, task["task_sha256"])

    threads = [threading.Thread(target=work, args=(name,)) for name in names]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == [] and mismatches == []


# Literals that must be refused before any binding check, without raising
# ZeroDivisionError out of execute and without hanging.
_BAD_LITERALS = ("1/0", "-7/0", "1/00", "1e200000000", "1e1000", "1/-2", " 1", "nan", "inf", "0x10", "1_000",
                 "١")


@pytest.mark.parametrize("value,exact", [("0.5", Fraction(1, 2)), ("-2.25", Fraction(-9, 4)), (".5", Fraction(1, 2)),
                                         ("3.", Fraction(3)), ("+1", Fraction(1)), ("2/4", Fraction(1, 2)),
                                         ("-3/1", Fraction(-3)), ("007", Fraction(7)),
                                         ("1e3", Fraction(1000)), ("1.5E-2", Fraction(3, 200))])
def test_v1_literals_accepted_before_still_decode_identically(value, exact):
    """Plain decimals and non-canonical integers/fractions keep their v1 meaning."""
    node, receipt = raw_from_json_recomputing(json.dumps({"version": 1, "node": {"op": "const", "value": value}}))
    assert node == Const(exact) and receipt["recomputed"] == candidate_hash(Const(exact))
    indicator, _ = raw_from_json_recomputing(json.dumps(
        {"version": 1, "node": {"op": "indicator", "target": obs("Y"), "value": value}}))
    assert indicator.value == exact


def _literal_sites(task, value):
    sites = {"const": record(add(obs("Y"), const(value))),
             "indicator": record(mul({"op": "indicator", "target": obs("X"), "value": value}, obs("Y")))}
    if task.get("registered_functions"):
        sites["nuisance_arg"] = record(ref(task, "pi1", const(value)))
        sites["beside_nuisance"] = record(add(ref(task, "pi1", obs("Z")), const(value)))
    return sites


@pytest.mark.parametrize("value", _BAD_LITERALS)
def test_bad_rational_literals_are_malformed_on_the_user_path(value, tmp_path):
    variance = ProblemSpec.from_dict({"estimand": {"kind": "variance", "of": "Y"},
                                      "model": {"kind": "nonparametric", "observation": ["Y"]}})
    v1 = candidate_task(run(variance, skip_formal=True))
    for site, candidate in _literal_sites(v1, value).items():
        candidate = dict(candidate, version=1)
        answer = execute(variance, artifact_dir=tmp_path / f"v1-{site}", skip_formal=True,
                         candidate_proposal={"task_sha256": v1["task_sha256"], "candidate_ir": candidate})
        assert answer.attempts[1]["status"] == "REJECTED_PROPOSAL", (site, answer.attempts[1])
        assert answer.attempts[1]["failure_category"] == "MODEL_MALFORMED"
    task = candidate_task(_base("ate_aipw"))
    for site, candidate in _literal_sites(task, value).items():
        answer, attempt = _user("ate_aipw", tmp_path / f"v3-{site}", candidate, task=task)
        assert attempt["status"] == "REJECTED_PROPOSAL", (site, attempt)
        assert attempt["failure_category"] == "MODEL_MALFORMED"
        assert answer.selected.candidate_sha == _base("ate_aipw").candidate_sha


@pytest.mark.parametrize("value", ["1/0", "1e200000000"])
@pytest.mark.parametrize("site", ["const", "indicator", "nuisance_arg"])
def test_bad_rational_literals_are_malformed_on_the_track(value, site, tmp_path):
    double = Double(lambda task: _returned(json.dumps(
        {"task_sha256": task["task_sha256"], "candidate_ir": _literal_sites(task, value)[site]})))
    answer = execute(_spec("ate_aipw"), mode=TRACK_MODE, provider=double, artifact_dir=tmp_path,
                     **_options("ate_aipw"))
    assert answer.track["proposal_status"] == "MALFORMED"
    assert answer.track["failure_category"] == "MODEL_MALFORMED"
    assert answer.selected.candidate_sha == _base("ate_aipw").candidate_sha


@pytest.mark.parametrize("value", ["1/0", "1e200000000"])
def test_bad_rational_literals_are_malformed_on_the_provider_path(value, tmp_path, monkeypatch):
    """deterministic-first: the provider's candidate_ir reply goes through the same decoder."""
    real_run = execution.run

    def without_formal(spec, **kwargs):  # reach the fallback without running Lean
        return real_run(spec, **{**kwargs, "skip_formal": True})

    monkeypatch.setattr(execution, "run", without_formal)
    replies = []

    def respond(task):
        replies.append(task)
        site = "nuisance_arg" if task.get("registered_functions") else "const"
        return _returned(json.dumps({"task_sha256": task["task_sha256"],
                                     "candidate_ir": _literal_sites(task, value)[site]}))

    answer = execute(_spec("ate_aipw"), mode="deterministic-first", provider=Double(respond),
                     artifact_dir=tmp_path, skip_continuous=True)
    rows = [a for a in answer.attempts if a.get("status") == "MALFORMED_OR_REJECTED_PROPOSAL"]
    assert replies and rows and rows[0]["failure_category"] == "MODEL_MALFORMED"
    assert answer.selected.candidate_sha == _base("ate_aipw").candidate_sha


# ---------------------------------------------------------------------------
# The registry itself is closed and self-checking
# ---------------------------------------------------------------------------
def _rows():
    return candidate_task(_base("ate_aipw"))["registered_functions"]


@pytest.mark.parametrize("tamper", [
    lambda rows: [dict(rows[0], definition={**rows[0]["definition"], "target": "Z"})] + rows[1:],
    lambda rows: [dict(rows[0], definition_sha256="0" * 64)] + rows[1:],
    lambda rows: rows + [rows[0]],
    lambda rows: [dict(rows[0], definition={**rows[0]["definition"], "weight": 0.5})] + rows[1:],
    lambda rows: [dict(rows[0], name="pi 1")] + rows[1:],
    lambda rows: [dict(rows[0], arguments=[])] + rows[1:],
    lambda rows: [dict(rows[0], arguments=[[{"op": "obs", "name": "Z"}], [{"op": "obs", "name": "Z"}]])] + rows[1:],
    lambda rows: [dict(rows[0], arguments=[["Z"]])] + rows[1:],
    lambda rows: [dict(rows[0], extra=True)] + rows[1:],
    lambda rows: [],
], ids=["definition_changed", "hash_changed", "duplicate_row", "float_in_definition", "bad_name",
        "no_signature", "duplicate_signature", "string_argument", "extra_field", "empty"])
def test_tampered_registries_are_refused(tamper):
    with pytest.raises(ValueError):
        FunctionRegistry(tamper(_rows()))


def test_version_three_requires_a_registry_and_only_it():
    registry = FunctionRegistry(_rows())
    node = Nuisance("pi1", (Obs("Z"),))
    with pytest.raises(ValueError):
        raw_to_json(node, version=3)
    with pytest.raises(ValueError):
        raw_to_json(Const(Fraction(1)), registry=registry)
    text = raw_to_json(node, version=3, registry=registry)
    with pytest.raises(ValueError):
        raw_from_json_recomputing(text)
    assert raw_from_json_recomputing(text, registry=registry)[0] == node


def test_registered_buildable_count_over_the_examples():
    from autoeif import ir

    found = {}
    for path in sorted(EXAMPLES.glob("*.json")):
        name = path.stem
        base = _base(name) if name in REGISTERED else run(_spec(name), skip_formal=True,
                                                          skip_continuous=True)
        found[name] = candidate_task(base)["schema"]
    assert sorted(n for n, s in found.items() if s.endswith("v2")) == sorted(REGISTERED)
    assert len(found) == 19
    assert proposal_registry.kernel_function_registry(_base("ate_aipw")) is not None
    assert ir.registered_applications(Const(Fraction(1))) == {}


# ---------------------------------------------------------------------------
# Real Lean (opt-in pinned gate): AutoEIF's own candidates re-certify
# ---------------------------------------------------------------------------
@pytest.mark.formal_resource
@pytest.mark.parametrize("name", ["ate_aipw", "mar_mean_aipw", "potential_outcome_mean"])
def test_real_lean_kernel_candidate_round_trip_re_certifies(name, tmp_path):
    from autoeif.formal.config import DEFAULT_CONFIG

    if os.environ.get("AUTOEIF_REQUIRE_LEAN") != "1" or not DEFAULT_CONFIG.available():
        pytest.skip("real Lean run: set AUTOEIF_REQUIRE_LEAN=1 and provide the pinned Lean environment")
    spec = _spec(name)
    base = run(spec, artifact_dir=tmp_path / "base", skip_continuous=True)
    task = candidate_task(base)
    answer = execute(spec, artifact_dir=tmp_path / "check", skip_continuous=True, candidate_proposal={
        "task_sha256": task["task_sha256"], "candidate_ir": task["candidate_ir"]})
    checked = answer.attempts[1]["result"]
    assert checked["verdict"] == base.verdict
    assert checked["candidate"]["sha256"] == base.candidate_sha
    assert (checked["formal_verification"] or {}).get("certificate_sha256") \
        == (base.to_dict()["formal_verification"] or {}).get("certificate_sha256")
    assert checked["proof_route"] == base.to_dict()["proof_route"]


@pytest.mark.formal_resource
def test_real_lean_expanded_and_wrong_ate_candidates(tmp_path):
    from autoeif.formal.config import DEFAULT_CONFIG

    if os.environ.get("AUTOEIF_REQUIRE_LEAN") != "1" or not DEFAULT_CONFIG.available():
        pytest.skip("real Lean run: set AUTOEIF_REQUIRE_LEAN=1 and provide the pinned Lean environment")
    spec = _spec("ate_aipw")
    base = run(spec, artifact_dir=tmp_path / "base", skip_continuous=True)
    task = candidate_task(base)
    expanded = execute(spec, artifact_dir=tmp_path / "expanded", skip_continuous=True,
                       candidate_proposal={"task_sha256": task["task_sha256"],
                                           "candidate_ir": _ate_aipw(task)})
    checked = expanded.attempts[1]["result"]
    assert checked["candidate"]["sha256"] != base.candidate_sha
    # Accepted exactly when Lean certifies it; otherwise recorded as not certified.
    submission = expanded.user_submissions[0]
    assert checked["verdict"] in {"FORMALLY_VERIFIED", "NUMERICALLY_VERIFIED_ONLY"}
    assert expanded.to_dict()["requested_proposal_accepted"] is (
        checked["verdict"] == "FORMALLY_VERIFIED"
        and submission["certification_basis"] in ("COMPILED_DERIVATIVE", "ESTIMAND_TEMPLATE"))
    wrong = execute(spec, artifact_dir=tmp_path / "wrong", skip_continuous=True,
                    candidate_proposal={"task_sha256": task["task_sha256"],
                                        "candidate_ir": _ate_aipw(task, centred=False)})
    assert wrong.attempts[1]["result"]["verdict"] not in {"FORMALLY_VERIFIED", "NUMERICALLY_VERIFIED_ONLY"}
    assert wrong.to_dict()["requested_proposal_accepted"] is False
    assert wrong.selected.candidate_sha == base.candidate_sha
