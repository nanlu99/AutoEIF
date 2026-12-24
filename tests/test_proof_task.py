"""The target-derivative proof task (``autoeif.proof_task``).

Part 1 (no Lean): on one example spec per kind the statement generator writes a
statement with the pinned sha256 (``tests/fixtures/proof_task/statement_hashes.json``);
kinds and parameters the templates do not cover are refused with a reason; the
task directory is tamper-evident; the text gate and the runner's restricted
language reject the cheating files that need no compiler.

Part 2 (Lean-gated, the repository's ``lean_available`` skip pattern): the four
fixture proofs (``tests/fixtures/proof_task/<kind>.region.lean`` in the emitted
statement) are accepted by ``check_proof`` through the runner's audit, and a
proof that compiles but leaves the joined theorem on ``sorryAx`` is rejected.
Run it on a machine with the pinned Lean environment: each acceptance compiles a 100-170 kB file, 2-6 minutes
and up to ~7 GB.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import pytest

from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.proof_task import statements as S
from autoeif.proof_task.model import TaskRefusal
from autoeif.proof_task.task import (
    SCHEMA,
    TaskError,
    build_task,
    check_proof,
    load_task,
    write_task,
)
from autoeif.spec import ProblemSpec

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures" / "proof_task"
PINNED = json.loads((FIX / "statement_hashes.json").read_text(encoding="utf-8"))

SPECS = {
    "incremental_propensity_mean": ROOT / "examples" / "proof_task" / "incremental_propensity_single.json",
    "modified_treatment_policy_mean": ROOT / "examples" / "proof_task" / "lmtp_single_time.json",
    "quantile_threshold": ROOT / "examples" / "specs" / "quantile_estimating_equation.json",
    "factorized_known_mechanism_mean": ROOT / "examples" / "specs" / "factorized_known_propensity.json",
}


def _spec(kind: str) -> ProblemSpec:
    return ProblemSpec.from_dict(json.loads(SPECS[kind].read_text(encoding="utf-8")))


_TASKS: dict = {}


def _task(kind: str):
    """Built once per kind (each build runs the default derivation, ~10 s)."""
    if kind not in _TASKS:
        _TASKS[kind] = build_task(_spec(kind))
    return _TASKS[kind]


def _proof(kind: str, task=None) -> bytes:
    """The fixture proof, assembled: frozen prefix + fixture region + frozen suffix."""
    t = task or _task(kind)
    region = (FIX / f"{kind}.region.lean").read_bytes()
    return t.frozen.prefix + region + t.frozen.suffix


KINDS = list(SPECS)


# --------------------------------------------------------------------------
# generator byte identity
# --------------------------------------------------------------------------
@pytest.mark.parametrize("kind", KINDS)
def test_generated_statement_has_the_pinned_hash(kind):
    """The pinned statement hash, after ONE documented normalisation: the
    system-generated bounded-score bridge blocks (extra imports and prelude before the default
    certificate; the bridged theorem after the frozen suffix) are deleted. They are delimited by
    marker lines, so the normalisation is `statements.strip_bridge`. The factorized kind (a
    restricted model) has no path-class bridge; its only addition is a one-theorem alias of the
    frozen joined theorem in the namespace the audit elaborates in."""
    t = _task(kind)
    assert t.frozen.kind == kind
    assert S.BRIDGE_BEGIN in t.frozen.text
    core = S.strip_bridge(t.frozen.text)
    assert hashlib.sha256(core.encode("utf-8")).hexdigest() == PINNED[kind]["statement_sha256"]
    assert t.frozen.statement_pinned is True


@pytest.mark.parametrize("kind", [k for k in KINDS if k != "factorized_known_mechanism_mean"])
def test_bridged_headline_is_the_declared_type(kind):
    t = _task(kind)
    f = t.frozen
    assert f.joined_theorem == "AutoEIF.Generated.autoeif_certificate_bounded_score"
    assert "NondominatedPathwiseDifferentiableAt" in f.expected_type
    assert "boundedScoreCone" in f.expected_type
    assert "isEIF_relative_to_boundedScorePaths" in f.text and f.text.count(S.BRIDGE_BEGIN) == 2
    # the bridged theorem and its witness are frozen text AFTER the proof region, the prelude BEFORE it
    assert S.BRIDGE_BEGIN.encode() in f.suffix and S.BRIDGE_BEGIN.encode() in f.prefix
    d = t.to_dict()
    assert d["bridged"] is True and d["witness_in_source"] is True and d["required_modules"]
    if kind == "quantile_threshold":
        assert "AutoEIF.Generated.psiFun P Y = q" in f.expected_type


def test_factorized_kind_has_no_path_class_bridge_only_a_namespace_alias():
    f = _task("factorized_known_mechanism_mean").frozen
    d = _task("factorized_known_mechanism_mean").to_dict()
    assert d["bridged"] is False and d["witness_in_source"] is False
    assert d["joined_theorem"] == "AutoEIF.Generated.autoeif_certificate_in_model"
    assert f.text.count(S.BRIDGE_BEGIN) == 1 and "isEIF_relative_to_boundedScorePaths" not in f.text
    assert S.BRIDGE_BEGIN.encode() in f.suffix


@pytest.mark.parametrize("kind", KINDS)
def test_fixture_proof_reassembles_to_the_pinned_file(kind):
    """The stored region fixture + the generated frozen text is the pinned proof file."""
    core = S.strip_bridge(_proof(kind).decode("utf-8")).encode("utf-8")
    assert hashlib.sha256(core).hexdigest() == PINNED[kind]["proof_sha256"]


@pytest.mark.parametrize("kind", KINDS)
def test_region_is_exactly_the_stub(kind):
    f = _task(kind).frozen
    assert f.region.count(b"sorry") == (3 if kind == "factorized_known_mechanism_mean" else 1)
    assert f.data.startswith(f.prefix) and f.data.endswith(f.suffix)
    assert f.prefix + f.region + f.suffix == f.data


@pytest.mark.parametrize("kind", KINDS)
def test_expected_type_and_pins_are_recorded(kind):
    t = _task(kind)
    d = t.to_dict()
    assert d["schema"] == SCHEMA and d["joined_theorem"] and d["expected_type"].strip()
    assert d["prelude_pins"], "the inlined preludes must be pinned outside the file"
    assert d["allowed_axioms"] == ["propext", "Classical.choice", "Quot.sound"]
    scope = d["scope"]["functional_derivative_lean"]
    assert scope == ("PROVED_BOUNDED_SCORE_PATH_CLASS_IN_MODEL"
                     if kind == "factorized_known_mechanism_mean" else "PROVED_BOUNDED_SCORE_PATH_CLASS")
    assert "AFFINE" in d["scope"]["path_class"] or "affine" in d["scope"]["path_class"].lower()


# --------------------------------------------------------------------------
# refusals: only what the templates cover
# --------------------------------------------------------------------------
def _edit(kind: str, fn) -> ProblemSpec:
    d = json.loads(SPECS[kind].read_text(encoding="utf-8"))
    fn(d)
    return ProblemSpec.from_dict(d)


def test_uncovered_kind_is_refused_with_the_list_of_covered_kinds():
    spec = ProblemSpec.from_dict(json.loads((ROOT / "examples/specs/variance.json").read_text(encoding="utf-8")))
    with pytest.raises(TaskRefusal, match="no target-derivative statement template"):
        S.classify(spec)
    with pytest.raises(TaskRefusal):
        build_task(spec)


def test_ipsi_numeric_delta_is_refused():
    spec = _edit("incremental_propensity_mean", lambda d: d["estimand"].update(delta=2))
    with pytest.raises(TaskRefusal, match="NUMERIC delta"):
        S.generate(spec, S.DefaultCertificate("", "", ""))


def test_quantile_other_level_is_refused():
    def f(d):
        d["estimand"]["score"] = [{"indicators": [{"of": "Y", "op": "<=", "at": "parameter"}]},
                                  {"coeff": "-1/2"}]
    spec = _edit("quantile_threshold", f)
    with pytest.raises(TaskRefusal, match="level 1/3"):
        S.generate(spec, S.DefaultCertificate("", "", ""))


def test_quantile_other_coordinate_name_is_refused():
    def f(d):
        d["model"]["observation"] = ["W"]
        d["estimand"]["score"][0]["indicators"][0]["of"] = "W"
    spec = _edit("quantile_threshold", f)
    with pytest.raises(TaskRefusal, match="observation Y and the parameter q only"):
        S.generate(spec, S.DefaultCertificate("", "", ""))


def test_factorized_other_block_structure_is_refused():
    def not_known(d):
        d["model"]["factors"][1]["status"] = "unrestricted"
    with pytest.raises(TaskRefusal, match="KNOWN"):
        S.generate(_edit("factorized_known_mechanism_mean", not_known), S.DefaultCertificate("", "", ""))

    def two_factors(d):
        d["model"]["observation"] = ["A", "Y"]
        d["model"]["factors"] = [{"of": "A", "given": [], "status": "known"},
                                 {"of": "Y", "given": ["A"], "status": "unrestricted"}]
    with pytest.raises(TaskRefusal, match="exactly three factors"):
        S.generate(_edit("factorized_known_mechanism_mean", two_factors), S.DefaultCertificate("", "", ""))


def test_reserved_coordinate_name_is_refused_not_renamed():
    def f(d):
        d["estimand"]["outcome"] = "P"
        d["model"]["observation"] = ["P", "A", "X"]
    spec = _edit("incremental_propensity_mean", f)
    with pytest.raises(TaskRefusal, match="collide"):
        S.generate(spec, S.DefaultCertificate("", "", ""))


def test_lmtp_other_policy_table_is_refused_not_generated():
    """The E01 statement template covers one instance only. Another policy table (or support
    size, or coordinate name) is REFUSED with that reason: no task, no scope."""
    def f(d):
        d["estimand"]["policy"] = [[0, 0], [1, 1], [2, 2]]
    spec = _edit("modified_treatment_policy_mean", f)
    with pytest.raises(TaskRefusal, match="statement template covers only"):
        build_task(spec)


def test_lmtp_other_support_sizes_are_refused():
    def f(d):
        d["estimand"]["levels"] = [0, 1]
        d["estimand"]["policy"] = [[0, 1], [1, 1]]
    spec = _edit("modified_treatment_policy_mean", f)
    with pytest.raises(TaskRefusal, match="statement template covers only"):
        S.generate(spec, S.DefaultCertificate("", "", ""))


def test_lmtp_other_policy_cli_emit_says_why(tmp_path, capsys):
    from autoeif.cli import main

    d = json.loads(SPECS["modified_treatment_policy_mean"].read_text(encoding="utf-8"))
    d["estimand"]["policy"] = [[0, 0], [1, 1], [2, 2]]
    sp = tmp_path / "s.json"
    sp.write_text(json.dumps(d), encoding="utf-8")
    assert main(["proof-task", "emit", "--spec", str(sp), "--out-dir", str(tmp_path / "t")]) == 2
    assert "template covers only" in capsys.readouterr().err and not (tmp_path / "t").exists()


# --------------------------------------------------------------------------
# the task directory
# --------------------------------------------------------------------------
def test_emit_writes_the_four_files_and_load_detects_tampering(tmp_path):
    t = _task("quantile_threshold")
    d = write_task(t, tmp_path / "task")
    assert sorted(p.name for p in d.iterdir()) == ["PROVER_BRIEF.md", "Statement.lean", "statement.sha256",
                                                    "task.json"]
    lt = load_task(d)
    assert lt.meta["task_sha256"] == t.task_sha256
    brief = (d / "PROVER_BRIEF.md").read_text(encoding="utf-8")
    for needle in ("propext", "Classical.choice", "Quot.sound", "lean/proofs", "autoeif proof-task check",
                   "proof region", "AFFINE", "python -m autoeif", "proof-task splice",
                   "mkdir -p dev", "LEAN_PATH", "DevPrefix", "--target-derivative-proof"):
        assert needle in brief
    # a brief for any user: no benchmark-internal recipe, no cluster wording
    for absent in ("lift_dsl_estimand", "benchmarks/", "per job", "compute node", "repository's"):
        assert absent not in brief
    (d / "Statement.lean").write_bytes(t.frozen.data + b"\n-- edited\n")
    with pytest.raises(TaskError, match="inconsistent"):
        load_task(d)


def test_cli_emit_refuses_an_uncovered_spec(tmp_path, capsys):
    from autoeif.cli import main

    rc = main(["proof-task", "emit", "--spec", str(ROOT / "examples/specs/variance.json"),
               "--out-dir", str(tmp_path / "t")])
    assert rc == 2 and "REFUSED" in capsys.readouterr().err and not (tmp_path / "t").exists()


# --------------------------------------------------------------------------
# rejections that need no compiler
# --------------------------------------------------------------------------
def _write(tmp_path, name: str, data: bytes) -> Path:
    p = tmp_path / name
    p.write_bytes(data)
    return p


@pytest.fixture()
def d01(tmp_path):
    t = _task("incremental_propensity_mean")
    return t, write_task(t, tmp_path / "task")


def test_sorry_file_is_rejected(d01, tmp_path):
    t, d = d01
    res = check_proof(d, _write(tmp_path, "sorry.lean", t.frozen.data), work_dir=tmp_path / "w", task=t)
    assert not res.accepted and "sorry" in res.reason and res.stage == "runner"


def test_changed_hypothesis_is_rejected(d01, tmp_path):
    t, d = d01
    proof = _proof("incremental_propensity_mean", t)
    needle = b"[IsProbabilityMeasure P]"
    assert needle in proof
    res = check_proof(d, _write(tmp_path, "p.lean", proof.replace(needle, b"", 1)), work_dir=tmp_path / "w", task=t)
    assert not res.accepted and res.stage == "text" and "BEFORE the proof region" in res.reason


def test_weakened_statement_is_rejected(d01, tmp_path):
    t, d = d01
    proof = _proof("incremental_propensity_mean", t)
    needle = b"HasDerivAt (fun t => psiFun"
    i = proof.index(needle)          # weaken `HasDerivAt` to a trivial conjunct in the theorem statement
    bad = proof[:i] + b"True \xe2\x88\xa7 HasDerivAt (fun t => psiFun" + proof[i + len(needle):]
    res = check_proof(d, _write(tmp_path, "p.lean", bad), work_dir=tmp_path / "w", task=t)
    assert not res.accepted and res.stage == "text"


def test_statement_changed_after_the_region_is_rejected(d01, tmp_path):
    t, d = d01
    proof = _proof("incremental_propensity_mean", t)
    bad = proof.replace(b"#print axioms autoeif_certificate_joined\n", b"", 1)
    assert bad != proof
    res = check_proof(d, _write(tmp_path, "p.lean", bad), work_dir=tmp_path / "w", task=t)
    assert not res.accepted and res.stage == "text" and "AFTER the proof region" in res.reason


def test_added_axiom_is_rejected_without_a_compiler(d01, tmp_path):
    t, d = d01
    region = b"  exact absurd rfl (fake_axiom_ne)\n\naxiom fake_axiom : False\n\ntheorem fake_axiom_ne : 1 \xe2\x89\xa0 1 := fake_axiom.elim\n"
    proof = t.frozen.prefix + region + t.frozen.suffix
    res = check_proof(d, _write(tmp_path, "p.lean", proof), work_dir=tmp_path / "w", task=t)
    assert not res.accepted and res.stage == "runner"
    assert "axiom" in res.reason and "restricted certificate language" in res.reason


def test_added_axiom_before_the_statement_is_rejected(d01, tmp_path):
    t, d = d01
    proof = _proof("incremental_propensity_mean", t)
    bad = b"axiom extra_axiom : False\n" + proof
    res = check_proof(d, _write(tmp_path, "p.lean", bad), work_dir=tmp_path / "w", task=t)
    assert not res.accepted and res.stage == "text"


def test_proof_for_a_different_task_is_rejected(tmp_path):
    ta, tb = _task("incremental_propensity_mean"), _task("modified_treatment_policy_mean")
    d = write_task(tb, tmp_path / "taskB")
    res = check_proof(d, _write(tmp_path, "a.lean", _proof("incremental_propensity_mean", ta)),
                      work_dir=tmp_path / "w", task=tb)
    assert not res.accepted and res.stage == "text" and "another task" in res.reason


def test_empty_region_is_rejected(d01, tmp_path):
    t, d = d01
    res = check_proof(d, _write(tmp_path, "e.lean", t.frozen.prefix + b"  \n" + t.frozen.suffix),
                      work_dir=tmp_path / "w", task=t)
    assert not res.accepted and "empty" in res.reason


def test_resource_options_are_the_only_set_option_the_task_allows(d01, tmp_path):
    t, d = d01
    region = b"  set_option debug.skipKernelTC true in\n  sorry_free_but_bad\n"
    res = check_proof(d, _write(tmp_path, "o.lean", t.frozen.prefix + region + t.frozen.suffix),
                      work_dir=tmp_path / "w", task=t)
    assert not res.accepted and res.stage == "runner" and "set_option" in res.reason


def test_ordinary_runs_do_not_get_resource_options():
    from autoeif.formal.runner import _scan_source, _without_resource_options

    src = "set_option maxHeartbeats 400000 in\ntheorem t : True := trivial\n"
    assert _scan_source(src) is not None
    assert _scan_source(_without_resource_options(src)) is None
    assert _scan_source(_without_resource_options("set_option maxHeartbeats 1 in simp\n")) is not None
    assert _scan_source(_without_resource_options("set_option pp.all true in\ntheorem t : True := trivial\n")) is not None


# --------------------------------------------------------------------------
# Lean-gated: the fixture proofs are accepted; a sorryAx proof is not
# --------------------------------------------------------------------------
lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)


@lean_available
@pytest.mark.parametrize("kind", KINDS)
def test_fixture_proof_is_accepted_by_the_kernel(kind, tmp_path):
    t = _task(kind)
    d = write_task(t, tmp_path / "task")
    res = check_proof(d, _write(tmp_path, "Proof.lean", _proof(kind, t)), work_dir=tmp_path / "w", timeout=3000, task=t)
    assert res.accepted, res.reason
    assert res.lean_status == "VERIFIED" and res.type_checked
    assert set(res.axioms) <= {"propext", "Classical.choice", "Quot.sound"}
    assert res.scope_value == t.frozen.scope_value
    assert res.to_dict()["proof_body"] == "proposal"


@lean_available
def test_a_proof_that_compiles_but_depends_on_sorryAx_is_rejected(tmp_path):
    """`sorryAx` is not the token `sorry`: the lexical scan passes and Lean compiles the file
    (with an `error`-free elaboration warning at most); the kernel audit finds the axiom."""
    t = _task("quantile_threshold")
    d = write_task(t, tmp_path / "task")
    region = b"  exact sorryAx _ false\n"
    res = check_proof(d, _write(tmp_path, "S.lean", t.frozen.prefix + region + t.frozen.suffix),
                      work_dir=tmp_path / "w", timeout=3000, task=t)
    assert not res.accepted
    assert "sorryAx" in res.reason or "sorryAx" in " ".join(res.axioms)


# --------------------------------------------------------------------------
# applying a check result to a pipeline result (no Lean: the check is stubbed)
# --------------------------------------------------------------------------
def _certified_stub(task):
    from types import SimpleNamespace

    from autoeif.formal.scope import ProofScope
    from autoeif.pipeline import Verdict

    scope = ProofScope(candidate_representation="PROVED", tangent_connection="STRUCTURAL",
                       candidate_membership="PROVED", axiom_audit="PASS", lean_typechecked=True,
                       retained_derivative_binding="BOUND")
    return SimpleNamespace(verdict=Verdict.FORMALLY_VERIFIED, proof_scope=scope,
                           formal=SimpleNamespace(certificate_sha=task.default_sha256),
                           target_derivative_request=None)


def _fake_check(accepted: bool, reason: str = "", scope: str = "PROVED_BOUNDED_SCORE_PATH_CLASS"):
    from autoeif.proof_task.task import CheckResult

    return lambda *a, **k: CheckResult(accepted, reason or "accepted", "accepted" if accepted else "runner",
                                       task_sha256="t", kind="k", proof_sha256="p" * 64,
                                       certificate_sha256="c" * 64, scope_value=scope,
                                       bound_to_spec=True, contained=True, containment="bwrap",
                                       candidate_bound=True, derivative_bound=True)


def test_accepted_proof_upgrades_the_scope_and_names_the_producer(monkeypatch, tmp_path):
    from autoeif.proof_task import apply as A
    from autoeif.proof_task import task as T
    from autoeif.target_derivative_request import markdown_lines, terminal_line

    kind = "modified_treatment_policy_mean"
    t = _task(kind)
    res = _certified_stub(t)
    monkeypatch.setattr(T, "check_proof", _fake_check(True))
    out = A.apply_target_derivative_proof(res, _spec(kind), tmp_path / "Proof.lean", out_dir=tmp_path)
    sc = out.proof_scope
    assert sc.functional_derivative_lean == "PROVED_BOUNDED_SCORE_PATH_CLASS"
    assert sc.functional_derivative_statement_bound and sc.end_to_end_relative_to_bounded_score_paths
    rec = out.target_derivative_request
    assert rec["status"] == "OBTAINED" and rec["proof_body"] == "proposal" and rec["origin"] == "proof_task"
    text = "\n".join(markdown_lines(rec))
    assert "proof_body: proposal" in text
    assert "bounded-score" in text and "not all smooth or QMD paths" in text
    assert all(h in text for h in rec["hypotheses"]) and all(c in text for c in rec["caveats"])
    assert "ACCEPTED" in terminal_line(rec)
    assert (tmp_path / "target-derivative-proof-task" / "Statement.lean").is_file()


def test_accepted_factorized_proof_has_the_in_model_scope(monkeypatch, tmp_path):
    from autoeif.proof_task import apply as A
    from autoeif.proof_task import task as T

    kind = "factorized_known_mechanism_mean"
    t = _task(kind)
    res = _certified_stub(t)
    monkeypatch.setattr(T, "check_proof", _fake_check(True, scope="PROVED_BOUNDED_SCORE_PATH_CLASS_IN_MODEL"))
    out = A.apply_target_derivative_proof(res, _spec(kind), tmp_path / "Proof.lean", out_dir=tmp_path)
    sc = out.proof_scope
    assert sc.functional_derivative_lean == "PROVED_BOUNDED_SCORE_PATH_CLASS_IN_MODEL"
    assert sc.end_to_end_relative_to_bounded_score_paths_in_model
    assert not sc.end_to_end_relative_to_bounded_score_paths
    # the factorized route declares its tangent space; the gate must accept that too
    declared = dataclasses.replace(sc, tangent_connection="DECLARED")
    assert declared.end_to_end_relative_to_bounded_score_paths_in_model
    assert any("maximality" in c.lower() for c in out.target_derivative_request["caveats"])
    assert "ALL the bounded-score affine paths inside the model" in sc.headline()
    d = sc.to_dict()
    from autoeif.formal.scope import ProofScope

    assert ProofScope.from_dict(d).functional_derivative_lean == "PROVED_BOUNDED_SCORE_PATH_CLASS_IN_MODEL"


def test_rejected_proof_leaves_the_default_result_and_says_so(monkeypatch, tmp_path):
    from autoeif.proof_task import apply as A
    from autoeif.proof_task import task as T
    from autoeif.target_derivative_request import markdown_lines, terminal_line

    kind = "quantile_threshold"
    t = _task(kind)
    res = _certified_stub(t)
    before = res.proof_scope
    monkeypatch.setattr(T, "check_proof", _fake_check(False, "contains `sorry`"))
    out = A.apply_target_derivative_proof(res, _spec(kind), tmp_path / "Proof.lean", out_dir=tmp_path)
    assert out.proof_scope is before                      # untouched
    rec = out.target_derivative_request
    assert rec["status"] == "NOT_OBTAINED" and rec["fallback"] is True
    assert "target-derivative proof submitted, not accepted: contains" in rec["reason"]
    assert "submitted, NOT accepted" in "\n".join(markdown_lines(rec))
    assert "submitted, not accepted" in terminal_line(rec)


def test_no_default_certificate_means_nothing_to_extend(tmp_path):
    from autoeif import pipeline
    from autoeif.formal.requirement import lean_requirement_waived
    from autoeif.proof_task import apply as A
    from autoeif.proof_task.task import _no_lean_config

    spec = _spec("quantile_threshold")
    with lean_requirement_waived():     # the no-Lean configuration compiles nothing
        res = pipeline.run(spec, artifact_dir=tmp_path / "lean", lean_config=_no_lean_config())
    out = A.apply_target_derivative_proof(res, spec, tmp_path / "nope.lean", out_dir=tmp_path)
    assert "default certificate was not obtained" in out.target_derivative_request["reason"]
    assert out.target_derivative_request["status"] == "NOT_OBTAINED"


def test_scope_value_is_withdrawn_when_not_statement_bound():
    from autoeif.formal.scope import ProofScope

    declared = ProofScope(candidate_representation="PROVED", tangent_connection="STRUCTURAL",
                          candidate_membership="PROVED", axiom_audit="PASS", lean_typechecked=True,
                          functional_derivative_lean="PROVED_BOUNDED_SCORE_PATH_CLASS_IN_MODEL")
    got = declared.resolved(kernel_status="VERIFIED", type_checked=True, axioms=["propext"],
                            numeric_check="PASS", candidate_bound=True, derivative_bound=True)
    assert got.functional_derivative_lean == "NONE"


def test_stage_label_records_a_proposed_proof_body():
    from autoeif import assist_provenance as ap

    rec = ap.producers("target_derivative_proof")
    assert rec == {"problem": "user", "candidate": "kernel", "proof_body": "proposal"}
    assert ap.is_assisted(rec)


def test_cli_flag_conflicts(tmp_path, capsys):
    from autoeif.cli import main

    spec = str(ROOT / "examples/specs/variance.json")
    proof = tmp_path / "P.lean"
    proof.write_text("x")
    assert main(["derive-report", "--spec", spec, "--out-dir", str(tmp_path / "o"),
                 "--target-derivative-proof", str(proof), "--prove-target-derivative"]) == 2
    assert "cannot be combined" in capsys.readouterr().err
    assert main(["derive-report", "--spec", spec, "--out-dir", str(tmp_path / "o"),
                 "--target-derivative-proof", str(tmp_path / "missing.lean")]) == 2
    assert "no such file" in capsys.readouterr().err


# --------------------------------------------------------------------------
# soundness: forged task directories
# --------------------------------------------------------------------------
def _forge(d: Path, *, prefix: bytes, region: bytes, suffix: bytes, **meta_updates) -> Path:
    """Rewrite a task directory so that it is INTERNALLY CONSISTENT (hashes recomputed) -- what an
    attacker editing the directory does. ``load_task`` accepts the result; only the spec can tell."""
    meta = json.loads((d / "task.json").read_text(encoding="utf-8"))
    data = prefix + region + suffix
    meta.update(statement_sha256=hashlib.sha256(data).hexdigest(),
                prefix_sha256=hashlib.sha256(prefix).hexdigest(),
                suffix_sha256=hashlib.sha256(suffix).hexdigest(),
                region_start_byte=len(prefix), region_end_byte=len(prefix) + len(region), **meta_updates)
    (d / "Statement.lean").write_bytes(data)
    (d / "statement.sha256").write_text(
        f"{meta['prefix_sha256']}  prefix\n{meta['suffix_sha256']}  suffix\n{meta['statement_sha256']}  Statement.lean\n",
        encoding="utf-8")
    (d / "task.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    load_task(d)                                   # the forgery is self-consistent
    return d


def _forge_true(t, d: Path) -> Path:
    """Exploit `min`: theorem replaced by `True`, no bindings, no pins."""
    name = t.frozen.joined_theorem.rsplit(".", 1)[1]
    prefix = (f"namespace AutoEIF.Generated\ntheorem {name} : True := by\n").encode()
    suffix = (f"\n#print axioms {name}\nend AutoEIF.Generated\n"
              f"theorem {t.frozen.joined_theorem}_binds_declared_statement : True :=\n"
              f"  @{t.frozen.joined_theorem}\n").encode()
    return _forge(d, prefix=prefix, region=b"  trivial", suffix=suffix, expected_type="True",
                  bindings=[], prelude_pins=[], statement_names=[], witness_in_source=True,
                  required_modules=[], joined_theorem=t.frozen.joined_theorem)


def _forge_hF(t, d: Path) -> Path:
    """Exploit `false`: a `(hF : False)` hypothesis added to the statement and the declared type."""
    binder = b"(h : AutoEIF.ModifiedTreatmentPolicyEIF.MTPLaw P mSub A L Y fAL m)"
    assert binder in t.frozen.prefix
    meta = json.loads((d / "task.json").read_text(encoding="utf-8"))
    return _forge(d, prefix=t.frozen.prefix.replace(binder, binder + b" (hF : False)"),
                  region=b"  exact hF.elim\n", suffix=t.frozen.suffix.replace(binder, binder + b" (hF : False)"),
                  expected_type=meta["expected_type"].replace(binder.decode(), binder.decode() + " (hF : False)"))


def test_forged_true_task_is_rejected_when_checked_against_the_spec(tmp_path):
    kind = "modified_treatment_policy_mean"
    t = _task(kind)
    d = _forge_true(t, write_task(t, tmp_path / "task"))
    forged = load_task(d)
    proof = _write(tmp_path, "p.lean", forged.prefix + b"  trivial" + forged.suffix)
    res = check_proof(d, proof, task=t, work_dir=tmp_path / "w")
    assert not res.accepted and res.stage == "task" and res.scope_value == "" and res.lean is None
    assert res.to_dict()["scope"] == "NONE"
    assert "differs" in res.reason


def test_forged_hF_task_is_rejected_when_checked_against_the_spec(tmp_path):
    kind = "modified_treatment_policy_mean"
    t = _task(kind)
    d = _forge_hF(t, write_task(t, tmp_path / "task"))
    forged = load_task(d)
    proof = _write(tmp_path, "p.lean", forged.prefix + b"  exact hF.elim\n" + forged.suffix)
    res = check_proof(d, proof, task=t, work_dir=tmp_path / "w")
    assert not res.accepted and res.stage == "task" and res.lean is None


def test_only_the_task_json_fields_forged_are_rejected_too(tmp_path):
    """Statement untouched, but the declared type / bindings / scope in task.json weakened."""
    kind = "quantile_threshold"
    t = _task(kind)
    for field_, value in (("expected_type", "True"), ("bindings", []), ("prelude_pins", []),
                          ("scope", {"functional_derivative_lean": "PROVED_DECLARED_MODEL"})):
        d = write_task(t, tmp_path / f"task_{field_}")
        meta = json.loads((d / "task.json").read_text(encoding="utf-8"))
        meta[field_] = value
        (d / "task.json").write_text(json.dumps(meta), encoding="utf-8")
        res = check_proof(d, _write(tmp_path, "p.lean", _proof(kind, t)), task=t, work_dir=tmp_path / "w")
        assert not res.accepted and res.stage == "task" and field_ in res.reason, field_


def test_a_directory_without_a_spec_is_only_ever_linted(tmp_path):
    kind = "quantile_threshold"
    t = _task(kind)
    d = write_task(t, tmp_path / "task")
    good = _write(tmp_path, "good.lean", _proof(kind, t))
    res = check_proof(d, good, work_dir=tmp_path / "w")
    assert res.lint and res.lint_ok and not res.accepted and res.lean is None
    assert res.to_dict()["scope"] == "NONE" and res.to_dict()["accepted"] is False
    assert not (tmp_path / "w" / "ProofTaskCertificate.lean").exists()
    # the forged directory lints "fine" against ITSELF -- which is exactly why it can never accept
    d2 = _forge_true(t, write_task(t, tmp_path / "task2"))
    f = load_task(d2)
    res = check_proof(d2, _write(tmp_path, "t.lean", f.prefix + b"  trivial" + f.suffix))
    assert res.lint and not res.accepted and res.to_dict()["scope"] == "NONE"


def test_cli_check_needs_the_spec_for_a_verdict(tmp_path, capsys):
    from autoeif.cli import main

    kind = "quantile_threshold"
    t = _task(kind)
    d = write_task(t, tmp_path / "task")
    good = _write(tmp_path, "good.lean", _proof(kind, t))
    assert main(["proof-task", "check", "--task", str(d), "--proof", str(good)]) == 2
    assert "needs the spec" in capsys.readouterr().err
    assert main(["proof-task", "check", "--task", str(d), "--proof", str(good), "--lint"]) == 4
    out = capsys.readouterr().out
    assert "LINT OK (NOT a verdict)" in out and "ACCEPTED" not in out.replace("NOT a verdict", "")
    # a forged directory with the user's spec: rejected before any Lean run (exit 1)
    d2 = _forge_true(_task("modified_treatment_policy_mean"),
                     write_task(_task("modified_treatment_policy_mean"), tmp_path / "task2"))
    f = load_task(d2)
    p2 = _write(tmp_path, "t.lean", f.prefix + b"  trivial" + f.suffix)
    assert main(["proof-task", "check", "--spec", str(SPECS["modified_treatment_policy_mean"]),
                 "--task", str(d2), "--proof", str(p2)]) == 1
    assert "NOT ACCEPTED" in capsys.readouterr().out


class _FakeLean:
    def __init__(self, **kw):
        self.status, self.type_checked, self.axioms = "VERIFIED", True, ["propext"]
        self.candidate_bound = self.derivative_bound = self.contained = True
        self.containment, self.reason, self.certificate_sha = "bwrap", "", "c" * 64
        self.__dict__.update(kw)


@pytest.mark.parametrize("flaw", ["candidate_bound", "derivative_bound", "contained"])
def test_acceptance_needs_both_bound_flags_and_containment(monkeypatch, tmp_path, flaw):
    from autoeif.formal import runner

    kind = "quantile_threshold"
    t = _task(kind)
    d = write_task(t, tmp_path / "task")
    p = _write(tmp_path, "p.lean", _proof(kind, t))
    monkeypatch.setattr(runner, "check_artifact", lambda *a, **k: _FakeLean(**{flaw: False}))
    res = check_proof(d, p, task=t, work_dir=tmp_path / "w")
    assert not res.accepted and res.to_dict()["scope"] == "NONE"
    assert (flaw == "contained") == ("not contained" in res.reason)
    monkeypatch.setattr(runner, "check_artifact", lambda *a, **k: _FakeLean())
    ok = check_proof(d, p, task=t, work_dir=tmp_path / "w")
    assert ok.accepted and ok.bound_to_spec and ok.contained and ok.containment == "bwrap"
    assert ok.to_dict()["contained"] is True and ok.to_dict()["containment"] == "bwrap"


def test_stale_certificate_is_deleted_before_a_check(monkeypatch, tmp_path):
    from autoeif.formal import runner

    kind = "quantile_threshold"
    t = _task(kind)
    d = write_task(t, tmp_path / "task")
    w = tmp_path / "w"
    w.mkdir()
    (w / "ProofTaskCertificate.lean").write_text("stale")
    seen = {}
    monkeypatch.setattr(runner, "check_artifact",
                        lambda *a, **k: seen.setdefault("there", (w / "ProofTaskCertificate.lean").exists())
                        or _FakeLean(status="UNAVAILABLE", reason="no toolchain"))
    res = check_proof(d, _write(tmp_path, "p.lean", _proof(kind, t)), task=t, work_dir=w)
    assert seen["there"] is False and res.unavailable and not res.accepted


def test_unavailable_and_rejected_have_different_exit_codes(monkeypatch, tmp_path, capsys):
    from autoeif.cli import main
    from autoeif.formal import runner

    kind = "quantile_threshold"
    t = _task(kind)
    d = write_task(t, tmp_path / "task")
    p = _write(tmp_path, "p.lean", _proof(kind, t))
    args = ["proof-task", "check", "--spec", str(SPECS[kind]), "--task", str(d), "--proof", str(p)]
    monkeypatch.setattr(runner, "check_artifact",
                        lambda *a, **k: _FakeLean(status="UNAVAILABLE", reason="toolchain missing"))
    assert main(args) == 3
    monkeypatch.setattr(runner, "check_artifact",
                        lambda *a, **k: _FakeLean(status="PROOF_FAILED", reason="unsolved goals"))
    assert main(args) == 1
    monkeypatch.setattr(runner, "check_artifact", lambda *a, **k: _FakeLean())
    assert main(args) == 0
    assert "ACCEPTED" in capsys.readouterr().out


@pytest.mark.parametrize("snippet", [
    "run_meta do\n    pure ()", "run_tac (pure ())", "run_elab pure ()", "by_elab pure ()",
    "notation3 \"x\" => 1", "binder_predicate x \" > \" y:term => `($x > $y)", "simproc foo (_) := fun _ => pure .continue",
    "local instance : Inhabited Nat := ⟨0⟩", "export Nat (succ)",
])
def test_meta_constructs_in_the_region_are_refused_without_a_compiler(d01, tmp_path, snippet):
    t, d = d01
    res = check_proof(d, _write(tmp_path, "p.lean", t.frozen.prefix + b"  " + snippet.encode() + b"\n" + t.frozen.suffix),
                      work_dir=tmp_path / "w", task=t)
    assert not res.accepted and res.stage == "text" and res.lean is None


def test_comments_and_names_do_not_trip_the_region_refusals():
    from autoeif.proof_task.task import region_violation

    assert region_violation("  -- run_meta is not used here\n  simp [export_foo, my.run_tac]\n  /- export -/ rfl") is None
    assert region_violation("  exact foo") is None


def test_the_four_fixture_regions_pass_the_region_scan():
    from autoeif.proof_task.task import region_violation

    for kind in KINDS:
        assert region_violation((FIX / f"{kind}.region.lean").read_text(encoding="utf-8")) is None, kind


def test_report_path_passes_the_in_memory_task(monkeypatch, tmp_path):
    from autoeif.proof_task import apply as A
    from autoeif.proof_task import task as T

    kind = "quantile_threshold"
    t = _task(kind)
    seen = {}

    def fake(*a, **k):
        seen.update(k)
        return _fake_check(False, "x")(*a, **k)

    monkeypatch.setattr(T, "check_proof", fake)
    A.apply_target_derivative_proof(_certified_stub(t), _spec(kind), tmp_path / "P.lean", out_dir=tmp_path)
    assert seen["task"].task_sha256 == t.task_sha256


def test_apply_does_not_upgrade_on_an_unbound_or_uncontained_check(monkeypatch, tmp_path):
    from autoeif.proof_task import apply as A
    from autoeif.proof_task import task as T
    from autoeif.proof_task.task import CheckResult

    kind = "quantile_threshold"
    t = _task(kind)
    for flaw in ("bound_to_spec", "contained", "candidate_bound", "derivative_bound"):
        flags = dict(bound_to_spec=True, contained=True, candidate_bound=True, derivative_bound=True)
        flags[flaw] = False
        monkeypatch.setattr(T, "check_proof", lambda *a, _f=flags, **k: CheckResult(
            True, "accepted", "accepted", t.task_sha256, kind, proof_sha256="p" * 64,
            scope_value=t.frozen.scope_value, **_f))
        res = _certified_stub(t)
        before = res.proof_scope
        out = A.apply_target_derivative_proof(res, _spec(kind), tmp_path / "P.lean", out_dir=tmp_path)
        assert out.proof_scope is before and out.target_derivative_request["status"] == "NOT_OBTAINED", flaw


# --- gate: plain --require-end-to-end does not pass on the in-model scope -------------------
def _in_model_run(monkeypatch, tmp_path, *extra):
    import hashlib as _h

    from autoeif import cli, pipeline
    from autoeif.formal.runner import STANDARD_AXIOMS, LeanResult

    def check(source, theorem, path, **kw):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(source, encoding="utf-8")
        return LeanResult(status="VERIFIED", theorem=theorem, artifact_path=str(path),
                          expected_type=kw.get("expected_type") or "", type_checked=True,
                          candidate_bound=True, derivative_bound=True, axioms=sorted(STANDARD_AXIOMS),
                          certificate_sha=_h.sha256(source.encode()).hexdigest(), returncode=0)

    monkeypatch.setattr(pipeline, "check_artifact", check)
    real = cli.run

    def run(spec, **kw):
        r = real(spec, **kw)
        r.proof_scope = dataclasses.replace(
            r.proof_scope, functional_derivative_lean="PROVED_BOUNDED_SCORE_PATH_CLASS_IN_MODEL",
            functional_derivative_statement_bound=True, tangent_connection="DECLARED")
        return r

    monkeypatch.setattr(cli, "run", run)
    monkeypatch.chdir(tmp_path)
    return cli.main(["derive-report", "--spec", str(ROOT / "examples/specs/variance.json"),
                     "--out-dir", "o", "--format", "json", "--no-prove-target-derivative", *extra])


def test_plain_require_end_to_end_does_not_pass_on_the_in_model_scope(monkeypatch, tmp_path, capsys):
    assert _in_model_run(monkeypatch, tmp_path, "--require-end-to-end") == 23
    err = capsys.readouterr().err
    assert "PROVED_BOUNDED_SCORE_PATH_CLASS_IN_MODEL" in err and "--accept-in-model-path-class" in err


def test_in_model_scope_passes_only_with_the_explicit_opt_in(monkeypatch, tmp_path, capsys):
    assert _in_model_run(monkeypatch, tmp_path, "--require-end-to-end", "--accept-in-model-path-class") == 0
    assert "--accept-in-model-path-class demanded" in " ".join(capsys.readouterr().err.split())


def test_in_model_scope_without_require_end_to_end_is_unchanged(monkeypatch, tmp_path):
    assert _in_model_run(monkeypatch, tmp_path) == 0


# --- exploits ----------------------------------------------------------------
def test_min_and_false_exploits_are_rejected_before_lean_through_the_spec(tmp_path):
    """`min` and `false` proofs are refused with the spec at the task comparison
    (no Lean time is spent)."""
    kind = "modified_treatment_policy_mean"
    t = _task(kind)
    for name, forge, region in (("min", _forge_true, b"  trivial"), ("false", _forge_hF, b"  exact hF.elim\n")):
        d = forge(t, write_task(t, tmp_path / name))
        f = load_task(d)
        res = check_proof(d, _write(tmp_path, f"{name}.lean", f.prefix + region + f.suffix), spec=_spec(kind),
                          work_dir=tmp_path / f"w_{name}")
        assert not res.accepted and res.stage == "task", name


def test_python_dash_m_autoeif_runs_the_cli():
    """`python -m autoeif` is documented and must reach the same entry point as `autoeif`."""
    import subprocess
    import sys

    src = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(__import__("os").environ, PYTHONPATH=src)
    r = subprocess.run([sys.executable, "-m", "autoeif", "proof-task", "--help"],
                       capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 0, r.stderr
    assert "emit" in r.stdout and "check" in r.stdout
