"""Output-gate probes. Where no natural trigger exists the failure is
INJECTED, and each test says so. "Lean-like host" means
``runner.toolchain_matches`` is stubbed to pass while the pinned oleans are
missing: the real code path on which the runner writes the certificate and then
reports UNAVAILABLE.
"""
from __future__ import annotations

import copy
import json
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path

import pytest

from autoeif import cli, pipeline, target_eval
from autoeif.ir import Const, serialize
from autoeif.numeric import NumericalResult
from autoeif.report import to_json, to_markdown
from autoeif.spec import ProblemSpec

V = pipeline.Verdict

MEAN = {
    "estimand": {"kind": "expression", "program": {
        "version": 1, "definitions": {}, "body": {
            "op": "expectation", "over": ["Y"], "law": "P",
            "body": {"op": "coord", "name": "Y"}}}},
    "model": {"kind": "nonparametric", "observation": ["Y"]},
}
RATIO = {
    "estimand": {"kind": "expression", "program": {
        "version": 1, "definitions": {}, "body": {
            "op": "div", "args": [
                {"op": "expectation", "over": ["Y", "A"], "law": "P",
                 "body": {"op": "mul", "args": [{"op": "coord", "name": "Y"},
                                                 {"op": "coord", "name": "A"}]}},
                {"op": "expectation", "over": ["Y", "A"], "law": "P",
                 "body": {"op": "coord", "name": "A"}}]}}},
    "model": {"kind": "nonparametric", "observation": ["Y", "A"]},
}


def _spec(source):
    return ProblemSpec.from_dict(copy.deepcopy(source))


def _starve(monkeypatch):
    real = target_eval.evaluate_target_result

    def limited(program, law, **kw):
        return real(program, law, **{**kw, "max_steps": 1})
    monkeypatch.setattr(target_eval, "evaluate_target_result", limited)


def _lean_like_host(monkeypatch):
    from autoeif.formal import runner
    monkeypatch.setattr(runner, "toolchain_matches", lambda *a, **k: None)


def _needles(result):
    """Candidate-bearing strings of an ESTABLISHED control run."""
    out = [result.candidate_ir, result.candidate_latex, result.derivative_ir,
           str(result.candidate_sympy) if result.candidate_sympy is not None else ""]
    return [text for text in out if len(text) > 10]


def _leaks(text, needles):
    return [needle for needle in needles if needle in text]


def _lean_defs(root: Path):
    return {str(f.relative_to(root)): f.read_text(errors="ignore")
            for f in sorted(root.rglob("*.lean")) if "def candidate" in f.read_text(errors="ignore")}


# --- the projection's node is the withheld candidate -----------
@pytest.mark.parametrize("project", [True, False])
def test_projection_object_publishes_no_candidate(tmp_path, monkeypatch, project):
    from test_output_gate_retention import LAWS, _product_spec

    spec = _product_spec()
    control = pipeline.run(spec, laws=list(LAWS), artifact_dir=tmp_path / "c",
                           skip_formal=True, skip_continuous=True)
    assert control.verdict == V.NUMERICALLY_VERIFIED_ONLY
    real = pipeline.verify_tangent
    # INJECTED: membership ERROR on every check (no natural trigger at this size).
    monkeypatch.setattr(pipeline, "verify_tangent",
                        lambda *a, **k: replace(real(*a, **k), membership="ERROR",
                                                warnings=["injected membership error"]))
    res = pipeline.run(spec, laws=list(LAWS), artifact_dir=tmp_path / "w", skip_formal=True,
                       skip_continuous=True, project_onto_tangent=project)
    assert res.verdict == V.REQUIRED_CHECKS_INCOMPLETE
    assert "TANGENT_ERROR" in res.candidate_withheld["reason_codes"]
    assert not _leaks(to_json(res) + to_markdown(res), _needles(control))
    if project:
        assert res.projection is not None and res.projection.node is None
        assert res.projection.available is True and res.projection.to_dict()["withheld"] is True
        for name in ("basis", "rhs", "coeffs", "block_nodes", "gram"):
            assert not getattr(res.projection, name)
        # the exact projection survives privately (diagnosis, not publication)
        assert serialize(res._withheld_projection.node) == control.candidate_ir


# --- incompleteness under a Lean pass is not INCONSISTENT -----
class _FormalOK:
    ok = True
    status = "VERIFIED"

    def to_dict(self):
        return {"status": "VERIFIED"}


@pytest.mark.parametrize("numerical, code", [
    (NumericalResult(status="ERROR", reason="2 required direction(s) had no admissible step"),
     "NUMERICAL_ERROR"),
    (NumericalResult(status="ERROR", incomplete_check="TargetPrecisionInsufficient"),
     "TARGET_CHECK_INCOMPLETE"),
    (NumericalResult(status="UNSUPPORTED", reason="structurally inapplicable"),
     "NUMERICAL_UNSUPPORTED"),
])
def test_lean_ok_with_incomplete_numerics_is_incomplete(numerical, code):
    spec = _spec(MEAN)
    out = pipeline.PipelineResult(spec=spec, verdict=V.DERIVATION_FAILED)
    out.candidate_node = Const(F(1))
    out.formal = _FormalOK()
    out.numerical = numerical
    out.verdict = pipeline._adjudicate(out)
    pipeline._apply_output_gates(out, spec)
    assert out.verdict == V.REQUIRED_CHECKS_INCOMPLETE, out.verdict
    assert code in out.candidate_withheld["reason_codes"]
    assert any("uncorroborated" in w for w in out.warnings)


def test_genuine_contradiction_stays_inconsistent():
    spec = _spec(MEAN)
    out = pipeline.PipelineResult(spec=spec, verdict=V.DERIVATION_FAILED)
    out.candidate_node = Const(F(1))
    out.formal = _FormalOK()
    out.numerical = NumericalResult(status="FAIL", failures=["x"])
    out.verdict = pipeline._adjudicate(out)
    pipeline._apply_output_gates(out, spec)
    assert out.verdict == V.INCONSISTENT_VERIFICATION_RESULTS
    assert out.candidate_withheld["reason_codes"] == ["NUMERICAL_FAIL"]


# --- matrix joint-check exception path -----------------------
def test_matrix_exception_path_redacts_withheld_child_values(tmp_path, monkeypatch):
    from test_matrix_pipeline import _laws
    from test_matrix_pipeline import _spec as _matrix_spec

    from autoeif import matrix_pipeline as mp
    from autoeif.target_eval import TargetPrecisionInsufficient

    real_joint, real_run = mp._joint_check, pipeline.run

    # INJECTED: the joint check raises after it appended rows (both raise points
    # are real, but no small law reaches them).
    def raises_after_rows(*a, **k):
        real_joint(*a, **k)
        raise TargetPrecisionInsufficient("injected: later law needs more precision")

    calls = {"n": 0}

    def first_child_withheld(*a, **k):
        child = real_run(*a, **k)
        calls["n"] += 1
        if calls["n"] == 1:
            child.candidate_withheld = {"status": "WITHHELD",
                                        "reason_codes": ["TARGET_CHECK_INCOMPLETE"],
                                        "candidate_sha256": child.candidate_sha, "reason": "injected"}
            pipeline._withhold_candidate(child)
        return child
    monkeypatch.setattr(mp, "_joint_check", raises_after_rows)
    monkeypatch.setattr(pipeline, "run", first_child_withheld)
    res = mp.run_matrix(_matrix_spec(), laws=_laws(), artifact_dir=tmp_path)
    joint = res.to_dict()["joint_numerical_verification"]
    assert joint["laws"], "the injected failure must come after rows were written"
    for row in joint["laws"]:
        for key in ("candidate_means", "covariance", "candidate_values"):
            assert row.get(key, "[withheld]") == "[withheld]"
        assert all(d["score_pairings"] == "[withheld]" for d in row["directions"])
    assert res.verdict == V.REQUIRED_CHECKS_INCOMPLETE


# --- early returns never release an unchecked candidate --
def test_unsupported_derivative_returns_no_formula(tmp_path, monkeypatch):
    from autoeif.ir import UnsupportedConstruct

    control = pipeline.run(_spec(RATIO), artifact_dir=tmp_path / "c", skip_formal=True)
    real = pipeline.from_sympy
    calls = {"n": 0}

    # INJECTED: canonicalising the compiled derivative fails (second call).
    def second_fails(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise UnsupportedConstruct("injected: derivative has an unsupported head")
        return real(*a, **k)
    monkeypatch.setattr(pipeline, "from_sympy", second_fails)
    res = pipeline.run(_spec(RATIO), artifact_dir=tmp_path / "w", skip_formal=True)
    record = res.to_dict()
    assert res.verdict == V.DERIVATION_FAILED and res.numerical is None
    assert record["candidate"]["sympy"] is None
    assert res.candidate_withheld["reason_codes"] == ["NUMERICAL_NOT_RUN"]
    assert not _leaks(to_json(res) + to_markdown(res), _needles(control))


def test_unsupported_raw_replay_returns_no_candidate(tmp_path, monkeypatch):
    control = pipeline.run(_spec(RATIO), artifact_dir=tmp_path / "c", skip_formal=True,
                           refold=False)
    real = pipeline.raw_to_json

    # INJECTED: the raw replay vocabulary is exceeded.
    def fails_auto(node, *a, **k):
        if k.get("version") == "auto":
            raise ValueError("injected: replay vocabulary exceeded")
        return real(node, *a, **k)
    monkeypatch.setattr(pipeline, "raw_to_json", fails_auto)
    res = pipeline.run(_spec(RATIO), artifact_dir=tmp_path / "w", skip_formal=True, refold=False)
    record = res.to_dict()
    assert res.numerical is None and "replay representation unsupported" in res.error
    assert not record["candidate"]["canonical_ir"] and record["candidate"]["sympy"] is None
    assert res.candidate_withheld["reason_codes"] == ["NUMERICAL_NOT_RUN"]
    assert not _leaks(to_json(res) + to_markdown(res), _needles(control))


# --- Lean-like host ---------------------
def test_cli_out_dir_carries_no_withheld_certificate(tmp_path, monkeypatch, capsys):
    control = pipeline.run(_spec(MEAN), artifact_dir=tmp_path / "c", skip_formal=True)
    _starve(monkeypatch)
    _lean_like_host(monkeypatch)
    out = tmp_path / "cli"
    code = cli.main(["derive-report", "--spec-json", json.dumps(MEAN), "--out-dir", str(out),
                     "--format", "json", "--bundle"])
    report = json.loads(capsys.readouterr().out)
    assert code == 24 and report["verdict"] == "REQUIRED_CHECKS_INCOMPLETE"
    # UNAVAILABLE on a Lean-like host without oleans; VERIFIED on a real Lean host.
    assert report["formal_verification"]["status"] in ("UNAVAILABLE", "VERIFIED")
    assert report["formal_verification"]["certificate_sha256"]
    assert not _lean_defs(out), "withheld candidate's Lean source left in the out-dir"
    texts = "".join(f.read_text(errors="ignore") for f in out.rglob("*")
                    if f.is_file() and f.suffix != ".pdf")
    assert not _leaks(texts, _needles(control))


def test_solve_request_artifact_dir_carries_no_withheld_certificate(tmp_path, monkeypatch):
    from autoeif.system_request import solve_request

    _starve(monkeypatch)
    _lean_like_host(monkeypatch)
    report = solve_request({"version": 1, "family": "scalar", "problem": copy.deepcopy(MEAN)},
                           tmp_path / "req", skip_formal=False)
    assert not _lean_defs(Path(report["artifact_dir"]))


def test_released_run_still_publishes_its_certificate(tmp_path, monkeypatch):
    """A RELEASED candidate keeps its certificate."""
    _lean_like_host(monkeypatch)
    res = pipeline.run(_spec(MEAN), artifact_dir=tmp_path / "art")
    assert not res.candidate_withheld and res.candidate_node is not None
    path = Path(res.formal.artifact_path)
    assert path.parent == tmp_path / "art" and path.exists()
    assert "def candidate" in path.read_text()


@pytest.mark.parametrize("source", [MEAN, RATIO], ids=["mean", "ratio"])
def test_route_assumptions_do_not_republish_the_candidate(tmp_path, monkeypatch, source):
    control = pipeline.run(_spec(source), artifact_dir=tmp_path / "c", skip_formal=True)
    _starve(monkeypatch)
    _lean_like_host(monkeypatch)
    res = pipeline.run(_spec(source), artifact_dir=tmp_path / "w")
    assert res.verdict == V.REQUIRED_CHECKS_INCOMPLETE
    text = json.dumps(res.to_dict(), default=str) + to_markdown(res)
    assert not _leaks(text, _needles(control) + [str(control.candidate_sympy)])
    if res.formal is not None:
        assert any(line.startswith("[withheld: route hypotheses") for line in res.assumptions)


# --- withheld-run redaction -------------------------------------------------------------
def test_withheld_formal_record_hides_the_declared_statement():
    record = pipeline._redact_withheld_formal({"status": "UNAVAILABLE", "expected_type": "∀ ...",
                                               "artifact_path": "/x.lean", "stderr_tail": "t",
                                               "certificate_sha256": "abc"})
    assert record["expected_type"] == record["artifact_path"] == record["stderr_tail"] == "[withheld]"
    assert record["certificate_sha256"] == "abc"


def test_guard_details_are_redacted_on_a_withheld_run(tmp_path, monkeypatch):
    from test_output_gate_retention import LAWS, _product_spec

    from autoeif.project_symbolic import SymbolicProjection

    real = pipeline.verify_tangent
    monkeypatch.setattr(pipeline, "verify_tangent",
                        lambda *a, **k: replace(real(*a, **k), membership="ERROR",
                                                warnings=["could not evaluate (secret-term)"]))
    monkeypatch.setattr(pipeline, "project_symbolic",
                        lambda t, n: SymbolicProjection(None, "none (secret-term)"))
    res = pipeline.run(_product_spec(), laws=list(LAWS), artifact_dir=tmp_path,
                       skip_formal=True, skip_continuous=True)
    assert res.candidate_withheld
    details = res.output_gate["details"]
    assert all("secret-term" not in str(d["detail"]) for d in details)
    assert all("secret-term" not in w for w in res.warnings if w.startswith("OUTPUT_GATE: "))


def test_private_payload_is_absent_from_vars_and_copies(tmp_path, monkeypatch):
    import copy as _copy

    _starve(monkeypatch)
    res = pipeline.run(_spec(MEAN), artifact_dir=tmp_path, skip_formal=True)
    assert res.candidate_withheld and res._withheld_check_payload is not None
    assert not [key for key in vars(res) if "withheld_" in key]
    assert res.candidate_sympy is None and res.candidate_node is None
    clone = _copy.copy(res)
    assert clone._withheld_check_payload is None and clone._withheld_derivative is None


# --- no private certificate directory remains ---
def _staging_dirs(root: Path):
    return sorted(root.glob("autoeif-certificate-*"))


def test_no_private_certificate_dir_remains_after_released_withheld_or_raising_runs(
        tmp_path, monkeypatch):
    import tempfile

    private_root = tmp_path / "tmp"
    private_root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(private_root))
    _lean_like_host(monkeypatch)

    released = pipeline.run(_spec(MEAN), artifact_dir=tmp_path / "released")
    assert not released.candidate_withheld and Path(released.formal.artifact_path).exists()
    assert _staging_dirs(private_root) == []

    with monkeypatch.context() as m:
        _starve(m)
        withheld = pipeline.run(_spec(MEAN), artifact_dir=tmp_path / "withheld")
    assert withheld.candidate_withheld and withheld.formal.artifact_path == ""
    assert _staging_dirs(private_root) == []

    real = pipeline.check_artifact

    def written_then_raises(source, theorem, path, **kw):
        real(source, theorem, path, **kw)
        assert Path(path).parent.name.startswith("autoeif-certificate-")
        raise RuntimeError("injected failure after the certificate was staged")
    monkeypatch.setattr(pipeline, "check_artifact", written_then_raises)
    with pytest.raises(RuntimeError, match="injected"):
        pipeline.run(_spec(MEAN), artifact_dir=tmp_path / "raising")
    assert _staging_dirs(private_root) == []
    assert not list((tmp_path / "raising").rglob("*.lean"))


def test_private_registry_is_lock_guarded():
    assert hasattr(pipeline._PRIVATE_LOCK, "acquire")


# --- no matrix component publishes withheld values -
def _matrix_public_text(result) -> str:
    return json.dumps(result.to_dict(), default=str) + result.to_markdown()


def _assert_matrix_withholds(result, child_index, codes):
    from autoeif.ir import serialize

    record = result.to_dict()
    child = result.components[child_index]
    node, _replay = child._withheld_check_payload
    text = _matrix_public_text(result)
    assert serialize(node) not in text and str(child._withheld_candidate_sympy) not in text
    joint = record["joint_numerical_verification"]
    assert joint["candidate_values_withheld"] is True
    for row in joint["laws"]:
        for key, value in row.items():
            if key.startswith(("candidate", "covariance")):
                assert value == "[withheld]", key
        for direction in row["directions"]:
            assert direction["score_pairings"] == direction["errors"] == "[withheld]"
    entry = record["components"][child_index]["report"]
    assert entry["candidate_withheld"]["reason_codes"] == codes
    assert entry["candidate_withheld"]["candidate_sha256"] == child.candidate_sha
    assert record["components"][child_index]["candidate_sha256"] == child.candidate_sha
    assert entry["candidate"]["canonical_ir"] == "" and "coefficients" not in json.dumps(entry["candidate"])
    return record


def test_refuted_matrix_child_publishes_no_values(tmp_path):
    from test_matrix_pipeline import _laws
    from test_matrix_pipeline import _spec as _matrix_spec

    from autoeif.ir import Mul
    from autoeif.matrix_pipeline import run_matrix

    law = _laws()[0]
    good = run_matrix(_matrix_spec(), laws=(law,), artifact_dir=tmp_path / "good")
    wrong = Mul((Const(F(-1)), good.components[0].candidate_node))
    bad = run_matrix(_matrix_spec(), laws=(law,), artifact_dir=tmp_path / "bad",
                     candidate_overrides=(wrong, None, None, None))
    assert bad.status == "FAIL" and bad.verdict == V.NUMERICAL_VERIFICATION_FAILED
    record = _assert_matrix_withholds(bad, 0, ["NUMERICAL_FAIL"])
    joint = record["joint_numerical_verification"]
    assert joint["status"] == "FAIL" and joint["failures"]  # the refutation stays visible
    assert record["withheld_components"][0]["reason_codes"] == ["NUMERICAL_FAIL"]


def test_incomplete_matrix_child_publishes_no_values(tmp_path, monkeypatch):
    from test_matrix_pipeline import _laws
    from test_matrix_pipeline import _spec as _matrix_spec

    from autoeif.matrix_pipeline import run_matrix

    real_run = pipeline.run
    calls = {"n": 0}

    # INJECTED: the first child's checks are reported incomplete (no small law
    # starves only one child's target evaluation).
    def first_child_incomplete(*a, **k):
        child = real_run(*a, **k)
        calls["n"] += 1
        if calls["n"] == 1:
            child.candidate_withheld = {"status": "WITHHELD",
                                        "reason_codes": ["TARGET_CHECK_INCOMPLETE"],
                                        "candidate_sha256": child.candidate_sha, "reason": "injected"}
            pipeline._withhold_candidate(child)
        return child
    monkeypatch.setattr(pipeline, "run", first_child_incomplete)
    res = run_matrix(_matrix_spec(), laws=_laws(), artifact_dir=tmp_path)
    assert res.verdict == V.REQUIRED_CHECKS_INCOMPLETE
    _assert_matrix_withholds(res, 0, ["TARGET_CHECK_INCOMPLETE"])


def test_established_matrix_record_is_unchanged_by_the_gate(tmp_path):
    """An established matrix publishes its values exactly as before: none of
    the redaction markers appear, and every joint row carries its numbers."""
    from test_matrix_pipeline import _laws
    from test_matrix_pipeline import _spec as _matrix_spec

    from autoeif.matrix_pipeline import run_matrix

    res = run_matrix(_matrix_spec(), laws=_laws(), artifact_dir=tmp_path)
    assert res.status == "PASS"
    record = res.to_dict()
    text = json.dumps(record, default=str)
    assert "[withheld]" not in text and "withheld_components" not in record
    assert "candidate_values_withheld" not in record["joint_numerical_verification"]
    for row in record["joint_numerical_verification"]["laws"]:
        assert isinstance(row["candidate_means"], list) and isinstance(row["covariance"], list)
