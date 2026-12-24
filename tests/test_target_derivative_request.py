"""``--prove-target-derivative``: the joined theorem as a request, with fallback.

What is pinned here:

* without the option nothing changes: no record, no report line, the same
  bytes (the derivation, the numerical layers and the reports are the real
  ones throughout);
* with the option and a joined theorem, the result is the strict opt-in's
  (``pipeline.run(..., prove_target_derivative=True)``) and the report names
  the path class;
* with the option and no joined theorem, the result is the default pipeline's,
  unchanged (verdict, certificate, exit code, published files), plus a record
  and a line saying the proof was requested and not obtained, with the reason;
* ``--require-end-to-end`` is not relaxed: it reads the scope of the reported
  result.

Only the Lean kernel call is replaced, by a stand-in that records what it was
asked. The two tests under "The real kernel" call the real kernel and follow the
``REQUIRE_LEAN=1`` gate of the other target-derivative tests.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from autoeif import cli, pipeline
from autoeif import target_derivative_request as tdr
from autoeif.execution import execute
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import STANDARD_AXIOMS, LeanResult
from autoeif.formal.scope import ProofScope
from autoeif.pipeline import PipelineResult, Verdict
from autoeif.report import to_json, to_markdown
from autoeif.spec import ProblemSpec

SPECS = Path(__file__).resolve().parents[1] / "examples" / "specs"
KEY = "target_derivative_request"
LINE = "Target-derivative proof (`--prove-target-derivative`, on by default in the CLI)"
PATH_CLASS = "bounded-score affine paths dP_t = (1 + t s) dP"

#: The joined route applies to these example specifications ...
JOINED = ("variance", "ate_aipw", "mar_mean_aipw")
#: ... and refuses these, with the reason it gives.
REFUSED = {
    "quantile_estimating_equation": ("this route covers only estimands written as an expression "
                                     "program (estimand kind 'estimating_equation' is not one)"),
    "restricted_score_span_mean": "named source derivative proof requires the nonparametric model",
    "constant_functional": ("this route covers only estimands written as an expression program "
                            "(estimand kind 'constant' is not one)"),
}


def _load(name: str) -> dict:
    return json.loads((SPECS / f"{name}.json").read_text(encoding="utf-8"))


def _spec(name: str) -> ProblemSpec:
    return ProblemSpec.from_dict(_load(name))


def _is_joined(kwargs: dict) -> bool:
    """Whether the kernel was handed the joined statement.

    It differentiates the target along ``AutoEIF.PsiDeriv.affinePath``; no
    default route of the example specifications names that path in its headline
    (an estimating-equation headline states a ``HasDerivAt`` of its own).
    """
    return "AutoEIF.PsiDeriv.affinePath" in (kwargs.get("expected_type") or "")


def _kernel(monkeypatch, *, joined: str = "VERIFIED", default: str = "VERIFIED"):
    """Replace the kernel call only; returns the list of statements it was asked."""
    asked: list[str] = []

    def check(source, theorem, path, **kwargs):
        kind = "joined" if _is_joined(kwargs) else "default"
        asked.append(kind)
        status = joined if kind == "joined" else default
        ok = status == "VERIFIED"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
        return LeanResult(
            status=status, theorem=theorem, artifact_path=str(path),
            expected_type=kwargs.get("expected_type") or "", type_checked=ok,
            candidate_bound=ok, derivative_bound=ok,
            axioms=sorted(STANDARD_AXIOMS) if ok else [],
            certificate_sha=hashlib.sha256(source.encode("utf-8")).hexdigest(),
            returncode=0 if ok else 1,
            reason="" if ok else "stand-in kernel: the proof was not accepted")

    monkeypatch.setattr(pipeline, "check_artifact", check)
    return asked


def _without_request(record: dict) -> dict:
    return {key: value for key, value in record.items() if key != KEY}


def _published(directory: Path) -> dict:
    return {path.name: path.read_bytes() for path in sorted(Path(directory).iterdir())}


def _derive_report(tmp_path: Path, label: str, name: str, *extra: str) -> tuple[int, Path]:
    """Run the CLI in ``tmp_path`` with a relative ``--out-dir``, so recorded paths agree."""
    code = cli.main(["derive-report", "--spec", str(SPECS / f"{name}.json"),
                     "--out-dir", label, "--format", "json", *extra])
    return code, tmp_path / label


# ---------------------------------------------------------------------------
# The option exists where it was promised, and nowhere it was not
# ---------------------------------------------------------------------------
def test_the_option_is_offered_by_the_three_commands_and_defaults_to_on():
    parser = cli.build_parser()
    base = {"derive-report": ["--spec", "s.json"], "execute": ["--spec", "s.json"],
            "execute-request": ["--request", "r.json"]}
    for command, required in base.items():
        # None = not given = the default, which is ON (see test_default_*).
        assert parser.parse_args([command, *required]).prove_target_derivative is None
        assert parser.parse_args(
            [command, *required, "--prove-target-derivative"]).prove_target_derivative is True
        assert parser.parse_args(
            [command, *required, "--no-prove-target-derivative"]).prove_target_derivative is False
    for command, required in {"solve": ["--request", "r.json"],
                              "interpret": ["--text", "t.txt"]}.items():
        for flag in ("--prove-target-derivative", "--no-prove-target-derivative"):
            with pytest.raises(SystemExit):
                parser.parse_args([command, *required, flag])


def test_help_names_the_path_class_and_the_fallback(capsys):
    for command in ("derive-report", "execute", "execute-request"):
        with pytest.raises(SystemExit):
            cli.build_parser().parse_args([command, "--help"])
        text = " ".join(capsys.readouterr().out.split())
        assert "--prove-target-derivative" in text
        assert "bounded-score affine paths dP_t = (1 + t g) dP" in text
        assert "requested and not obtained" in text
        # a --no-formal run attempts nothing, so no such line (see the --no-formal tests below)
        assert "A --no-formal run attempts no proof and adds no such line" in text
        assert "as attempted: false" in text
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["derive-report", "--help"])
    assert "--require-end-to-end the gate is not relaxed" in " ".join(capsys.readouterr().out.split())


# ---------------------------------------------------------------------------
# Without the option nothing changes
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["variance", "quantile_estimating_equation"])
def test_a_run_without_the_request_carries_no_record_and_no_line(monkeypatch, tmp_path, name):
    _kernel(monkeypatch)
    result = pipeline.run(_spec(name), artifact_dir=tmp_path / "lean")
    assert result.target_derivative_request == {}
    assert KEY not in result.to_dict()
    assert KEY not in json.loads(to_json(result))
    assert LINE not in to_markdown(result)


def test_the_strict_python_option_is_unchanged_and_still_refuses(monkeypatch, tmp_path):
    """``prove_target_derivative=True`` keeps its meaning: no fallback, no record."""
    asked = _kernel(monkeypatch)
    strict = pipeline.run(_spec("quantile_estimating_equation"), artifact_dir=tmp_path / "lean",
                          prove_target_derivative=True)
    assert strict.verdict == Verdict.NUMERICALLY_VERIFIED_ONLY
    assert strict.route_unsupported_reason == REFUSED["quantile_estimating_equation"]
    assert strict.target_derivative_request == {} and asked == []


# ---------------------------------------------------------------------------
# The joined theorem, when the route delivers it
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", JOINED)
def test_an_obtained_request_is_the_strict_result_and_names_the_path_class(
        monkeypatch, tmp_path, name):
    asked = _kernel(monkeypatch)
    spec = _spec(name)
    strict = pipeline.run(spec, artifact_dir=tmp_path / "strict", prove_target_derivative=True)
    assert asked == ["joined"]
    result = tdr.run_requesting_target_derivative(spec, artifact_dir=tmp_path / "strict")
    assert asked == ["joined", "joined"], "an obtained request runs the pipeline once"

    assert result.verdict == Verdict.FORMALLY_VERIFIED
    assert result.route == tdr.joined_route_name()
    assert _without_request(result.to_dict()) == strict.to_dict()
    scope = result.proof_scope
    assert scope.functional_derivative_lean != "NONE"
    record = result.target_derivative_request
    assert record["requested"] is True and record["status"] == tdr.OBTAINED
    assert record["fallback"] is False and record["reported_result"] == "JOINED_THEOREM"
    assert record["functional_derivative_lean"] == scope.functional_derivative_lean
    assert record["path_class"], "an obtained proof is never recorded without its path class"
    if scope.functional_derivative_lean == "PROVED_NAMED_PATH_CLASS":
        assert scope.functional_derivative_statement_bound
        assert record["path_class"].startswith(PATH_CLASS)

    markdown = to_markdown(result)
    line = next(text for text in markdown.splitlines() if LINE in text)
    assert "obtained.**" in line and "NOT" not in line
    assert record["path_class"] in line
    assert f"`functional_derivative_lean = {scope.functional_derivative_lean}`" in line
    assert markdown.index(LINE) < markdown.index("## Input"), "on the first screen"
    assert "HasDerivAt" in result.formal.expected_type
    assert "AutoEIF.PsiDeriv.affinePath" in result.formal.expected_type
    assert f"- Declared statement: `{result.formal.expected_type}`" in markdown
    assert json.loads(to_json(result))[KEY] == record

    # Published exactly where, and exactly as, the strict run publishes it.
    assert Path(result.formal.artifact_path).parent == tmp_path / "strict"
    assert Path(result.formal.artifact_path).is_file()
    assert pipeline._staged_dirs() == []


def test_the_default_routes_unbound_bridge_is_not_an_obtained_request():
    """``PROVED_NAMED_PATH_CLASS`` alone is what a default route may report."""
    def result(**scope):
        return PipelineResult(
            spec=_spec("variance"), verdict=Verdict.FORMALLY_VERIFIED,
            formal=LeanResult(status="VERIFIED"),
            proof_scope=ProofScope(
                symbolic_derivative_numeric_check="PASS", candidate_representation="PROVED",
                tangent_connection="STRUCTURAL", candidate_membership="PROVED",
                axiom_audit="PASS", lean_typechecked=True,
                retained_derivative_binding="BOUND", **scope))

    assert not tdr.obtained(result(functional_derivative_lean="NONE"))
    assert not tdr.obtained(result(functional_derivative_lean="PROVED_NAMED_PATH_CLASS"))
    bound = result(functional_derivative_lean="PROVED_NAMED_PATH_CLASS",
                   functional_derivative_statement_bound=True)
    assert tdr.obtained(bound)
    bound.verdict = Verdict.NUMERICALLY_VERIFIED_ONLY
    assert not tdr.obtained(bound)
    bound.verdict = Verdict.FORMALLY_VERIFIED
    bound.candidate_withheld = {"status": "WITHHELD", "reason_codes": ["X"], "reason": "r"}
    assert not tdr.obtained(bound)


def test_the_bounded_score_value_is_an_obtained_request_and_the_line_says_affine_paths():
    """Integration of the flag with the bounded-score bridge: wording is binding."""
    result = PipelineResult(
        spec=_spec("variance"), verdict=Verdict.FORMALLY_VERIFIED,
        formal=LeanResult(status="VERIFIED"), route=tdr.joined_route_name(),
        proof_scope=ProofScope(
            symbolic_derivative_numeric_check="PASS", candidate_representation="PROVED",
            tangent_connection="STRUCTURAL", candidate_membership="PROVED",
            axiom_audit="PASS", lean_typechecked=True,
            retained_derivative_binding="BOUND",
            functional_derivative_lean="PROVED_BOUNDED_SCORE_PATH_CLASS",
            functional_derivative_statement_bound=True))
    assert tdr.obtained(result)
    record = tdr.obtained_record(result)
    text = " ".join(tdr.markdown_lines(record))
    assert "bounded-score affine paths dP_t = (1 + t g) dP" in text
    assert "dense in L2_0(P)" in text and "hypotheses" in text
    assert "efficient influence function of Ψ relative to" in text
    assert "exponential" not in text or "same score" in text
    for forbidden in ("along all", "pathwise differentiable in the nonparametric model",
                      "efficiency bound is"):
        assert forbidden not in text


def test_a_scope_value_without_a_named_path_class_is_rendered_from_the_scope(
        monkeypatch, tmp_path):
    """A value added to the scope vocabulary later needs no change here."""
    _kernel(monkeypatch)
    monkeypatch.setattr(tdr, "PATH_CLASS", {})
    result = tdr.run_requesting_target_derivative(_spec("variance"), artifact_dir=tmp_path)
    record = result.target_derivative_request
    value = result.proof_scope.functional_derivative_lean
    prose = dict((row[0], row[2]) for row in result.proof_scope.explain())[
        "functional_derivative_lean"]
    assert record["status"] == tdr.OBTAINED
    assert record["path_class"] == f"the path class of the scope value {value}: {prose}"
    assert record["path_class"] in to_markdown(result)


def test_the_pdf_paragraph_is_the_report_line_without_markup(monkeypatch, tmp_path):
    from autoeif.report_pdf import _tex_prose

    _kernel(monkeypatch)
    for name in ("variance", "quantile_estimating_equation"):
        result = tdr.run_requesting_target_derivative(_spec(name), artifact_dir=tmp_path / name)
        record = result.target_derivative_request
        plain = tdr.plain_text(record)
        assert "**" not in plain and "`" not in plain and "\n" not in plain
        assert plain.startswith(
            "Target-derivative proof (--prove-target-derivative, on by default in the CLI)")
        assert (record.get("path_class") or record["reason"]) in plain
        tex = tdr.tex_text(record, _tex_prose)
        assert tex.startswith("\\par\\noindent Target-derivative proof")
        assert "-{}-prove-target-derivative" in tex and "--" not in tex


# ---------------------------------------------------------------------------
# The fallback
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(REFUSED))
def test_a_refused_request_reports_the_default_result_unchanged(monkeypatch, tmp_path, name):
    asked = _kernel(monkeypatch)
    spec = _spec(name)
    plain = pipeline.run(spec, artifact_dir=tmp_path / "lean")
    published = _published(tmp_path / "lean")
    assert asked == ["default"]

    result = tdr.run_requesting_target_derivative(spec, artifact_dir=tmp_path / "lean")
    assert asked == ["default", "default"], "the refused route never reached the kernel"
    assert _without_request(result.to_dict()) == plain.to_dict()
    assert result.formal.certificate_sha == plain.formal.certificate_sha
    assert _published(tmp_path / "lean") == published
    assert pipeline._staged_dirs() == []

    record = result.target_derivative_request
    assert record["requested"] is True and record["status"] == tdr.NOT_OBTAINED
    assert record["fallback"] is True and record["reported_result"] == "DEFAULT_PIPELINE"
    assert record["reason"] == REFUSED[name]
    assert record["attempt"] == {"verdict": Verdict.NUMERICALLY_VERIFIED_ONLY,
                                 "proof_route": "", "formal_status": None}
    assert "path_class" not in record and "functional_derivative_lean" not in record
    reported = plain.proof_scope.functional_derivative_lean
    assert record["reported_functional_derivative_lean"] == reported

    markdown, plain_markdown = to_markdown(result), to_markdown(plain)
    added = [text for text in markdown.splitlines() if LINE in text]
    assert len(added) == 1
    assert REFUSED[name] in added[0]
    if reported == "PROVED_DECLARED_MODEL":
        # The default certificate already proves Ψ → DΨ over the declared model:
        # the request is reported as not needed, never as a shortfall.
        assert "not needed" in added[0] and "requested, NOT obtained" not in added[0]
        assert "[target-derivative proof: not needed" in tdr.terminal_line(record)
    else:
        assert "requested, NOT obtained" in added[0]
        assert "the request adds no claim" in added[0]
    # The line never says more, or less, than the default result's own scope.
    assert ("not an end-to-end result" in added[0]) == (reported == "NONE")
    assert (f"`functional_derivative_lean = {reported}`" in added[0]) == (reported != "NONE")
    assert markdown.replace(added[0] + "\n\n", "") == plain_markdown


def test_a_rejected_joined_proof_falls_back_and_publishes_nothing_of_its_own(
        monkeypatch, tmp_path):
    spec = _spec("ate_aipw")
    _kernel(monkeypatch)
    plain = pipeline.run(spec, artifact_dir=tmp_path / "plain")
    asked = _kernel(monkeypatch, joined="PROOF_FAILED")
    result = tdr.run_requesting_target_derivative(spec, artifact_dir=tmp_path / "requested")
    assert asked == ["joined", "default"]

    assert result.verdict == plain.verdict == Verdict.FORMALLY_VERIFIED
    assert result.route == plain.route != tdr.joined_route_name()
    assert "AutoEIF.PsiDeriv.affinePath" not in result.formal.expected_type
    assert result.formal.certificate_sha == plain.formal.certificate_sha
    assert result.proof_scope == plain.proof_scope
    # The rejected joined certificate was never written into the published directory.
    assert _published(tmp_path / "requested") == _published(tmp_path / "plain")
    assert pipeline._staged_dirs() == []
    record = result.target_derivative_request
    assert record["status"] == tdr.NOT_OBTAINED
    assert record["attempt"] == {"verdict": Verdict.FORMAL_PROOF_FAILED,
                                 "proof_route": tdr.joined_route_name(),
                                 "formal_status": "PROOF_FAILED"}
    assert record["reason"].startswith(
        "the joined theorem was not accepted (Lean status PROOF_FAILED)")


def test_an_attempt_that_raises_is_a_reason_not_an_error(monkeypatch, tmp_path):
    spec = _spec("variance")
    _kernel(monkeypatch)
    plain = pipeline.run(spec, artifact_dir=tmp_path / "plain")

    def check(source, theorem, path, **kwargs):
        if _is_joined(kwargs):
            raise RuntimeError("joined route   fault")
        return LeanResult(status="UNAVAILABLE", theorem=theorem, reason="no kernel here")

    monkeypatch.setattr(pipeline, "check_artifact", check)
    result = tdr.run_requesting_target_derivative(spec, artifact_dir=tmp_path / "requested")
    assert result.target_derivative_request["reason"] == (
        "the target-derivative attempt raised RuntimeError: joined route fault")
    assert result.target_derivative_request["attempt"] is None
    assert result.candidate_sha == plain.candidate_sha
    assert result.formal.status == "UNAVAILABLE"
    assert pipeline._staged_dirs() == []


def test_without_lean_no_attempt_is_made(monkeypatch, tmp_path):
    asked = _kernel(monkeypatch)
    spec = _spec("variance")
    plain = pipeline.run(spec, artifact_dir=tmp_path / "plain", skip_formal=True)
    result = tdr.run_requesting_target_derivative(spec, artifact_dir=tmp_path / "requested",
                                                  skip_formal=True)
    assert asked == []
    assert _without_request(result.to_dict()) == plain.to_dict()
    assert result.target_derivative_request["status"] == tdr.NOT_OBTAINED
    assert result.target_derivative_request["attempted"] is False
    assert "--no-formal" in result.target_derivative_request["reason"]
    assert result.target_derivative_request["attempt"] is None
    assert result.target_derivative_request["reported_functional_derivative_lean"] is None
    # Nothing was attempted, so nothing is rendered: the record stays in the JSON.
    assert tdr.rendered_record(result) == {}
    assert tdr.markdown_lines(result.target_derivative_request) == []
    assert tdr.terminal_line(result.target_derivative_request) == ""
    assert to_markdown(result) == to_markdown(plain)
    assert json.loads(to_json(result))[KEY]["attempted"] is False


def test_the_strict_option_cannot_be_passed_to_the_request_form(tmp_path):
    with pytest.raises(ValueError, match="strict form"):
        tdr.run_requesting_target_derivative(_spec("variance"), artifact_dir=tmp_path,
                                             prove_target_derivative=True)


# ---------------------------------------------------------------------------
# derive-report
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("extra", [("--no-formal",), ("--no-formal", "--bundle")])
def test_cli_no_formal_request_differs_from_the_plain_run_by_the_json_record_only(
        monkeypatch, tmp_path, capsys, extra):
    monkeypatch.chdir(tmp_path)
    plain_code, plain = _derive_report(tmp_path, "plain", "variance", *extra, "--no-prove-target-derivative")
    plain_out = capsys.readouterr()
    code, requested = _derive_report(tmp_path, "requested", "variance", *extra,
                                     "--prove-target-derivative")
    out = capsys.readouterr()
    assert code == plain_code == 10

    report = json.loads((requested / "report.json").read_text(encoding="utf-8"))
    assert report[KEY]["status"] == tdr.NOT_OBTAINED
    assert _without_request(report) == json.loads(
        (plain / "report.json").read_text(encoding="utf-8"))
    assert _without_request(json.loads(out.out)) == json.loads(plain_out.out)
    assert report[KEY]["attempted"] is False
    # With formal verification off no proof is attempted, so neither the report
    # nor the terminal mentions the request; only the JSON record says so.
    markdown = (requested / "report.md").read_text(encoding="utf-8")
    assert LINE not in markdown and "requested, NOT obtained" not in markdown
    assert markdown == (plain / "report.md").read_text(encoding="utf-8")
    assert "[target-derivative proof" not in out.err
    assert "[target-derivative proof" not in plain_out.err
    if "--bundle" in extra:
        manifest = json.loads((requested / "manifest.json").read_text(encoding="utf-8"))
        plain_manifest = json.loads((plain / "manifest.json").read_text(encoding="utf-8"))
        assert manifest[KEY] == report[KEY] and KEY not in plain_manifest
        assert LINE not in (requested / "REPRODUCE.md").read_text(encoding="utf-8")
        assert LINE not in (plain / "REPRODUCE.md").read_text(encoding="utf-8")
        for name in ("canonical_ir.txt", "candidate.json", "spec.json", "estimator.py"):
            assert (requested / name).read_bytes() == (plain / name).read_bytes()


def test_cli_fallback_has_the_plain_runs_exit_certificate_and_files(
        monkeypatch, tmp_path, capsys):
    _kernel(monkeypatch)
    monkeypatch.chdir(tmp_path)
    name = "quantile_estimating_equation"
    plain_code, plain = _derive_report(tmp_path, "plain", name, "--no-prove-target-derivative")
    capsys.readouterr()
    code, requested = _derive_report(tmp_path, "requested", name, "--prove-target-derivative")
    err = capsys.readouterr().err
    assert code == plain_code == 0

    report = json.loads((requested / "report.json").read_text(encoding="utf-8"))
    plain_report = json.loads((plain / "report.json").read_text(encoding="utf-8"))
    assert report[KEY]["status"] == tdr.NOT_OBTAINED
    assert report[KEY]["reason"] == REFUSED[name]
    assert report["verdict"] == plain_report["verdict"] == Verdict.FORMALLY_VERIFIED
    assert (report["formal_verification"]["certificate_sha256"]
            == plain_report["formal_verification"]["certificate_sha256"])
    assert report["proof_scope"] == plain_report["proof_scope"]
    assert {path.name for path in (requested / "lean").iterdir()} == {
        path.name for path in (plain / "lean").iterdir()}
    for path in (plain / "lean").iterdir():
        assert (requested / "lean" / path.name).read_bytes() == path.read_bytes()
    assert "requested, NOT obtained" in err and "and is not end-to-end]" in err


def test_cli_obtained_request_exits_zero_and_says_the_path_class(monkeypatch, tmp_path, capsys):
    _kernel(monkeypatch)
    monkeypatch.chdir(tmp_path)
    code, requested = _derive_report(tmp_path, "requested", "variance",
                                     "--prove-target-derivative")
    err = capsys.readouterr().err
    assert code == 0
    report = json.loads((requested / "report.json").read_text(encoding="utf-8"))
    assert report["verdict"] == Verdict.FORMALLY_VERIFIED
    assert report["proof_route"] == tdr.joined_route_name()
    assert report[KEY]["status"] == tdr.OBTAINED
    assert report[KEY]["functional_derivative_lean"] == (
        report["proof_scope"]["functional_derivative_lean"])
    assert f"[target-derivative proof: obtained along {report[KEY]['path_class']}" in err
    markdown = (requested / "report.md").read_text(encoding="utf-8")
    assert report[KEY]["path_class"] in markdown


@pytest.mark.parametrize("name", ["variance", "quantile_estimating_equation",
                                  "constant_functional"])
def test_require_end_to_end_reads_the_reported_scope_and_is_not_relaxed(
        monkeypatch, tmp_path, capsys, name):
    """Both flags: the gate judges whichever result is reported, by its own rule.

    For an obtained request that is the joined result, so the exit equals the
    gate applied to the strict opt-in's result; for a fallback it is the
    default result, so the exit equals the gate without the request. The
    expected codes are computed, not written down, because which scope values
    the gate accepts is the gate's business.
    """
    _kernel(monkeypatch)
    monkeypatch.chdir(tmp_path)
    plain_code, _ = _derive_report(tmp_path, "gate", name, "--require-end-to-end", "--no-prove-target-derivative")
    real = cli.run
    monkeypatch.setattr(cli, "run", lambda spec, **kw: real(
        spec, prove_target_derivative=True, **kw))
    strict_code, _ = _derive_report(tmp_path, "strict-gate", name, "--require-end-to-end", "--no-prove-target-derivative")
    monkeypatch.setattr(cli, "run", real)
    capsys.readouterr()

    code, requested = _derive_report(tmp_path, "both", name, "--require-end-to-end",
                                     "--prove-target-derivative")
    err = capsys.readouterr().err
    report = json.loads((requested / "report.json").read_text(encoding="utf-8"))
    obtained = report[KEY]["status"] == tdr.OBTAINED
    assert obtained == (name == "variance")
    assert code == (strict_code if obtained else plain_code)
    assert "--require-end-to-end is not relaxed by --prove-target-derivative" in err
    assert f"exit {code}]" in err
    # A fallback never satisfies the gate because it was requested: it passes
    # only where the default result already passes on its own.
    if not obtained and code == 0:
        assert report["proof_scope"]["functional_derivative_lean"] == "PROVED_DECLARED_MODEL"
    if not obtained and report["proof_scope"]["functional_derivative_lean"] == "NONE":
        assert code == cli._EXIT_END_TO_END_REQUIRED


def test_cli_refuses_the_combinations_it_does_not_offer(monkeypatch, tmp_path, capsys):
    from test_matrix_cli import matrix_input

    code = cli.main(["derive-report", "--spec-json", json.dumps(matrix_input()),
                     "--out-dir", str(tmp_path / "matrix"), "--prove-target-derivative"])
    assert code == 2
    assert "scalar specifications only" in capsys.readouterr().err
    assert not (tmp_path / "matrix").exists()

    monkeypatch.setattr(cli, "_assist_provider", lambda args: (object(), 2))
    code = cli.main(["derive-report", "--spec", str(SPECS / "variance.json"),
                     "--out-dir", str(tmp_path / "assist"), "--prove-target-derivative"])
    assert code == 2
    assert "cannot be combined with --assist" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# execute / execute-request
# ---------------------------------------------------------------------------
def test_execute_request_form_validates_its_combinations(tmp_path):
    spec = _spec("variance")
    with pytest.raises(ValueError, match="deterministic-only"):
        execute(spec, mode="deterministic-first", provider=object(), artifact_dir=tmp_path,
                request_target_derivative=True)
    with pytest.raises(ValueError, match="candidate or proof proposal"):
        execute(spec, artifact_dir=tmp_path, request_target_derivative=True,
                proof_proposal={"task_sha256": "0" * 64, "proof_body": "trivial"})
    with pytest.raises(ValueError, match="not both"):
        execute(spec, artifact_dir=tmp_path, request_target_derivative=True,
                prove_target_derivative=True)
    with pytest.raises(ValueError, match="boolean"):
        execute(spec, artifact_dir=tmp_path, request_target_derivative=1)


def test_a_native_request_family_attempts_nothing_without_formal_verification(tmp_path):
    """A native request family has no joined route. With formal verification on, the
    record says requested, NOT obtained; with it off, nothing was attempted, so the
    record says so (``attempted: false``) and no rendering shows it."""
    from autoeif import request_execution as runtime
    from autoeif.target import Node, TargetProgram

    program = TargetProgram(1, (), Node("pow", (Node("expectation", (Node("coord", name="Y"),),
                                                     over=("Y",)),), power=2))
    request = {"version": 1, "family": "lowrank_gaussian", "program": program.to_dict(),
               "model": {"kind": "lowrank_gaussian", "version": 1, "shape": [1, 1], "rank": 1,
                         "entry_layout": [["Y", [0, 0]]], "known_covariance": [["1"]]},
               "point": {"mean": [["2"]]}}
    off = runtime.execute_request(request, tmp_path / "off", skip_formal=True,
                                  request_target_derivative=True)[KEY]
    assert off["status"] == tdr.NOT_OBTAINED and off["attempted"] is False
    assert tdr.markdown_lines(off) == [] and tdr.terminal_line(off) == ""
    on = tdr.not_obtained_record(off["reason"])
    assert "attempted" not in on
    assert "requested, NOT obtained" in tdr.terminal_line(on)


def test_execute_records_an_obtained_request_and_a_fallback(monkeypatch, tmp_path):
    _kernel(monkeypatch)
    joined = execute(_spec("variance"), artifact_dir=tmp_path / "joined",
                     request_target_derivative=True).to_dict()
    assert joined["status"] == Verdict.FORMALLY_VERIFIED
    assert joined["result"]["proof_route"] == tdr.joined_route_name()
    assert joined["result"][KEY]["status"] == tdr.OBTAINED
    assert joined["attempts"][0]["result"][KEY] == joined["result"][KEY]

    name = "quantile_estimating_equation"
    plain = execute(_spec(name), artifact_dir=tmp_path / "run").to_dict()
    fallback = execute(_spec(name), artifact_dir=tmp_path / "run",
                       request_target_derivative=True).to_dict()
    assert fallback["result"][KEY]["status"] == tdr.NOT_OBTAINED
    assert fallback["result"][KEY]["reason"] == REFUSED[name]
    assert KEY not in plain["result"]
    fallback["result"] = _without_request(fallback["result"])
    fallback["attempts"][0]["result"] = _without_request(fallback["attempts"][0]["result"])
    assert fallback == plain


def test_execute_selected_retry_result_still_says_requested_not_obtained(monkeypatch, tmp_path):
    """A fixed proof retry of the DEFAULT theorem can be the selected result."""
    def kernel():
        calls = {"default": 0}

        def check(source, theorem, path, **kwargs):
            joined = _is_joined(kwargs)
            calls["default"] += 0 if joined else 1
            ok = not joined and calls["default"] > 1   # the default baseline fails once
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(source, encoding="utf-8")
            return LeanResult(
                status="VERIFIED" if ok else "PROOF_FAILED", theorem=theorem,
                artifact_path=str(path), expected_type=kwargs.get("expected_type") or "",
                type_checked=ok, candidate_bound=ok, derivative_bound=ok,
                axioms=sorted(STANDARD_AXIOMS) if ok else [],
                certificate_sha=hashlib.sha256(source.encode("utf-8")).hexdigest(),
                returncode=0 if ok else 1, reason="" if ok else "stand-in kernel: not accepted")

        monkeypatch.setattr(pipeline, "check_artifact", check)

    spec = _spec("variance")
    kernel()
    plain = execute(spec, artifact_dir=tmp_path / "run").to_dict()
    kernel()
    requested = execute(spec, artifact_dir=tmp_path / "run", request_target_derivative=True).to_dict()
    assert plain["status"] == requested["status"] == Verdict.FORMALLY_VERIFIED
    stages = [row["stage"] for row in requested["attempts"]]
    assert stages == [row["stage"] for row in plain["attempts"]] and len(stages) == 2
    assert stages[1].startswith("deterministic_proof_")
    for row in requested["attempts"]:
        assert row["result"][KEY]["status"] == tdr.NOT_OBTAINED
    record = requested["result"][KEY]
    assert record["reason"].startswith("the joined theorem was not accepted")
    assert record["reported_functional_derivative_lean"] == (
        requested["result"]["proof_scope"]["functional_derivative_lean"])
    requested["result"] = _without_request(requested["result"])
    for row in requested["attempts"]:
        row["result"] = _without_request(row["result"])
    assert requested == plain


def test_execute_cli_exit_and_stderr(monkeypatch, tmp_path, capsys):
    _kernel(monkeypatch)
    monkeypatch.chdir(tmp_path)
    name = "quantile_estimating_equation"
    plain_code = cli.main(["execute", "--spec", str(SPECS / f"{name}.json"), "--out-dir", "run",
                           "--output", "plain.json", "--no-prove-target-derivative"])
    plain_err = capsys.readouterr().err
    code = cli.main(["execute", "--spec", str(SPECS / f"{name}.json"), "--out-dir", "run",
                     "--output", "requested.json", "--prove-target-derivative"])
    err = capsys.readouterr().err
    assert code == plain_code == 0
    record = json.loads((tmp_path / "requested.json").read_text(encoding="utf-8"))
    assert record["result"][KEY]["status"] == tdr.NOT_OBTAINED
    assert "[target-derivative proof: requested, NOT obtained" in err
    assert "[target-derivative proof" not in plain_err

    code = cli.main(["execute", "--spec", str(SPECS / "variance.json"), "--out-dir", "joined",
                     "--output", "joined.json", "--prove-target-derivative"])
    err = capsys.readouterr().err
    assert code == 0
    assert "[target-derivative proof: obtained along " in err

    for extra, message in ((["--rewrite"], "--rewrite"),
                           (["--proof-proposal", "missing.json"], None)):
        code = cli.main(["execute", "--spec", str(SPECS / "variance.json"), "--out-dir", "bad",
                         "--prove-target-derivative", *extra])
        out = json.loads(capsys.readouterr().out)
        assert code == 2 and out["status"] == "INVALID_INPUT"
        if message:
            assert message in out["reason"]


# ---------------------------------------------------------------------------
# The real kernel (REQUIRE_LEAN=1, like the other target-derivative tests)
# ---------------------------------------------------------------------------
_REQUIRE_LEAN = pytest.mark.skipif(
    os.environ.get("REQUIRE_LEAN") != "1",
    reason="real Lean kernel runs are opt-in: set REQUIRE_LEAN=1 on a host with the pinned Lean environment")


@_REQUIRE_LEAN
@pytest.mark.slow
def test_real_lean_obtained_request_on_variance(tmp_path):
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned environment"
    result = tdr.run_requesting_target_derivative(_spec("variance"), artifact_dir=tmp_path)
    assert result.verdict == Verdict.FORMALLY_VERIFIED, result.to_dict()
    assert result.route == tdr.joined_route_name()
    assert result.formal.type_checked and "HasDerivAt" in result.formal.expected_type
    assert set(result.formal.axioms) <= STANDARD_AXIOMS
    record = result.target_derivative_request
    assert record["status"] == tdr.OBTAINED
    assert record["functional_derivative_lean"] == result.proof_scope.functional_derivative_lean
    assert record["path_class"] in to_markdown(result)


@_REQUIRE_LEAN
@pytest.mark.slow
def test_real_lean_fallback_on_the_quantile_example(tmp_path):
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned environment"
    spec = _spec("quantile_estimating_equation")
    plain = pipeline.run(spec, artifact_dir=tmp_path / "plain")
    result = tdr.run_requesting_target_derivative(spec, artifact_dir=tmp_path / "requested")
    assert plain.verdict == Verdict.FORMALLY_VERIFIED, plain.to_dict()
    assert result.verdict == plain.verdict and result.route == plain.route
    assert result.formal.certificate_sha == plain.formal.certificate_sha
    assert result.proof_scope == plain.proof_scope
    record = result.target_derivative_request
    assert record["status"] == tdr.NOT_OBTAINED
    assert record["reason"] == REFUSED["quantile_estimating_equation"]


# ---------------------------------------------------------------------------
# On by default; `--no-prove-target-derivative` is the off switch
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["variance", "quantile_estimating_equation"])
def test_default_equals_the_explicit_request_and_off_switch_equals_the_old_default(
        monkeypatch, tmp_path, capsys, name):
    _kernel(monkeypatch)
    monkeypatch.chdir(tmp_path)
    code_off, off = _derive_report(tmp_path, "zzoff", name, "--no-prove-target-derivative")
    err_off = capsys.readouterr().err
    code_def, default = _derive_report(tmp_path, "zzdflt", name)
    err_def = capsys.readouterr().err
    code_req, requested = _derive_report(tmp_path, "zzreq", name, "--prove-target-derivative")
    err_req = capsys.readouterr().err
    assert KEY not in json.loads((off / "report.json").read_text(encoding="utf-8"))
    assert "[target-derivative proof" not in err_off
    rep = lambda d: (d / "report.json").read_text(encoding="utf-8").replace(d.name, "X")  # noqa: E731
    assert rep(default) == rep(requested)
    assert json.loads(rep(off)).keys() == (json.loads(rep(default)).keys() - {KEY})
    assert err_def.replace("zzdflt", "zzreq") == err_req
    assert "[target-derivative proof:" in err_def
    assert code_def == code_req
    if name == "quantile_estimating_equation":
        # No joined route: the default result, unchanged, plus the record.
        assert code_def == code_off
        record = json.loads((default / "report.json").read_text(encoding="utf-8"))
        assert record[KEY]["status"] == tdr.NOT_OBTAINED
        assert _without_request(json.loads(rep(default))) == json.loads(rep(off))


def test_default_never_turns_an_unsupported_combination_into_an_error(monkeypatch, tmp_path, capsys):
    """Only the EXPLICIT flag is a usage error where the request cannot be served."""
    from test_matrix_cli import matrix_input

    code = cli.main(["derive-report", "--spec-json", json.dumps(matrix_input()),
                     "--out-dir", str(tmp_path / "matrix"), "--no-formal"])
    assert "scalar specifications only" not in capsys.readouterr().err
    assert code == cli.main(["derive-report", "--spec-json", json.dumps(matrix_input()),
                             "--out-dir", str(tmp_path / "matrix2"), "--no-formal",
                             "--no-prove-target-derivative"])
    # execute: proposals and non-deterministic modes keep the default off, silently.
    from autoeif import execution_cli as ec

    ns = lambda **kw: type("A", (), kw)()  # noqa: E731
    assert ec._target_derivative_option(ns(mode="deterministic-only")) == {"request_target_derivative": True}
    assert ec._target_derivative_option(ns(mode="deterministic-first")) == {}
    assert ec._target_derivative_option(ns(mode="deterministic-only", proof_proposal="p")) == {}
    assert ec._target_derivative_option(ns(mode="deterministic-only", target_derivative_proof="p")) == {}
    assert ec._target_derivative_option(
        ns(mode="deterministic-only", prove_target_derivative=False)) == {}
    # --no-formal attempts no proof: the default does not apply, the explicit flag still does
    assert ec._target_derivative_option(ns(mode="deterministic-only", no_formal=True)) == {}
    assert ec._target_derivative_option(
        ns(mode="deterministic-only", no_formal=True, prove_target_derivative=True)) == {
            "request_target_derivative": True}


def test_the_default_request_does_not_apply_to_a_no_formal_run(monkeypatch, tmp_path, capsys):
    """Without the flag a --no-formal run is the plain run: no request record, no stderr line."""
    monkeypatch.chdir(tmp_path)
    code_off, off = _derive_report(tmp_path, "zzoff", "variance", "--no-formal",
                                   "--no-prove-target-derivative")
    err_off = capsys.readouterr().err
    code_def, default = _derive_report(tmp_path, "zzdflt", "variance", "--no-formal")
    err_def = capsys.readouterr().err
    assert code_def == code_off
    rep = lambda d: (d / "report.json").read_text(encoding="utf-8").replace(d.name, "X")  # noqa: E731
    assert KEY not in json.loads(rep(default)) and rep(default) == rep(off)
    assert (default / "report.md").read_text(encoding="utf-8").replace("zzdflt", "zzoff") == (
        off / "report.md").read_text(encoding="utf-8")
    assert "[target-derivative proof" not in err_def and "[target-derivative proof" not in err_off


def test_execute_default_records_and_off_switch_does_not(monkeypatch, tmp_path, capsys):
    _kernel(monkeypatch)
    monkeypatch.chdir(tmp_path)
    spec = str(SPECS / "quantile_estimating_equation.json")
    off = cli.main(["execute", "--spec", spec, "--out-dir", "run", "--output", "off.json",
                    "--no-prove-target-derivative"])
    err_off = capsys.readouterr().err
    on = cli.main(["execute", "--spec", spec, "--out-dir", "run", "--output", "on.json"])
    err_on = capsys.readouterr().err
    assert on == off == 0
    assert KEY not in json.loads((tmp_path / "off.json").read_text(encoding="utf-8"))["result"]
    assert json.loads((tmp_path / "on.json").read_text(encoding="utf-8"))["result"][KEY]["status"] \
        == tdr.NOT_OBTAINED
    assert "[target-derivative proof" not in err_off and "[target-derivative proof:" in err_on
