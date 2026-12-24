"""`derive-report` exit codes, and what they are allowed to mean.

The command is advertised as a CI gate, so its exit status is an interface, not
a convenience. The thing this file pins down is that a *partial* certificate
cannot occupy the same exit code as a complete one.

Most encoded routes are representer-only: Lean never sees a definition of Ψ at
all. The theorem defines `dψ` as ⟪h, ·⟫ for a representer `h` that Python
emitted, and certifies the candidate against THAT. The kernel's acceptance is
real, and the statement it accepted is much weaker than "this candidate is the
EIF of the declared estimand". A gate reading only `exit 0` could not tell the
two apart, and would advertise the weaker one as the stronger.

The bands asserted here:

    0   complete   — kernel accepted AND the chain reaches the declared estimand
    12  incomplete — kernel accepted, chain stops short (not a failure)
    23  failure    — --require-end-to-end was given and the chain stopped short
    31  fault      — a certificate exists whose scope could not be determined

Lean is stubbed throughout: what is under test is the mapping from a
`ProofScope` to an exit status, which is entirely downstream of the kernel.
"""
from __future__ import annotations

import json

import pytest

from autoeif import cli
from autoeif.formal.runner import LeanResult
from autoeif.formal.scope import ProofScope
from autoeif.pipeline import Verdict

MEAN = {"estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "nonparametric", "observation": ["Y"]}}

#: The kernel accepted an artifact, but the route bound no statement, so no
#: typed witness ties the theorem to this candidate. Nothing is certified.
UNBOUND = ProofScope(
    symbolic_derivative_numeric_check="PASS",
    candidate_representation="UNVERIFIED",
    tangent_connection="UNVERIFIED",
    candidate_membership="UNVERIFIED",
    axiom_audit="PASS",
    lean_typechecked=False,
    notes=("the route declared no expected_type",),
)

#: What most routes reach: the candidate is certified RELATIVE to the compiled
#: derivative, and Lean did not additionally re-prove Ψ → DΨ. That is the
#: designed boundary (docs/trust-model.md), not a shortfall.
CERTIFIED = ProofScope(
    symbolic_derivative_numeric_check="PASS",
    candidate_representation="PROVED",
    tangent_connection="DECLARED",
    candidate_membership="PROVED",
    axiom_audit="PASS",
    functional_derivative_lean="NONE",
    lean_typechecked=True,
    # The pipeline also stamps the retained-derivative binding; a certified run
    # records BOUND (certification is strict on it).
    retained_derivative_binding="BOUND",
    notes=("the compiled representer is checked numerically, not formally",),
)

#: The target-derivative certificate as well.
COMPLETE = ProofScope(
    symbolic_derivative_numeric_check="PASS",
    candidate_representation="PROVED",
    tangent_connection="DECLARED",
    candidate_membership="PROVED",
    axiom_audit="PASS",
    functional_derivative_lean="PROVED_DECLARED_MODEL",
    lean_typechecked=True,
    # The pipeline also stamps the retained-derivative binding; a certified run
    # records BOUND (certification is strict on it).
    retained_derivative_binding="BOUND",
)

#: Alias for UNBOUND:
#: "accepted by the kernel, but the gate is not satisfied".
PARTIAL = UNBOUND

CERTIFICATE = LeanResult(
    status="VERIFIED", theorem="AutoEIF.Generated.candidate_isEIF",
    artifact_path="/tmp/x.lean", axioms=["propext", "Classical.choice"],
    certificate_sha="ab" * 32, statlean_rev="deadbeef", lean_toolchain="v4.x",
)


@pytest.fixture()
def spec_file(tmp_path):
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(MEAN), encoding="utf-8")
    return path


def _certify(monkeypatch, scope, *, lean=CERTIFICATE,
             verdict=Verdict.FORMALLY_VERIFIED):
    """Run the real pipeline, then dress the result as a certified one.

    Only the kernel call is faked. The derivation, the canonical IR, the hash
    and both numerical layers are the real ones, so the result object the exit
    logic sees is the real shape.
    """
    real = cli.run

    def fake(spec, **kw):
        kw["skip_formal"] = True
        result = real(spec, **kw)
        result.formal = lean
        result.proof_scope = scope
        result.verdict = verdict
        return result

    monkeypatch.setattr(cli, "run", fake)


def _run(spec_file, tmp_path, *extra):
    return cli.main(["derive-report", "--no-prove-target-derivative", "--spec", str(spec_file),
                     "--out-dir", str(tmp_path / "out"), "--format", "json",
                     *extra])


# ---------------------------------------------------------------------------
# The bands
# ---------------------------------------------------------------------------
def test_a_complete_certificate_exits_zero(monkeypatch, spec_file, tmp_path):
    """The one case whose meaning must NOT change: a fully connected chain."""
    _certify(monkeypatch, COMPLETE)
    assert _run(spec_file, tmp_path) == 0


def test_a_partial_certificate_does_not_exit_zero(monkeypatch, spec_file,
                                                  tmp_path):
    _certify(monkeypatch, PARTIAL)
    assert _run(spec_file, tmp_path) == 12


def test_partial_and_complete_do_not_share_an_exit_code(monkeypatch, spec_file,
                                                        tmp_path):
    """The point of the whole exercise, asserted directly.

    Same verdict, same candidate, same kernel outcome — only the scope differs,
    and that difference has to be visible to a caller that reads nothing but
    `$?`.
    """
    _certify(monkeypatch, COMPLETE)
    complete = _run(spec_file, tmp_path)
    _certify(monkeypatch, PARTIAL)
    partial = _run(spec_file, tmp_path)
    assert complete != partial


def test_require_end_to_end_turns_a_partial_chain_into_a_failure(
        monkeypatch, spec_file, tmp_path):
    _certify(monkeypatch, PARTIAL)
    code = _run(spec_file, tmp_path, "--require-end-to-end")
    assert code != 0
    assert code == 23, "an explicitly demanded chain that was not delivered is a failure"


def test_require_end_to_end_also_rejects_a_certified_run_without_the_psi_bridge(
        monkeypatch, spec_file, tmp_path):
    """The flag means what its name says, and only that.

    A certified run is exit 0 by default — the core certificate starts at the
    compiled derivative, so demanding a Lean proof of Ψ → DΨ by default would
    fail every run where the target-derivative certificate is not obtained. Asking for it explicitly is what the flag is for, and then not getting
    it is a failure.
    """
    _certify(monkeypatch, CERTIFIED)
    assert _run(spec_file, tmp_path) == 0
    assert _run(spec_file, tmp_path, "--require-end-to-end") == 23


def test_require_end_to_end_leaves_a_complete_chain_at_zero(
        monkeypatch, spec_file, tmp_path):
    _certify(monkeypatch, COMPLETE)
    assert _run(spec_file, tmp_path, "--require-end-to-end") == 0


def test_the_partial_code_is_an_incompleteness_not_a_failure():
    """12 sits with 10/11, not with 20+.

    A representer-only certificate is strictly more than a numerical pass and
    strictly less than a proof; putting it beside a refutation would be as
    misleading in the other direction.
    """
    assert cli._EXIT_PARTIAL_CERTIFICATE > cli._EXIT[Verdict.NUMERICALLY_VERIFIED_ONLY]
    assert cli._EXIT_PARTIAL_CERTIFICATE < cli._EXIT[Verdict.FORMAL_PROOF_FAILED]
    assert cli._EXIT_END_TO_END_REQUIRED >= 20
    assert cli._EXIT_SCOPE_UNAVAILABLE >= 30


def test_no_other_exit_code_changed_meaning():
    """Everything except 0 keeps exactly the status it had."""
    assert cli._EXIT == {
        Verdict.FORMALLY_VERIFIED: 0,
        Verdict.NUMERICALLY_VERIFIED_ONLY: 10,
        Verdict.FORMAL_VERIFICATION_UNSUPPORTED: 11,
        Verdict.FORMAL_PROOF_FAILED: 20,
        Verdict.NUMERICAL_VERIFICATION_FAILED: 21,
        Verdict.DERIVATION_FAILED: 22,
        Verdict.INCONSISTENT_VERIFICATION_RESULTS: 30,
    }
    # The partial, end-to-end-required and scope-unavailable codes must not collide with the verdict codes.
    new = {cli._EXIT_PARTIAL_CERTIFICATE, cli._EXIT_END_TO_END_REQUIRED,
           cli._EXIT_SCOPE_UNAVAILABLE}
    assert not (new & set(cli._EXIT.values()))


# ---------------------------------------------------------------------------
# A missing scope is a fault, and a run without a certificate is normal
# ---------------------------------------------------------------------------
def test_a_certificate_with_no_scope_is_refused(monkeypatch, spec_file,
                                                tmp_path, capsys):
    _certify(monkeypatch, None)
    code = _run(spec_file, tmp_path)
    assert code == 31
    err = capsys.readouterr().err
    assert "refusing to report" in err


def test_a_malformed_scope_is_refused(monkeypatch, spec_file, tmp_path):
    _certify(monkeypatch, {"functional_derivative_lean": "wishful thinking"})
    assert _run(spec_file, tmp_path) == 31


def test_no_certificate_at_all_is_reported_normally(spec_file, tmp_path):
    """`--no-formal` has nothing to scope; the numerical verdict still governs."""
    code = _run(spec_file, tmp_path, "--no-formal")
    assert code == cli._EXIT[Verdict.NUMERICALLY_VERIFIED_ONLY]


# ---------------------------------------------------------------------------
# What the terminal says
# ---------------------------------------------------------------------------
def test_the_terminal_states_the_undischarged_links(monkeypatch, spec_file,
                                                    tmp_path, capsys):
    _certify(monkeypatch, PARTIAL)
    _run(spec_file, tmp_path)
    err = capsys.readouterr().err

    assert "[proof scope]" in err
    flat = " ".join(err.split())
    assert "COMPILED ARTIFACT, UNCHECKED STATEMENT" in flat
    assert "open" in flat
    # The reason, named rather than implied.
    assert "NO KERNEL-CHECKED TYPED WITNESS" in flat
    assert "nothing establishes WHICH proposition was proved" in flat
    # And how to make a gate reject it.
    assert "--require-end-to-end" in flat


def test_the_terminal_says_when_the_chain_is_complete(monkeypatch, spec_file,
                                                      tmp_path, capsys):
    _certify(monkeypatch, COMPLETE)
    _run(spec_file, tmp_path)
    flat = " ".join(capsys.readouterr().err.split())
    assert "formally certified the emitted candidate" in flat
    assert "relative to that compiled derivative" in flat
    assert "COMPILED ARTIFACT, UNCHECKED STATEMENT" not in flat
    # `undischarged` still lists the declared tangent space — a modelling input,
    # not a theorem — but it must not be presented as a hole in the argument.
    assert "the candidate IS certified relative to the compiled derivative" in flat
    assert "NOT established by the kernel" not in flat


def test_the_scope_block_goes_to_stderr_so_json_stays_pipeable(
        monkeypatch, spec_file, tmp_path, capsys):
    """`--format json | jq` must keep working."""
    _certify(monkeypatch, PARTIAL)
    _run(spec_file, tmp_path)
    captured = capsys.readouterr()
    payload = json.loads(captured.out)          # raises if prose leaked in
    assert payload["verdict"] == Verdict.FORMALLY_VERIFIED
    assert "[proof scope]" not in captured.out


def test_a_rejected_artifact_never_borrows_the_accepted_headline(
        monkeypatch, spec_file, tmp_path, capsys):
    """Every `headline()` sentence opens "The Lean kernel accepted …".

    Printing it after a rejection would assert an acceptance that never
    happened, so the rejected path must not use it at all.
    """
    rejected = LeanResult(status="PROOF_FAILED", theorem="t",
                          reason="kernel rejected the generated proof")
    _certify(monkeypatch, COMPLETE, lean=rejected,
             verdict=Verdict.FORMAL_PROOF_FAILED)
    code = _run(spec_file, tmp_path)
    flat = " ".join(capsys.readouterr().err.split())

    assert code == cli._EXIT[Verdict.FORMAL_PROOF_FAILED]
    assert "no certificate was accepted" in flat
    assert "kernel accepted a proof" not in flat


# ---------------------------------------------------------------------------
# The retained-derivative binding
# ---------------------------------------------------------------------------
def _with_binding(scope, binding):
    from dataclasses import replace
    return replace(scope, retained_derivative_binding=binding)


@pytest.mark.parametrize("binding", ["NOT_RECORDED", "REFUSED"])
def test_an_unbound_derivative_never_exits_as_certified(monkeypatch, spec_file,
                                                        tmp_path, binding):
    """Every downstream link proved, but the derivative was not shown to be the
    compiled one: partial (12) by default, failure (23) when a gate asks."""
    _certify(monkeypatch, _with_binding(CERTIFIED, binding))
    assert _run(spec_file, tmp_path) == 12
    assert _run(spec_file, tmp_path, "--require-end-to-end") == 23


def test_a_template_defined_certificate_is_labelled_as_such(monkeypatch, spec_file,
                                                            tmp_path, capsys):
    """The template interpretation is certified (exit 0), and the terminal says
    which interpretation, never "relative to the compiled derivative"."""
    _certify(monkeypatch, _with_binding(CERTIFIED, "ESTIMAND_TEMPLATE_BY_DESIGN"))
    assert _run(spec_file, tmp_path) == 0
    flat = " ".join(capsys.readouterr().err.split())
    assert "TEMPLATE-DEFINED derivative" in flat
    assert "the estimand-template derivative (no compiled derivative" in flat
    assert "IS certified relative to the compiled derivative" not in flat
    assert "relative to that compiled derivative" not in flat
    # The target-derivative certificate is still not delivered.
    assert _run(spec_file, tmp_path, "--require-end-to-end") == 23
