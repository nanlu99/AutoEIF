"""The containment line must not invent an operator action.

`report.to_markdown` prints, for every formal result, whether the elaboration
was boxed. There are two distinct reasons it can say NO:

* a compile ran outside the box because the operator set
  `AUTOEIF_ALLOW_UNCONTAINED=1`, which is a decision by a person and belongs in
  the report; or
* no compile was attempted at all -- `UNAVAILABLE` for a missing dependency,
  `REJECTED` for an unverified toolchain -- in which case nothing was executed,
  there was nothing to contain, and nobody opted out of anything.

The line must not assert the first reason unconditionally. On the paths that
return `UNAVAILABLE` before the compiler is reached, doing so would tell the
reader an environment variable had been set that had not been set. A report
that invents an operator action is worse than one that says less, so this pins
the distinction rather than the wording of either branch.
"""
from __future__ import annotations

from autoeif import report as report_mod
from autoeif.formal.runner import LeanResult
from autoeif.formal.scope import ProofScope
from autoeif.numeric import NumericalResult
from autoeif.pipeline import PipelineResult
from autoeif.spec import ProblemSpec

OPT_OUT = "AUTOEIF_ALLOW_UNCONTAINED"


def _spec() -> ProblemSpec:
    return ProblemSpec.from_dict({
        "estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "nonparametric", "observation": ["Y"]},
    })


def _rendered(formal: LeanResult) -> str:
    out = PipelineResult(spec=_spec(), verdict="", formal=formal,
                         route="demo_route")
    # A result carrying a certificate must also carry a scope, or the reporter
    # refuses outright -- by design, and not the thing under test here. The
    # weakest scope is enough: nothing below reads any of its dimensions.
    if formal.status not in ("UNAVAILABLE", "REJECTED"):
        out.proof_scope = ProofScope()
    out.numerical = NumericalResult(status="PASS", paths=("point_mass",),
                                    laws=("two_point",), n_directions=4)
    out.candidate_latex = r"Y - \psi"
    out.candidate_ir = "(sub Y psi)"
    out.candidate_sha = "0" * 64
    return report_mod.to_markdown(out)


def _containment_line(text: str) -> str:
    hits = [ln for ln in text.splitlines() if "Elaboration containment" in ln]
    assert len(hits) == 1, f"expected exactly one containment line, got {hits}"
    return hits[0]


def test_no_compile_attempted_is_not_reported_as_an_opt_out():
    for status in ("UNAVAILABLE", "REJECTED"):
        line = _containment_line(_rendered(
            LeanResult(status=status, theorem="cert",
                       reason="the declared modules do not resolve")))
        assert OPT_OUT not in line, (
            f"the {status} result claims an opt-out nobody made: {line}")
        assert "no compile was attempted" in line, line
        assert "not an opt-out" in line, line


def test_an_actual_uncontained_compile_still_names_the_opt_out():
    """The control. Without this the test above is satisfied by deleting the
    sentence, and the operator's decision would stop being reported at all."""
    line = _containment_line(_rendered(
        LeanResult(status="VERIFIED", theorem="cert", returncode=0,
                   contained=False, containment="none")))
    assert OPT_OUT in line, line
    assert "full filesystem rights" in line, line


def test_a_contained_compile_says_yes_and_claims_nothing_further():
    line = _containment_line(_rendered(
        LeanResult(status="VERIFIED", theorem="cert", returncode=0,
                   contained=True, containment="bwrap user-namespace sandbox")))
    assert "**yes**" in line, line
    assert OPT_OUT not in line, line
    assert "no compile was attempted" not in line, line
