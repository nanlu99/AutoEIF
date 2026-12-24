"""Shared assertions for adversarial (mutation) tests.

Why this module exists
----------------------
A mutation test rots into a green light that means nothing in two ways:

* the mutation is a **no-op** on the estimand at hand, so "the attack was not
  accepted" is true for a reason that has nothing to do with the verifier;
* the mutant is refused **somewhere else entirely** — the route declines, the
  toolchain is missing, the fixture never built a valid artifact — so the test
  cannot tell *"rejected for my reason"* from *"rejected for any reason"*.

The rule that closes both: **every adversarial test needs an
accepted control under identical configuration, and must verify that the
intended mutation actually occurred.** These helpers take the control's
``PipelineResult`` as an argument precisely so that it cannot be forgotten.

Each function asserts ``status != "VERIFIED"`` *and* the specific site and
reason of the refusal.
"""
from __future__ import annotations

from pathlib import Path

from autoeif.pipeline import Verdict

__all__ = [
    "MEAN_ZERO",
    "DERIVATIVE",
    "assert_mutation_is_real",
    "assert_numerically_refuted",
    "assert_lean_refused",
]

#: The mean-zero obligation ``E_P[φ] = 0``. A mutation tagged with this is
#: caught by centring alone.
MEAN_ZERO = "mean_zero"

#: The derivative identity ``⟨φ, s⟩ = dΨ(s)``. A mutation tagged with this
#: leaves ``E_P[φ] = 0`` intact, so *only* the derivative check can catch it —
#: which is what makes it the interesting half of the adversarial corpus. A
#: verifier that had quietly degraded to checking centring would pass these.
DERIVATIVE = "derivative"


def assert_mutation_is_real(mutated, honest, name: str) -> None:
    """The mutant is a different candidate from the accepted control.

    "A mutation test is only evidence if the mutation *matters*." If the
    mutant canonicalises to the honest candidate, a FAIL would be a bug and a
    PASS would be vacuous — either way the test proves nothing about the
    verifier.
    """
    assert mutated.candidate_sha, f"{name!r}: no candidate hash was recorded"
    assert mutated.candidate_sha != honest.candidate_sha, (
        f"mutation {name!r} is a NO-OP: it canonicalises to the accepted "
        f"candidate ({honest.candidate_ir}), so nothing here tests the "
        f"verifier."
    )


def assert_numerically_refuted(mutated, honest, name: str, violates: str,
                               verdict=Verdict.NUMERICAL_VERIFICATION_FAILED) -> None:
    """The numerical layer refused the mutant, on the obligation it should.

    ``violates`` is ``MEAN_ZERO`` or ``DERIVATIVE``. Naming it is what turns
    "something went wrong" into "the thing I broke is the thing that was
    caught": a ``DERIVATIVE`` mutant must still satisfy ``E_P[φ] = 0`` exactly,
    so a FAIL that came from the centring check instead would mean the mutation
    under test is not the one being detected.

    ``verdict`` is the overall verdict the FAIL must produce. Pass ``None`` only
    where a *known, separately-recorded* adjudication defect makes it something
    else; never to make an otherwise-failing case go green.
    """
    assert honest.numerical is not None and honest.numerical.status == "PASS", (
        "the accepted control did not pass, so this configuration refuses "
        "everything and a refusal of the mutant is not evidence: "
        f"{honest.numerical.to_dict() if honest.numerical else None}"
    )
    assert_mutation_is_real(mutated, honest, name)

    num = mutated.numerical
    assert num is not None, f"{name!r}: the numerical layer did not run"
    assert num.status == "FAIL", (
        f"mutation {name!r} was NOT caught: {num.to_dict()}"
    )
    assert num.n_directions == honest.numerical.n_directions, (
        f"mutation {name!r} was probed along {num.n_directions} directions but "
        f"the accepted control along {honest.numerical.n_directions}: the two "
        f"runs are not the same configuration, so the refusal is not "
        f"attributable to the mutation"
    )
    assert num.failures, f"{name!r}: FAIL with no recorded failing direction"

    if violates == MEAN_ZERO:
        assert num.max_mean_zero_error > 0, (
            f"{name!r} was declared a centring violation but E_P[φ] = 0 held; "
            f"{num.to_dict()}"
        )
        assert any("E_P[phi]" in f for f in num.failures), num.failures[:3]
    elif violates == DERIVATIVE:
        assert num.max_mean_zero_error == 0.0, (
            f"{name!r} is supposed to be a mean-zero-PRESERVING mutation, "
            f"catchable only by the derivative identity, but centring already "
            f"failed (E_P[φ] error {num.max_mean_zero_error}). Either the "
            f"mutation changed or the classification is wrong; as written the "
            f"test no longer exercises the derivative check."
        )
        assert num.max_derivative_error > 0, num.to_dict()
        assert any("dPsi/dt" in f or "<phi,s>" in f for f in num.failures), \
            num.failures[:3]
    else:                                                    # pragma: no cover
        raise AssertionError(f"unknown obligation {violates!r}")

    if verdict is not None:
        assert mutated.verdict == verdict, (
            f"{name!r}: the numerical FAIL did not reach the overall verdict "
            f"({mutated.verdict})"
        )


def assert_lean_refused(mutated, honest, name: str) -> None:
    """The FORMAL layer refused the mutant, at the kernel, for this mutation.

    Every clause rules out a way a bare ``status != "VERIFIED"`` could have
    been true without the verifier doing anything:

    * the route declined, so Lean never saw the candidate (``formal is None``);
    * the mutant took a *different* route from the control, so the two runs
      differ by more than the mutation;
    * the file Lean read did not contain the mutated candidate;
    * ``UNAVAILABLE`` — no toolchain, nothing compiled at all;
    * ``REJECTED`` — refused by the source lint before the kernel ran. That is
      a real refusal but a different one, and the routes do not emit `sorry`,
      so it would mean something else had gone wrong.
    """
    assert honest.verdict == Verdict.FORMALLY_VERIFIED, (
        "the accepted control did not obtain a certificate, so this "
        f"configuration certifies nothing: {honest.to_dict()}"
    )
    assert_mutation_is_real(mutated, honest, name)

    assert mutated.route == honest.route, (
        f"mutation {name!r} took route {mutated.route!r} but the accepted "
        f"control took {honest.route!r}; the refusal may be route selection "
        f"rather than the proof failing. "
        f"unsupported_reason={mutated.route_unsupported_reason!r}"
    )
    art = mutated.formal
    assert art is not None, (
        f"no certificate was generated for {name!r}, so the formal layer never "
        f"ruled on it: {mutated.route_unsupported_reason!r}"
    )
    if mutated.candidate_withheld:
        # Output gate: a refuted candidate is withheld and its certificate is
        # not published (generated privately, deleted); the text Lean read is
        # kept privately for exactly this kind of diagnosis.
        assert art.artifact_path == "", "a withheld candidate's certificate path was published"
        src = mutated._withheld_certificate_source
        assert src, "no private record of the certificate the kernel refused"
    else:
        src = Path(art.artifact_path).read_text(encoding="utf-8")
    assert mutated.candidate_sha in src, (
        "the artifact handed to Lean does not quote the mutated candidate's "
        "hash, so it is not established that Lean checked the mutant"
    )
    assert art.certificate_sha != honest.formal.certificate_sha, (
        "the mutant produced byte-identical Lean to the accepted control"
    )
    assert art.status == "PROOF_FAILED", (
        f"mutation {name!r}: expected the kernel to reject the generated proof, "
        f"got status={art.status!r} reason={art.reason!r}"
    )
    assert art.returncode not in (None, 0), (
        f"mutation {name!r}: lean did not run to a non-zero exit, so the "
        f"refusal did not come from the kernel (returncode={art.returncode!r}, "
        f"reason={art.reason!r})"
    )
    assert "does not check" in art.reason, art.reason
    assert mutated.verdict != Verdict.FORMALLY_VERIFIED
