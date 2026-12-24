"""A shipped certificate must arrive with a statement of what it covers.

A bundle is the artifact that outlives the session: someone finds it months
later, sees `certificate.lean`, sees `FORMALLY_VERIFIED`, and concludes that
the EIF of their estimand was proved. For most routes that conclusion is wrong
— a representer route never defines Ψ in Lean at all — and the only thing
standing between the reader and that mistake is the recorded `ProofScope`.

So these tests assert the two halves of that guarantee:

* when a scope exists it is carried into `manifest.json` *and* spelled out in
  `REPRODUCE.md`, undischarged links included; and
* when a certificate would be shipped without one, `write_bundle` **refuses**,
  before writing a single file.

The scope is attached to the result directly rather than measured through Lean,
so the guarantee is tested even where no toolchain is installed — and so this
file does not depend on which module ends up populating `proof_scope`.
"""
from __future__ import annotations

import hashlib
import json

import pytest

from autoeif.bundle import write_bundle
from autoeif.formal.runner import LeanResult
from autoeif.formal.scope import SCOPE_CONTRACT_VERSION, ProofScope, ScopeError
from autoeif.pipeline import Verdict, run
from autoeif.spec import ProblemSpec

MEAN_SPEC = {
    "estimand": {"kind": "mean", "of": "Y"},
    "model": {"kind": "nonparametric", "observation": ["Y"]},
}

#: What the representer routes actually establish: the kernel accepted a
#: theorem about this candidate, but Ψ was never defined in Lean, so the chain
#: to the declared estimand is open at its first link.
# NOTE. A route that supplies its own representer and never defines Ψ in Lean is
# not "partial" (`docs/trust-model.md`): the core certificate starts at the
# compiled derivative, so a route with a
# bound statement, a clean axiom audit, a proved representation and membership,
# and a declared tangent space IS certified *relative to the compiled derivative*
# (`certified_eif_relative_to_compiled_derivative == True`).
#
# A genuinely partial certificate is one where a link Lean is actually
# responsible for is missing. The sharpest case is an artifact the kernel
# accepted whose statement was never bound to the declared one.
PARTIAL = ProofScope(
    candidate_representation="PROVED",
    tangent_connection="DECLARED",
    candidate_membership="PROVED",
    axiom_audit="PASS",
    notes=("The representer was emitted by Python and checked numerically.",),
    # The kernel accepted *something*; no typed witness bound it to the declared
    # statement, so nothing established *what*. The scope contract refuses to let the
    # dimensions above be read as a certificate on that basis.
    lean_typechecked=False,
)

#: What the library-adapter and constant routes establish: every link closed.
FULL = ProofScope(
    candidate_representation="PROVED",
    tangent_connection="DECLARED",
    candidate_membership="PROVED",
    # Present and recorded, but NOT what makes this certified: the optional Lean
    # proof of Ψ → DΨ plays no part in the decision.
    functional_derivative_lean="PROVED_NAMED_PATH_CLASS",
    # A RECORDED scope, so it carries the two facts the PIPELINE stamps
    # from the run rather than from the route: the kernel accepted the
    # artifact with a clean axiom audit, and a typed witness bound the
    # headline theorem to its declared statement. Without them, the scope contract
    # makes every value above unreachable — an unbound artifact records
    # nothing but weakest values, whatever its route declared. The pipeline
    # also stamps the retained-derivative binding; a certified run records
    # BOUND (certification is strict on it).
    lean_typechecked=True,
    axiom_audit="PASS",
    retained_derivative_binding="BOUND",
)


def _result(tmp_path, *, scope, certificate=True,
            verdict=Verdict.FORMALLY_VERIFIED):
    """A real derived result, dressed with a certificate and a scope.

    The derivation is real (so the bundle has a genuine candidate, IR and
    hash); only the Lean outcome is synthesised, because what is under test is
    the bundle's bookkeeping, not the kernel.
    """
    spec = ProblemSpec.from_dict(MEAN_SPEC)
    spec.validate()
    result = run(spec, artifact_dir=tmp_path / "lean", skip_formal=True)
    if certificate:
        cert = tmp_path / "cert.lean"
        cert.write_text("theorem autoeif_certificate : True := trivial\n",
                        encoding="utf-8")
        result.formal = LeanResult(
            status="VERIFIED",
            theorem="AutoEIF.Generated.autoeif_certificate",
            artifact_path=str(cert),
            axioms=["propext", "Classical.choice", "Quot.sound"],
            certificate_sha=hashlib.sha256(cert.read_bytes()).hexdigest(),
            statlean_rev="statlean-test-rev",
            lean_toolchain="leanprover/lean4:test",
        )
        result.verdict = verdict
    result.proof_scope = scope
    return result


def _manifest(tmp_path):
    return json.loads((tmp_path / "bundle" / "manifest.json").read_text())


def _reproduce(tmp_path):
    return (tmp_path / "bundle" / "REPRODUCE.md").read_text(encoding="utf-8")


# --- the scope reaches the manifest ------------------------------------

def test_manifest_carries_every_dimension_of_the_scope(tmp_path):
    m = write_bundle(_result(tmp_path, scope=PARTIAL), tmp_path / "bundle",
                     spec_dict=MEAN_SPEC, pdf=False)

    assert m.proof_scope is not None
    # Against `to_dict()`, not `explain()`: the latter is prose and stringifies
    # booleans, so comparing a manifest value to it would test the renderer.
    wire = PARTIAL.to_dict()
    for name, _value, _prose in PARTIAL.explain():
        assert name in m.proof_scope, name
        assert m.proof_scope[name] == wire[name], name
    # Every dimension, not merely the ones `explain()` chose to narrate.
    for name, value in wire.items():
        assert m.proof_scope[name] == value, name
    assert m.proof_scope["notes"] == list(PARTIAL.notes)
    assert m.scope_contract_version == SCOPE_CONTRACT_VERSION
    assert m.proof_scope["contract_version"] == SCOPE_CONTRACT_VERSION

    # …and it survives the round trip to disk, which is what a reader sees.
    on_disk = _manifest(tmp_path)
    assert on_disk["proof_scope"] == m.proof_scope
    assert on_disk["certified_eif_relative_to_compiled_derivative"] is False


def test_a_fully_connected_scope_is_recorded_as_such(tmp_path):
    m = write_bundle(_result(tmp_path, scope=FULL), tmp_path / "bundle",
                     spec_dict=MEAN_SPEC, pdf=False)
    assert m.certified_eif_relative_to_compiled_derivative is True
    assert _manifest(tmp_path)["certified_eif_relative_to_compiled_derivative"] is True


def test_the_headline_claim_is_recomputed_not_taken_from_the_payload(tmp_path):
    """A serialised scope asserting the conclusion must not be believed.

    `certified_eif_relative_to_compiled_derivative` is derived data. If it travelled from the wire
    into the manifest, an edited artifact could claim a completeness its own
    five dimensions contradict — so follow it the whole way, from a lying
    payload through `from_dict` to the bytes on disk.
    """
    lying = dict(PARTIAL.to_dict(), certified_eif_relative_to_compiled_derivative=True)
    assert lying["certified_eif_relative_to_compiled_derivative"] is True
    scope = ProofScope.from_dict(lying)
    assert scope.certified_eif_relative_to_compiled_derivative is False

    m = write_bundle(_result(tmp_path, scope=scope), tmp_path / "bundle",
                     spec_dict=MEAN_SPEC, pdf=False)
    assert m.certified_eif_relative_to_compiled_derivative is False
    assert _manifest(tmp_path)["certified_eif_relative_to_compiled_derivative"] is False
    assert _manifest(tmp_path)["proof_scope"]["certified_eif_relative_to_compiled_derivative"] is False


# --- the scope reaches the human-readable file --------------------------

def test_reproduce_md_states_every_undischarged_connection(tmp_path):
    write_bundle(_result(tmp_path, scope=PARTIAL), tmp_path / "bundle",
                 spec_dict=MEAN_SPEC, pdf=False)
    text = _reproduce(tmp_path)

    assert PARTIAL.headline() in text
    undischarged = PARTIAL.undischarged()
    assert undischarged, "the fixture must have something left open"
    for item in undischarged:
        assert item in text, f"REPRODUCE.md omits: {item}"
    # The route's own caveats are surfaced too.
    for note in PARTIAL.notes:
        assert note in text
    # And the reader is told, in one word, whether the chain closed.
    assert "**no**" in text
    assert "does **not** mean" in text


def test_reproduce_md_does_not_overstate_a_partial_certificate(tmp_path):
    """The prose must not read as a complete proof of the declared estimand."""
    write_bundle(_result(tmp_path, scope=PARTIAL), tmp_path / "bundle",
                 spec_dict=MEAN_SPEC, pdf=False)
    text = _reproduce(tmp_path)

    # The substance, by the objects it is about, not a literal phrase such as
    # "NOT a complete proof", which passes on any file containing those words
    # and fails on a rewrite that makes the point more precisely.
    assert "**no**" in text, "the certified question must be answered, and answered no"
    assert PARTIAL.headline() in text
    assert "UNCHECKED STATEMENT" in text, (
        "a partial certificate must name WHY it is partial, not merely decline "
        "the strong claim")
    # And it must not make the strong claim in any of its spellings.
    # NB: the blacklist may not contain "Lean verified the whole derivation".
    # REPRODUCE.md QUOTES that sentence in order to forbid it — "it is what
    # would license the words ... which must not be used without it" — so
    # banning the string would punish the document for being explicit. Ban the
    # claims that would only ever appear as assertions.
    for overclaim in (
        "efficient influence function of the DECLARED estimand",
        "complete proof that the candidate is the EIF",
    ):
        assert overclaim not in text, overclaim


def test_reproduce_md_makes_the_strong_claim_only_when_earned(tmp_path):
    write_bundle(_result(tmp_path, scope=FULL), tmp_path / "bundle",
                 spec_dict=MEAN_SPEC, pdf=False)
    text = _reproduce(tmp_path)

    assert FULL.headline() in text
    assert "**yes**" in text
    # Even a complete chain reports what rests on the model rather than a
    # theorem: T here is DECLARED, not derived.
    for item in FULL.undischarged():
        assert item in text


# --- a certificate with no scope is refused -----------------------------

def test_certificate_without_a_scope_is_refused(tmp_path):
    with pytest.raises(ScopeError):
        write_bundle(_result(tmp_path, scope=None), tmp_path / "bundle",
                     spec_dict=MEAN_SPEC, pdf=False)


def test_the_refusal_leaves_no_partial_bundle(tmp_path):
    """Refusing after writing half a bundle would ship the thing anyway."""
    out = tmp_path / "bundle"
    with pytest.raises(ScopeError):
        write_bundle(_result(tmp_path, scope=None), out,
                     spec_dict=MEAN_SPEC, pdf=False)
    assert not out.exists()


def test_a_failed_proof_attempt_also_needs_a_scope(tmp_path):
    """Lean source is shipped for a failed attempt too, so it needs coverage."""
    r = _result(tmp_path, scope=None, verdict=Verdict.FORMAL_PROOF_FAILED)
    r.formal.status = "PROOF_FAILED"
    with pytest.raises(ScopeError):
        write_bundle(r, tmp_path / "bundle", spec_dict=MEAN_SPEC, pdf=False)


def test_a_malformed_scope_is_refused_rather_than_downgraded(tmp_path):
    """An unknown value must not quietly read as "not established"."""
    bad = dict(PARTIAL.to_dict(), tangent_connection="totally_proved")
    with pytest.raises(ScopeError):
        write_bundle(_result(tmp_path, scope=bad), tmp_path / "bundle",
                     spec_dict=MEAN_SPEC, pdf=False)


def test_a_scope_from_a_different_contract_version_is_refused(tmp_path):
    """Values whose meaning may have changed are not reinterpreted silently."""
    stale = dict(PARTIAL.to_dict(),
                 contract_version=SCOPE_CONTRACT_VERSION + 1)
    with pytest.raises(ScopeError):
        write_bundle(_result(tmp_path, scope=stale), tmp_path / "bundle",
                     spec_dict=MEAN_SPEC, pdf=False)


# --- no certificate ------------------------------------------------------

def test_a_bundle_with_no_certificate_says_it_establishes_nothing(tmp_path):
    m = write_bundle(_result(tmp_path, scope=None, certificate=False),
                     tmp_path / "bundle", spec_dict=MEAN_SPEC, pdf=False)

    assert m.proof_scope is None
    assert m.certified_eif_relative_to_compiled_derivative is False
    text = _reproduce(tmp_path)
    assert "no Lean certificate" in text
    assert "does **not** mean" in text


@pytest.mark.parametrize("scope", [PARTIAL, FULL])
def test_the_bundle_and_the_report_state_the_same_coverage(tmp_path, scope):
    """The archive and the document a reader opens must not disagree.

    Both read the scope the pipeline recorded, and both ask
    `ProofScope.certified_eif_relative_to_compiled_derivative` rather than re-deriving the rule. If
    one of them ever grew its own notion of "verified", a bundle could ship a
    manifest and a report that contradict each other.
    """
    from autoeif.report import resolve_scope

    result = _result(tmp_path, scope=scope)
    m = write_bundle(result, tmp_path / "bundle", spec_dict=MEAN_SPEC,
                     pdf=False)

    from_report = resolve_scope(result)
    assert from_report is not None
    assert m.certified_eif_relative_to_compiled_derivative is from_report.certified_eif_relative_to_compiled_derivative
    assert m.proof_scope == from_report.to_dict()

    # The report's own JSON carries it too, under the same contract version.
    payload = json.loads((tmp_path / "bundle" / "report.json").read_text())
    assert payload["proof_scope"]["contract_version"] == SCOPE_CONTRACT_VERSION
