"""End-to-end verification pipeline, including adversarial mutation tests.

The mutation tests are the most important thing here. A verifier that accepts
everything is worthless, so for each supported case the tests deliberately corrupt the
candidate and assert that the system *refuses* to certify it. If one of these
ever starts passing, the verification layer has stopped verifying.

Every mutation test below pairs with an **accepted control under identical
configuration** (the ``*_baseline`` fixtures) and asserts the refusal happened
at the intended site, for the intended reason — see ``tests/_adversarial.py``
for why bare ``status != "VERIFIED"`` is not enough.
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest
from _adversarial import (
    DERIVATIVE,
    MEAN_ZERO,
    assert_lean_refused,
    assert_numerically_refuted,
)

from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.prelude_pin import binding_heads
from autoeif.ir import (
    Add,
    Const,
    Expectation,
    Mul,
    Obs,
    Pow,
    candidate_hash,
    from_sympy,
    serialize,
)
from autoeif.pipeline import Verdict, run
from autoeif.spec import ProblemSpec, SpecError

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)

CONST_SPEC = {
    "estimand": {"kind": "constant", "value": 1},
    "model": {"kind": "nonparametric", "observation": ["Y"]},
}
MEAN_SPEC = {
    "estimand": {"kind": "mean", "of": "Y"},
    "model": {"kind": "nonparametric", "observation": ["Y"]},
}
VARIANCE_SPEC = {
    "estimand": {"kind": "variance", "of": "Y"},
    "model": {"kind": "nonparametric", "observation": ["Y"]},
}


def _variance_candidate():
    """φ = (Y − E[Y])² − Var(Y), in the canonical expanded form AutoEIF emits."""
    c = Obs("Y")
    mc = Expectation(c)
    h = Add((Pow(c, 2), Mul((Const(Fraction(-2)), mc, c)), Pow(mc, 2)))
    return Add((Pow(c, 2), Mul((Const(Fraction(-2)), mc, c)), Pow(mc, 2),
                Mul((Const(Fraction(-1)), Expectation(h)))))


def _spec(d):
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


# ---------------------------------------------------------------------------
# Canonical IR
# ---------------------------------------------------------------------------
def test_ir_hash_is_order_invariant_but_content_sensitive():
    a = Add((Obs("Y"), Const(Fraction(1))))
    b = Add((Const(Fraction(1)), Obs("Y")))
    c = Add((Obs("Y"), Const(Fraction(2))))
    assert candidate_hash(a) == candidate_hash(b)
    assert candidate_hash(a) != candidate_hash(c)


def test_ir_round_trip_is_stable():
    """Serialising a node twice gives identical text and hash."""
    node = Add((Obs("Y"), Mul((Const(Fraction(-1)), Expectation(Obs("Y"))))))
    assert serialize(node) == serialize(node)
    assert candidate_hash(node) == candidate_hash(node)


def test_ir_rejects_unmodelled_constructs():
    import sympy as sp

    from autoeif.ir import UnsupportedConstruct

    with pytest.raises(UnsupportedConstruct,
                       match="function 'sin' is not a declared nuisance"):
        from_sympy(sp.sin(sp.Symbol("Y_star")))


def test_ir_rejects_free_integration_variable():
    """A candidate still depending on an unstarred RV is a derivation bug."""
    import sympy as sp

    from autoeif.ir import UnsupportedConstruct

    with pytest.raises(
            UnsupportedConstruct,
            match="neither a starred observation coordinate nor a declared "
                  "scalar parameter"):
        from_sympy(sp.Symbol("Y"))


# ---------------------------------------------------------------------------
# Safe input parser
# ---------------------------------------------------------------------------
def test_spec_requires_a_model():
    with pytest.raises(SpecError, match="model"):
        ProblemSpec.from_dict({"estimand": {"kind": "mean", "of": "Y"}})


def test_spec_rejects_float_constants():
    with pytest.raises(SpecError, match="exact rational"):
        ProblemSpec.from_dict({
            "estimand": {"kind": "constant", "value": 0.5},
            "model": {"kind": "nonparametric", "observation": ["Y"]},
        })


def test_spec_rejects_non_identifier_coordinates():
    with pytest.raises(SpecError, match="must be a plain identifier"):
        ProblemSpec.from_dict({
            "estimand": {"kind": "mean", "of": "Y"},
            "model": {"kind": "nonparametric", "observation": ["import os"]},
        })


def test_spec_rejects_estimand_referencing_absent_coordinate():
    s = ProblemSpec.from_dict({
        "estimand": {"kind": "mean", "of": "W"},
        "model": {"kind": "nonparametric", "observation": ["Y"]},
    })
    with pytest.raises(SpecError, match="absent"):
        s.validate()


# ---------------------------------------------------------------------------
# Numerical layer: correct candidates survive
# ---------------------------------------------------------------------------
def test_constant_candidate_passes_numerically(tmp_path):
    r = run(_spec(CONST_SPEC), artifact_dir=tmp_path, skip_formal=True)
    assert r.numerical.status == "PASS", r.numerical.failures
    assert r.numerical.max_derivative_error == 0.0
    assert r.candidate_ir == "(const 0/1)"


def test_mean_candidate_passes_numerically(tmp_path):
    r = run(_spec(MEAN_SPEC), artifact_dir=tmp_path, skip_formal=True)
    assert r.numerical.status == "PASS", r.numerical.failures
    assert r.numerical.n_directions > 0


# ---------------------------------------------------------------------------
# MUTATION TESTS — wrong candidates must be rejected
#
# Each mutation declares WHICH obligation it breaks. That is the difference
# between "the verifier said no" and "the verifier said no because of the thing
# I broke": a DERIVATIVE mutant keeps E_P[φ] = 0 exactly, so if the centring
# check is what fires, the derivative identity is no longer being exercised and
# the test has silently stopped covering it.
# ---------------------------------------------------------------------------
_MEAN_MUTATIONS = {
    # φ = −(Y − E[Y]): wrong sign. Still mean-zero.
    "wrong_sign": (Add((Mul((Const(Fraction(-1)), Obs("Y"))), Expectation(Obs("Y")))),
                   DERIVATIVE),
    # φ = Y: centring term dropped
    "missing_centering": (Obs("Y"), MEAN_ZERO),
    # φ = Y − E[Y] + 1: spurious constant
    "extra_constant": (Add((Obs("Y"),
                            Mul((Const(Fraction(-1)), Expectation(Obs("Y")))),
                            Const(Fraction(1)))), MEAN_ZERO),
    # φ = 2(Y − E[Y]): wrong scale. Still mean-zero.
    "wrong_scale": (Mul((Const(Fraction(2)),
                         Add((Obs("Y"),
                              Mul((Const(Fraction(-1)), Expectation(Obs("Y"))))))))
                    , DERIVATIVE),
}


@pytest.fixture(scope="module")
def mean_numeric_baseline(tmp_path_factory):
    """Accepted control for the numerical mean mutations.

    Same spec, same layer, same settings as the mutants — only the candidate
    differs. Without it, every mutation test below would also pass on a
    configuration that refuses everything.
    """
    return run(_spec(MEAN_SPEC),
               artifact_dir=tmp_path_factory.mktemp("mean-num-ok"),
               skip_formal=True)


@pytest.mark.parametrize("name,mutant,violates",
                         [(k, m, v) for k, (m, v) in sorted(_MEAN_MUTATIONS.items())])
def test_numerical_verifier_rejects_mutated_mean_candidates(
        name, mutant, violates, tmp_path, mean_numeric_baseline):
    r = run(_spec(MEAN_SPEC), artifact_dir=tmp_path, skip_formal=True,
            candidate_override=mutant)
    assert_numerically_refuted(r, mean_numeric_baseline, name, violates)


_CONST_MUTATIONS = {
    "nonzero_constant": (Const(Fraction(1)), MEAN_ZERO),
    "negative_constant": (Const(Fraction(-3)), MEAN_ZERO),
    "depends_on_obs": (Obs("Y"), MEAN_ZERO),
}


@pytest.fixture(scope="module")
def const_numeric_baseline(tmp_path_factory):
    """Accepted control for the numerical constant-functional mutations."""
    return run(_spec(CONST_SPEC),
               artifact_dir=tmp_path_factory.mktemp("const-num-ok"),
               skip_formal=True)


@pytest.mark.parametrize("name,mutant,violates",
                         [(k, m, v) for k, (m, v) in sorted(_CONST_MUTATIONS.items())])
def test_numerical_verifier_rejects_mutated_constant_candidates(
        name, mutant, violates, tmp_path, const_numeric_baseline):
    r = run(_spec(CONST_SPEC), artifact_dir=tmp_path, skip_formal=True,
            candidate_override=mutant)
    assert_numerically_refuted(r, const_numeric_baseline, name, violates)


# ---------------------------------------------------------------------------
# Formal layer (requires Lean)
#
# The `*_formal_baseline` fixtures are the ACCEPTED CONTROLS. Each runs the
# honest candidate through the same `run(...)` call the mutants use and asserts
# a certificate really was obtained; every adversarial test below compares
# against it, so none of them can pass on a configuration that certifies
# nothing. Lean elaboration dominates the wall clock, so they are module-scoped.
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def const_formal_baseline(tmp_path_factory):
    r = run(_spec(CONST_SPEC), artifact_dir=tmp_path_factory.mktemp("const-ok"))
    assert r.verdict == Verdict.FORMALLY_VERIFIED, r.to_dict()
    return r


@pytest.fixture(scope="module")
def mean_formal_baseline(tmp_path_factory):
    r = run(_spec(MEAN_SPEC), artifact_dir=tmp_path_factory.mktemp("mean-ok"))
    assert r.verdict == Verdict.FORMALLY_VERIFIED, r.to_dict()
    return r


@lean_available
def test_constant_functional_is_formally_verified(const_formal_baseline):
    """The headline end-to-end case: spec in, Lean certificate out."""
    r = const_formal_baseline
    assert r.formal.status == "VERIFIED"
    assert r.formal.axioms == ["propext", "Classical.choice", "Quot.sound"]
    assert not any("sorryAx" in a for a in r.formal.axioms)
    assert r.route == "constant_functional_full_tangent"
    # The artifact exists and quotes the candidate hash that the report shows.
    src = Path(r.formal.artifact_path).read_text()
    assert r.candidate_sha in src
    assert "sorry" not in src
    # BOTH structural equations elaborated outside the artifact. Asserted
    # rather than left incidental: the verdict requires both, so a silent
    # regression in either one would show up here as a verdict change with no
    # test naming the cause. `derivative_bound` is the type-ascription binding
    # that pins WHICH functional `derivative_is_zero` differentiates.
    assert r.formal.candidate_bound is True, r.formal.to_dict()
    assert r.formal.derivative_bound is True, r.formal.to_dict()
    assert r.proof_scope.certified_eif_relative_to_compiled_derivative is True


def test_a_wrong_constant_candidate_is_refused_at_route_selection_and_says_why():
    """Route selection refuses φ ≢ 0 for a constant functional, by name.

    The two refusals happen at different layers, so each has its own test. The
    control and the attack differ only in the candidate.
    """
    from autoeif.formal.routes import ConstantFunctionalFullTangent

    spec = _spec(CONST_SPEC)
    route = ConstantFunctionalFullTangent()
    assert route.applies(spec, Const(Fraction(0)))        # accepted control
    assert not route.applies(spec, Const(Fraction(1)))    # the attack
    assert "must be identically zero" in route.why_not(spec, Const(Fraction(1)))


@lean_available
def test_mutated_constant_candidate_is_not_formally_verified(
        tmp_path, const_formal_baseline):
    """A corrupted candidate must not obtain a certificate.

    Asserting only `verdict != FORMALLY_VERIFIED` and `formal is None or
    status != "VERIFIED"` would be equally true when the spec fails to build,
    when no route is encoded for the family, or when Lean is absent. Nor does
    φ ≡ 1 fail the `mean_zero` obligation of a generated proof: **no proof is
    generated at all** — the route declines first, and `formal is None` would
    pass for that reason.

    So: pin the layer. No route accepts it, no artifact is written, and the
    recorded reason is the constant route's own precondition rather than the
    other routes' "wrong estimand kind". The claim that the Lean proof fails too is
    `test_a_forced_constant_certificate_does_not_check`, which reaches Lean.
    """
    r = run(_spec(CONST_SPEC), artifact_dir=tmp_path,
            candidate_override=Const(Fraction(1)))
    assert r.candidate_sha != const_formal_baseline.candidate_sha
    assert r.verdict != Verdict.FORMALLY_VERIFIED
    assert r.formal is None, (
        f"a certificate was generated for a candidate no route accepts: "
        f"{r.formal.to_dict() if r.formal else None}"
    )
    assert r.route == ""
    assert ("constant_functional_full_tangent: candidate for a constant "
            "functional must be identically zero") in r.route_unsupported_reason


@lean_available
@pytest.mark.slow
def test_a_forced_constant_certificate_does_not_check(tmp_path):
    """Drive the constant route past its own precondition: Lean must refuse.

    The pipeline never reaches Lean for a wrong constant candidate, so without
    this nothing establishes that the *proof* is sensitive to the candidate at
    all — the Python-side guard would be the only thing between a wrong
    candidate and a certificate, which is the self-certification the
    architecture exists to prevent.

    Accepted control under identical configuration: the same route, the same
    spec and the same runner, with the honest candidate: control
    VERIFIED, both attacks PROOF_FAILED with returncode 1.
    """
    from autoeif.formal.routes import ConstantFunctionalFullTangent
    from autoeif.formal.runner import check_artifact

    spec = _spec(CONST_SPEC)
    route = ConstantFunctionalFullTangent()

    good = route.generate(spec, Const(Fraction(0)))
    ok = check_artifact(good.source, good.theorem_name, tmp_path / "ok.lean",
                        expected_type=good.expected_type, timeout=1800,
                        statement_names=binding_heads(good.candidate_binding))
    assert ok.status == "VERIFIED", ok.to_dict()
    assert ok.type_checked

    bad = route.generate(spec, Const(Fraction(1)))
    assert bad.source != good.source, "the mutation never reached the Lean text"
    res = check_artifact(bad.source, bad.theorem_name, tmp_path / "bad.lean",
                         expected_type=bad.expected_type, timeout=1800,
                         statement_names=binding_heads(bad.candidate_binding))
    assert res.status == "PROOF_FAILED", res.to_dict()
    assert res.returncode not in (None, 0), (
        "lean did not run to a non-zero exit, so the refusal is not the kernel's"
    )
    assert "does not check" in res.reason


@lean_available
@pytest.mark.slow
def test_a_constant_certificate_that_differentiates_another_functional_is_refused(
        tmp_path):
    """The constant route's DERIVATIVE binding has to discriminate.

    `derivative_is_zero` carries the functional it differentiates in its *type*,
    and the headline's expected type names only its `.derivative` projection —
    so an artifact that differentiated some other constant satisfies the
    expected type unnoticed: the route's strongest optional claim would
    be internally named rather than externally bound.

    The binding closes it with a type ascription, and a binding with no refusal
    test would be vacuous. So the mutation here is the one the ascription is supposed to catch and NOTHING
    ELSE catches: the artifact stays internally consistent (`derivative_spec`
    proves by `simp` for any constant), the headline still elaborates, and the
    candidate equation is untouched. Only the derivative binding can refuse it.

    Accepted control under identical configuration: same route, same spec, same
    runner, unmutated source.
    """
    from autoeif.formal.routes import ConstantFunctionalFullTangent
    from autoeif.formal.runner import check_artifact

    spec = _spec(CONST_SPEC)
    route = ConstantFunctionalFullTangent()
    good = route.generate(spec, Const(Fraction(0)))

    ok = check_artifact(good.source, good.theorem_name, tmp_path / "ok.lean",
                        expected_type=good.expected_type,
                        candidate_binding=good.candidate_binding, timeout=1800)
    assert ok.status == "VERIFIED", ok.to_dict()
    assert ok.candidate_bound and ok.derivative_bound, ok.to_dict()

    # Differentiate a DIFFERENT constant. `(1 : ℝ)` is the declared estimand
    # value, so this is the swap the ascription must notice.
    mutated = good.source.replace(
        "(fun _ => (1 : ℝ))", "(fun _ => (2 : ℝ))")
    assert mutated != good.source, "the mutation never reached the Lean text"

    # STEP 1 -- the mutant with ONLY the candidate equation. It must VERIFY,
    # with the candidate bound and the derivative recorded as unbound. This is
    # what makes step 2 a discriminating control rather than a tautology:
    # `derivative_bound=False` is also the DEFAULT on
    # every rejection before or during the audit, so asserting it alone would
    # pass against a mutant that failed to compile, a broken driver, or a
    # missing toolchain -- none of which is the ascription doing its job.
    half = check_artifact(mutated, good.theorem_name, tmp_path / "half.lean",
                          expected_type=good.expected_type,
                          candidate_binding=(good.candidate_binding[0],),
                          timeout=1800,
                          statement_names=binding_heads(good.candidate_binding))
    assert half.status == "VERIFIED", half.to_dict()
    assert half.candidate_bound is True, half.to_dict()
    assert half.derivative_bound is False, half.to_dict()

    # STEP 2 -- the same mutant with BOTH equations. The only thing that has
    # changed is the derivative equation, so a refusal here is the ascription's.
    res = check_artifact(mutated, good.theorem_name, tmp_path / "bad.lean",
                         expected_type=good.expected_type,
                         candidate_binding=good.candidate_binding, timeout=1800)
    assert res.status != "VERIFIED", (
        "a certificate differentiating a functional other than the declared "
        "estimand was accepted with the derivative equation present, so the "
        "ascription established nothing and 'relative to the compiled "
        "derivative' is unearned: " + str(res.to_dict()))
    assert res.derivative_bound is False


@lean_available
def test_nonparametric_mean_is_formally_verified(mean_formal_baseline):
    """Ψ(P) = E_P[Y], certified through a non-circular derivative.

    `dψ(g) = ⟪Y, g⟫` is built from the estimand, never from the candidate, so
    the theorem has real content rather than being true by construction.
    """
    r = mean_formal_baseline
    assert r.formal.status == "VERIFIED"
    assert r.formal.axioms == ["propext", "Classical.choice", "Quot.sound"]
    assert r.route == "representer_full_tangent"
    src = Path(r.formal.artifact_path).read_text()
    assert r.candidate_sha in src
    # The derivative must be built from the representer h, not from the candidate.
    assert "innerSL ℝ (hh.toLp (hRepr P Y))" in src
    assert "hRepr" in src


@lean_available
@pytest.mark.parametrize("name,mutant",
                         [(k, m) for k, (m, _v) in sorted(_MEAN_MUTATIONS.items())])
def test_mutated_mean_candidates_fail_the_generated_lean_proof(
        name, mutant, tmp_path, mean_formal_baseline):
    """Corrupted candidates must fail the FORMAL layer too, not just numerics.

    This is what distinguishes a real certificate from a rubber stamp: the
    generated proof is attempted against the mutated candidate and must not
    check. `assert_lean_refused` pins *where* it failed — same route as the
    accepted control, an artifact really was written and quotes the mutant's
    own hash, and `lean` exited non-zero. So the refusal is the kernel's, not
    the route selector's, not a missing toolchain, and not the source lint.
    """
    r = run(_spec(MEAN_SPEC), artifact_dir=tmp_path, candidate_override=mutant)
    assert_lean_refused(r, mean_formal_baseline, name)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def test_report_contains_required_fields(tmp_path):
    from autoeif.report import to_json, to_markdown

    r = run(_spec(CONST_SPEC), artifact_dir=tmp_path, skip_formal=True)
    md = to_markdown(r)
    for needle in ("Overall verdict", "Estimand", "Model", "Canonical representation",
                   "Candidate SHA-256", "Numerical verification", "Formal verification"):
        assert needle in md
    import json as _json
    payload = _json.loads(to_json(r))
    assert payload["candidate"]["sha256"] == r.candidate_sha
    assert payload["verdict"] == r.verdict


def test_numerical_pass_alone_never_reads_as_formally_verified(tmp_path):
    r = run(_spec(MEAN_SPEC), artifact_dir=tmp_path, skip_formal=True)
    assert r.numerical.status == "PASS"
    assert r.verdict == Verdict.NUMERICALLY_VERIFIED_ONLY
    from autoeif.report import to_markdown
    assert "FORMALLY_VERIFIED" not in to_markdown(r).split("## Formal")[0]


# ---------------------------------------------------------------------------
# Variance: a functional that is genuinely NONLINEAR in P
# ---------------------------------------------------------------------------
def test_variance_candidate_passes_numerically(tmp_path):
    """Var is quadratic in P, so a forward difference carries O(h) truncation
    error. The verifier must use central differences (exact for a quadratic
    functional) rather than a loosened tolerance."""
    r = run(_spec(VARIANCE_SPEC), artifact_dir=tmp_path, skip_formal=True)
    assert r.numerical.status == "PASS", r.numerical.failures
    assert r.numerical.converged


@pytest.fixture(scope="module")
def variance_numeric_baseline(tmp_path_factory):
    """Accepted control for the numerical variance mutations."""
    return run(_spec(VARIANCE_SPEC),
               artifact_dir=tmp_path_factory.mktemp("var-num-ok"),
               skip_formal=True)


@pytest.fixture(scope="module")
def variance_formal_baseline(tmp_path_factory):
    r = run(_spec(VARIANCE_SPEC), artifact_dir=tmp_path_factory.mktemp("var-ok"))
    assert r.verdict == Verdict.FORMALLY_VERIFIED, r.to_dict()
    return r


@lean_available
def test_variance_is_formally_verified(variance_formal_baseline):
    """A nonlinear functional, via the SAME representer route as the
    mean — evidence the schema generalises rather than hard-coding examples."""
    r = variance_formal_baseline
    assert r.formal.axioms == ["propext", "Classical.choice", "Quot.sound"]
    assert r.route == "representer_full_tangent"


_VARIANCE_MUTATIONS = {
    "drop_centering": (Add((Pow(Obs("Y"), 2),
                            Mul((Const(Fraction(-2)), Expectation(Obs("Y")), Obs("Y"))),
                            Pow(Expectation(Obs("Y")), 2))), MEAN_ZERO),
    # Both of these preserve E_P[φ] = 0 exactly, so the derivative identity is
    # the only thing that can catch them — the point of a nonlinear functional.
    "wrong_sign": (Mul((Const(Fraction(-1)), _variance_candidate())), DERIVATIVE),
    "extra_constant": (Add((_variance_candidate(), Const(Fraction(1)))), MEAN_ZERO),
    "wrong_scale": (Mul((Const(Fraction(3)), _variance_candidate())), DERIVATIVE),
}


@pytest.mark.parametrize("name,mutant,violates",
                         [(k, m, v) for k, (m, v) in sorted(_VARIANCE_MUTATIONS.items())])
def test_numerical_verifier_rejects_mutated_variance_candidates(
        name, mutant, violates, tmp_path, variance_numeric_baseline):
    r = run(_spec(VARIANCE_SPEC), artifact_dir=tmp_path, skip_formal=True,
            candidate_override=mutant)
    assert_numerically_refuted(r, variance_numeric_baseline, name, violates)


@lean_available
@pytest.mark.parametrize("name,mutant",
                         [(k, m) for k, (m, _v) in sorted(_VARIANCE_MUTATIONS.items())])
def test_mutated_variance_candidates_fail_the_generated_lean_proof(
        name, mutant, tmp_path, variance_formal_baseline):
    r = run(_spec(VARIANCE_SPEC), artifact_dir=tmp_path, candidate_override=mutant)
    assert_lean_refused(r, variance_formal_baseline, name)


def test_inconsistency_between_layers_is_escalated(tmp_path, monkeypatch):
    """If Lean certified something the numerics contradict, that is a system
    fault and must be surfaced as such — never resolved in favour of the
    nicer-looking answer."""
    from autoeif import pipeline as _pl

    r = run(_spec(VARIANCE_SPEC), artifact_dir=tmp_path, skip_formal=True)
    r.numerical.status = "FAIL"

    class _FakeFormal:
        ok = True
        status = "VERIFIED"

    r.formal = _FakeFormal()
    assert _pl._adjudicate(r) == Verdict.INCONSISTENT_VERIFICATION_RESULTS
