"""Tangent-space semantics: the model layer must be more than a boolean.

The point of a `TangentSpec` is that every layer consults the *same* object.
The sharpest consequence is numerical: a restricted model must be probed only
along scores it actually contains. Restricting the tangent enlarges the set of
influence functions, so a candidate can be correct for a restricted model and
still fail along a direction outside it — perturbing there tests a different
statistical problem and is not evidence.
"""
from __future__ import annotations

from fractions import Fraction

import pytest

from autoeif.numeric import default_laws
from autoeif.spec import ProblemSpec
from autoeif.tangent_space import (
    FullTangent,
    SpannedTangent,
    TangentSpec,
    tangent_for,
)

MEAN = {"estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "nonparametric", "observation": ["Y"]}}


def _law():
    s = ProblemSpec.from_dict(MEAN)
    s.validate()
    return default_laws(s)[1]          # the skewed law: non-uniform on purpose


# ---------------------------------------------------------------------------
# The abstraction
# ---------------------------------------------------------------------------
def test_nonparametric_model_has_the_full_tangent():
    s = ProblemSpec.from_dict(MEAN)
    t = s.model.tangent
    assert isinstance(t, FullTangent)
    assert t.is_full
    assert t.formal_entry_point() == "candidate_isEIF_of_full_tangent"
    assert "L²₀(P)" in t.describe()


def test_model_description_reports_the_tangent_not_a_boolean():
    s = ProblemSpec.from_dict(MEAN)
    assert "L²₀(P)" in s.model.describe()


def test_unknown_model_kind_is_refused_rather_than_defaulted():
    """A model with no encoded tangent semantics must not silently become
    nonparametric — that would certify the wrong object."""
    with pytest.raises(ValueError, match="no tangent semantics"):
        tangent_for("some-unencoded-model")


def _dispatches(kind: str) -> bool:
    """Whether `tangent_for` has semantics for ``kind`` (a missing declaration
    for a known kind is a different error from an unknown kind)."""
    try:
        tangent_for(kind)
    except ValueError as exc:
        if "no tangent semantics" in str(exc):
            return False
    except (KeyError, TypeError):
        pass
    return True


def test_supported_tangents_lists_exactly_the_kinds_tangent_for_accepts():
    """The table in the refusal message and the dispatch are one source: every
    listed kind is accepted, and every kind the model layer routes to
    `tangent_for` (plus a few near-miss names) is accepted only if listed."""
    from autoeif.spec import SUPPORTED_MODELS
    from autoeif.tangent_space import SUPPORTED_TANGENTS

    for kind in SUPPORTED_TANGENTS:
        assert _dispatches(kind), kind
    probes = set(SUPPORTED_TANGENTS) | set(SUPPORTED_MODELS) | {
        "full", "restricted", "parametric", "some-unencoded-model"}
    for kind in probes:
        assert _dispatches(kind) == (kind in SUPPORTED_TANGENTS), kind
    with pytest.raises(ValueError) as info:
        tangent_for("some-unencoded-model")
    assert f"supported: {', '.join(sorted(SUPPORTED_TANGENTS))}" in str(info.value)


def test_model_kinds_dispatched_by_kind_have_tangent_semantics():
    """Every model kind the spec layer hands to `tangent_for` under its own name
    is listed (the factorisation-derived kinds and the Gaussian geometry take
    their own routes)."""
    from autoeif.spec import SUPPORTED_MODELS
    from autoeif.tangent_space import SUPPORTED_TANGENTS

    routed_elsewhere = {"gaussian_fixed_rank", "nmdp", "mdp"}
    assert set(SUPPORTED_MODELS) - routed_elsewhere <= set(SUPPORTED_TANGENTS)


# ---------------------------------------------------------------------------
# Score directions are mean-zero and model-valid
# ---------------------------------------------------------------------------
def test_full_tangent_directions_are_mean_zero():
    law = _law()
    dirs = FullTangent().score_directions(law)
    assert dirs
    for _, s in dirs:
        m = sum((p * v for p, v in zip(law.probs, s)), Fraction(0))
        assert m == 0, "score directions must be exactly mean-zero"


def test_spanned_tangent_directions_are_mean_zero_and_only_the_generators():
    """A restricted model yields ONLY its own generators, centred."""
    law = _law()
    t = SpannedTangent(
        generators=(("g_Y", lambda o: o["Y"]),),
        label="linear-in-Y",
    )
    dirs = t.score_directions(law)
    assert [n for n, _ in dirs] == ["g_Y"]
    (_, s), = dirs
    m = sum((p * v for p, v in zip(law.probs, s)), Fraction(0))
    assert m == 0
    # And it is genuinely a proper subspace: fewer directions than the full one.
    assert len(dirs) < len(FullTangent().score_directions(law))


def test_spanned_tangent_requires_the_membership_entry_point():
    """A proper subspace needs φ ∈ T proved, not just the representer identity."""
    t = SpannedTangent(generators=(("g", lambda o: o["Y"]),))
    assert not t.is_full
    assert t.formal_entry_point() == "candidate_isEIF_of_membership"
    obligations = t.obligations()
    assert obligations, "a restricted tangent must declare its extra obligations"
    assert any("lie IN the tangent space" in o for o in obligations)


def test_full_tangent_declares_no_extra_obligations():
    assert FullTangent().obligations() == ()


# ---------------------------------------------------------------------------
# The numerical verifier consults the model
# ---------------------------------------------------------------------------
def test_numerical_verifier_uses_model_score_directions(tmp_path, monkeypatch):
    """The verifier must ask the tangent for directions, not hard-code them."""
    from autoeif.pipeline import run

    seen = []
    original = FullTangent.score_directions

    def spy(self, law):
        out = original(self, law)
        seen.append(len(out))
        return out

    monkeypatch.setattr(FullTangent, "score_directions", spy)
    s = ProblemSpec.from_dict(MEAN)
    s.validate()
    r = run(s, artifact_dir=tmp_path, skip_formal=True)
    assert r.numerical.status == "PASS"
    assert seen, "the numerical verifier never consulted the tangent space"
    assert "model_scores" in r.numerical.paths


def test_restricting_the_tangent_reduces_the_directions_probed(tmp_path, monkeypatch):
    """Fewer model-valid scores ⟹ fewer directions checked.

    This is the observable consequence of taking the model seriously: the
    verifier stops perturbing along directions the model excludes.
    """
    from autoeif.pipeline import run

    s = ProblemSpec.from_dict(MEAN)
    s.validate()
    baseline = run(s, artifact_dir=tmp_path, skip_formal=True).numerical.n_directions

    monkeypatch.setattr(FullTangent, "score_directions", lambda self, law: [])
    restricted = run(s, artifact_dir=tmp_path, skip_formal=True).numerical.n_directions
    assert restricted < baseline


def test_tangent_spec_base_class_refuses_to_guess():
    """A subclass that forgets a method must not inherit a silent default.

    No `match=`: these raise a bare `NotImplementedError` with no message, so
    the **exception type is the whole contract** and a `match=` here could only
    be vacuous. The accepted control is the concrete subclass below, under the
    same call, which shows the calls themselves are well-formed and that the
    refusal is the missing override rather than a broken invocation.
    """
    class Bare(TangentSpec):
        pass

    # Accepted control, identical calls on a real implementation.
    full = FullTangent()
    assert full.score_directions(_law())
    assert full.formal_entry_point()

    with pytest.raises(NotImplementedError):
        Bare().score_directions(_law())
    with pytest.raises(NotImplementedError):
        Bare().formal_entry_point()
