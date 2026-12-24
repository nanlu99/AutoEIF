"""How strong an equality a rewrite asserts, and which may rewrite a final EIF.

Refolding is only meaningful if it preserves the observation-level function,

    phi_raw(o) = phi_refolded(o)   for P-almost every o.

Several moves that are valid somewhere are not that. Two integrands with equal
integrals are not the same influence function; deleting a residual whose
conditional mean is zero leaves every expectation unchanged and changes the
function and its variance; and replacing a gradient by its projection onto a
smaller tangent space -- Kallus and Uehara's Markov weight ``μ_t = E[λ_t | s_t,
a_t]`` for the cumulative ratio ``λ_t`` -- is a different
estimator, not a rewrite of the same one.

This module is the source tree's single gate for that distinction. A
:class:`~autoeif.identities.ModelIdentity` may DECLARE its kind (``equality``);
the identity loop (:func:`autoeif.identities.apply_identities`) refuses every
declared kind that is not function-preserving, by name, before it rewrites
anything. A projection is not an identity at all: it is a separate pass with
proof obligations (:mod:`autoeif.mdp._projection`).

What this gate guarantees, and what it does not. The kind is
SELF-DECLARED: the loop refuses a rule that declares a non-preserving kind, but it
cannot check that a rule declaring ``almost_sure`` -- or declaring nothing (``""``,
the default, still admitted) -- really preserves the function. Three
checks do not rely on the declaration:

* a model-scoped identity (``ModelIdentity.model``, e.g. the Markov readings'
  ``"M2"``) is refused on an estimand that does not declare that model
  (:func:`check_rewrite_model`);
* on an estimand that declares a statistical model, a rewrite that introduces a
  projection-reserved head ``mu_t`` is refused when it happens, whatever it
  declares (:func:`check_no_projection_heads`), and the projection pass refuses
  such a head again;
* the projection pass projects only a weight that is exactly the compiled cumulative
  ratio, each ``ρ_k`` on stage ``k``'s own coordinates; anything else is left
  unprojected with an ``[unverified]`` note.

An undeclared rewrite that preserves every one of those shapes and still changes the
function (rescaling a residual, say) is not caught here; the formal lane's bound
certificate and the numerical lane's checks are the guards for it.

Undeclared kinds are not refused on a model-declaring estimand: the declaration is
self-reported, so requiring it would add a label, not a check, and would refuse the
stage-generic rule sets without making any derivation safer.
"""
from __future__ import annotations

import enum
import re
from typing import FrozenSet

__all__ = ["EqualityKind", "FUNCTION_PRESERVING", "may_merge_eif", "RewriteRefused",
           "ProjectionByRewriteRefused", "check_rewrite_kind", "check_rewrite_model",
           "check_no_projection_heads", "PROJECTION_HEAD_PATTERN"]


class EqualityKind(str, enum.Enum):
    """How strong an equality a rewrite asserts between its two sides."""

    #: Same term after unfolding a definition; no mathematical content.
    DEFINITIONAL = "definitional"
    #: Ring/field algebra on total functions, valid pointwise.
    ALGEBRAIC = "algebraic"
    #: Equal outside a P-null set at every law of the DECLARED model (e.g. the
    #: Markov reading of a full-history regression inside M2). Function-preserving.
    ALMOST_SURE = "almost_sure"
    #: Equal only after integrating; the integrands may differ pointwise.
    UNDER_INTEGRAL = "under_integral"
    #: Equal expectations only -- e.g. dropping a mean-zero residual.
    SAME_EXPECTATION = "same_expectation"
    #: One side is the tangent-space projection of the other. Changes the
    #: function and its variance; never an equivalent representation.
    PROJECTION = "projection"


#: The kinds that preserve the observation-level function.
FUNCTION_PRESERVING: FrozenSet[EqualityKind] = frozenset({
    EqualityKind.DEFINITIONAL,
    EqualityKind.ALGEBRAIC,
    EqualityKind.ALMOST_SURE,
})


class RewriteRefused(ValueError):
    """A rewrite that is not function-preserving was offered as an identity."""


class ProjectionByRewriteRefused(RewriteRefused):
    """A rewrite introduced the projection's object ``μ_t``: ``λ_t → μ_t`` is a
    tangent-space projection, not a function-preserving equality."""


#: The heads only the projection pass may introduce (``mu_0``, ``mu_1``, ...).
PROJECTION_HEAD_PATTERN = re.compile(r"^mu_\d+$")


def _projection_heads(expr) -> set:
    import sympy as sp

    return {type(f).__name__ for f in expr.atoms(sp.Function)
            if PROJECTION_HEAD_PATTERN.match(type(f).__name__)}


def check_rewrite_model(scope: str, declared: str, description: str = "") -> None:
    """Refuse an identity scoped to model ``scope`` on an estimand declaring
    ``declared`` (``scope == ""``: valid in every model)."""
    if scope and scope != declared:
        raise RewriteRefused(
            f"identity {description!r} holds in the statistical model {scope!r} only "
            f"(an almost-sure equality there), but the estimand declares "
            f"{declared or 'no model'!r}; it may not rewrite this estimand's influence "
            f"function")


def check_no_projection_heads(before, after, declared: str, description: str = "") -> None:
    """Refuse a rewrite that introduced a projection-reserved head ``mu_t`` on an
    estimand that declares the statistical model ``declared``."""
    new = sorted(_projection_heads(after) - _projection_heads(before))
    if new:
        raise ProjectionByRewriteRefused(
            f"identity {description!r} introduced {new} on an estimand that declares the "
            f"model {declared!r}: μ_t = E[λ_t | s_t, a_t] is the object of the "
            f"tangent-space projection onto the Markov model (EqualityKind.PROJECTION) "
            f"-- it changes the function and its variance -- and may only be made by the "
            f"projection pass, with its obligations, never by a rewrite")


def may_merge_eif(kind) -> bool:
    """Whether a rewrite of ``kind`` may rewrite a *final* EIF expression."""
    return EqualityKind(kind) in FUNCTION_PRESERVING


def check_rewrite_kind(kind: str, description: str = "") -> None:
    """Refuse a declared kind that is not function-preserving (``""`` = undeclared,
    the default, admitted)."""
    if not kind:
        return
    try:
        k = EqualityKind(kind)
    except ValueError:
        raise RewriteRefused(
            f"identity {description!r} declares an unknown equality kind {kind!r}; "
            f"known: {[e.value for e in EqualityKind]}") from None
    if k not in FUNCTION_PRESERVING:
        raise RewriteRefused(
            f"identity {description!r} declares a {k.value!r} equality, which does not "
            f"preserve the observation-level function: it may not rewrite an influence "
            f"function. Only {sorted(e.value for e in FUNCTION_PRESERVING)} rewrites are "
            f"admitted; a tangent-space projection is a separate pass with proof "
            f"obligations, never an identity")
