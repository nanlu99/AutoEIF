"""Tangent-space semantics — the model layer.

A bare boolean `tangent_is_full` is enough to pick a full-tangent proof route
and nothing else, and it would let the *numerical* verifier perturb in
directions a restricted model forbids — a path outside the model is not
evidence about that model's EIF.

A :class:`TangentSpec` makes the tangent space a first-class object that every
layer consults:

* the **numerical verifier** asks it for model-valid score directions, so
  restricted models are probed only along scores the model actually contains;
* the **formal layer** asks it which StatLean entry point applies — `T = ⊤`
  admits `candidate_isEIF_of_full_tangent`, a proper subspace requires
  `candidate_isEIF_of_membership` and a membership proof;
* the **report** asks it for a description and for the obligations it carries.

Restricting the tangent space *enlarges* the set of influence functions and
shrinks the efficiency bound, so silently treating a restricted model as
nonparametric would certify the wrong object. Nothing here ever widens a
declared tangent space to make a proof easier.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Dict, List, Sequence, Tuple

__all__ = [
    "TangentSpec",
    "FullTangent",
    "SpannedTangent",
    "CoxProportionalHazardsTangent",
    "tangent_for",
    "SUPPORTED_TANGENTS",
]


class TangentSpec:
    """A tangent space `T ⊆ L²₀(P)`."""

    kind: str = "abstract"

    def describe(self) -> str:
        raise NotImplementedError

    @property
    def is_full(self) -> bool:
        return False

    def score_directions(self, law) -> List[Tuple[str, List[Fraction]]]:
        """Model-valid, mean-zero score directions on ``law``'s support.

        Each entry is ``(label, s)`` with ``E_P[s] = 0``. The numerical
        verifier perturbs along these only; a direction outside the model
        would test a different statistical problem.
        """
        raise NotImplementedError

    def formal_entry_point(self) -> str:
        """Which StatLean verification entry point this tangent admits."""
        raise NotImplementedError

    def project(self, law, f):
        """``Π_T f`` on a finitely supported law, in exact rational arithmetic.

        Every tangent space must be able to project onto itself: the *efficient*
        influence function is the projection of any influence function onto
        ``T``, and ``φ ∈ T`` is checked by measuring ``‖φ − Π_T φ‖``. A kind
        with no encoded projection raises rather than falling back to centring,
        which would silently treat a restricted model as nonparametric.
        """
        raise NotImplementedError(
            f"no projection encoded for tangent kind {self.kind!r}"
        )

    def obligations(self) -> Tuple[str, ...]:
        """Extra proof obligations the tangent imposes, for the report."""
        return ()


def _centre(law, s: Sequence[Fraction]) -> List[Fraction]:
    """Project a direction onto mean-zero under ``law``."""
    m = sum((p * v for p, v in zip(law.probs, s)), Fraction(0))
    return [v - m for v in s]


@dataclass(frozen=True)
class FullTangent(TangentSpec):
    """`T = L²₀(P)` — the locally nonparametric model.

    Every mean-zero square-integrable direction is a valid score, so the
    verifier may perturb along a spanning family of the whole space.
    """

    kind: str = "full"

    def describe(self) -> str:
        return "T = L²₀(P) (full; locally nonparametric model)"

    @property
    def is_full(self) -> bool:
        return True

    def score_directions(self, law) -> List[Tuple[str, List[Fraction]]]:
        n = len(law.support)
        out: List[Tuple[str, List[Fraction]]] = []
        # Additional score probes. The nonparametric falsifier separately
        # tests every positive-mass atom, whose point-mass scores span L²₀(P).
        for j in range(1, min(n, 5)):
            s = [Fraction(0)] * n
            s[0], s[j] = Fraction(1), Fraction(-1)
            out.append((f"e0-e{j}", _centre(law, s)))
        return out

    def formal_entry_point(self) -> str:
        return "candidate_isEIF_of_full_tangent"

    def project(self, law, f):
        """On the full space the projection is just centring."""
        m = sum((p * v for p, v in zip(law.probs, f)), Fraction(0))
        return [v - m for v in f]


@dataclass(frozen=True)
class SpannedTangent(TangentSpec):
    """`T = closure span{g₁, …, g_k}` — a declared proper subspace.

    The generators are functions of the observation, given as callables over a
    coordinate mapping. They are centred under the evaluation law before use,
    so membership in `L²₀(P)` holds by construction.

    A candidate is an *efficient* influence function for such a model only if it
    also lies in `T`; that is why this reports
    ``candidate_isEIF_of_membership`` rather than the full-tangent entry point,
    and why it records the membership obligation for the report.
    """

    generators: Tuple[Tuple[str, Callable], ...] = ()
    label: str = "restricted"
    kind: str = "spanned"
    #: The observation coordinates the generators are built from, kept as DATA
    #: alongside the callables. A lambda cannot be introspected, and the
    #: symbolic projection needs to know which coordinate each generator
    #: centres in order to write `Π_T φ` in closed form.
    generator_coords: Tuple[str, ...] = ()

    def describe(self) -> str:
        names = ", ".join(n for n, _ in self.generators) or "(none)"
        return (f"T = closure span{{{names}}} ⊊ L²₀(P) "
                f"({self.label}; restricted model)")

    def score_directions(self, law) -> List[Tuple[str, List[Fraction]]]:
        out: List[Tuple[str, List[Fraction]]] = []
        for name, g in self.generators:
            raw = [Fraction(g(dict(zip(law.coords, pt)))) for pt in law.support]
            out.append((name, _centre(law, raw)))
        return out

    def formal_entry_point(self) -> str:
        return "candidate_isEIF_of_membership"

    def project(self, law, f):
        """``Π_T f`` for ``T = span`` of the centred generators (Gram system)."""
        from .projection import project_span

        basis = [s for _n, s in self.score_directions(law)]
        return project_span(law, f, basis)

    def obligations(self) -> Tuple[str, ...]:
        return (
            "The candidate must lie IN the tangent space T, not merely "
            "represent the derivative on it — a restricted model admits many "
            "influence functions and only the one inside T is efficient.",
            "The generators must span a closed subspace of L²₀(P).",
        )


@dataclass(frozen=True)
class CoxProportionalHazardsTangent(TangentSpec):
    """The tangent space of van der Vaart's Cox model (1998, §25.12.1) -- DERIVED.

    ``T`` is the closed linear span of the scores of the model's four
    one-dimensional submodel families through ``P``: the θ-shift (score ``ℓ̇``),
    the baseline-hazard paths ``dΛ_t = (1 + t a) dΛ`` (scores ``B a``), the
    covariate-law paths (``b(Z) − E b(Z)``) and the censoring-law tilts (the
    censoring martingale integrals ``M^C_c``). It is not supplied by the user: the
    model kind names the model, and ``lean/proofs/CoxScoreOperatorFull.lean``
    proves that every generator is the score of a submodel of that model
    differentiable in quadratic mean (``VdVModel.generator_isQMDModelScore``) and
    that the certificate's tangent space is their closed span
    (``closedTangent_eq_tangentSpace``) -- hence ``TANGENT_PROVED``. What is NOT
    claimed: that these families exhaust every QMD submodel of the model (the
    maximal tangent set); the space is the textbook's.

    The model's baseline hazard is atomless, so no finitely supported law is in
    the model and the exact layers have no projection to compute here
    (:attr:`finite_law_unavailable`); the continuous layer for this model
    (:mod:`autoeif.numeric_cox`) checks membership at continuous-time laws of the
    model instead.
    """

    kind: str = "cox_proportional_hazards"
    status: str = "TANGENT_PROVED"

    #: Why the finite-law checks (projection laws, membership) do not apply. Read
    #: by :func:`autoeif.tangent_verify.verify_tangent`, which then reports both as
    #: NOT_CHECKED with this reason instead of failing a projection it cannot form.
    finite_law_unavailable: str = (
        "van der Vaart's Cox model takes the baseline hazard Λ atomless, so no "
        "finitely supported law belongs to it and its tangent space (the closed span "
        "of the θ-score, the baseline-hazard scores B a, the covariate scores and the "
        "censoring scores) has no finite-law projection; membership of the candidate "
        "is checked by the continuous Cox-model layer (autoeif.numeric_cox) and "
        "proved in Lean")

    def describe(self) -> str:
        return ("T = closed span of the scores of van der Vaart's Cox model (θ-shift, "
                "baseline hazard dΛ_t = (1 + t a) dΛ, covariate law, censoring law) ⊊ "
                "L²₀(P); derived from the model, each generator a QMD score of a "
                "submodel (restricted model)")

    def score_directions(self, law) -> List[Tuple[str, List[Fraction]]]:
        raise NotImplementedError(self.finite_law_unavailable)

    def formal_entry_point(self) -> str:
        return "candidate_isEIF_of_membership"

    def obligations(self) -> Tuple[str, ...]:
        return (
            "The candidate must lie IN the tangent space T, not merely represent the "
            "derivative on it: the Cox model is restricted, and only the influence "
            "function inside T is efficient.",
            "The derivative of θ is the θ-coordinate on T: 1 on the θ-score and 0 on "
            "every nuisance score (its existence and uniqueness on the closed tangent "
            "space are proved).",
        )


def _nonparametric(**_kwargs) -> TangentSpec:
    return FullTangent()


def _factorized(**kwargs) -> TangentSpec:
    # Derived, not declared: the compiler decides which score blocks survive
    # from the per-factor statuses. See `autoeif.model_compiler`.
    from .model_compiler import Factor, compile_factorized

    factors = tuple(
        Factor(of=f["of"], given=tuple(f["given"]), status=f["status"],
               generators=tuple((n, tuple(m)) for n, m in f.get("generators", ())))
        for f in kwargs["factors"]
    )
    # A factor conditioning on a strict subset of the coordinates before it
    # declares a conditional independence; compiled only when the model says
    # so explicitly, refused otherwise.
    return compile_factorized(kwargs["observation"], factors,
                              declared_independence=bool(
                                  kwargs.get("declared_independence", False)))


def _score_span(**kwargs) -> TangentSpec:
    # T = span{g − E[g]} for the declared coordinate g. The generator is
    # declared as DATA (a coordinate name), never as user-supplied code.
    of = kwargs.get("of")
    if not of:
        raise ValueError("model kind 'score_span' requires a generator coordinate")
    names = (of,) if isinstance(of, str) else tuple(of)
    return SpannedTangent(
        generators=tuple((f"{c}_centred", (lambda o, _n=c: o[_n]))
                         for c in names),
        label="score span of " + ", ".join(names),
        generator_coords=names,
    )


def _spanned(**kwargs) -> TangentSpec:
    return SpannedTangent(**kwargs)


def _cox_proportional_hazards(**kwargs) -> TangentSpec:
    # Derived, not declared: the model kind takes no generator.
    if kwargs:
        raise ValueError("model kind 'cox_proportional_hazards' takes no tangent "
                         "declaration; its tangent space is derived from the model")
    return CoxProportionalHazardsTangent()


#: The model kinds with encoded tangent semantics: ``kind -> (description,
#: builder)``. `tangent_for` dispatches on this table and nothing else, so the
#: kinds it accepts and the kinds `SUPPORTED_TANGENTS` lists are the same set.
_TANGENT_BUILDERS: Dict[str, Tuple[str, Callable[..., TangentSpec]]] = {
    "nonparametric": ("T = L²₀(P); every mean-zero direction is a valid score.",
                      _nonparametric),
    "factorized": ("T = ⊕_j T_j over the blocks a declared factorisation leaves "
                   "free; derived by autoeif.model_compiler.", _factorized),
    "score_span": ("T = span{g − E[g]} for a declared coordinate g.", _score_span),
    "spanned": ("T = closure span of declared generator functions (a proper "
                "subspace).", _spanned),
    "cox_proportional_hazards": ("T = closed span of the scores of van der Vaart's "
                                 "Cox model; derived from the model (proved in "
                                 "Lean).", _cox_proportional_hazards),
}

#: ``kind -> description`` for every model kind `tangent_for` accepts.
SUPPORTED_TANGENTS: Dict[str, str] = {
    kind: description for kind, (description, _) in _TANGENT_BUILDERS.items()
}


def tangent_for(model_kind: str, **kwargs) -> TangentSpec:
    """Build the tangent specification for a declared model kind."""
    entry = _TANGENT_BUILDERS.get(model_kind)
    if entry is None:
        raise ValueError(
            f"no tangent semantics encoded for model kind {model_kind!r}; "
            f"supported: {', '.join(sorted(SUPPORTED_TANGENTS))}"
        )
    return entry[1](**kwargs)
