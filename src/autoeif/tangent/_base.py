"""TangentSpace ABC and shared opaque-atom helpers.

Concrete subclasses live in sibling modules
(``nonparametric``, ``symmetric_location``, ``conditional_moment``,
``additive``, ``intersection``); the driver lives in ``_driver``.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import sympy as sp

if TYPE_CHECKING:  # pragma: no cover - import cycle broken for runtime only
    # ``__add__``/``__and__`` are annotated with these, but the real imports
    # must stay inside the method bodies because ``additive`` and
    # ``intersection`` import this module. Without this block the annotations
    # name classes that exist in no scope at all, so every type checker reports
    # the return types as undefined (ruff F821, mypy name-defined) and any
    # future caller of ``typing.get_type_hints`` on a TangentSpace would raise
    # NameError.
    from .additive import AdditiveTangent
    from .intersection import IntersectionTangent


# ---------------------------------------------------------------------------
# Helpers (shared across all concrete tangent spaces)
# ---------------------------------------------------------------------------
def _opaque_expectation(expr: sp.Expr, name: str = "_E") -> sp.Expr:
    """Return an opaque scalar atom representing ``E[expr]``.

    The atom name is derived from a hash of ``expr`` so equal inputs
    yield equal atoms (memoisation). Used by ``_l2_inner_product`` and
    by the default ``fisher_information`` implementation.
    """
    h = abs(hash(expr)) % (10 ** 8)
    return sp.Function(f"{name}_{h:08d}")()


def _opaque_conditional_expectation(
    expr: sp.Expr, given: sp.Symbol, name: str = "_cE"
) -> sp.Expr:
    """Return an opaque atom representing ``E[expr | given]`` evaluated at the
    given conditioner. It is instantiated as ``f(given)`` so SymPy treats it
    as a function of the conditioning variable.
    """
    h = abs(hash((expr, given))) % (10 ** 8)
    return sp.Function(f"{name}_{h:08d}")(given)


def _l2_inner_product(f: sp.Expr, g: sp.Expr) -> sp.Expr:
    """Return an opaque scalar atom for ``<f, g>_{L_2(P)} = E[f·g]``.

    The default ``TangentSpace.fisher_information`` invokes this; subclasses
    that have closed-form Fisher matrices (e.g., Cox partial-likelihood)
    override the method directly.
    """
    if g is f:
        return _opaque_expectation(f * f, name="_E_sq")
    return _opaque_expectation(f * g, name="_E_prod")


def ordinary_score(log_density: sp.Expr, parameter) -> sp.Expr:
    """Compute the ordinary score ``∂_θ log p(O; θ, η)``.

    Vector parameters are supported when ``parameter`` is an iterable of
    ``sp.Symbol`` instances; the result is an ``sp.Matrix`` column vector.
    """
    if hasattr(parameter, "__iter__"):
        comps = [sp.diff(log_density, p) for p in parameter]
        return sp.Matrix(comps)
    return sp.diff(log_density, parameter)


def cond_expectation(g: sp.Expr, given: sp.Symbol) -> sp.Expr:
    """Public alias of the opaque conditional-expectation atom.

    Re-exported so users and tangent-space subclasses speak the same
    notation as the rest of the pipeline.
    """
    return _opaque_conditional_expectation(g, given, name="cond_E")


# ---------------------------------------------------------------------------
# TangentSpace ABC
# ---------------------------------------------------------------------------
@dataclass
class TangentSpace(ABC):
    """L_2(P)-closed linear subspace of mean-zero functions of O.

    Concrete subclasses describe Ṗ_η for one model family and expose the
    L_2(P)-orthogonal projection onto it. Every subclass MUST satisfy:

      (i)   ``project`` is linear: project(αs + βt) == α project(s) + β project(t)
      (ii)  ``project`` is idempotent: project∘project == project
      (iii) ``project`` is self-adjoint under <·,·>_{L_2(P)}
      (iv)  project(s) lies in the declared tangent set

    Symbolic exploration only: these helpers do not supply model-bound
    projection proofs or certificate eligibility. ``validate`` probes three
    algebraic axioms on supplied samples; it does not check tangent membership.
    Use the typed ``TangentSpec`` machinery for certification obligations.
    """

    cite: str = field(default="", init=False)  # textbook citation

    def certification_scope(self) -> dict:
        """Explicit boundary for the expression-only API.

        A sampled axiom check or a closed-form-looking expression cannot
        discharge the model/tangent connection or analytic obligations.
        """
        return {
            "eligible": False,
            "status": "NON_CERTIFYING",
            "reason": ("SymPy tangent expressions have no model-bound "
                       "projection certificate; symmetry uses a score-pattern "
                       "shortcut, sums assume orthogonality and intersections "
                       "assume commuting projectors without checking them"),
        }

    @abstractmethod
    def project(self, score: sp.Expr) -> sp.Expr:
        """Return the L_2(P)-orthogonal projection of ``score`` onto Ṗ_η."""

    def orthogonal_complement_project(self, score: sp.Expr) -> sp.Expr:
        """Π_⊥(s) = s − Π(s). Used by the engine to compute ℓ̃."""
        return sp.expand(score - self.project(score))

    def fisher_information(self, eff_score: sp.Expr) -> sp.Expr:
        """Default: Ĩ = E[ℓ̃·ℓ̃] (scalar) or E[ℓ̃·ℓ̃ᵀ] (matrix).

        Subclasses with closed forms override this.
        """
        if isinstance(eff_score, sp.MatrixBase):
            n = eff_score.shape[0]
            entries = [
                [_l2_inner_product(eff_score[i], eff_score[j]) for j in range(n)]
                for i in range(n)
            ]
            return sp.Matrix(entries)
        return _l2_inner_product(eff_score, eff_score)

    def simplify_hook(self, eif: sp.Expr) -> sp.Expr:
        """Optional model-specific final-form rewrite. Default: identity."""
        return eif

    # Composition operators ------------------------------------------------
    def __add__(self, other: "TangentSpace") -> "AdditiveTangent":
        from .additive import AdditiveTangent
        return AdditiveTangent(spaces=[self, other])

    def __and__(self, other: "TangentSpace") -> "IntersectionTangent":
        from .intersection import IntersectionTangent
        return IntersectionTangent(spaces=[self, other])

    # Numerical axiom validation ------------------------------------------
    def validate(
        self,
        sample,
        *,
        score_a: sp.Expr,
        score_b: sp.Expr | None = None,
        atol: float = 1e-8,
    ) -> dict:
        """Sample diagnostics for three projection axioms; never certification.

        ``sample`` is a callable ``(expr) -> np.ndarray`` that evaluates a
        SymPy expression on the supplied sample. Subclasses or callers
        provide it; membership in the declared tangent set is not checked.
        """
        import numpy as np

        sb = score_b if score_b is not None else score_a
        report = {}

        # (i) Linearity: project(2*a + 3*b) == 2*project(a) + 3*project(b)
        lhs = self.project(2 * score_a + 3 * sb)
        rhs = 2 * self.project(score_a) + 3 * self.project(sb)
        report["linear"] = bool(np.max(np.abs(sample(lhs - rhs))) < atol)

        # (ii) Idempotency: project(project(a)) == project(a)
        once = self.project(score_a)
        twice = self.project(once)
        report["idempotent"] = bool(np.max(np.abs(sample(once - twice))) < atol)

        # (iii) Self-adjointness: <project(a), b> == <a, project(b)>
        ip_lhs = sample(self.project(score_a) * sb)
        ip_rhs = sample(score_a * self.project(sb))
        report["self_adjoint"] = bool(
            np.abs(np.mean(ip_lhs) - np.mean(ip_rhs)) < atol
        )

        report["all_pass"] = all(report.values())
        return report
