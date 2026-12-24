"""Orthogonal projection onto a tangent space, computed exactly.

Why this module exists
----------------------
A tangent space is only useful if you can *project onto it*. Three separate jobs
need it:

* the **efficient** influence function is the projection of any influence
  function onto ``T``, so a restricted model's EIF is not the nonparametric one;
* ``φ ∈ T`` is an obligation for a proper subspace, and checking it means
  measuring ``‖φ − Π_T φ‖``;
* a compiled tangent space is only trustworthy if it *behaves* like one, and the
  cheapest evidence is that its projection is idempotent, self-adjoint, and has
  the declared complement orthogonal to it.

Everything here is exact rational arithmetic over a finitely supported law, for
the same reason the discrete verifier is: "the residual is exactly zero" is a
much stronger statement than "the residual is small", and it is available here.

What is and is not proved
-------------------------
These are *computations*, not proofs. They establish that the compiled tangent
space has the right properties **on the law being tested**, which is evidence
that the compiler is correct and is not a theorem about the model. The formal
status of a compiled tangent space is reported separately by
:mod:`autoeif.model_compiler`, and for the factorised case it is
``TANGENT_UNVERIFIED``: the orthogonal-decomposition theorem it rests on is
standard, and is not formalised here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "inner",
    "norm_sq",
    "conditional_expectation",
    "project",
    "project_block",
    "project_span",
    "residual",
    "tangent_diagnostics",
    "TangentDiagnostics",
    "orthogonal_basis",
    "projection_geometry",
    "ProjectionGeometry",
    "MAX_GEOMETRY_SUPPORT",
]

Vec = List[Fraction]


# ---------------------------------------------------------------------------
# L²(P) primitives
# ---------------------------------------------------------------------------
def inner(law, f: Sequence[Fraction], g: Sequence[Fraction]) -> Fraction:
    """``⟪f, g⟫ = E_P[f·g]``."""
    return sum((p * a * b for p, a, b in zip(law.probs, f, g)), Fraction(0))


def norm_sq(law, f: Sequence[Fraction]) -> Fraction:
    return inner(law, f, f)


def mean(law, f: Sequence[Fraction]) -> Fraction:
    return sum((p * a for p, a in zip(law.probs, f)), Fraction(0))


def conditional_expectation(law, f: Sequence[Fraction],
                            given: Sequence[str]) -> Vec:
    """``E_P[f | given]`` evaluated at every support point.

    ``given = ()`` gives the unconditional mean broadcast over the support,
    which is what makes the telescoping identity in :func:`project_block` work
    at the first factor without a special case.
    """
    if not given:
        m = mean(law, f)
        return [m] * len(law.support)
    idx = [law.coords.index(c) for c in given]
    num: Dict[tuple, Fraction] = {}
    den: Dict[tuple, Fraction] = {}
    for pt, p, v in zip(law.support, law.probs, f):
        key = tuple(pt[i] for i in idx)
        num[key] = num.get(key, Fraction(0)) + p * v
        den[key] = den.get(key, Fraction(0)) + p
    out: Vec = []
    for pt in law.support:
        key = tuple(pt[i] for i in idx)
        d = den[key]
        # A stratum of probability zero contributes nothing to any integral, so
        # the conditional expectation there is arbitrary; zero keeps it finite.
        out.append(num[key] / d if d else Fraction(0))
    return out


# ---------------------------------------------------------------------------
# Block projection — the factorised case
# ---------------------------------------------------------------------------
def project_block(law, f: Sequence[Fraction], upto: Sequence[str],
                  prev: Sequence[str]) -> Vec:
    """``Π_{T_j} f = E[f | v₁…v_j] − E[f | v₁…v_{j−1}]``.

    For a chain factorisation ``p(o) = ∏_j p(v_j | v₁…v_{j−1})`` the tangent
    space splits as an orthogonal direct sum ``⊕_j T_j`` with

        ``T_j = {s(v₁…v_j) : E[s | v₁…v_{j−1}] = 0}``,

    and this difference of nested conditional expectations is the projection
    onto the ``j``-th summand. Summing over every block telescopes to
    ``f − E[f]``, the projection onto the nonparametric tangent space
    ``L²₀(P)`` — a property the diagnostics below check rather than assume.
    """
    upper = conditional_expectation(law, f, upto)
    lower = conditional_expectation(law, f, prev)
    return [a - b for a, b in zip(upper, lower)]


# ---------------------------------------------------------------------------
# Finite-span projection — the Gram system
# ---------------------------------------------------------------------------
class SingularSystemError(ValueError):
    """The linear system handed to :func:`_solve_exact` is singular."""


def _solve_exact(matrix: List[List[Fraction]], rhs: List[Fraction], *,
                 allow_singular: bool = False) -> List[Fraction]:
    """Solve ``matrix · x = rhs`` exactly over ℚ by Gauss--Jordan elimination.

    Exact: a pivot is zero or it is not, so singularity is detected, never
    approximated. A singular matrix raises :class:`SingularSystemError`
    (with its rank) unless ``allow_singular`` is set. With ``allow_singular``
    the free variables are set to zero, which is a solution exactly when the
    system is consistent; an inconsistent singular system still raises. The
    normal equations of a projection (:func:`project_span`) are always
    consistent, so a dependent spanning list is admissible there; every other
    caller needs the unique solution and gets the error instead.
    """
    n = len(rhs)
    if len(matrix) != n or any(len(r) != n for r in matrix):
        raise ValueError(f"_solve_exact needs a square {n}x{n} system")
    aug = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    where: List[int] = []
    row = 0
    for col in range(n):
        pivot = next((r for r in range(row, n) if aug[r][col] != 0), None)
        if pivot is None:
            continue
        aug[row], aug[pivot] = aug[pivot], aug[row]
        pv = aug[row][col]
        aug[row] = [x / pv for x in aug[row]]
        for r in range(n):
            if r != row and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [x - factor * y for x, y in zip(aug[r], aug[row])]
        where.append(col)
        row += 1
        if row == n:
            break
    if row < n:
        # Rows ``row..n-1`` have a zero coefficient part after elimination.
        if not allow_singular:
            raise SingularSystemError(
                f"singular {n}x{n} linear system (rank {row}); no unique solution")
        if any(aug[r][n] != 0 for r in range(row, n)):
            raise SingularSystemError(
                f"inconsistent singular {n}x{n} linear system (rank {row})")
    out = [Fraction(0)] * n
    for i, col in enumerate(where):
        out[col] = aug[i][n]
    return out


def project_span(law, f: Sequence[Fraction],
                 basis: Sequence[Sequence[Fraction]]) -> Vec:
    """``Π_T f`` for ``T = span(basis)``, via the normal equations ``Gc = b``."""
    k = len(basis)
    if k == 0:
        return [Fraction(0)] * len(law.support)
    gram = [[inner(law, basis[i], basis[j]) for j in range(k)] for i in range(k)]
    rhs = [inner(law, basis[i], f) for i in range(k)]
    # Dependent generators make ``G`` singular; the normal equations are still
    # consistent and every solution gives the same projection in ``L²(P)``.
    coeffs = _solve_exact(gram, rhs, allow_singular=True)
    return [sum((c * b[i] for c, b in zip(coeffs, basis)), Fraction(0))
            for i in range(len(law.support))]


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------
def project(tangent, law, f: Sequence[Fraction]) -> Vec:
    """``Π_T f`` for any compiled tangent space.

    Dispatches on the tangent's own declared structure. A tangent kind with no
    encoded projection raises rather than falling back to centring — silently
    treating a proper subspace as ``L²₀(P)`` would return the wrong object and
    is exactly the failure this layer exists to prevent.
    """
    projector = getattr(tangent, "project", None)
    if projector is not None:
        return projector(law, list(f))
    raise NotImplementedError(
        f"no projection encoded for tangent kind {getattr(tangent, 'kind', '?')!r}; "
        f"refusing to fall back to centring, which would silently treat a "
        f"restricted model as nonparametric"
    )


def residual(tangent, law, f: Sequence[Fraction]) -> Vec:
    """``f − Π_T f``, the part of ``f`` the model cannot see."""
    p = project(tangent, law, f)
    return [a - b for a, b in zip(f, p)]


# ---------------------------------------------------------------------------
# Does the compiled tangent space behave like one?
# ---------------------------------------------------------------------------
class TangentDiagnostics:
    """Exact finite-law geometry; ``checked`` records complete-basis coverage."""

    def __init__(self):
        self.checked: bool = True
        self.reason: str = ""
        self.idempotent: bool = True
        self.self_adjoint: bool = True
        self.residual_orthogonal: bool = True
        self.range_mean_zero: bool = True
        self.blocks_orthogonal: bool = True
        self.failures: List[str] = []

    @property
    def ok(self) -> bool:
        return self.checked and not self.failures

    def to_dict(self) -> dict:
        return {
            "checked": self.checked,
            "reason": self.reason,
            "idempotent": self.idempotent,
            "self_adjoint": self.self_adjoint,
            "residual_orthogonal": self.residual_orthogonal,
            "range_mean_zero": self.range_mean_zero,
            "blocks_orthogonal": self.blocks_orthogonal,
            "ok": self.ok,
            "failures": self.failures[:10],
        }


def _probe_functions(law, limit: int = 6) -> List[Tuple[str, Vec]]:
    """A spanning-ish family of test functions on the support."""
    n = len(law.support)
    out: List[Tuple[str, Vec]] = []
    for j in range(min(n, limit)):
        v = [Fraction(0)] * n
        v[j] = Fraction(1)
        out.append((f"e{j}", v))
    for i, name in enumerate(law.coords):
        out.append((name, [pt[i] for pt in law.support]))
        out.append((f"{name}^2", [pt[i] ** 2 for pt in law.support]))
    return out


def tangent_diagnostics(tangent, law) -> TangentDiagnostics:
    """Check the compiled tangent's projection on ``law``, exactly.

    A projection onto a closed subspace of ``L²(P)`` must satisfy ``Π² = Π``,
    ``⟪Πf, g⟫ = ⟪f, Πg⟫``, and ``f − Πf ⊥ range(Π)``. Any tangent space inside
    ``L²₀(P)`` must additionally have mean-zero range. These are cheap, exact,
    and catch the errors a hand-derived decomposition actually makes. Up to
    ``MAX_GEOMETRY_SUPPORT`` every support indicator is checked; above it probes
    can refute a map, but ``checked`` is false even when none refutes it.
    """
    d = TangentDiagnostics()
    # Use the complete-basis implementation for bounded supports.
    # Range equality with the model is a separate check: these diagnostics
    # check geometry without deriving a purported model basis from the map
    # being tested.
    if len(law.support) <= MAX_GEOMETRY_SUPPORT:
        geometry = projection_geometry(
            tangent, law, blocks=getattr(tangent, "block_projections", None))
        for name in ("idempotent", "self_adjoint", "residual_orthogonal",
                     "range_mean_zero", "blocks_orthogonal"):
            setattr(d, name, getattr(geometry, name))
        d.failures = geometry.failures
        return d
    d.checked = False
    d.reason = (f"support of {len(law.support)} points exceeds the complete-basis "
                f"limit {MAX_GEOMETRY_SUPPORT}; only probes checked")
    probes = _probe_functions(law)
    try:
        projected = {name: project(tangent, law, f) for name, f in probes}
    except NotImplementedError as exc:
        d.failures.append(str(exc))
        return d

    for name, f in probes:
        pf = projected[name]
        twice = project(tangent, law, pf)
        if not _l2_zero(law, [a - b for a, b in zip(twice, pf)]):
            d.idempotent = False
            d.failures.append(f"Π is not idempotent on {name!r}")
        if mean(law, pf) != 0:
            d.range_mean_zero = False
            d.failures.append(
                f"Π{name!r} has mean {mean(law, pf)} ≠ 0; the range escapes L²₀(P)"
            )
        res = [a - b for a, b in zip(f, pf)]
        for other, g in probes:
            if inner(law, res, projected[other]) != 0:
                d.residual_orthogonal = False
                d.failures.append(
                    f"residual of {name!r} is not orthogonal to Π{other!r}"
                )
                break

    for name, f in probes[:4]:
        for other, g in probes[:4]:
            if inner(law, projected[name], g) != inner(law, f, projected[other]):
                d.self_adjoint = False
                d.failures.append(f"Π is not self-adjoint on ({name!r}, {other!r})")
                break

    blocks = getattr(tangent, "block_projections", None)
    if blocks is not None:
        names = list(blocks)
        for name, f in probes[:4]:
            for a in range(len(names)):
                for b in range(a + 1, len(names)):
                    pa = blocks[names[a]](law, list(f))
                    pb = blocks[names[b]](law, list(f))
                    if inner(law, pa, pb) != 0:
                        d.blocks_orthogonal = False
                        d.failures.append(
                            f"blocks {names[a]!r} and {names[b]!r} are not "
                            f"orthogonal on {name!r}; the declared factorisation "
                            f"does not give an orthogonal decomposition"
                        )
                        break
    return d


# ---------------------------------------------------------------------------
# Complete-basis projection geometry (report-only)
# ---------------------------------------------------------------------------
#: Largest support on which :func:`projection_geometry` runs (2⁵, and 3³ for three
#: ternary coordinates). Its cost grows as ``n² · dim T`` exact rational
#: operations with growing denominators; above this the check reports NOT_CHECKED
#: with the reason rather than silently sampling.
MAX_GEOMETRY_SUPPORT = 32


def orthogonal_basis(law, vectors: Sequence[Sequence[Fraction]]) -> List[Vec]:
    """An ``L²(P)``-orthogonal basis of ``span(vectors)``, by exact Gram--Schmidt.

    A vector whose residual has zero ``L²(P)`` norm is dependent on the ones
    before it (or zero ``P``-almost surely) and is dropped, so ``len`` of the
    result is the exact rank of the span in ``L²(P)``.
    """
    out: List[Vec] = []
    norms: List[Fraction] = []
    for v in vectors:
        r = list(v)
        for q, nq in zip(out, norms):
            c = inner(law, r, q) / nq
            if c:
                r = [a - c * b for a, b in zip(r, q)]
        nr = inner(law, r, r)
        if nr != 0:
            out.append(r)
            norms.append(nr)
    return out


def _l2_zero(law, v: Sequence[Fraction]) -> bool:
    """Is ``v = 0`` in ``L²(P)`` (zero at every point of positive mass)?"""
    return all(p == 0 or x == 0 for p, x in zip(law.probs, v))


@dataclass
class ProjectionGeometry:
    """Exact complete-basis checks that a compiled projection is the orthogonal
    projection onto the declared model's finite-law tangent space.

    Computed on ONE finitely supported law, on the complete basis of support
    indicators; evidence about the compiler on that law, never a proof about the
    model. Range equality is checked only when an independent model basis is
    supplied; otherwise ``range_equals_model_tangent`` is None.
    """

    law: str
    support_size: int
    checked: bool = True
    reason: str = ""
    idempotent: bool = True
    self_adjoint: bool = True
    residual_orthogonal: bool = True
    range_mean_zero: bool = True
    blocks_orthogonal: bool = True
    range_equals_model_tangent: Optional[bool] = None
    range_rank: int = 0
    model_tangent_rank: int = 0
    joint_rank: int = 0
    blocks: Tuple[str, ...] = ()
    failures: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.checked and not self.failures

    def to_dict(self) -> dict:
        out: dict = {"law": self.law, "support_size": self.support_size,
                     "checked": self.checked, "ok": self.ok,
                     "basis": "support indicators (complete basis of L²(P))"}
        if not self.checked:
            out["reason"] = self.reason
            return out
        out.update({
            "idempotent": self.idempotent,
            "self_adjoint": self.self_adjoint,
            "residual_orthogonal": self.residual_orthogonal,
            "range_mean_zero": self.range_mean_zero,
            "blocks_orthogonal": self.blocks_orthogonal,
            "range_equals_model_tangent": self.range_equals_model_tangent,
            "range_rank": self.range_rank,
            "model_tangent_rank": self.model_tangent_rank,
            "joint_rank": self.joint_rank,
            "blocks": list(self.blocks),
            "failures": self.failures[:10],
        })
        return out


def projection_geometry(
    tangent,
    law,
    *,
    model_scores: Optional[Sequence[Sequence[Fraction]]] = None,
    blocks: Optional[Mapping[str, Callable]] = None,
    max_support: int = MAX_GEOMETRY_SUPPORT,
) -> ProjectionGeometry:
    """Check ``Π = tangent.project`` on the COMPLETE basis of ``L²(P)``.

    ``model_scores`` spans the declared model's finite-law tangent space at
    ``law`` and must be built from the model DECLARATION, independently of the
    compiled projection (for a factorised model: the scores of one-factor tilts,
    :meth:`autoeif.model_compiler.FactorizedTangent.model_tangent_scores`).

    Checked exactly, on the support indicators ``e_1, …, e_n``:

    * idempotence ``Π(Πe_k) = Πe_k``;
    * self-adjointness ``⟪Πe_i, e_j⟫ = ⟪e_i, Πe_j⟫`` for every pair;
    * mean-zero range ``E[Πe_k] = 0``;
    * residual orthogonal to the range ``⟪e_k − Πe_k, q⟫ = 0`` for every ``q`` in
      an orthogonal basis of ``range(Π)``;
    * pairwise orthogonality of the ranges of the ``blocks`` projectors;
    * ``range(Π) = span(model_scores)``, by exact ranks:
      ``rank range(Π) = rank T_fin = rank(range(Π) + T_fin)``.

    :func:`tangent_diagnostics` delegates bounded supports here and retains
    explicitly incomplete probes above this support-size cap.
    """
    n = len(law.support)
    out = ProjectionGeometry(law=getattr(law, "label", "?"), support_size=n)
    if n > max_support:
        out.checked = False
        out.reason = (f"support of {n} points exceeds the complete-basis limit "
                      f"{max_support}; not checked rather than sampled")
        return out

    def indicator(k: int) -> Vec:
        e = [Fraction(0)] * n
        e[k] = Fraction(1)
        return e

    cols = [project(tangent, law, indicator(k)) for k in range(n)]
    probs = law.probs

    for k in range(n):
        twice = project(tangent, law, cols[k])
        if not _l2_zero(law, [a - b for a, b in zip(twice, cols[k])]):
            out.idempotent = False
            out.failures.append(f"Π is not idempotent on e{k}")
            break
    for i in range(n):
        if not out.self_adjoint:
            break
        for j in range(i + 1, n):
            # ⟪Πe_i, e_j⟫ = p_j (Πe_i)_j and ⟪e_i, Πe_j⟫ = p_i (Πe_j)_i.
            if probs[j] * cols[i][j] != probs[i] * cols[j][i]:
                out.self_adjoint = False
                out.failures.append(f"Π is not self-adjoint on (e{i}, e{j})")
                break
    for k in range(n):
        if mean(law, cols[k]) != 0:
            out.range_mean_zero = False
            out.failures.append(f"E[Πe{k}] = {mean(law, cols[k])} ≠ 0")
            break

    range_basis = orthogonal_basis(law, cols)
    out.range_rank = len(range_basis)
    for k in range(n):
        res = [a - b for a, b in zip(indicator(k), cols[k])]
        if any(inner(law, res, q) != 0 for q in range_basis):
            out.residual_orthogonal = False
            out.failures.append(f"the residual of e{k} is not orthogonal to range(Π)")
            break

    if blocks:
        names = tuple(blocks)
        out.blocks = names
        bases = {name: orthogonal_basis(law, [blocks[name](law, indicator(k))
                                              for k in range(n)])
                 for name in names}
        for a in range(len(names)):
            for b in range(a + 1, len(names)):
                if any(inner(law, qa, qb) != 0
                       for qa in bases[names[a]] for qb in bases[names[b]]):
                    out.blocks_orthogonal = False
                    out.failures.append(
                        f"blocks {names[a]!r} and {names[b]!r} have non-orthogonal ranges")

    if model_scores is None:
        # Geometry alone establishes no connection to a declared model.
        return out
    model_basis = orthogonal_basis(law, model_scores)
    out.model_tangent_rank = len(model_basis)
    out.joint_rank = len(orthogonal_basis(law, list(range_basis) + list(model_basis)))
    out.range_equals_model_tangent = (
        out.range_rank == out.model_tangent_rank == out.joint_rank)
    if not out.range_equals_model_tangent:
        out.failures.append(
            f"range(Π) has rank {out.range_rank}, the declared model's finite-law tangent "
            f"space has rank {out.model_tangent_rank}, their sum has rank {out.joint_rank}: "
            f"the compiled projection does not project onto the declared model's tangent space")
    return out
