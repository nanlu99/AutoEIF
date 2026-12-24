"""Symbolic projection onto a declared tangent space.

Why this matters
----------------
For a restricted model the efficient influence function is the *projection* of
any influence function onto ``T``. AutoEIF's derivation does not consult the
model, so it returns the nonparametric influence function; on a proper subspace
that object still represents the derivative but is generally not the efficient
one.

:mod:`autoeif.tangent_verify` can already *detect* that numerically. Detecting
is not enough: this module supplies the right answer for the case where the
projection has a closed form in the canonical IR: a finite-dimensional span or the compiled factorized model's retained
unrestricted conditional-score blocks.

The formula
-----------
For ``T = span{b₁, …, b_k}`` with ``bᵢ`` centred, the normal equations
``G c = r`` with ``G_ij = E[bᵢbⱼ]`` and ``rᵢ = E[bᵢ·φ]`` give

    Π_T φ = Σᵢ cᵢ bᵢ .

Every entry is an expectation of a polynomial in observation coordinates, so the
whole thing lives inside the canonical IR; no extra primitive is needed. The
solve is done by Cramer's rule, which keeps the result a ratio of determinants
of expectation atoms rather than requiring a symbolic linear-algebra backend.

For ``k = 1`` this is just

    Π_T φ = (E[b·φ] / E[b²]) · b ,

which for ``b = Z − E[Z]`` is the familiar ``(Cov(φ,Z)/Var(Z))·(Z − E[Z])``.

Factorized projection
---------------------
:func:`project_factorized` builds the sum of conditional-expectation differences
for the factorisation compiler's unrestricted blocks, omitting known factors. This
is a projection for square-integrable inputs at laws of the declared model.
The returned obligations record that scope; construction does not establish
model validity or a formal proof. Parametric blocks require a conditional-score
Gram solve and are refused. :func:`project_symbolic` delegates proper factorized
tangents to this construction; a full tangent (``is_full``) returns the candidate
as it is.
"""
from __future__ import annotations

from fractions import Fraction
from typing import List, Optional, Sequence, Tuple

from .ir import Add, CondExp, Const, Expectation, IRNode, Mul, Obs, Pow
from .model_compiler import FactorizedTangent

__all__ = ["project_symbolic", "project_factorized", "SymbolicProjection", "MAX_SPAN_DIM"]

#: Cramer's rule on a k×k matrix of symbolic entries grows as k!; beyond this the
#: expression stops being something a human can check, which defeats the purpose.
MAX_SPAN_DIM = 3


class SymbolicProjection:
    """The outcome of attempting a closed-form projection.

    The linear system is kept alongside the answer. A formal certificate has to
    *prove* that the coefficients solve the normal equations, and it can only do
    that against the same Gram entries, right-hand sides and determinant the
    coefficients were built from. Recomputing them downstream would let the two
    drift apart silently; carrying them is what keeps the Lean goal and the
    returned expression talking about one object.
    """

    def __init__(self, node: Optional[IRNode] = None, reason: str = "",
                 dimension: int = 0, *, coords: Sequence[str] = (),
                 basis: Sequence[IRNode] = (),
                 gram: Optional[List[List[IRNode]]] = None,
                 rhs: Sequence[IRNode] = (),
                 det: Optional[IRNode] = None,
                 coeffs: Sequence[IRNode] = (),
                 factor_blocks: Sequence[Tuple[str, Tuple[str, ...], Tuple[str, ...]]] = (),
                 block_nodes: Sequence[IRNode] = (),
                 dropped_factors: Sequence[str] = (),
                 obligations: Sequence[str] = ()):
        self.node = node
        self.reason = reason
        self.dimension = dimension
        #: Generator coordinates, in the order the system was built.
        self.coords = tuple(coords)
        #: The centred generators ``bᵢ = cᵢ − E[cᵢ]``.
        self.basis = tuple(basis)
        #: ``G_ij = E[bᵢbⱼ]``. SYMMETRIC BY CONSTRUCTION: entry ``(i,j)`` and
        #: entry ``(j,i)`` are the *same node*, not two nodes that happen to be
        #: mathematically equal. A generated proof would otherwise face two
        #: distinct atoms for one quantity and could not close by `ring`.
        self.gram = [list(row) for row in (gram or [])]
        #: ``rᵢ = E[bᵢ·φ]``.
        self.rhs = tuple(rhs)
        #: ``det G``. Non-zero exactly when the declared generators are linearly
        #: independent in L²(P); the certificate carries it as a hypothesis.
        self.det = det
        #: Cramer coefficients ``cᵢ = det(Gᵢ)/det(G)``.
        self.coeffs = tuple(coeffs)
        #: Retained factor name, block coordinates and centring coordinates,
        #: copied from the compiler in factor order (not a new tangent model).
        self.factor_blocks = tuple(factor_blocks)
        #: The corresponding conditional-expectation differences actually summed.
        self.block_nodes = tuple(block_nodes)
        #: Known factors omitted from the sum.
        self.dropped_factors = tuple(dropped_factors)
        #: Conditions on interpreting a symbolic construction as a projection.
        #: ``ok`` means an expression is available, not that these are discharged.
        self.obligations = tuple(obligations)

    @property
    def ok(self) -> bool:
        return self.node is not None

    def to_dict(self) -> dict:
        record: dict = {"available": self.ok, "reason": self.reason,
                        "dimension": self.dimension}
        if self.factor_blocks or self.dropped_factors or self.obligations:
            record.update({
                "factor_blocks": [{"of": name, "reads": list(reads), "given": list(given)}
                                  for name, reads, given in self.factor_blocks],
                "dropped_factors": list(self.dropped_factors),
                "obligations": list(self.obligations),
            })
        return record


# ---------------------------------------------------------------------------
# IR helpers
# ---------------------------------------------------------------------------
def _neg(node: IRNode) -> IRNode:
    return Mul((Const(Fraction(-1)), node))


def _sub(a: IRNode, b: IRNode) -> IRNode:
    return Add((a, _neg(b)))


def _centred(coord: str) -> IRNode:
    """``c − E[c]``, the centred generator."""
    return _sub(Obs(coord), Expectation(Obs(coord)))


def _inner(a: IRNode, b: IRNode) -> IRNode:
    """``⟪a, b⟫ = E[a·b]``.

    Observation nodes inside an ``Expectation`` are the bound ones by
    construction, so this is the L²(P) inner product and not a pointwise
    product of starred coordinates.
    """
    return Expectation(Mul((a, b)))


def _det(matrix: List[List[IRNode]]) -> IRNode:
    """Determinant by cofactor expansion, built directly in the IR."""
    n = len(matrix)
    if n == 1:
        return matrix[0][0]
    if n == 2:
        return _sub(Mul((matrix[0][0], matrix[1][1])),
                    Mul((matrix[0][1], matrix[1][0])))
    terms: List[IRNode] = []
    for j in range(n):
        minor = [row[:j] + row[j + 1:] for row in matrix[1:]]
        term = Mul((matrix[0][j], _det(minor)))
        terms.append(term if j % 2 == 0 else _neg(term))
    return Add(tuple(terms))


def _ratio(num: IRNode, den: IRNode) -> IRNode:
    return Mul((num, Pow(den, -1)))


# ---------------------------------------------------------------------------
# The projection
# ---------------------------------------------------------------------------
def project_factorized(tangent: FactorizedTangent,
                       candidate: IRNode) -> SymbolicProjection:
    """Build ``Σ_j (E[candidate | reads_j] − E[candidate | given_j])``.

    Only unrestricted factors contribute; known factors contribute zero. The
    block sets come from the ``FactorizedTangent`` compiler, including
    its explicitly declared conditional independences. Distinct blocks are
    orthogonal at laws satisfying those declarations. This function receives no
    law and therefore cannot check them: at a misspecified law the same IR can
    evaluate to a blockwise sum that is not an orthogonal projection. Numerical
    consumers must retain the compiler's law check, and formal consumers must
    discharge the relevant model/geometry obligations.

    No full-tangent shortcut is taken: an arbitrary input need not be centred,
    and the unrestricted chain projects it to ``candidate − E[candidate]``.
    No conditional-expectation simplification or formal promotion is performed.
    """
    if not isinstance(tangent, FactorizedTangent):
        return SymbolicProjection(
            None, "project_factorized requires a compiled factorized tangent",
        )
    parametric = [f.of for f in tangent.factors if f.status == "parametric"]
    if parametric:
        return SymbolicProjection(
            None,
            "parametric factor block(s) " + ", ".join(parametric)
            + " require a Gram solve on conditional score generators; projecting "
            "onto the whole unrestricted block would change the declared tangent. "
            "That symbolic conditional-score Gram solve is not encoded here",
        )

    factor_blocks = []
    block_nodes = []
    dropped_factors = []
    for j, factor in enumerate(tangent.factors):
        if factor.status == "known":
            dropped_factors.append(factor.of)
            continue
        reads, given = tangent._block_sets(j)
        upper = CondExp(candidate, reads) if reads else Expectation(candidate)
        lower = CondExp(candidate, given) if given else Expectation(candidate)
        factor_blocks.append((factor.of, reads, given))
        block_nodes.append(_sub(upper, lower))

    if not block_nodes:
        node: IRNode = Const(Fraction(0))
    elif len(block_nodes) == 1:
        node = block_nodes[0]
    else:
        node = Add(tuple(block_nodes))
    obligations = (
        "The input candidate must be square-integrable under the evaluation law P.",
        "The evaluation law must satisfy every declared conditional independence "
        "in the compiled factorization; outside that model this blockwise sum "
        "need not be a projection. Model validity is not checked by constructing IR.",
        "This symbolic construction is not a proof of tangent membership, "
        "orthogonality, score attainability or EIF validity; it does not promote "
        "the compiled tangent's formal status.",
    ) + tangent.obligations()
    return SymbolicProjection(
        node,
        "conditional-expectation sum over retained unrestricted factor blocks; "
        "a projection only for square-integrable inputs at laws of the declared model",
        factor_blocks=factor_blocks,
        block_nodes=block_nodes,
        dropped_factors=dropped_factors,
        obligations=obligations,
    )


def project_symbolic(tangent, candidate: IRNode) -> SymbolicProjection:
    """``Π_T candidate`` in closed form, when the tangent space admits one."""
    if getattr(tangent, "is_full", False):
        return SymbolicProjection(
            candidate, "T = L²₀(P); a mean-zero candidate is already in T", 0
        )

    if isinstance(tangent, FactorizedTangent):
        return project_factorized(tangent, candidate)

    coords: Sequence[str] = getattr(tangent, "generator_coords", ())
    if not coords:
        return SymbolicProjection(
            None,
            f"no closed-form projection is encoded for tangent kind "
            f"{getattr(tangent, 'kind', '?')!r}. Supported constructions are "
            "the compiled factorized tangent (known/unrestricted "
            "blocks) and bounded coordinate-score spans. "
            "See docs/adding-a-primitive.md.",
        )
    if len(coords) > MAX_SPAN_DIM:
        return SymbolicProjection(
            None,
            f"the declared span has dimension {len(coords)}; closed-form "
            f"projection is limited to dimension {MAX_SPAN_DIM} (Cramer's rule "
            f"grows as k!)",
            len(coords),
        )
    # A repeated coordinate makes the Gram matrix singular: `det G` is then
    # identically zero, Cramer's rule divides by it, and Lean's totalised
    # `x / 0 = 0` would hand back a "projection" that certifies nothing. Worse,
    # a certificate would carry `det G ≠ 0` as an UNSATISFIABLE hypothesis and
    # compile — vacuously. Refuse the declaration instead; a caller who wants
    # this subspace should declare a basis for it.
    dupes = sorted({c for c in coords if list(coords).count(c) > 1})
    if dupes:
        return SymbolicProjection(
            None,
            f"the declared generators are linearly dependent: "
            f"{', '.join(dupes)} appears more than once, so the Gram matrix is "
            f"singular and the normal equations have no unique solution. "
            "Declare a basis for the span rather than a spanning list.",
            len(coords),
        )

    basis = [_centred(c) for c in coords]
    k = len(basis)
    # Built symmetric: `G_ij` and `G_ji` are the SAME node, so a
    # downstream proof sees one atom for E[bᵢbⱼ] instead of two that happen to
    # be equal. Cramer's rule solves `G c = r`, while the certificate's normal
    # equations read `Σᵢ cᵢ G_ij = r_j` — the transpose. They coincide only
    # because G is symmetric, and here that is true syntactically rather than
    # needing a rewrite inside the generated proof.
    gram = [[_inner(basis[min(i, j)], basis[max(i, j)]) for j in range(k)]
            for i in range(k)]
    rhs = [_inner(basis[i], candidate) for i in range(k)]

    det = _det(gram)
    parts: List[IRNode] = []
    coeffs: List[IRNode] = []
    for i in range(k):
        replaced = [row[:] for row in gram]
        for r in range(k):
            replaced[r][i] = rhs[r]
        coeff = _ratio(_det(replaced), det)
        coeffs.append(coeff)
        parts.append(Mul((coeff, basis[i])))
    node = parts[0] if k == 1 else Add(tuple(parts))
    return SymbolicProjection(
        node,
        f"closed-form projection onto a {k}-dimensional span, by Cramer's rule "
        f"on the Gram system",
        k,
        coords=coords,
        basis=basis,
        gram=gram,
        rhs=rhs,
        det=det,
        coeffs=coeffs,
    )
