"""Is the point-mass contamination path inside the model at all?

The ordinary derivation differentiates ``ψ`` along ``F_ε = (1−ε)F + εδ_{o*}``.
When a coordinate is continuous and the model is the absolutely continuous
laws, ``F_ε`` has an atom, hence no Lebesgue density. A moving-law expectation
has a canonical extension to measures for which its kernel is integrable.
Other expressions, especially conditional means and fixed-law averages, need
additional version/domain semantics. Existence of such an extension does not
establish that its point-mass calculation transfers to model-score derivatives.

Some targets have no such extension at all. ``ψ(F) = ∫ f(z)² dz`` evaluated at ``F_ε`` contains
``ε² ∫ δ(z − z*)² dz``, which diverges: ``ψ(F_ε)`` is undefined for every
``ε ≠ 0``, so the "path" is not a path in the model and no derivative along it
exists (Luedtke, Carone and van der Laan 2015, p. 876). A formula obtained by
sifting the deltas anyway is an invalid derivation even when it coincides with
the true influence function.

This module supplies a bounded sufficient obstruction detector, not a complete
extension or derivative-transfer classifier. Inside each Lebesgue
integral over a continuous coordinate ``v``, every factor that carries a
density value at the integration point contributes one power of
``δ(v − v*)`` under contamination (a factor in a denominator contributes a
negative power: conditional densities are ratios). If the net power at some
point is two or more, the contaminated integrand contains ``δ(v − v*)^k`` with
``k ≥ 2`` and the contaminated target diverges. Nothing here judges whether
``ψ`` has an influence function -- it usually does, along paths that stay in
the model -- only whether this particular path is admissible.

Discrete coordinates are never flagged: a point mass is a law of the declared
discrete model, and a product of Kronecker deltas is finite.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import sympy as sp

#: Typed obstruction kind, matched by consumers instead of message text.
INADMISSIBLE_POINT_MASS_PATH = "INADMISSIBLE_POINT_MASS_PATH"


@dataclass(frozen=True)
class PathObstruction:
    """Why the point-mass path leaves the declared model, with its witness."""

    kind: str
    coordinate: str
    order: int
    witness: str
    statement: str
    target: str = ""
    model: str = "absolutely continuous laws for the continuous coordinates"

    def to_dict(self) -> Dict[str, object]:
        return {"kind": self.kind, "coordinate": self.coordinate,
                "order": self.order, "witness": self.witness,
                "statement": self.statement, "target": self.target,
                "model": self.model}


class PathAdmissibilityError(ValueError):
    """The requested derivation would differentiate along a path outside the model.

    Raised instead of returning a formula. ``obstruction`` is the typed record;
    it names the coordinate, the divergent witness term and the model, and it
    never asserts that the target lacks an influence function.
    """

    def __init__(self, obstruction: PathObstruction):
        self.obstruction = obstruction
        super().__init__(obstruction.statement)


def _density_heads() -> set:
    from .symbols import JOINT_DENSITY, MARGINAL_DENSITY

    heads = {JOINT_DENSITY}
    try:
        heads.update(MARGINAL_DENSITY.values())
    except Exception:  # pragma: no cover - registry shape guard
        pass
    return heads


def _is_continuous_coordinate(v) -> bool:
    """Is the integration variable a continuous registered coordinate?

    Discrete coordinates are also integrated with ``Integral`` (their deltas are
    Kronecker), so continuity comes from the RV registry. Lowering renames
    clashing binders to ``Dummy('<name>_bound')``; those map back to ``<name>``.
    Unregistered variables are not judged.
    """
    from .symbols import _REGISTRY, is_continuous

    name = getattr(v, "name", "")
    if isinstance(v, sp.Dummy) and name.endswith("_bound"):
        name = name[: -len("_bound")]
    if name not in _REGISTRY:
        return False
    return bool(is_continuous(_REGISTRY[name].symbol))


#: Order returned for a non-polynomial function of a contaminated density
#: (log δ, √δ, ...): undefined along the point-mass path, hence inadmissible.
_UNDEFINED_ORDER = 10**6


def _order(expr: sp.Expr, v: sp.Symbol, heads: set) -> int:
    """Net power of ``δ(v − v*)`` that contaminating ``expr`` produces.

    Computed recursively so that ratios cancel wherever they sit: the compiler
    writes ``E[Y | Z=z]`` as ONE integral over ``y`` whose integrand is
    ``y f(y, z) / ∫ f(y', z) dy'``, so its net order in ``z`` is 1 − 1 = 0.

    * sums: the largest order among the terms;
    * products and integer powers: orders add, a denominator subtracts;
    * an integral over other variables: the order of its integrand;
    * a density call with ``v`` itself among its arguments: 1;
    * a derivative: the order of what it differentiates (it is linear);
    * any other function, or a non-integer power, of something of positive
      order: undefined (returned as a large order).
    """
    if not isinstance(expr, sp.Basic) or v not in expr.free_symbols:
        return 0
    if isinstance(expr, sp.Add):
        return max(_order(t, v, heads) for t in expr.args)
    if isinstance(expr, sp.Mul):
        return sum(_order(f, v, heads) for f in expr.args)
    if isinstance(expr, sp.Pow):
        base, exp = expr.args
        k = _order(base, v, heads)
        if k == 0:
            return 0
        if exp.is_Integer:
            return int(exp) * k
        return _UNDEFINED_ORDER if k > 0 else 0
    if isinstance(expr, sp.Integral):
        if any(lim[0] == v for lim in expr.limits):
            return 0          # v is bound here; judged at this integral itself
        return _order(expr.function, v, heads)
    if isinstance(expr, sp.Function) and expr.func in heads:
        return 1 if any(arg == v for arg in expr.args) else 0
    if isinstance(expr, (sp.Max, sp.Min, sp.Abs, sp.Piecewise)):
        # Piecewise-linear: the contaminated value keeps the largest order.
        return max((_order(a, v, heads) for a in expr.args), default=0)
    if isinstance(expr, sp.Derivative):
        # Linear: contaminating ∂f gives ∂δ, which the derivative sift
        # integrates by parts (average derivative effects). Same order.
        return _order(expr.expr, v, heads)
    if isinstance(expr, sp.Function):
        inner = max((_order(a, v, heads) for a in expr.args), default=0)
        return _UNDEFINED_ORDER if inner > 0 else 0
    return 0


def point_mass_obstruction(lowered: sp.Expr, target: str = "") -> Optional[PathObstruction]:
    """The first inadmissibility witness in ``lowered``, or ``None``."""
    if not isinstance(lowered, sp.Basic):
        return None
    heads = _density_heads()
    for node in sp.preorder_traversal(lowered):
        if not isinstance(node, sp.Integral):
            continue
        variables = [lim[0] for lim in node.limits]
        integrand = node.function
        for v in variables:
            if not _is_continuous_coordinate(v):
                continue
            k = _order(integrand, v, heads)
            if k < 2:
                continue
            if k >= _UNDEFINED_ORDER:
                witness = (f"a non-polynomial function of DiracDelta({v} - {v}_star) "
                           f"inside Integral(..., ({v}, -oo, oo))")
                what = "applies a non-polynomial function to the density"
            else:
                witness = f"Integral(DiracDelta({v} - {v}_star)**{k}, ({v}, -oo, oo))"
                what = f"integrates a power {k} of the density at the same point"
            return PathObstruction(
                kind=INADMISSIBLE_POINT_MASS_PATH,
                coordinate=str(v), order=min(k, _UNDEFINED_ORDER), witness=witness,
                target=target,
                statement=(
                    f"The point-mass path F_eps = (1-eps)F + eps*delta leaves "
                    f"the model: {v} is continuous, the contaminated law has "
                    f"an atom and no Lebesgue density, and the target {what}, "
                    f"so its value along the path contains {witness}, which is "
                    f"not finite. psi(F_eps) is undefined for every eps != 0, so "
                    f"no derivative along this path exists. This is not a "
                    f"statement that psi has no influence function; "
                    f"differentiate along dominated paths "
                    f"(derive(..., path='dominated')) instead."),
            )
    return None
