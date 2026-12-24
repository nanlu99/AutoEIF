"""The per-stage tangent-space projection onto the Markov model M2 (at every
horizon from two on).

Why a projection and not a rewrite
----------------------------------
The derivation does not consult the model: for Kallus and Uehara's policy value it
returns their Theorem 1 function (the efficient influence function of the
NON-Markov model M1),

    φ1 = −Ψ + v_0 + Σ_t λ_t (v_{t+1} − q_t),      λ_t = Π_{k ≤ t} ρ_k,

which the full-history and the Markov model share at every horizon (one
compiled derivative). In the Markov model M2 the
tangent space is the smaller ``T_M2 = ⊕ B(v | pa(v))`` the factorisation compiler
derives from M2's factorisation (:func:`autoeif.mdp._coordinates.TrajectoryCoordinates
.markov_factors`), and the efficient influence function is the PROJECTION of φ1 onto
it (Remark 6, p. 11), which is Theorem 3:

    φ3 = Π_{T_M2} φ1 = −Ψ + v_0 + Σ_t μ_t (v_{t+1} − q_t),   μ_t = E[λ_t | s_t, a_t].

The two functions differ (``φ1 − φ3 = Σ_t (λ_t − μ_t)(v_{t+1} − q_t)``, not zero in
general) and so do their variances; they agree only as linear functionals on
``T_M2``. So ``λ_t → μ_t`` is never an identity (``EqualityKind.PROJECTION`` is not
function-preserving, :mod:`autoeif.identities.equality`); it is THIS pass, applied
once after the identity loop, with its proof obligations recorded.

What the pass does, stage by stage (read off the compiled model, not hard-coded)
------------------------------------------------------------------------------
1. Split the refolded expression into stage terms ``W_t · ε_t``: ``W_t`` the product
   of the density ratios ``ρ_0 ⋯ ρ_t`` (exactly a prefix product), ``ε_t`` the
   residual; terms with no ratio form the initial block.
2. The residual of stage ``t`` must lie in the block ``B(v | pa)`` of the factor that
   follows the stage's action in the compiled factorisation (``p(s_{t+1} | s_t,
   a_t)``, or ``p(R | s_T, a_T)`` at the last stage): it may read the observation only
   at ``v`` and ``pa``. Checked structurally; a residual that still reads the past (the
   full-history regression before the Markov identities ran) is refused.
3. The weight must be EXACTLY the compiled cumulative ratio ``λ_t = ρ_0 ⋯ ρ_t`` with
   every ``ρ_k`` applied to stage ``k``'s own starred coordinates -- ``ρ_k(a_k, s_k)``
   (the Markov reading) or ``ρ_k(a_k, s_0, …, s_k)`` (the full-history one the
   stage-generic refold names; the two agree a.s. in M2). A ratio applied to any other
   arguments (a rewrite that moved ``ρ_0`` to ``(a_1, s_1)``, say) is not ``λ_t`` and
   nothing is projected. Once the weight is known to be ``λ_t``:
   if it reads the observation only at ``pa = (s_t, a_t)`` (stage 0, ``λ_0 =
   ρ_0(a_0, s_0)``) it is ``(s_t, a_t)``-measurable, hence its own ``E[λ_t | s_t,
   a_t]``, and stays; otherwise it is replaced by ``μ_t(s_t, a_t) := E[λ_t | s_t,
   a_t]`` (Table 4, p. 36: "μ_t Marginal density ratio E[λ_t | s_t, a_t]"), a new
   nuisance.

What the pass guarantees, and what it does not. It checks the
stage blocks STRUCTURALLY: which coordinates each residual reads, that each weight is
the compiled ``λ_t`` with its own arguments, and that the initial block reads ``s_0``
only. It does NOT prove that a residual is centred given ``(s_t, a_t)`` or that the
coefficients inside a block are the right ones (a rewrite that rescaled ``R − q_1``
would pass the structural check); centring is recorded as an obligation, and the
guards for it are the formal lane (the certificate, which binds the candidate to the
compiled derivative) and the numerical lane (the representation and membership checks
on a basis of ``T_M2``).

Obligations, recorded on the result (discharged by the formal lane's certificate,
``lean/proofs/MDP2Value.lean`` at two stages and ``MDP3Value.lean`` at three, and checked numerically by the ordinary lane on a
basis of ``T_M2``; on this surface they are stated, not proved):

* ``ε_t ∈ B(v | s_t, a_t)``: centred given ``(s_t, a_t)`` (the regression's
  definition in M2);
* ``(W_t − μ_t)·ε_t ⟂ T_M2`` -- THE projection step (Kallus and Uehara, p. 44;
  ``MarkovTangent.stage_resid_perp``, derived from the M2 clauses);
* hence the projected function lies in ``T_M2`` and represents the same derivative
  there: it is the efficient influence function of M2.

An identity that introduces ``μ_t`` itself (a rewrite ``λ_t → μ_t``) is refused by
the identity loop on every model-declaring estimand (M1 or M2) as it happens, and
again here (:class:`ProjectionByRewriteRefused`): only this pass may introduce the
projection's objects.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import sympy as sp
from sympy.core.function import AppliedUndef

from ..identities.equality import ProjectionByRewriteRefused

if TYPE_CHECKING:
    from ..model_compiler import FactorizedTangent
    from ._coordinates import TrajectoryCoordinates

__all__ = ["StageStructureError", "ProjectionByRewriteRefused", "MarkovProjection",
           "project_onto_markov_tangent", "apply_markov_projection", "mu_name",
           "PROJECTION_HEAD_PREFIX"]

#: The heads only this pass may introduce (``mu_t``).
PROJECTION_HEAD_PREFIX = "mu_"


class StageStructureError(ValueError):
    """The expression is not in stagewise weighted-residual form for the declared
    model; nothing was projected (the message says what is missing)."""


def mu_name(t: int) -> str:
    return f"{PROJECTION_HEAD_PREFIX}{t}"


@dataclass
class MarkovProjection:
    """The record of one projection: what was replaced, by what, and on which
    obligations."""

    model: str
    unprojected: sp.Expr
    projected: sp.Expr
    stages: List[Dict[str, str]] = field(default_factory=list)
    nuisances: List[Dict[str, str]] = field(default_factory=list)
    obligations: List[str] = field(default_factory=list)
    tangent: str = ""

    def to_dict(self) -> dict:
        return {"model": self.model, "tangent": self.tangent,
                "unprojected": str(self.unprojected), "projected": str(self.projected),
                "stages": [dict(s) for s in self.stages],
                "nuisances": [dict(n) for n in self.nuisances],
                "obligations": list(self.obligations)}


def _star_index(coords: "TrajectoryCoordinates") -> Dict[sp.Symbol, str]:
    return {rv.star(): rv.name for rv in coords.all_coordinates()}


def _reads(expr: sp.Expr, stars: Dict[sp.Symbol, str]) -> set:
    """Which observation coordinates ``expr`` reads (its starred symbols)."""
    return {stars[s] for s in expr.free_symbols if s in stars}


def _ratio_stage(f: sp.Basic, H: int) -> Optional[int]:
    """``k`` when ``f`` is an applied density-ratio head ``rho_k`` (the heads the
    stage-generic refold generates), else ``None``."""
    if isinstance(f, AppliedUndef):
        name = type(f).__name__
        for k in range(H):
            if name == f"rho_{k}":
                return k
    return None


def _own_ratio_arguments(coords: "TrajectoryCoordinates", k: int) -> set:
    """The argument tuples under which ``ρ_k`` IS stage ``k``'s density ratio:
    ``(a_k, s_k)`` (Markov) and ``(a_k, s_0, …, s_k)`` (full history), starred."""
    a = coords.action(k).star()
    return {(a, coords.state(k).star()),
            (a,) + tuple(rv.star() for rv in coords.state_history(k))}


def project_onto_markov_tangent(expr: sp.Expr, coords: "TrajectoryCoordinates",
                                tangent: "FactorizedTangent") -> MarkovProjection:
    """``Π_{T_M2}`` of a refolded stagewise expression (see the module docstring).

    Raises :class:`ProjectionByRewriteRefused` if ``μ_t`` is already present, and
    :class:`StageStructureError` if the expression is not in the stage form the
    projection formula applies to.
    """
    H = coords.horizon
    present = sorted({type(f).__name__ for f in expr.atoms(sp.Function)
                      if type(f).__name__.startswith(PROJECTION_HEAD_PREFIX)})
    if present:
        raise ProjectionByRewriteRefused(
            f"the refolded expression already contains {present}: an identity replaced "
            f"a cumulative density ratio λ_t by the Markov ratio μ_t = E[λ_t | s_t, a_t]. "
            f"That is the tangent-space projection onto the Markov model -- it changes "
            f"the function and its variance (EqualityKind.PROJECTION) -- and may only be "
            f"made by the projection pass, with its obligations, never by a rewrite")
    stars = _star_index(coords)
    by_name = {f.of: f for f in tangent.factors}
    order = list(coords.joint_order)

    groups: Dict[int, List[Tuple[sp.Expr, sp.Expr]]] = {}
    initial: List[sp.Expr] = []
    for term in sp.Add.make_args(sp.expand(expr)):
        ratios, rest = [], []
        for f in sp.Mul.make_args(term):
            base, exp = (f.base, f.exp) if isinstance(f, sp.Pow) else (f, 1)
            k = _ratio_stage(base, H)
            if k is None:
                rest.append(f)
                continue
            if exp != 1:
                raise StageStructureError(
                    f"the term {term} carries ρ_{k} to the power {exp}; a stage weight "
                    f"is a product of distinct density ratios")
            ratios.append((k, base))
        if not ratios:
            initial.append(term)
            continue
        ks = sorted(k for k, _ in ratios)
        t = ks[-1]
        if ks != list(range(t + 1)):
            raise StageStructureError(
                f"the term {term} is weighted by ρ_{ks}: not a cumulative ratio "
                f"λ_t = ρ_0 ⋯ ρ_t, so it is not a stage term of the policy-value form")
        for k, base in ratios:
            own = _own_ratio_arguments(coords, k)
            if tuple(base.args) not in own:
                raise StageStructureError(
                    f"the term {term} carries {base}: ρ_{k} is applied to "
                    f"({', '.join(map(str, base.args))}), not to stage {k}'s own "
                    f"coordinates ({' or '.join('(' + ', '.join(map(str, o)) + ')' for o in sorted(own, key=len))}); "
                    f"the weight is not the compiled cumulative ratio λ_{t} = "
                    f"{' · '.join(f'ρ_{j}' for j in range(t + 1))}, so the projection "
                    f"formula does not apply to it")
        weight = sp.Mul(*[b for _, b in sorted(ratios, key=lambda kb: kb[0])])
        groups.setdefault(t, []).append((weight, sp.Mul(*rest)))

    if not groups:
        raise StageStructureError("no stage term (a density-ratio-weighted residual) was "
                                  "found; the expression is not in stagewise form")

    out = MarkovProjection(model="M2", unprojected=expr, projected=sp.Integer(0),
                           tangent=tangent.describe())
    projected_terms: List[sp.Expr] = []
    for t in sorted(groups):
        weights = {w for w, _ in groups[t]}
        if len(weights) != 1:
            raise StageStructureError(
                f"stage {t} carries two different weights {sorted(map(str, weights))}; "
                f"a stage has one cumulative ratio")
        (W,) = weights
        eps = sp.Add(*[r for _, r in groups[t]])
        # The block this stage's residual must lie in: the factor right after a_t.
        a_t = coords.action(t).name
        nxt = order[order.index(a_t) + 1]
        fac = by_name[nxt]
        allowed = {fac.of, *fac.given}
        if not set(fac.given) >= {coords.state(t).name, a_t}:
            raise StageStructureError(
                f"the compiled factor p({fac.of} | {', '.join(fac.given)}) does not "
                f"condition on the stage's state and action ({coords.state(t).name}, "
                f"{a_t}); the per-stage projection formula does not apply")
        extra = _reads(eps, stars) - allowed
        if extra:
            raise StageStructureError(
                f"the stage-{t} residual {eps} reads {sorted(extra)}, outside the block "
                f"B({fac.of} | {', '.join(fac.given)}) of the declared model: a "
                f"full-history regression is the Markov one only after the model's "
                f"almost-sure identities (the Markov rule set) have run")
        given = tuple(fac.given)
        reads_w = _reads(W, stars)
        if reads_w <= set(given):
            new_w, nuis = W, None
        else:
            head = sp.Function(mu_name(t))
            star_of = {rv.name: rv.star() for rv in coords.all_coordinates()}
            new_w = head(*[star_of[c] for c in given])
            lam_text = " · ".join(f"ρ_{k}" for k in range(t + 1))
            nuis = {"name": mu_name(t), "arguments": ", ".join(given),
                    "definition": f"E_P[{lam_text} | {', '.join(given)}]",
                    "cumulative_ratio": str(W),
                    "source": "Kallus and Uehara 2020, Table 4 (p. 36): μ_t = E[λ_t | "
                              "s_t, a_t]; Eq. (5), p. 20: μ_t = ρ_t · E[λ_{t−1} | s_t]"}
            out.nuisances.append(nuis)
        projected_terms.append(sp.expand(new_w * eps))
        block = f"B({fac.of} | {', '.join(fac.given)})"
        out.stages.append({"stage": str(t), "weight": str(W),
                           "projected_weight": str(new_w), "residual": str(eps),
                           "block": block})
        out.obligations.append(
            f"stage {t}: the residual {eps} lies in {block} -- a function of "
            f"({', '.join(sorted(allowed))}) [checked structurally here] centred given "
            f"({', '.join(given)}) [the regression's definition in M2]")
        if nuis is not None:
            out.obligations.append(
                f"stage {t}: ({W} − {new_w})·({eps}) ⟂ T_M2, with {new_w} = E[{W} | "
                f"{', '.join(given)}] -- the projection step (Kallus and Uehara p. 44; "
                f"MarkovTangent.stage_resid_perp, derived from the M2 clauses)")
    init = sp.Add(*initial)
    extra = _reads(init, stars) - {coords.state(0).name}
    if extra:
        raise StageStructureError(
            f"the initial block {init} reads {sorted(extra)}; it must be a function of "
            f"{coords.state(0).name} alone (the block B({coords.state(0).name} | ∅))")
    out.obligations.append(
        "the projected function lies in T_M2 and represents the compiled derivative "
        "there (Π_{T_M2} φ1 = φ3; Remark 6, p. 11): it is the efficient influence "
        "function of the Markov model M2, whose tangent space the factorisation compiler "
        "derived")
    out.projected = sp.Add(*projected_terms, init)
    return out


def apply_markov_projection(result, coords: "TrajectoryCoordinates",
                            tangent: "FactorizedTangent"):
    """Project ``result.raw`` onto the declared Markov model's tangent space, in place.

    On a stage-form expression: ``result.raw`` becomes the projection, the expression
    before it is kept (``result.unprojected``), the record and every obligation travel
    on the result (``result.tangent_projection``, ``result.assumptions``), and each new
    ``μ_t`` is recorded with its definition (the model's builder carries the named
    nuisance handle). Otherwise -- the raw derivative, or a partial refold --
    nothing is projected and the result says so: it is then an influence function of
    M2 (Remark 6) but NOT its efficient one. A rewrite that already introduced ``μ_t``
    raises :class:`ProjectionByRewriteRefused`.
    """
    try:
        proj = project_onto_markov_tangent(result.raw, coords, tangent)
    except ProjectionByRewriteRefused:
        raise
    except StageStructureError as exc:
        note = (f"[unverified] NOT projected onto the Markov model's tangent space T_M2 "
                f"({exc}). The returned expression is a gradient of the declared Markov "
                f"model M2 (Kallus and Uehara, Remark 6) but not its efficient influence "
                f"function, which is the projection; refold it with the model's identity "
                f"bundle (mdp_dr_ope_model(...).identities()) to obtain it")
        if note not in result.assumptions:
            result.assumptions = tuple(result.assumptions) + (note,)
        return result
    result.unprojected = result.raw
    result.raw = proj.projected
    result.tangent_projection = proj.to_dict()
    lines = [f"[projection] Π_{{T_M2}}: the efficient influence function of the Markov "
             f"model M2 is the projection of the derived (M1) influence function onto "
             f"its tangent space, {proj.tangent.split(' — ')[0]} (Kallus and Uehara 2020, Theorem 3 "
             f"and Remark 6); a projection, not an equality: the function and its "
             f"variance change"]
    for n in proj.nuisances:
        lines.append(f"definition: {n['name']}({n['arguments']}) = {n['definition']}  "
                     f"({n['source']})")
    lines += [f"[projection obligation] {o}" for o in proj.obligations]
    for line in lines:
        if line not in result.assumptions:
            result.assumptions = tuple(result.assumptions) + (line,)
    return result
