"""The per-stage tangent projection for the typed policy value in the Markov model M2.

The typed kind ``trajectory_policy_value`` at two stages derives ONE candidate for
both of Kallus and Uehara's models: Theorem 1's function (their M1 EIF), written by
the derivation as one fraction over the printed denominators (the full-history
``nmdp`` certificate certifies it on all of ``L²₀(P)``). In the Markov model M2
(model ``mdp``) the tangent space
is the factorisation compiler's ``T_M2 = ⊕ B(v | pa(v))`` and the efficient influence
function is the projection of that candidate onto it -- Theorem 3:

    Π_{T_M2}(λ₁(R − q1) + η₀(v1 − q0) + v0 − θ) = μ₁(R − q1) + η₀(v1 − q0) + v0 − θ,

    μ₁ = E[λ₁ | S1, A1]   (Kallus and Uehara, Table 4, p. 36),

with every other object the derivation's own (full-history regressions bound exactly
as the full-history ``nmdp`` certificate binds them; in M2 they are almost surely their Markov readings).
This module is that step on the canonical IR:

1. DECOMPOSE: the derived candidate must equal the stagewise representer built from
   the estimand (:func:`autoeif.formal.nmdp2_value_codegen.representer_for`) minus the
   centring atom, as rational functions of the IR's atoms up to the two printed
   denominators' inverses -- the same exact polynomial-division check the M1 route
   uses. Anything else is not projected (the reason is returned).
2. PROJECT, stage by stage: the stage-0 weight ``η₀`` reads ``(S0, A0)`` only, so its
   conditional expectation given ``(S0, A0)`` is itself and it stays; the stage-1
   weight ``λ₁ = η₀η₁`` reads the whole history and becomes ``μ₁ =
   CondExp(λ₁ | S1, A1)``, a new IR node (a conditional expectation of a bounded
   function -- no new primitive).

The obligations (each residual in its block of ``T_M2``, ``(λ₁ − μ₁)(R − q1) ⟂ T_M2``,
the projected candidate in ``T_M2``) are carried on the record; the formal route
discharges them in Lean (``lean/proofs/MDP2Value.lean``) and the numerical layer
checks representation and membership on a basis of ``T_M2`` at laws of the model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import List, Optional

from .ir import Add, CondExp, Const, IRNode, Mul, Pow, serialize
from .spec import ProblemSpec

__all__ = ["PolicyProjection", "project_markov", "project_two_stage_markov",
           "project_three_stage_markov", "markov_projection_atoms"]


@dataclass
class PolicyProjection:
    """The outcome of the typed per-stage projection (duck-compatible with
    :class:`autoeif.project_symbolic.SymbolicProjection` where the pipeline reads it)."""

    node: Optional[IRNode] = None
    reason: str = ""
    dimension: int = 0
    stages: List[dict] = field(default_factory=list)
    obligations: List[str] = field(default_factory=list)
    unprojected_ir: str = ""

    @property
    def ok(self) -> bool:
        return self.node is not None

    def to_dict(self) -> dict:
        return {"available": self.ok, "reason": self.reason, "dimension": self.dimension,
                "kind": "markov_stage_projection", "stages": list(self.stages),
                "obligations": list(self.obligations)}


def markov_projection_atoms(spec: ProblemSpec) -> dict:
    """The IR atoms of the two-stage representer (shared with the M1 route) plus the
    projection's ``λ₁`` and ``μ₁ = CondExp(λ₁ | S1, A1)``."""
    from .formal.nmdp2_value_codegen import _atoms, names

    n = names(spec)
    x = dict(_atoms(n))
    eta0 = Mul((x["pe0"], x["f0"], Pow(x["f01"], -1)))
    eta1 = Mul((x["pe1"], x["f012"], Pow(x["f0123"], -1)))
    lam1 = Mul((eta0, eta1))
    x.update(eta0=eta0, eta1=eta1, lam1=lam1, mu1=CondExp(lam1, (n["s1"], n["a1"])))
    return x


def project_two_stage_markov(spec: ProblemSpec, node: IRNode) -> PolicyProjection:
    """``Π_{T_M2}`` of the derived two-stage candidate (see the module docstring)."""
    from .formal.nmdp2_value_codegen import binding_coefficients, names

    out = PolicyProjection(unprojected_ir=serialize(node))
    if spec.estimand.kind != "trajectory_policy_value" or spec.model.kind != "mdp" \
            or len(spec.estimand.params["stages"]) != 2:
        out.reason = ("the two-stage per-stage Markov projection applies to the two-stage "
                      "policy value in the model 'mdp' only")
        return out
    try:
        found = binding_coefficients(spec, node)
    except Exception as exc:  # noqa: BLE001 -- an unreadable candidate is not projected
        out.reason = (f"the derived candidate could not be read as the stagewise "
                      f"representer ({type(exc).__name__}: {exc})")
        return out
    if found is None:
        out.reason = ("the derived candidate is not the stagewise representer λ₁(R − q1) + "
                      "η₀(v1 − q0) + v0 minus the centring constant (exact polynomial "
                      "division up to the printed denominators' inverses); the per-stage "
                      "projection formula applies to that form only, so nothing is "
                      "substituted")
        return out
    n = names(spec)
    x = markov_projection_atoms(spec)
    minus = Const(Fraction(-1))
    stage1 = Mul((x["mu1"], Add((x["R"], Mul((minus, x["q1"]))))))
    stage0 = Mul((x["eta0"], Add((Mul((x["f012"], x["g1"])), Mul((minus, x["q0"]))))))
    init = Mul((x["f0"], x["g0"]))
    out.node = Add((stage1, stage0, init, Mul((minus, x["theta"]))))
    out.dimension = 2
    s0, a0, s1, a1, r = (n[k] for k in ("s0", "a0", "s1", "a1", "r"))
    out.stages = [
        {"stage": 0, "weight": "η₀ = π^e(A0 | S0)·f_0/f_01", "projected_weight": "η₀ (reads "
         f"({s0}, {a0}) only: its own conditional expectation)",
         "block": f"B({s1} | {s0}, {a0})", "residual": "v1 − q0"},
        {"stage": 1, "weight": "λ₁ = η₀η₁", "projected_weight":
         f"μ₁ = E[λ₁ | {s1}, {a1}] (Table 4, p. 36)", "block": f"B({r} | {s1}, {a1})",
         "residual": f"{r} − q1"}]
    out.obligations = [
        f"stage 0: v1 − q0 lies in B({s1} | {s0}, {a0}) (q0 = E[v1 | {s0}, {a0}])",
        f"stage 1: {r} − q1 lies in B({r} | {s1}, {a1}): q1 = E[{r} | H_a1] is almost "
        f"surely E[{r} | {s1}, {a1}] in the Markov model (Kallus and Uehara's M2; "
        f"the emission clause)",
        f"stage 1: (λ₁ − μ₁)·({r} − q1) ⟂ T_M2 (Kallus and Uehara p. 44; "
        f"MarkovTangent.stage_resid_perp, derived from the M2 clauses)",
        "the projected candidate lies in T_M2 and represents the compiled derivative "
        "there: Theorem 3, the efficient influence function of M2"]
    out.reason = ("per-stage projection onto the Markov model's tangent space T_M2 "
                  "(Kallus and Uehara 2020, Theorem 3 and Remark 6): the stage-1 weight "
                  "λ₁ = η₀η₁ replaced by μ₁ = E[λ₁ | S1, A1]")
    return out


def project_three_stage_markov(spec: ProblemSpec, node: IRNode) -> PolicyProjection:
    """``Π_{T_M2}`` of the derived THREE-stage candidate.

    The same two steps as at two stages, at ``T = 2``:

    1. DECOMPOSE: the derived candidate must equal the stagewise representer built from
       the estimand (:func:`autoeif.formal.mdp3_value_codegen.representer_for`: Theorem
       1 at ``T = 2``, ``λ₂(R − q2) + λ₁(v2 − q1) + η₀(v1 − q0) + v0``) minus the
       centring atom, by exact polynomial division up to the three printed denominators'
       inverses. Anything else is not projected (the reason is returned).
    2. PROJECT, stage by stage: ``η₀`` reads ``(S0, A0)`` only and stays; ``λ₁ = η₀η₁``
       becomes ``μ₁ = CondExp(λ₁ | S1, A1)`` and ``λ₂ = η₀η₁η₂`` becomes ``μ₂ =
       CondExp(λ₂ | S2, A2)`` (Kallus and Uehara, Table 4, p. 36) -- new IR nodes, each a
       conditional expectation of a bounded function.

    Theorem 3 at ``T = 2`` on the derivation's own atoms
    (:func:`autoeif.formal.mdp3_value_codegen.projected_candidate`). The obligations are
    carried on the record; the formal route discharges them in Lean
    (``lean/proofs/MDP3Value.lean``) and the numerical layer checks representation and
    membership on a basis of ``T_M2``.
    """
    from .formal import mdp3_value_codegen as cg

    out = PolicyProjection(unprojected_ir=serialize(node))
    if spec.estimand.kind != "trajectory_policy_value" or spec.model.kind != "mdp" \
            or len(spec.estimand.params["stages"]) != 3:
        out.reason = ("the three-stage per-stage Markov projection applies to the "
                      "three-stage policy value in the model 'mdp' only")
        return out
    try:
        found = cg.is_stagewise_representer(spec, node)
    except Exception as exc:  # noqa: BLE001 -- an unreadable candidate is not projected
        out.reason = (f"the derived candidate could not be read as the stagewise "
                      f"representer ({type(exc).__name__}: {exc})")
        return out
    if not found:
        out.reason = ("the derived candidate is not the stagewise representer λ₂(R − q2) + "
                      "λ₁(v2 − q1) + η₀(v1 − q0) + v0 minus the centring constant (exact "
                      "polynomial division up to the printed denominators' inverses); the "
                      "per-stage projection formula applies to that form only, so nothing "
                      "is substituted")
        return out
    n = cg.names(spec)
    s0, a0, s1, a1, s2, a2, r = (n[k] for k in ("s0", "a0", "s1", "a1", "s2", "a2", "r"))
    out.node = cg.projected_candidate(spec)
    out.dimension = 3
    out.stages = [
        {"stage": 0, "weight": "η₀ = π^e(A0 | S0)·f_0/f_01", "projected_weight": "η₀ (reads "
         f"({s0}, {a0}) only: its own conditional expectation)",
         "block": f"B({s1} | {s0}, {a0})", "residual": "v1 − q0"},
        {"stage": 1, "weight": "λ₁ = η₀η₁", "projected_weight":
         f"μ₁ = E[λ₁ | {s1}, {a1}] (Table 4, p. 36)", "block": f"B({s2} | {s1}, {a1})",
         "residual": "v2 − q1"},
        {"stage": 2, "weight": "λ₂ = η₀η₁η₂", "projected_weight":
         f"μ₂ = E[λ₂ | {s2}, {a2}] (Table 4, p. 36)", "block": f"B({r} | {s2}, {a2})",
         "residual": f"{r} − q2"}]
    out.obligations = [
        f"stage 0: v1 − q0 lies in B({s1} | {s0}, {a0}) (q0 = E[η₁η₂{r} | {s0}, {a0}] = "
        f"E[v1 | {s0}, {a0}], towers)",
        f"stage 1: v2 − q1 lies in B({s2} | {s1}, {a1}): v2 = E[η₂{r} | H_s2] is almost "
        f"surely a function of {s2} in the Markov model (Kallus and Uehara's M2) "
        f"and q1 = E[v2 | H_a1] is E[v2 | {s1}, {a1}] (the "
        f"transition clause)",
        f"stage 2: {r} − q2 lies in B({r} | {s2}, {a2}): q2 = E[{r} | H_a2] is almost "
        f"surely E[{r} | {s2}, {a2}] in M2 (the emission clause)",
        "stages 1, 2: (λ_t − μ_t)·ε_t ⟂ T_M2 (Kallus and Uehara p. 44; "
        "MarkovTangent.stage_resid_perp, derived from the M2 clauses)",
        "the projected candidate lies in T_M2 and represents the compiled derivative "
        "there: Theorem 3 at T = 2, the efficient influence function of M2"]
    out.reason = ("per-stage projection onto the Markov model's tangent space T_M2 "
                  "(Kallus and Uehara 2020, Theorem 3 and Remark 6): the stage weights "
                  "λ₁ = η₀η₁ and λ₂ = η₀η₁η₂ replaced by μ₁ = E[λ₁ | S1, A1] and "
                  "μ₂ = E[λ₂ | S2, A2]")
    return out


def project_markov(spec: ProblemSpec, node: IRNode) -> PolicyProjection:
    """``Π_{T_M2}`` of the derived candidate at two or three stages; any
    other horizon is not projected (the reason is returned)."""
    n_stages = len(spec.estimand.params.get("stages", ())) \
        if spec.estimand.kind == "trajectory_policy_value" else 0
    if n_stages == 2:
        return project_two_stage_markov(spec, node)
    if n_stages == 3:
        return project_three_stage_markov(spec, node)
    out = PolicyProjection(unprojected_ir=serialize(node))
    out.reason = (f"the per-stage Markov projection is implemented at two and three stages "
                  f"of the policy value in the model 'mdp'; this problem has {n_stages}")
    return out
