"""Compose the compiler's explicit and scalar implicit derivation paths.

Root values are NOT solved here. The independent target interpreter resolves
them at each numerical law. This adapter holds their symbols fixed for the
outer derivative, then adds the implicit-function chain contributions.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import sympy as sp

from ._pipeline.engine import OPEN_CONDITION, DerivationCondition
from ._pipeline.refolder import refold
from ._pipeline.sifter import sift
from .density_binding import DensityBinding, binding_scope, raw_context
from .dsl import E, Estimand, ImplicitEstimand
from .identities import ModelIdentity, apply_identities
from .identities.expectation_recognition import (
    linearity,
    recognise_expectations,
    recognise_expectations_peeling,
)
from .provenance import Provenance, ProvenanceReport
from .regularity import analyse as analyse_regularity
from .result import EIFResult, _fingerprint
from .target import TargetError, TargetProgram
from .target_lower import LoweredTarget


@dataclass(frozen=True)
class RootStage:
    """Immutable compiler inputs and outputs, before any candidate mutation."""

    name: str
    parameter: sp.Symbol
    bracket: tuple[Fraction, Fraction]
    equation: sp.Expr
    jacobian: sp.Expr
    derivative: sp.Expr
    outer_coefficient: sp.Expr

    def to_json(self) -> dict:
        return {
            "name": self.name,
            "parameter": str(self.parameter),
            "bracket": [str(value) for value in self.bracket],
            "equation": str(self.equation),
            "equation_sha256": _fingerprint(self.equation),
            "jacobian": str(self.jacobian),
            "jacobian_sha256": _fingerprint(self.jacobian),
            "derivative": str(self.derivative),
            "derivative_sha256": _fingerprint(self.derivative),
            "outer_coefficient": str(self.outer_coefficient),
            "outer_coefficient_sha256": _fingerprint(self.outer_coefficient),
        }


def _merge_bindings(destination: dict[str, DensityBinding],
                    incoming: dict[str, DensityBinding]) -> None:
    """A reused density head must retain its definition and dominating measure."""
    for name, binding in incoming.items():
        if name in destination and destination[name] != binding:
            raise TargetError(
                f"root subderivations give density head {name!r} conflicting bindings")
        destination[name] = binding


def _compact(expression: sp.Expr) -> sp.Expr:
    """Use the refold/recognition passes of the ordinary implicit route."""
    out = refold(expression, ())
    with linearity(True):
        for recognise in (recognise_expectations, recognise_expectations_peeling):
            out = apply_identities(out, [ModelIdentity.custom(fn=recognise)])
    return out


def derive_target_roots(program: TargetProgram, lowered: LoweredTarget, *,
                        refold_result: bool = True) -> EIFResult:
    """Derive ``D_P F + Σ_j ∂_θj F · IF_θj`` with the symbolic compiler.

    A scalar equation ``M(P, θ)=0`` is also the unconditional moment
    ``E_P[M(P, θ)]=0``. Wrapping it in ``E`` lets ``ImplicitEstimand`` propagate
    ALL P-dependent coefficients through its nuisance-score path.
    That path applies the defining relation only at the selected root; this
    relation and nonsingular Jacobian remain explicit, undischarged conditions.
    """
    from . import derive

    if not lowered.roots:
        raise TargetError("the root compiler adapter requires at least one lowered root")

    finish = _compact if refold_result else sift
    outer = derive(Estimand(lowered.expression), refold=refold_result)
    pieces = [outer.raw]
    subresults = [outer]
    bindings: dict[str, DensityBinding] = {}
    _merge_bindings(bindings, outer.density_bindings)
    stages = []
    conditions = []
    for root in lowered.roots:
        result = derive(ImplicitEstimand(root.parameter, E(root.equation)), refold=refold_result)
        subresults.append(result)
        _merge_bindings(bindings, result.density_bindings)
        with binding_scope() as stage_bindings:
            jacobian = finish(sp.diff(root.equation, root.parameter))
            coefficient = finish(sp.diff(lowered.expression, root.parameter))
        _merge_bindings(bindings, stage_bindings)
        stages.append(RootStage(root.name, root.parameter, root.bracket,
                                root.equation, jacobian, result.raw, coefficient))
        pieces.append(coefficient * result.raw)
        lo, hi = root.bracket
        for origin, statement, expression in (
            ("target_root_defining_relation",
             f"The selected {root.name}(P) satisfies its declared equation M(P, {root.name}) = 0; "
             "the implicit compiler uses this defining relation.", root.equation),
            ("target_root_selection",
             f"The declared equation has exactly one selected root {root.name}(P) in "
             f"the open bracket ({lo}, {hi}), persisting locally along admissible paths.",
             root.equation),
            ("target_root_jacobian",
             f"The parameter Jacobian ∂_{root.name} M(P, {root.name}(P)) is nonzero.",
             jacobian),
            ("target_root_domain",
             f"Every operation in the unsimplified equation for {root.name} is defined "
             "locally in P and in the parameter; its compiled law derivative exists "
             "and the assembled influence function is square-integrable.", root.equation),
        ):
            conditions.append(DerivationCondition(
                origin=origin, kind=OPEN_CONDITION, statement=statement,
                target=root.name, target_expression=expression))

    with binding_scope() as assembly_bindings:
        assembled = finish(sp.Add(*pieces))
    _merge_bindings(bindings, assembly_bindings)

    # Keep every subderivation's caveats and provenance, not just those of F
    # with the root symbols held fixed. No candidate override has happened.
    assumptions = tuple(dict.fromkeys(
        note for result in subresults for note in result.assumptions))
    all_conditions = tuple(condition for result in subresults for condition in result.conditions)
    all_conditions += tuple(conditions)
    assumptions += tuple(condition.tagged() for condition in conditions)
    provenance = Provenance()
    heads: set[tuple[str, str]] = set()
    for result in subresults:
        if result.provenance is not None:
            provenance = provenance | result.provenance.root
            heads.update(result.provenance.by_head)
    regularity = analyse_regularity(assembled)
    for statement in (regularity.qualification, *regularity.obligations):
        note = f"[unverified] {statement}"
        if statement and note not in assumptions:
            assumptions += (note,)

    outer.root_outer_derivative = outer.derivative
    outer.derivative = None  # the fixed-parameter outer derivative is not the assembled one
    outer.raw = assembled
    outer.compiled_derivative = assembled
    outer.target_program = program
    outer.root_stages = tuple(stages)
    outer.density_bindings = bindings
    outer.assumptions = assumptions
    outer.conditions = all_conditions
    outer.provenance = ProvenanceReport(provenance, tuple(sorted(heads)))
    outer.regularity = regularity
    if not refold_result:
        # The caller's raw lowering scope includes every equation and all
        # subderivation aliases; the early outer snapshot alone is incomplete.
        outer.raw_context = raw_context()
    return outer
