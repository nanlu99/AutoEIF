"""Proposer side of the bounded-score path-class bridge.

Emits, inside a generated certificate, the final headline clause and its proof
from ``lean/proofs/BoundedScorePath.lean``: the affine-path derivative clause
the certificate already proves, plus its efficient-influence-function clause,
give StatLean's selected-path pathwise differentiability relative to the
bounded-score cone and the candidate as the efficient influence function of
that derivative.

This is a PROPOSAL. The declared type the runner checks is rendered separately
(``bounded_path_contract``); nothing here is trusted until the kernel, the
statement binding and the axiom audit accept the certificate.
"""
from __future__ import annotations

from typing import Sequence, Tuple

from .prelude_pin import inline_prelude

__all__ = ["PRELUDE_FILE", "IMPORTS", "bridge_prelude", "final_clause",
           "final_clause_proof", "bounded_factor"]

PRELUDE_FILE = "BoundedScorePath.lean"

#: Modules the inlined prelude imports beyond the certificate template's own.
IMPORTS: Tuple[str, ...] = (
    "StatLean.AsymptoticStatistics.Core.MassMethod",
    "StatLean.AsymptoticStatistics.Core.NondominatedPathwise",
    "Mathlib.Analysis.Calculus.Deriv.Slope",
)

_NS = "AutoEIF.BoundedScorePath"
_PD = "AsymptoticStatistics.Core.NondominatedPathwise.NondominatedPathwiseDifferentiableAt"
_TS = "AsymptoticStatistics.Core.NondominatedTangent.tangentSpace"
_CONE = f"({_NS}.boundedScoreCone P)"


def bridge_prelude() -> str:
    """``lean/proofs/BoundedScorePath.lean``, pasted through the pinning mechanism."""
    return inline_prelude(PRELUDE_FILE, "strip_imports_and_axiom_prints")


def final_clause(psi: str, deriv: str, candidate: str,
                 premises: Sequence[Tuple[str, str]] = (), pad: str = "      ") -> str:
    """The clause, as the certificate's own theorem states it."""
    lines = []
    if premises:
        lines.append("∀ " + " ".join(f"({name} : {typ})" for name, typ in premises) + ",")
    lines += [
        f"Nonempty ({_PD} P {_CONE} ({psi})) ∧",
        f"{_TS} {_CONE} = ⊤ ∧",
        f"∀ (hpd : {_PD} P {_CONE} ({psi})),",
        f"  Pathwise.IsEfficientInfluenceFunction P ({_TS} {_CONE}) hpd.derivative",
        f"    {candidate} ∧",
        f"  ∀ (v : ↥({_TS} {_CONE})),",
        f"    hpd.derivative v = {deriv} ⟨(v : ↥(L2ZeroMean P)), Submodule.mem_top⟩",
    ]
    return ("\n" + pad).join(lines)


def bounded_factor(kernel_hypothesis: str, measurable: str, bound: str) -> str:
    """``Integrable (K·s)`` from ``Integrable K`` and a bounded measurable score."""
    return f"({_NS}.integrable_mul_bounded {kernel_hypothesis} {measurable} {bound})"


def final_clause_proof(psi: str, deriv: str, candidate: str, eif: str, second: str,
                       premise_names: Sequence[str] = (),
                       extra_args: str = "", score_names: str =
                       "cM hpositive hbound hmeas hintegrable hzero") -> str:
    """Tactic lines proving the clause from the two clauses already in scope.

    ``eif`` proves the influence-function clause; ``second`` names the proved
    affine-path clause. ``extra_args`` discharges whatever that clause asks per
    score beyond the score itself, written with ``score_names``.
    """
    lines = []
    if premise_names:
        lines.append("intro " + " ".join(premise_names))
    tail = f" {extra_args}" if extra_args else ""
    lines += [
        f"exact {_NS}.isEIF_relative_to_boundedScorePaths P",
        f"  ({psi}) ({deriv}) {candidate}",
        f"  ({eif})",
        f"  (fun g s hrep {score_names} =>",
        f"    ({second} g s hrep {score_names}{tail}).2.2.2)",
    ]
    return "\n".join(lines)
