"""Verify a compiled tangent space, and the candidate's membership in it.

Two separate questions:

**Is the compiled tangent space a tangent space?**
A projection onto a closed subspace of ``L²(P)`` must be idempotent,
self-adjoint, and leave a residual orthogonal to its range; a tangent space must
additionally live inside ``L²₀(P)``; and a factorised model's blocks must be
mutually orthogonal or the direct sum is not a direct sum. These are checked
exactly, on every reference law.

**Is the candidate in it?**
For ``T = L²₀(P)`` this is free. For a proper subspace it is an
obligation, and the one most easily forgotten: a restricted model admits *many*
influence functions, and only the one lying in ``T`` is the efficient one.
Reporting an influence function that is not in ``T`` as "the EIF" would
overstate the result exactly where the user is least able to check it.

Both are computations on finitely supported laws, not proofs: they check the
compiler's output on those laws only. The formal status of the compiled tangent
space is reported separately: ``TANGENT_PROVED`` where a Lean proof of the
decomposition exists (a full factorisation, the Cox model), otherwise a status
saying the decomposition is not formalised here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Callable, List, Mapping, Optional, Sequence

from .numeric import (
    DiscreteLaw,
    DiscreteLayerInapplicable,
    ZeroMassCell,
    default_laws,
    eval_ir,
    law_scalars,
    psi_evaluator,
)
from .projection import inner, project, tangent_diagnostics
from .spec import ProblemSpec

__all__ = ["TangentResult", "declared_dag_scope", "verify_tangent"]


@dataclass
class TangentResult:
    """What was established about the tangent space and the candidate in it."""

    status: str = "TANGENT_STRUCTURAL"      # from the compiled tangent
    describe: str = ""
    is_full: bool = True
    formal_entry_point: str = ""
    # IN_TANGENT | NOT_IN_TANGENT | ERROR | NOT_CHECKED (no law could evaluate it)
    # | NOT_APPLICABLE (the default: T = L²₀(P), membership is free)
    membership: str = "NOT_APPLICABLE"
    max_membership_residual: str = "0"      # exact rational, as a string
    projection_laws: str = "NOT_CHECKED"    # OK | VIOLATED | NOT_CHECKED
    laws: tuple = ()
    obligations: tuple = ()
    excluded_directions_checked: int = 0
    failures: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    #: What the tangent space IS, for a model that declares conditional
    #: independence: the compiler's declared DAG tangent at its own status,
    #: connected to the model by declaration, never a full-model claim. Empty
    #: otherwise, and then omitted from the serialised record.
    tangent_scope: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.failures

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "describe": self.describe,
            "is_full": self.is_full,
            "formal_entry_point": self.formal_entry_point,
            "membership": self.membership,
            "max_membership_residual": self.max_membership_residual,
            "projection_laws": self.projection_laws,
            "laws": list(self.laws),
            "obligations": list(self.obligations),
            "excluded_directions_checked": self.excluded_directions_checked,
            "failures": self.failures[:10],
            "warnings": self.warnings,
            **({"tangent_scope": dict(self.tangent_scope)} if self.tangent_scope else {}),
        }


def declared_dag_scope(tangent) -> dict:
    """The scope record of a compiled tangent that declares conditional
    independence, or ``{}`` for any other tangent.

    The tangent is the factorisation compiler's ``T = ⊕_v B(v | pa(v))`` for the
    DECLARED parent sets: its status is the compiler's own (``TANGENT_UNVERIFIED``
    -- block orthogonality under the declared independences and score
    attainability are not formalised here) and its connection to the model is
    DECLARED. Every efficiency statement about a candidate is relative to it; it is
    never a statement about the nonparametric (full) model.
    """
    if not getattr(tangent, "declares_independence", False):
        return {}
    text = getattr(tangent, "_independence_text", None)
    return {
        "tangent": "declared_dag",
        "status": getattr(tangent, "status", "TANGENT_UNVERIFIED"),
        "connection": "DECLARED",
        "full_model_claim": False,
        "declared_independences": [text(r) if text else str(r)
                                   for r in getattr(tangent, "independences", ())],
        "claim": ("efficiency is assessed relative to the DECLARED DAG tangent space "
                  "T = ⊕ B(v | pa(v)) of the declared factorisation, at laws of that "
                  "model only; this is not a full-model (nonparametric) claim, and the "
                  "decomposition is not formally verified here (TANGENT_UNVERIFIED)"),
    }


def verify_tangent(
    spec: ProblemSpec,
    candidate=None,
    *,
    laws: Sequence[DiscreteLaw] = (),
    params: Optional[Mapping[str, Fraction]] = None,
    nuisances: Optional[Mapping[str, Callable]] = None,
) -> TangentResult:
    """Check the compiled tangent space, and the candidate's place in it."""
    tangent = spec.model.tangent
    out = TangentResult(
        status=getattr(tangent, "status", "TANGENT_STRUCTURAL"),
        describe=tangent.describe(),
        is_full=tangent.is_full,
        formal_entry_point=tangent.formal_entry_point(),
        obligations=tuple(tangent.obligations()),
        tangent_scope=declared_dag_scope(tangent),
    )

    # A model with no finitely supported law in it (the Cox model: its baseline
    # hazard is atomless) has no finite-law projection to check. Both questions are
    # reported as NOT CHECKED, with the model's own reason -- never as a violated
    # projection, which would blame the model compiler for an inapplicable check,
    # and never as membership, which nothing here established.
    unavailable = getattr(tangent, "finite_law_unavailable", "")
    if unavailable:
        out.projection_laws = "NOT_CHECKED"
        if candidate is not None and not tangent.is_full:
            out.membership = "NOT_CHECKED"
        out.warnings.append(unavailable)
        return out

    laws = list(laws) or default_laws(spec)
    if getattr(tangent, "declares_independence", False):
        # A model that declares conditional independence: its blocks are
        # orthogonal, and their sum a projection, only at laws of the model. A
        # law off it says nothing about the model's tangent space; it is skipped
        # with the violated statement, never reported as a violated projection
        # (which would blame the compiler for an inapplicable check).
        kept = []
        for law in laws:
            bad = tangent.law_violations(law)
            if bad:
                out.warnings.append(
                    f"law {law.label!r} is outside the declared model, so neither "
                    f"the projection laws nor membership were checked on it: {bad[0]}")
            else:
                kept.append(law)
        laws = kept
    out.laws = tuple(law.label for law in laws)

    # --- 1. Does the projection obey the projection laws? -----------------
    checked_any = False
    incomplete = False
    for law in laws:
        try:
            diag = tangent_diagnostics(tangent, law)
        except NotImplementedError as exc:
            out.projection_laws = "NOT_CHECKED"
            out.warnings.append(
                f"no projection is encoded for this tangent kind, so neither "
                f"the projection laws nor candidate membership could be "
                f"checked: {exc}"
            )
            return out
        checked_any = checked_any or diag.checked
        if not diag.checked:
            incomplete = True
            out.warnings.append(f"law {law.label!r}: {diag.reason}")
        if diag.failures:
            out.projection_laws = "VIOLATED"
            out.failures.extend(
                f"law {law.label!r}: {f}" for f in diag.failures[:3]
            )
    if checked_any and not incomplete and out.projection_laws != "VIOLATED":
        out.projection_laws = "OK"

    # --- 2. Did dropping a block actually shrink the space? ---------------
    # A compiler bug that produced a smaller *description* of the same space
    # would be invisible without this: each excluded direction must be wholly
    # outside T, i.e. its residual must carry all of its norm.
    excluded = getattr(tangent, "excluded_directions", None)
    if excluded is not None:
        for law in laws:
            for name, s in excluded(law):
                out.excluded_directions_checked += 1
                res = [a - b for a, b in zip(s, project(tangent, law, s))]
                if inner(law, res, res) != inner(law, s, s):
                    out.failures.append(
                        f"law {law.label!r}: excluded direction {name!r} is not "
                        f"orthogonal to T; the block was described as removed "
                        f"but the tangent space did not actually shrink"
                    )

    # --- 3. Is the candidate in T? ----------------------------------------
    if candidate is None:
        return out
    if tangent.is_full:
        # Membership is automatic once the candidate is mean-zero, which the
        # numerical verifier already checks; claiming more would be noise.
        out.membership = "NOT_APPLICABLE"
        return out

    worst = Fraction(0)
    # The laws on which membership was actually EVALUATED. Zero checks establish
    # nothing: a kind whose Ψ no finite law can evaluate skips every law and
    # must not be reported IN_TANGENT.
    checked = 0
    for law in laws:
        # The scalar denoting Ψ(P) is law-dependent, so it is resolved here
        # from the independent evaluator rather than taken as a fixed number.
        params_law = dict(params or {})
        pname = spec.estimand.parameter_name
        if pname not in params_law:
            try:
                params_law[pname] = psi_evaluator(spec)(law)
            except (ZeroDivisionError, ZeroMassCell, DiscreteLayerInapplicable) as exc:
                out.warnings.append(
                    f"law {law.label!r}: Ψ(P) could not be evaluated there "
                    f"({type(exc).__name__}: {exc}), so membership was not "
                    f"checked on it"
                )
                continue
            except Exception as exc:  # noqa: BLE001
                out.membership = "ERROR"
                out.warnings.append(
                    f"could not evaluate Ψ(P) on law {law.label!r}: "
                    f"{type(exc).__name__}: {exc}"
                )
                return out
        # Every other law-dependent scalar (the per-arm centring scalars
        # of a contrast) comes from the same per-law source the numerical
        # verifier uses. Only "Ψ is undefined at this law" skips the law; any
        # other failure is a bug and surfaces as membership ERROR below.
        try:
            for name, value in law_scalars(spec, law, params_law[pname]).items():
                params_law.setdefault(name, value)
        except (ZeroDivisionError, ZeroMassCell, DiscreteLayerInapplicable) as exc:
            out.warnings.append(
                f"law {law.label!r}: a law-dependent scalar is undefined there "
                f"({type(exc).__name__}: {exc}), so membership was not checked on it"
            )
            continue
        except Exception as exc:  # noqa: BLE001
            out.membership = "ERROR"
            out.warnings.append(
                f"could not evaluate the law-dependent scalars on law "
                f"{law.label!r}: {type(exc).__name__}: {exc}"
            )
            return out
        try:
            memo: dict = {}  # Expectation/CondExp values, fixed for this law
            # Membership is in L²(P): null observations need no candidate
            # evaluation (a conditional mean there need not be identified).
            phi = [eval_ir(candidate, dict(zip(law.coords, pt)), law,
                           params=params_law, nuisances=nuisances, cache=memo)
                   if mass > 0 else Fraction(0)
                   for pt, mass in zip(law.support, law.probs)]
        except Exception as exc:  # noqa: BLE001
            out.membership = "ERROR"
            out.warnings.append(
                f"could not evaluate the candidate on law {law.label!r}: "
                f"{type(exc).__name__}: {exc}"
            )
            return out
        res = [a - b for a, b in zip(phi, project(tangent, law, phi))]
        checked += 1
        worst = max(worst, inner(law, res, res))
        if inner(law, res, res) != 0:
            out.failures.append(
                f"law {law.label!r}: the candidate is NOT in the tangent space "
                f"(‖φ − Π_T φ‖² = {inner(law, res, res)}). On a restricted "
                f"model only the influence function lying in T is the efficient "
                f"one, so this candidate is an influence function but not the "
                f"EIF for this model."
            )
    if checked == 0:
        out.membership = "NOT_CHECKED"
        out.warnings.append(
            f"membership in the tangent space was not checked on any law: Ψ(P) could "
            f"not be evaluated on any of the {len(laws)} reference law(s), so nothing "
            f"here establishes that the candidate lies in T -- on a restricted model, "
            f"that it is the EFFICIENT influence function"
        )
        return out
    out.max_membership_residual = str(worst)
    if worst != 0:
        out.membership = "NOT_IN_TANGENT"
        return out
    if checked < len(laws):
        # membership on a SUBSET of the battery is evidence, not proof. A
        # skipped law (Psi or a law scalar undefined there) is typically the one
        # that discriminates: on the surviving independence-type law the
        # nonparametric IF already lies in T. Fail closed, like a zero-law check.
        out.membership = "NOT_CHECKED"
        out.warnings.append(
            f"membership in the tangent space was evaluated on only {checked} of "
            f"{len(laws)} reference law(s) (the others were skipped because a "
            f"law-dependent scalar was undefined there); that is not proof of "
            f"membership, so IN_TANGENT is not claimed")
        return out
    out.membership = "IN_TANGENT"
    return out
