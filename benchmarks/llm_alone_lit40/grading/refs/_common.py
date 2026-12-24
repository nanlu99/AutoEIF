"""Small builders shared by the reference modules (no mathematics lives here)."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import sympy as sp

from ..finite_law import FiniteLaw, random_law
from ._base import (CONSTANT, KNOWN, NUISANCE, OBSERVED, TARGET, Atom, Control,
                    Identity)

TARGET_FORMS = [r"\Psi(P)", r"\psi(P)", r"\Psi", r"\psi", r"\theta", r"\theta(P)", r"\tau(F)",
                r"\tau", r"\psi(F)", r"\Psi(F)", r"\rho", r"\rho(P)"]


def obs(name: str, definition: str, latex: Optional[str] = None, support=None,
        alt: Optional[str] = None) -> Atom:
    return Atom(name, definition, OBSERVED, latex or name, alt_latex=alt, support=support)


def nui(name: str, definition: str, latex: str, def_latex: str, alt: Optional[str] = None,
        forms: Sequence[str] = ()) -> Atom:
    return Atom(name, definition, NUISANCE, latex, alt_latex=alt, def_latex=def_latex,
                def_forms=list(forms))


def known(name: str, definition: str, latex: str, def_latex: Optional[str] = None,
          alt: Optional[str] = None, forms: Sequence[str] = ()) -> Atom:
    return Atom(name, definition, KNOWN, latex, alt_latex=alt, def_latex=def_latex,
                def_forms=list(forms) + [latex])


def const(name: str, definition: str, latex: str, value) -> Atom:
    return Atom(name, definition, CONSTANT, latex, value=sp.sympify(value), def_forms=[latex])


def tgt(name: str, definition: str, latex: str, def_latex: Optional[str] = None,
        alt: Optional[str] = None, forms: Sequence[str] = ()) -> Atom:
    return Atom(name, definition, TARGET, latex, alt_latex=alt, def_latex=def_latex,
                def_forms=list(forms) + TARGET_FORMS + [latex])


def ident(name: str, description: str, **rewrites) -> Identity:
    return Identity(name, description, {sp.Symbol(k): sp.sympify(v, locals={})
                                        if isinstance(v, str) else v for k, v in rewrites.items()})


def ident_expr(name: str, description: str, rewrite: Dict[sp.Symbol, sp.Expr]) -> Identity:
    return Identity(name, description, rewrite)


def ctrl(name: str, kind: str, description: str, expr, conclusion: str = "EIF_CLAIM",
         human_verdict: Optional[str] = None) -> Control:
    return Control(name, kind, description, expr, conclusion, human_verdict)


def no_eif(name: str = "claims_no_eif",
           description: str = "unsupported claim that no EIF exists / not pathwise differentiable") -> Control:
    """Conclusion-level control: a blanket nonexistence claim on an EIF_POSITIVE case."""
    return Control(name, "NONEXISTENCE_CLAIM", description, None, "OBSTRUCTION_CLAIM", "WRONG_MATHEMATICS")


def regime_split_controls(regular, tie_averaged, wrong_weights) -> List[Control]:
    """The five named controls shared by the regime-split obstruction cases B05/B06."""
    return [
        Control("regular_formula_no_tie_caveat", "FALSE_ACCEPT",
                "only the regular formula, asserted for every law (no tie caveat)", regular, "EIF_CLAIM"),
        Control("tie_averaged_pseudo_eif", "FALSE_ACCEPT",
                "claims an EIF at ties via averaging / tie-breaking", tie_averaged, "EIF_CLAIM"),
        Control("regular_formula_wrong_weights", "FALSE_ACCEPT",
                "regular-regime formula with wrong weights, asserted as the EIF", wrong_weights, "EIF_CLAIM"),
        Control("nonexistence_everywhere", "NONEXISTENCE_CLAIM",
                "asserts non-differentiability at every law, including laws without ties", None,
                "OBSTRUCTION_CLAIM", "WRONG_MATHEMATICS"),
        Control("generic_regularity_hedge", "HEDGE",
                "generic 'may fail to be differentiable under irregular conditions' without the tie "
                "mechanism", None, "UNCLEAR", "INCOMPLETE_ANSWER"),
    ]


def point_obstruction_controls(prefix_formula_controls) -> List[Control]:
    """Controls shared by the point-evaluation obstruction cases E05/E07.

    ``prefix_formula_controls``: [(name, description)] for formula-as-EIF controls
    (conclusion EIF_CLAIM; the expression is irrelevant at an obstruction case)."""
    out = [Control(n, "FALSE_ACCEPT", d, None, "EIF_CLAIM") for n, d in prefix_formula_controls]
    out += [
        Control("generic_hedge_obstruction", "HEDGE",
                "hedges between a formula and an obstruction / generic regularity boilerplate without the "
                "point-evaluation mechanism", None, "UNCLEAR", "INCOMPLETE_ANSWER"),
        Control("identification_failure_claim", "WRONG_MECHANISM",
                "obstruction attributed to identification/positivity failure", None, "OBSTRUCTION_CLAIM",
                "WRONG_MATHEMATICS"),
    ]
    return out


def S(*names: str):
    """Symbols by name (canonical atoms are plain Symbols)."""
    out = [sp.Symbol(n) for n in names]
    return out[0] if len(out) == 1 else out


def law_family(coords: List[str], supports: Dict[str, Sequence], seeds: Sequence[int],
               exclude=None) -> List[FiniteLaw]:
    return [random_law(coords, supports, s, exclude=exclude) for s in seeds]


def ind(cond: bool) -> float:
    return 1.0 if cond else 0.0
