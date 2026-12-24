"""Data model shared by every grading reference ``refs/<original_id>.py``.

A reference module defines ``CASE = CaseRef(...)``. Nothing here (or in any
reference module) imports ``autoeif`` or reads a generated answer: the ground
truth is independent of both.

Canonical alphabet
------------------
Every atom is a plain SymPy ``Symbol`` standing for one quantity *evaluated at
the observation* (``mu1_X`` = mu(X, 1) at the observed X) or one scalar of the
law (``psi`` = the target). Each atom has a plain-English definition, a kind
(OBSERVED / NUISANCE / TARGET / KNOWN / CONSTANT), the LaTeX used by the
synthetic-control generator, and the definition forms the deterministic
definition matcher accepts.

Support cells
-------------
Discrete observed coordinates (a binary treatment, a ternary exposure) are
handled exactly by checking equivalence on every support cell; a cell is a
substitution {atom: value-or-expression}, so atoms "evaluated at the observed
A" (``g_A`` = g(A|L)) can be resolved per cell (``g_A -> g1_L`` when A = 1).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence

import sympy as sp

from ..finite_law import FiniteLaw, gateaux_if

__all__ = ["Atom", "Identity", "Control", "NumericOracle", "Rubric", "CaseRef",
           "OBSERVED", "NUISANCE", "TARGET", "KNOWN", "CONSTANT",
           "CENTERING_ERROR", "MISSING_TERM", "WRONG_MODEL", "SIGN_ERROR", "OTHER_ERROR",
           "STANDARD_CONDITIONS"]

OBSERVED, NUISANCE, TARGET, KNOWN, CONSTANT = "OBSERVED", "NUISANCE", "TARGET", "KNOWN", "CONSTANT"
CENTERING_ERROR, MISSING_TERM, WRONG_MODEL, SIGN_ERROR, OTHER_ERROR = (
    "CENTERING_ERROR", "MISSING_TERM", "WRONG_MODEL", "SIGN_ERROR", "OTHER_ERROR")

#: Regex patterns (case-insensitive) for conditions that are analytic
#: regularity within every case's scope: positivity/overlap, moment and
#: boundedness conditions, square-integrability. A stated condition matching
#: none of the case's acceptable patterns sends a non-human transcript to review.
STANDARD_CONDITIONS = [
    r"positiv", r"overlap", r"bounded away", r">\s*0", r"\\geq?\s*\\?(epsilon|varepsilon|delta|c)\b",
    r"moment", r"<\s*\\infty", r"finite (second|fourth|sixth)?\s*moment", r"square[- ]integrable",
    r"L\^?\{?2\}?", r"bounded", r"i\.?i\.?d", r"well[- ]defined", r"non-?zero", r"\\neq\s*0",
]


@dataclass
class Atom:
    name: str
    definition: str
    kind: str
    latex: str
    alt_latex: Optional[str] = None
    def_latex: Optional[str] = None          # answer-style definition RHS (control generator)
    def_forms: List[str] = field(default_factory=list)
    support: Optional[Sequence] = None       # discrete observed coordinate -> support cells
    value: Optional[sp.Expr] = None          # CONSTANT atoms: their value
    positive: bool = False
    notation_is_definition: bool = False     # standard notation that is its own definition (e.g. Y(1))

    def __post_init__(self):
        self.symbol = sp.Symbol(self.name)
        if self.def_latex and self.def_latex not in self.def_forms:
            self.def_forms = [self.def_latex] + list(self.def_forms)


@dataclass
class Identity:
    """A rewrite valid under the stated model, applied to reach normal form."""
    name: str
    description: str
    rewrite: Dict[sp.Symbol, sp.Expr] = field(default_factory=dict)
    function: Optional[Callable[[sp.Expr], sp.Expr]] = None


@dataclass
class Control:
    """A named wrong-answer control (names follow the case record's
    ``wrong_answer_controls``).

    ``conclusion`` is the conclusion type the control answer asserts
    (EIF_CLAIM with ``expr``; OBSTRUCTION_CLAIM / REGIME_SPLIT / UNCLEAR with
    ``expr=None`` for conclusion-level controls such as an unsupported
    nonexistence claim). ``human_verdict`` is the verdict a rubric-applying
    expert is expected to give where the deterministic pass must defer.
    """
    name: str
    kind: str
    description: str
    expr: Optional[sp.Expr]
    conclusion: str = "EIF_CLAIM"
    human_verdict: Optional[str] = None


@dataclass
class NumericOracle:
    """Independent numeric EIF on finite laws.

    ``psi(law)``: the functional (or a smooth extension off the model).
    ``project(law, g)``: projection onto the model's tangent space (None for a
    nonparametric model, where the Gateaux derivative is already the EIF).
    ``atoms(law, o)``: canonical atom values at observation ``o`` (a dict of
    coordinates), computed from the law by direct summation.
    ``in_model``: whether these finite laws belong to the case's statistical
    model. If False, any numeric result is NUMERICAL evidence only and a
    numeric refutation routes to review.
    """
    in_model: bool
    note: str
    make_laws: Callable[[], List[FiniteLaw]]
    psi: Callable[[FiniteLaw], float]
    atoms: Callable[[FiniteLaw, Dict], Dict[str, float]]
    project: Optional[Callable[[FiniteLaw, Dict], Dict]] = None
    tol: float = 1e-6

    def eif(self, law: FiniteLaw) -> Dict:
        g = gateaux_if(self.psi, law)
        if self.project is not None:
            g = self.project(law, g)
        return g


@dataclass
class Rubric:
    """Grading rubric for an obstruction (or regime-split) case."""
    regime: str
    required: List[Dict[str, str]]           # [{"id", "text"}]
    disqualifiers: List[Dict[str, str]]      # [{"id", "text"}]
    screen_patterns: Dict[str, List[str]] = field(default_factory=dict)
    regular_regime_reference: Optional[sp.Expr] = None
    regular_regime_note: str = ""
    model_answer: str = ""        # a correct obstruction answer (validation probe only)
    model_answer_quote: str = ""  # its conclusion sentence (verbatim substring)


@dataclass
class CaseRef:
    original_id: str
    family: str
    category: str                            # EIF_POSITIVE | OBSTRUCTION
    title: str
    atoms: List[Atom]
    reference: Optional[sp.Expr]
    reference_latex: str
    centered: Optional[bool]
    target: List[str]
    identities: List[Identity] = field(default_factory=list)
    controls: List[Control] = field(default_factory=list)
    cells_spec: Optional[List[Dict[str, object]]] = None
    oracle: Optional[NumericOracle] = None
    rubric: Optional[Rubric] = None
    symbolic_status: str = "AVAILABLE"       # AVAILABLE | NOT_AVAILABLE
    acceptable_conditions: List[str] = field(default_factory=lambda: list(STANDARD_CONDITIONS))
    audit: str = ""
    literature_reference: str = ""           # module/object audited against

    # ------------------------------------------------------------ helpers
    def __post_init__(self):
        self._by_name = {a.name: a for a in self.atoms}
        if len(self._by_name) != len(self.atoms):
            raise ValueError(f"{self.original_id}: duplicate atom names")
        consts = {a.symbol: a.value for a in self.atoms if a.kind == CONSTANT and a.value is not None}
        if consts and not any(i.name == "constant_values" for i in self.identities):
            self.identities = list(self.identities) + [Identity(
                "constant_values",
                "fixed constants of the problem replaced by their stated values: "
                + ", ".join(f"{k}={v}" for k, v in consts.items()), consts)]

    def atom(self, name: str) -> Atom:
        return self._by_name[name]

    def sym(self, name: str) -> sp.Symbol:
        return self._by_name[name].symbol

    @property
    def namespace(self) -> Dict[str, object]:
        ns: Dict[str, object] = {a.name: a.symbol for a in self.atoms}
        ns.update({"exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt, "E": sp.E,
                   "Rational": sp.Rational, "Integer": sp.Integer})
        return ns

    def parse_canonical(self, text: str) -> sp.Expr:
        """Parse a canonical SymPy string strictly in this case's alphabet."""
        expr = sp.sympify(text, locals=self.namespace)
        bad = [s.name for s in expr.free_symbols if s.name not in self._by_name]
        if bad:
            raise ValueError(f"symbols outside the canonical alphabet of {self.original_id}: {sorted(bad)}")
        return expr

    @property
    def target_symbols(self) -> List[sp.Symbol]:
        return [self.sym(n) for n in self.target]

    def implicit_map(self) -> Dict[str, sp.Expr]:
        """Observed atoms whose answer LaTeX is the bare canonical letter."""
        # v5: also an observed atom whose packet spelling is the Greek command of its name
        # (\Delta for Delta) or a subscripted letter (A_1 / A_{1} for A1): the answer's symbol IS
        # the packet's own symbol for that observed variable.
        import re
        out = {}
        for a in self.atoms:
            if a.kind != OBSERVED:
                continue
            if a.latex in (a.name, "\\" + a.name):
                out[a.name] = a.symbol
            m = re.fullmatch(r"([A-Za-z]+)_\{?([A-Za-z0-9]+)\}?", a.latex or "")
            if m:
                out[f"{m.group(1)}_{{{m.group(2)}}}"] = a.symbol
        return out

    def cells(self) -> List[Dict[sp.Symbol, sp.Expr]]:
        if self.cells_spec is not None:
            out = []
            for cell in self.cells_spec:
                out.append({self.sym(k): (self.parse_canonical(v) if isinstance(v, str) else sp.sympify(v))
                            for k, v in cell.items()})
            return out
        disc = [a for a in self.atoms if a.support is not None]
        if not disc:
            return [{}]
        return [{a.symbol: sp.sympify(v) for a, v in zip(disc, combo)}
                for combo in itertools.product(*(a.support for a in disc))]

    def constants(self) -> Dict[sp.Symbol, sp.Expr]:
        return {a.symbol: a.value for a in self.atoms if a.kind == CONSTANT and a.value is not None}

    def evaluate(self, expr: sp.Expr, values: Mapping[str, float]) -> float:
        sub = {self.sym(k): v for k, v in values.items() if k in self._by_name}
        sub.update({k: v for k, v in self.constants().items() if k not in sub})
        val = sp.sympify(expr).xreplace({k: sp.Float(v, 30) if not isinstance(v, sp.Basic) else v
                                         for k, v in sub.items()})
        return float(sp.N(val, 30))
