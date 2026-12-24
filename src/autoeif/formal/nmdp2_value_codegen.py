"""Lean text for the two-stage policy-value route in the non-Markov model.

``ρ(P) = E_P[R · π^e(A0, S0) π^e(A1, S1) f_0 f_012 / (f_01 f_0123)] = E_{π^e}[R]`` for a
FIXED, KNOWN evaluation policy ``π^e`` in Kallus and Uehara's model M1 (JMLR 2020,
Theorem 1, Eq. (1), at ``T = 1``, terminal reward only). The analytic core is
``lean/proofs/NMDP2Value.lean``, inlined: Assumption 1 (the η-clause per stage, without
division) and Assumption 2 (bounded rewards) as the law hypotheses; the ratio bounds,
the cumulative-ratio bound, the μ-clause and every L² DERIVED; the two weighted stage
residuals, the telescoping of the initial value to the target, centring iff the
constant is ``θ``, representation, the a.s. positivity of both printed denominators,
and the StatLean adapter. The theorem is general: any measurable
state space with any reference measure ``ν``, any action space with any ``μA``, and a
HISTORY-READING stage-1 evaluation policy ``pe1(a1, s0, a0, s1)``; the specification AutoEIF compiles (Lebesgue states,
counting actions, the Markov ``π^e(a1 | s1)`` AutoEIF prints) is the instance, with
``pe1 := fun a₁ _ _ s₁ => π^e(a₁, s₁)``.

Three bound objects, as for the one-stage route:

* ``hRepr`` -- rendered from :func:`representer_for` (the ESTIMAND):
  ``λ₁(R − q1) + η₀(f_012·g1 − q0) + f_0·g0`` with ``η₀ = π^e f_0/f_01``,
  ``η₁ = π^e f_012/f_0123``; proved pointwise equal to the prelude's ``hRepr``;
* ``deriv`` -- ``⟪hRepr, ·⟫``, pinned outside the artifact;
* ``candidate.raw`` -- the IR the derivation produced (one fraction over
  ``f_01·f_0123``), bound to the prelude's ``candidateRaw`` at the prelude's ``target``
  ALMOST SURELY, through ``ae_f01_pos`` and ``ae_f0123_pos`` (Lean's ``x/0 = 0`` makes
  the two differ on the null sets). The derivation's centring atom, the flat IPW
  expectation, is the prelude's ``target`` by pointwise algebra (kernel-checked). The
  coefficients of the identities the binding needs (``f_01·f_01⁻¹ = 1``,
  ``f_0123·f_0123⁻¹ = 1``, ``Θ = θ``, and one per value atom the candidate writes
  through the regressions) are computed here by polynomial division --
  untrusted proof search; the kernel decides.

What the IR atoms MEAN, stated by the law hypothesis ``NMDP2Law``: the history
marginals ``f_0``, ``f_01``, ``f_012``, ``f_0123`` are bound by ``marg0``, ``law01``,
``marg012``, ``law``; ``E[R | H_a1]`` is ``q1`` (``nuis_q1``); the atom
``E[π^e(A1, S1) R / f_0123 | H_s1]`` is ``g1``, bound through the integrable product
``E[η₁ R | H_s1] = f_012·g1`` (``nuis_v1``); ``E[f_012·g1 | H_a0]`` is ``q0``
(``nuis_q0``); ``E[π^e(A0, S0) f_012 g1 / f_01 | S0]`` is ``g0``, bound through
``E[η₀·f_012 g1 | S0] = f_0·g0`` (``nuis_v0``) -- each spelling only after the IR
node's whole structure is checked. Any other node renders as itself (a conditional
expectation as Mathlib's ``condExp``), so a wrong candidate reaches the kernel and is
rejected there rather than refused here.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Any, Dict, Optional, Tuple

import sympy as sp

from ..ir import (
    Add,
    CondExp,
    Const,
    Density,
    Expectation,
    IRNode,
    Mul,
    Nuisance,
    Obs,
    Pow,
    serialize,
)
from ..spec import ProblemSpec
from .lean_codegen import CoordMap, LeanRenderError, _rat, lean_expr, lean_lambda
from .lean_names import Reservations, plain_ascii

NS = "AutoEIF.NMDP2Value"
TOP = "(⊤ : Submodule ℝ ↥(L2ZeroMean P))"

#: Identifiers the generated text binds itself, and Lean keywords (every coordinate
#: and the policy are spelled ``obs_<name>``; :mod:`autoeif.formal.lean_names`).
_RESERVED = frozenset({
    "P", "h", "hω", "hω₁", "hω₂", "hne₁", "hne₂", "hc", "hL", "hd", "hΘ", "hh", "Ω", "ω",
    "σ", "α", "ν", "μA", "T", "m₀", "sS0", "sH0", "sS1", "sH1", "f0", "f01", "f012",
    "f0123", "q1", "g1", "q0", "g0", "a₁", "s₁", "deriv", "hRepr", "candidate",
    "at", "by", "do", "fun", "have", "in", "let", "then", "else", "if", "match", "with",
    "from", "show", "end", "open", "theorem", "def", "variable", "where", "calc",
    "return", "for", "instance", "namespace", "section", "universe", "Type", "Prop",
    "Sort", "local", "macro", "syntax", "structure", "class", "abbrev", "example"})

_PLACEHOLDERS = {"s0": "zzSa", "a0": "zzAa", "s1": "zzSb", "a1": "zzAb", "r": "zzRew",
                 "pol": "zzPol"}


def _placeholder_text() -> str:
    """This generator's Lean text with placeholder names: what it binds itself."""
    from ..spec import ProblemSpec as _PS

    p = _PLACEHOLDERS
    spec = _PS.from_dict({"estimand": {"kind": "trajectory_policy_value",
                                       "stages": [[p["s0"], p["a0"], None],
                                                  [p["s1"], p["a1"], p["r"]]],
                                       "policy": p["pol"]},
                          "model": {"kind": "nmdp",
                                    "observation": [p["s0"], p["a0"], p["s1"], p["a1"],
                                                    p["r"]]}})
    rep = representer_for(spec)
    return "\n".join((body(spec, rep), expected_type(spec), candidate_binding(spec, rep),
                      hrepr_binding(spec), deriv_binding(spec)))


#: Measured, not hand-kept: see :mod:`autoeif.formal.lean_names`.
_NAMES = Reservations(_placeholder_text, _PLACEHOLDERS.values(), extra=_RESERVED)

_ROLES = (("first state", "s0"), ("first action", "a0"), ("second state", "s1"),
          ("second action", "a1"), ("reward", "r"), ("policy", "pol"))


def _ln(name: str) -> str:
    return _NAMES.spell(name)


def names(spec: ProblemSpec) -> Dict[str, Any]:
    p = spec.estimand.params
    (s0, a0, _n), (s1, a1, r) = p["stages"]
    pol = p["policy"]
    lean = {k: _ln(v) for k, v in (("s0", s0), ("a0", a0), ("s1", s1), ("a1", a1),
                                    ("r", r), ("pol", pol))}
    return {"s0": s0, "a0": a0, "s1": s1, "a1": a1, "r": r, "pol": pol,
            "h01": f"f_{s0}_{a0}", "h012": f"f_{s0}_{a0}_{s1}",
            "h0123": f"f_{s0}_{a0}_{s1}_{a1}", "lean": lean,
            "state_measure": p["state_measure"]}


def name_clash(spec: ProblemSpec) -> Optional[str]:
    """``None``, or why two objects would be ONE Lean identifier, or why a name cannot
    be spelled in Lean at all. The route declines."""
    n = names(spec)
    for role, key in _ROLES:
        if not plain_ascii(n[key]):
            return (f"the {role} name {n[key]!r} is not a plain ASCII identifier; the Lean "
                    f"certificate cannot spell it")
    seen: Dict[str, str] = {}
    for role, key in _ROLES:
        ident = n["lean"][key]
        if ident in seen:
            return (f"the {seen[ident]} and the {role} both render to the Lean identifier "
                    f"{ident!r}; a certificate would identify the two")
        seen[ident] = role
    return None


# ----------------------------------------------------------- the representer

def _atoms(n) -> Dict[str, IRNode]:
    S0, A0, S1, A1, R = (Obs(n[k]) for k in ("s0", "a0", "s1", "a1", "r"))
    pe0 = Nuisance(n["pol"], (A0, S0))
    pe1 = Nuisance(n["pol"], (A1, S1))
    f0 = Density(n["s0"], S0)
    f01 = Nuisance(n["h01"], (S0, A0))
    f012 = Nuisance(n["h012"], (S0, A0, S1))
    f0123 = Nuisance(n["h0123"], (S0, A0, S1, A1))
    q1 = CondExp(R, (n["s0"], n["a0"], n["s1"], n["a1"]))
    g1 = CondExp(Mul((Pow(f0123, -1), pe1, R)), (n["s0"], n["a0"], n["s1"]))
    q0 = CondExp(Mul((g1, f012)), (n["s0"], n["a0"]))
    g0 = CondExp(Mul((g1, Pow(f01, -1), f012, pe0)), (n["s0"],))
    theta = Expectation(Mul((Pow(f01, -1), Pow(f0123, -1), f0, f012, pe0, pe1, R)))
    return {"S0": S0, "A0": A0, "S1": S1, "A1": A1, "R": R, "pe0": pe0, "pe1": pe1,
            "f0": f0, "f01": f01, "f012": f012, "f0123": f0123, "q1": q1, "g1": g1,
            "q0": q0, "g0": g0, "theta": theta}


def representer_for(spec: ProblemSpec) -> IRNode:
    """``K = λ₁(R − q1) + η₀(f_012·g1 − q0) + f_0·g0`` from the ESTIMAND alone, with
    ``η₀ = π^e(A0, S0) f_0 f_01⁻¹``, ``η₁ = π^e(A1, S1) f_012 f_0123⁻¹``: Theorem 1's
    weighted stage residuals and initial value (Kallus and Uehara 2020, Eq. (1) at
    ``T = 1``), before the centring."""
    x = _atoms(names(spec))
    minus = Const(Fraction(-1))
    eta0 = Mul((x["pe0"], x["f0"], Pow(x["f01"], -1)))
    eta1 = Mul((x["pe1"], x["f012"], Pow(x["f0123"], -1)))
    v1 = Mul((x["f012"], x["g1"]))
    stage1 = Mul((eta0, eta1, Add((x["R"], Mul((minus, x["q1"]))))))
    stage0 = Mul((eta0, Add((v1, Mul((minus, x["q0"]))))))
    return Add((stage1, stage0, Mul((x["f0"], x["g0"]))))


# ----------------------------------------------------------- the spellings

class _TrajCoords(CoordMap):
    """The five coordinates, the policy, the four history densities and the four
    regressions -- each spelled only after its IR structure is checked; anything else
    renders as itself."""

    #: Bind the history σ-algebras a candidate conditions on to the law's own
    #: ``sS0 ⊆ sH0 ⊆ sS1 ⊆ sH1`` (``σ(S0)``, ``σ(S0, A0)``, ``σ(S0, A0, S1)``,
    #: ``σ(S0, A0, S1, A1)``), the σ-algebras ``NMDP2Law``'s nuisance identities are
    #: stated against. A route that reuses these coordinates without those σ-algebras
    #: (the Markov routes) sets this to ``False``.
    BIND_SIGMA = True

    def __init__(self, n):
        L = n["lean"]
        super().__init__(
            obs={n[k]: f"({L[k]} {{o}})" for k in ("s0", "a0", "s1", "a1", "r")},
            condexp=self._condexp, density=self._density)
        self.n = n
        self.x = _atoms(n)
        self.sigma_symbols = {
            frozenset([n["s0"]]): "sS0",
            frozenset([n["s0"], n["a0"]]): "sH0",
            frozenset([n["s0"], n["a0"], n["s1"]]): "sS1",
            frozenset([n["s0"], n["a0"], n["s1"], n["a1"]]): "sH1"}

    def render_nuisance(self, name, args, omega):
        n = self.n
        heads = {n["h01"]: ("f01", 2), n["h012"]: ("f012", 3), n["h0123"]: ("f0123", 4)}
        if name == n["pol"] and len(args) == 2:
            return f"({n['lean']['pol']} {args[0]} {args[1]})"
        if name in heads and len(args) == heads[name][1]:
            return f"({heads[name][0]} {' '.join(args)})"
        raise LeanRenderError(f"no rendering for nuisance {name!r} in this route")

    def _density(self, coord, at, omega):
        if coord != self.n["s0"]:
            raise LeanRenderError(f"no rendering for the marginal density of {coord!r}: the "
                                  f"route binds the initial state's density only")
        return f"(f0 {at})"

    def _condexp(self, node, omega):
        L = self.n["lean"]
        S0, A0, S1, A1 = (f"({L[k]} {omega})" for k in ("s0", "a0", "s1", "a1"))
        if node == self.x["q1"]:
            return f"(q1 {S0} {A0} {S1} {A1})"
        if node == self.x["g1"]:
            return f"(g1 {S0} {A0} {S1})"
        if node == self.x["q0"]:
            return f"(q0 {S0} {A0})"
        if node == self.x["g0"]:
            return f"(g0 {S0})"
        inner = omega + chr(39)
        bound = (self.sigma_symbols.get(frozenset(node.given)) if self.BIND_SIGMA else None)
        sigma = bound if bound is not None else self.render_sigma(node.given, inner)
        body_text = lean_expr(node.body, omega=inner, coords=self)
        return f"((P[fun {inner} => {body_text} | {sigma}]) {omega})"


def _coords(spec: ProblemSpec) -> _TrajCoords:
    return _TrajCoords(names(spec))


# ----------------------------------------------------------- proof search

class _Atoms:
    """SymPy symbols for the Lean atoms of the binding goal after unfolding."""

    def __init__(self, n, co: _TrajCoords):
        self.n, self.co = n, co
        self.by_key: Dict[Any, sp.Symbol] = {}
        self.lean: Dict[sp.Symbol, str] = {}
        L = n["lean"]
        self.S0, self.A0, self.S1, self.A1, self.R = (f"({L[k]} ω)" for k in
                                                      ("s0", "a0", "s1", "a1", "r"))
        #: value atoms a candidate writes through the regressions, symbol -> (kind, node):
        #: ``v1``: ``E[η₁ q1 | H_s1]`` (= f012·g1), ``q0``: ``E[v1-atom | H_a0]`` (= q0),
        #: ``v0``: ``E[η₀ q0-atom | S0]`` (= f0·g0), each equal a.s. to the named atom.
        self.vatoms: Dict[sp.Symbol, Tuple[str, IRNode]] = {}

    def atom(self, key, lean: str) -> sp.Symbol:
        if key not in self.by_key:
            s = sp.Symbol(f"x{len(self.by_key)}")
            self.by_key[key] = s
            self.lean[s] = lean
        return self.by_key[key]

    def F01(self):
        return self.atom(("F01",), f"(f01 {self.S0} {self.A0})")

    def u01(self):
        return self.atom(("u01",), f"(f01 {self.S0} {self.A0})⁻¹")

    def F0123(self):
        return self.atom(("F0123",), f"(f0123 {self.S0} {self.A0} {self.S1} {self.A1})")

    def u0123(self):
        return self.atom(("u0123",), f"(f0123 {self.S0} {self.A0} {self.S1} {self.A1})⁻¹")

    def target(self):
        return self.atom(("T",), _target(self.n))

    def to_sym(self, node: IRNode) -> sp.Expr:
        x = self.co.x
        L = self.n["lean"]
        simple = {
            "R": (self.R,), "pe0": (f"({L['pol']} {self.A0} {self.S0})",),
            "pe1": (f"({L['pol']} {self.A1} {self.S1})",), "f0": (f"(f0 {self.S0})",),
            "f012": (f"(f012 {self.S0} {self.A0} {self.S1})",),
            "q1": (f"(q1 {self.S0} {self.A0} {self.S1} {self.A1})",),
            "g1": (f"(g1 {self.S0} {self.A0} {self.S1})",),
            "q0": (f"(q0 {self.S0} {self.A0})",), "g0": (f"(g0 {self.S0})",)}
        if isinstance(node, Const):
            return sp.Rational(node.value.numerator, node.value.denominator)
        for key, (lean,) in simple.items():
            if node == x[key]:
                return self.atom((key,), lean)
        if node == x["f01"]:
            return self.F01()
        if node == x["f0123"]:
            return self.F0123()
        if node == x["theta"]:
            return self.atom(("Θ",), lean_expr(node, coords=self.co))
        if isinstance(node, Add):
            return sp.Add(*[self.to_sym(a) for a in node.args])
        if isinstance(node, Mul):
            return sp.Mul(*[self.to_sym(a) for a in node.args])
        if isinstance(node, Pow):
            if node.exp < 0 and node.base == x["f01"]:
                return self.u01() ** (-node.exp)
            if node.exp < 0 and node.base == x["f0123"]:
                return self.u0123() ** (-node.exp)
            if node.exp > 0:
                return self.to_sym(node.base) ** node.exp
        if isinstance(node, CondExp) and getattr(self.co, "BIND_SIGMA", False):
            sym = self._value_atom(node)
            if sym is not None:
                return sym
        return self.atom(("?", serialize(node)), lean_expr(node, coords=self.co))

    def _value_atom(self, node: CondExp):
        """The named atom a conditional expectation of a weighted regression stands for,
        or ``None``. Bodies are compared as polynomials in the atoms; nothing is trusted:
        Lean proves each identity (``condExp_W1_q1``, ``condExp_W0_q0``, the tower)."""
        n = self.n
        given = tuple(node.given)
        if set(given) == {n["s0"], n["a0"], n["s1"]}:
            kind = "v1"
            want = (self.atom(("q1",), f"(q1 {self.S0} {self.A0} {self.S1} {self.A1})")
                    * self.u0123() * self.atom(("f012",), f"(f012 {self.S0} {self.A0} {self.S1})")
                    * self.atom(("pe1",), f"({self.n['lean']['pol']} {self.A1} {self.S1})"))
            body = self.to_sym(node.body)
            if sp.expand(body - want) != 0:
                return None
        elif set(given) == {n["s0"], n["a0"]}:
            kind = "q0"
            body = self.to_sym(node.body)
            vs = [s_ for s_, (k_, _) in self.vatoms.items() if k_ == "v1"]
            if body not in vs:
                return None
        elif set(given) == {n["s0"]}:
            kind = "v0"
            body = self.to_sym(node.body)
            qs = [self.atom(("q0",), f"(q0 {self.S0} {self.A0})")] + [
                s_ for s_, (k_, _) in self.vatoms.items() if k_ == "q0"]
            w0 = (self.atom(("pe0",), f"({self.n['lean']['pol']} {self.A0} {self.S0})")
                  * self.atom(("f0",), f"(f0 {self.S0})") * self.u01())
            if not any(sp.expand(body - w0 * q_) == 0 for q_ in qs):
                return None
        else:
            return None
        sym = self.atom(("V", kind, serialize(node)), lean_expr(node, coords=self.co))
        self.vatoms[sym] = (kind, node)
        return sym

    def to_lean(self, e: sp.Expr) -> str:
        if isinstance(e, sp.Symbol):
            return self.lean[e]
        if e.is_Rational:
            return _rat(Fraction(int(e.p), int(e.q)))
        if e.is_Add:
            return "(" + " + ".join(self.to_lean(a) for a in
                                    sorted(e.args, key=sp.default_sort_key)) + ")"
        if e.is_Mul:
            return "(" + " * ".join(self.to_lean(a) for a in
                                    sorted(e.args, key=sp.default_sort_key)) + ")"
        if e.is_Pow and e.exp.is_Integer and int(e.exp) > 0:
            return f"({self.to_lean(e.base)} ^ {int(e.exp)})"
        raise LeanRenderError(f"no Lean spelling for the coefficient term {e}")


def binding_plan(spec: ProblemSpec, candidate: IRNode) -> Optional[Dict[str, Any]]:
    """``raw − candidateRaw = c₁·(F₀₁ u₀₁ − 1) + c₂·(F₀₁₂₃ u₀₁₂₃ − 1) + c₃·(Θ − θ) +
    Σ_k d_k·(V_k − named atom)`` as polynomials in the goal's atoms, rendered in Lean, or
    ``None`` when the difference is not such a combination (the kernel will then refuse
    whatever is emitted). ``V_k`` are the value atoms a candidate writes through the
    regressions (:meth:`_Atoms._value_atom`). Untrusted: the kernel checks the
    ``linear_combination``."""
    n = names(spec)
    co = _coords(spec)
    at = _Atoms(n, co)
    raw = at.to_sym(candidate)
    F01, u01, F0123, u0123, T = at.F01(), at.u01(), at.F0123(), at.u0123(), at.target()
    s = {k: at.to_sym(co.x[k]) for k in ("pe0", "pe1", "f0", "f012", "q1", "g1", "q0",
                                         "g0", "R")}
    eta0 = s["pe0"] * s["f0"] * u01
    eta1 = s["pe1"] * s["f012"] * u0123
    cand = (eta0 * eta1 * (s["R"] - s["q1"]) + eta0 * (s["f012"] * s["g1"] - s["q0"])
            + s["f0"] * s["g0"] - T)
    diff = sp.expand(raw - cand)
    theta_key = ("Θ",)
    uses_theta = theta_key in at.by_key
    th = at.by_key.get(theta_key)
    vsyms = sorted(at.vatoms, key=sp.default_sort_key)
    named = {"v1": s["f012"] * s["g1"], "q0": s["q0"], "v0": s["f0"] * s["g0"]}
    plan: Dict[str, Any] = {"uses_theta": uses_theta, "vatoms": [(v, at.vatoms[v]) for v in vsyms]}
    if diff == 0:
        plan.update(c1="0", c2="0", c3="0", vcoefs=["0"] * len(vsyms))
        return plan
    fixed = vsyms + [u01, u0123, F01, F0123] + ([th] if uses_theta else []) + [T]
    gens = fixed + sorted((x for x in diff.free_symbols if x not in fixed),
                          key=sp.default_sort_key)
    polys = ([F01 * u01 - 1, F0123 * u0123 - 1] + ([th - T] if uses_theta else [])
             + [v - named[at.vatoms[v][0]] for v in vsyms])
    quotients, rem = sp.reduced(diff, polys, *gens, order="lex")
    if rem != 0:
        return None
    plan["c1"] = at.to_lean(sp.expand(quotients[0]))
    plan["c2"] = at.to_lean(sp.expand(quotients[1]))
    plan["c3"] = at.to_lean(sp.expand(quotients[2])) if uses_theta else "0"
    k = 2 + (1 if uses_theta else 0)
    plan["vcoefs"] = [at.to_lean(sp.expand(quotients[k + i])) for i in range(len(vsyms))]
    return plan


def binding_coefficients(spec: ProblemSpec, candidate: IRNode
                         ) -> Optional[Tuple[str, str, str, bool]]:
    """``(c₁, c₂, c₃, uses_theta)`` of :func:`binding_plan` for a candidate with no value
    atom (the shape the other routes that share this proof search accept)."""
    plan = binding_plan(spec, candidate)
    if plan is None or plan["vatoms"]:
        return None
    return plan["c1"], plan["c2"], plan["c3"], plan["uses_theta"]


# ----------------------------------------------------------------- Lean text

_SIG = ("(sS0 sH0 sS1 sH1 : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω] (P : Measure Ω) "
        "[IsProbabilityMeasure P] {σ : Type*} [MeasurableSpace σ] (ν : Measure σ) "
        "{α : Type*} [MeasurableSpace α] (μA : Measure α)")
_AMBIENT = "[m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] {σ α : Type*}"


def _sig(n) -> str:
    L = n["lean"]
    return (f"({L['s0']} : Ω → σ) ({L['a0']} : Ω → α) ({L['s1']} : Ω → σ) "
            f"({L['a1']} : Ω → α) ({L['r']} : Ω → ℝ) (f0 : σ → ℝ) (f01 : σ → α → ℝ) "
            f"(f012 : σ → α → σ → ℝ) (f0123 : σ → α → σ → α → ℝ) ({L['pol']} : α → σ → ℝ) "
            f"(q1 : σ → α → σ → α → ℝ) (g1 : σ → α → σ → ℝ) (q0 : σ → α → ℝ) (g0 : σ → ℝ)")


def _fns(n) -> str:
    L = n["lean"]
    return (f"{L['s0']} {L['a0']} {L['s1']} {L['a1']} {L['r']} f0 f01 f012 f0123 "
            f"{L['pol']} q1 g1 q0 g0")


def _pe1(n) -> str:
    """The instance's stage-1 policy: the Markov ``π^e(a1 | s1)`` AutoEIF prints, as the
    prelude's history-reading ``pe1(a1, s0, a0, s1)``."""
    return f"(fun a₁ _ _ s₁ => {n['lean']['pol']} a₁ s₁)"


def _prelude_args(n) -> str:
    """The prelude's order: ``pe0 pe1 f0 f01 f012 f0123 q1 g1 q0 g0 S0 A0 S1 A1 R``."""
    L = n["lean"]
    return (f"{L['pol']} {_pe1(n)} f0 f01 f012 f0123 q1 g1 q0 g0 "
            f"{L['s0']} {L['a0']} {L['s1']} {L['a1']} {L['r']}")


def _target(n) -> str:
    L = n["lean"]
    return (f"({NS}.target P {L['pol']} {_pe1(n)} f0 f01 f012 f0123 "
            f"{L['s0']} {L['a0']} {L['s1']} {L['a1']} {L['r']})")


def _hyp(n) -> str:
    L = n["lean"]
    return (f"(h : {NS}.NMDP2Law sS0 sH0 sS1 sH1 P ν μA {L['s0']} {L['a0']} {L['s1']} "
            f"{L['a1']} {L['r']} f0 f01 f012 f0123 {L['pol']} {_pe1(n)} q1 g1 q0 g0)")


def _args(n) -> str:
    return f"sS0 sH0 sS1 sH1 P ν μA {_fns(n)} h"


def _memlp(n) -> str:
    return f"(hRepr_memLp {_args(n)})"


def expected_type(spec: ProblemSpec) -> str:
    n = names(spec)
    return (f"∀ {{Ω : Type*}} {_SIG} {_sig(n)}\n    {_hyp(n)},\n"
            f"  Pathwise.IsEfficientInfluenceFunction\n"
            f"    P {TOP}\n"
            f"    (deriv P {_fns(n)} {_memlp(n)} {TOP})\n"
            f"    (candidate {_args(n)}).toL2ZeroMean")


def candidate_binding(spec: ProblemSpec, candidate: IRNode) -> str:
    n = names(spec)
    return (f"∀ {{Ω : Type*}} {_SIG} {_sig(n)}\n    {_hyp(n)},\n"
            f"  (candidate {_args(n)}).raw = {lean_lambda(candidate, coords=_coords(spec))}")


def hrepr_binding(spec: ProblemSpec) -> str:
    n = names(spec)
    return (f"∀ {{Ω : Type*}} {{σ α : Type*}} {_sig(n)},\n"
            f"  hRepr {_fns(n)} = {lean_lambda(representer_for(spec), coords=_coords(spec))}")


def deriv_binding(spec: ProblemSpec) -> str:
    n = names(spec)
    return (f"∀ {{Ω : Type*}} {_AMBIENT} {_sig(n)}\n"
            f"    (hh : MemLp (hRepr {_fns(n)}) 2 P) (T : Submodule ℝ ↥(L2ZeroMean P)),\n"
            f"  deriv P {_fns(n)} hh T = (_root_.innerSL ℝ (hh.toLp (hRepr {_fns(n)}))).comp\n"
            f"      ((L2ZeroMean P).subtypeL.comp T.subtypeL)")


def _value_fact(n, co, i: int, kind: str, node: CondExp, names_by_node: Dict[str, str]) -> str:
    """The Lean ``have`` for one value atom: ``E[η₁ q1 | H_s1] = f012·g1``,
    ``E[v1-atom | H_a0] = q0``, ``E[η₀ q0-atom | S0] = f0·g0`` (almost surely)."""
    L = n["lean"]
    S0, A0, S1, A1 = (f"({L[k]} ω)" for k in ("s0", "a0", "s1", "a1"))
    lit = lean_expr(node, coords=co)
    body_p = lean_expr(node.body, omega="ω'", coords=co)
    S0p, A0p, S1p, A1p = (f"({L[k]} ω')" for k in ("s0", "a0", "s1", "a1"))
    if kind == "v1":
        return (
            f"  have hv{i} : ∀ᵐ ω ∂P, {lit}\n"
            f"      = f012 {S0} {A0} {S1} * g1 {S0} {A0} {S1} := by\n"
            f"    have e : (fun ω' => {body_p})\n"
            f"        = fun ω' => {NS}.W1 {_pe1(n)} f012 f0123 {L['s0']} {L['a0']} {L['s1']} "
            f"{L['a1']} ω'\n"
            f"          * q1 {S0p} {A0p} {S1p} {A1p} := by\n"
            f"      funext ω'\n"
            f"      simp only [{NS}.W1]\n"
            f"      ring\n"
            f"    rw [e]\n"
            f"    exact h.condExp_W1_q1\n")
    if kind == "q0":
        inner = names_by_node[node.body.serialize()]
        return (
            f"  have hv{i} : ∀ᵐ ω ∂P, {lit} = q0 {S0} {A0} := by\n"
            f"    have hv' : (fun ω' => {body_p}) =ᵐ[P]\n"
            f"        {NS}.v1 f012 g1 {L['s0']} {L['a0']} {L['s1']} := {inner}\n"
            f"    exact (condExp_congr_ae hv').trans h.nuis_q0\n")
    # kind == "v0": body = W0 * (q0 atom or a q0-literal)
    qlit = [(k_, nd) for k_, nd in names_by_node.items() if k_.startswith("q0|")]
    uses = [nm for key, nm in names_by_node.items() if key.startswith("q0|")
            and lean_expr_text_in(node, key, co)]
    del qlit
    filt = f"[{', '.join(uses)}]" if uses else None
    inner = (f"      filter_upwards {filt} with ω' hω'\n      simp only [{NS}.W0, hω']\n      ring\n"
             if filt else
             f"      refine Filter.Eventually.of_forall fun ω' => ?_\n"
             f"      simp only [{NS}.W0]\n      ring\n")
    return (
        f"  have hv{i} : ∀ᵐ ω ∂P, {lit} = f0 {S0} * g0 {S0} := by\n"
        f"    have hq' : (fun ω' => {body_p}) =ᵐ[P]\n"
        f"        fun ω' => {NS}.W0 {L['pol']} f0 f01 {L['s0']} {L['a0']} ω' * q0 {S0p} {A0p} := by\n"
        f"{inner}"
        f"    exact (condExp_congr_ae hq').trans h.condExp_W0_q0\n")


def lean_expr_text_in(node: IRNode, key: str, co) -> bool:
    """Does the (serialised) q0-literal ``key`` occur inside ``node``?"""
    stack = [node]
    while stack:
        cur = stack.pop()
        if "q0|" + cur.serialize() == key:
            return True
        stack.extend(cur.children())
    return False


def _binding_proof(spec: ProblemSpec, candidate: IRNode) -> str:
    n = names(spec)
    L = n["lean"]
    co = _coords(spec)
    plan = binding_plan(spec, candidate)
    if plan is None:
        plan = {"c1": "0", "c2": "0", "c3": "0", "uses_theta": False, "vatoms": [],
                "vcoefs": []}
    c1, c2, c3, uses_theta = plan["c1"], plan["c2"], plan["c3"], plan["uses_theta"]
    lines = []
    if uses_theta:
        theta = lean_expr(co.x["theta"], coords=co)
        lines.append(
            f"  have hΘ : {theta} = {_target(n)} := by\n"
            f"    unfold {NS}.target\n"
            f"    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)\n"
            f"    simp only [div_eq_mul_inv, mul_inv]\n"
            f"    ring\n")
    names_by_node: Dict[str, str] = {}
    fact_names = []
    # dependency order: v1 atoms, then q0 atoms, then v0 atoms
    order = {"v1": 0, "q0": 1, "v0": 2}
    ranked = sorted(enumerate(plan["vatoms"]), key=lambda t: order[t[1][1][0]])
    for idx, (_sym, (kind, node)) in ranked:
        nm = f"hv{idx}"
        lines.append(_value_fact(n, co, idx, kind, node, names_by_node))
        names_by_node[node.serialize()] = nm
        if kind == "q0":
            names_by_node["q0|" + node.serialize()] = nm
        fact_names.append((idx, nm))
    fact_names.sort()
    filt = ", ".join(["h.ae_f01_pos", "h.ae_f0123_pos"] + [nm for _, nm in fact_names])
    withs = " ".join(["hω₁", "hω₂"] + [f"hvω{i}" for i, _ in fact_names])
    lines.append(
        f"  filter_upwards [{filt}] with ω {withs}\n"
        f"  have hne₁ : f01 ({L['s0']} ω) ({L['a0']} ω) ≠ 0 := hω₁.ne'\n"
        f"  have hne₂ : f0123 ({L['s0']} ω) ({L['a0']} ω) ({L['s1']} ω) ({L['a1']} ω) ≠ 0 :=\n"
        f"    hω₂.ne'\n"
        f"  simp only [{NS}.candidateRaw, {NS}.hRepr, {NS}.W0, {NS}.W1, {NS}.v1, {NS}.v0]\n")
    combo = f"({c1}) * (mul_inv_cancel₀ hne₁) + ({c2}) * (mul_inv_cancel₀ hne₂)"
    if uses_theta:
        combo += f" + ({c3}) * hΘ"
    for i, c in enumerate(plan["vcoefs"]):
        combo += f" + ({c}) * hvω{i}"
    lines.append(f"  linear_combination {combo}\n")
    return "".join(lines)


def body(spec: ProblemSpec, candidate: IRNode) -> str:
    n = names(spec)
    sig, fns, pre = _sig(n), _fns(n), _prelude_args(n)
    co = _coords(spec)
    h_term = lean_lambda(representer_for(spec), coords=co)
    raw = lean_lambda(candidate, coords=co)
    return f'''
/-- The compiled derivative's representer, rendered from the canonical IR built
from the ESTIMAND: `λ₁(R − q1) + η₀(f_012·g1 − q0) + f_0·g0`. -/
noncomputable def hRepr {{σ α : Type*}} {sig} : Ω → ℝ :=
  {h_term}

/-- `hRepr` IS the prelude's representer, pointwise (no positivity needed: both
divide by the same densities). -/
theorem hRepr_eq {{σ α : Type*}} {sig} :
    hRepr {fns} = {NS}.hRepr {pre} := by
  funext ω
  simp only [hRepr, {NS}.hRepr, {NS}.W0, {NS}.W1, {NS}.v1, {NS}.v0]
  ring

/-- Square-integrability of `hRepr`: a CONCLUSION, from the prelude (every L² is
derived there from Kallus and Uehara's Assumptions 1 and 2). -/
theorem hRepr_memLp {_SIG} {sig}
    {_hyp(n)} :
    MemLp (hRepr {fns}) 2 P := by
  rw [hRepr_eq {fns}]
  exact h.hRepr_memLp

/-- **The pathwise derivative**, `dρ(s) = ⟪hRepr, s⟫`, from the COMPILED
representer only. -/
noncomputable def deriv {_AMBIENT} {sig}
    (hh : MemLp (hRepr {fns}) 2 P) (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (_root_.innerSL ℝ (hh.toLp (hRepr {fns}))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

/-- **AutoEIF's candidate IS the prelude's candidate at the prelude's target,
almost surely** -- and only almost surely: on the null sets `{{f_01 = 0}}` and
`{{f_0123 = 0}}` Lean's `x / 0 = 0` makes the two differ. The derivation's centring
atom is the target by pointwise algebra. -/
theorem candidate_raw_ae_eq {_SIG} {sig}
    {_hyp(n)} :
    ({raw}) =ᵐ[P] {NS}.candidateRaw {pre} {_target(n)} := by
{_binding_proof(spec, candidate)}
/-- AutoEIF's candidate as a StatLean `CandidateIF`: obligations transported. -/
noncomputable def candidate {_SIG} {sig}
    {_hyp(n)} : CandidateIF P where
  raw := {raw}
  memLp2 := MemLp.ae_eq (candidate_raw_ae_eq {_args(n)}).symm
    h.candidate_memLp_and_mean_zero.1
  mean_zero :=
    (integral_congr_ae (candidate_raw_ae_eq {_args(n)})).trans
      h.candidate_memLp_and_mean_zero.2

/-- **Headline.** The derivation's candidate is the efficient influence function of
the compiled derivative on the full tangent space of Kallus and Uehara's non-Markov
model M1, at every law satisfying `NMDP2Law` -- their Assumption 1 (the η-clause per
stage) and Assumption 2 (bounded rewards), as printed -- for every fixed evaluation
policy. -/
theorem autoeif_certificate {_SIG} {sig}
    {_hyp(n)} :
    Pathwise.IsEfficientInfluenceFunction P {TOP}
      (deriv P {fns} {_memlp(n)} {TOP})
      (candidate {_args(n)}).toL2ZeroMean := by
  have hc : (candidate {_args(n)}).toL2ZeroMean = ({NS}.candidate h).toL2ZeroMean :=
    CandidateIF.toL2ZeroMean_eq_of_aeEq (candidate_raw_ae_eq {_args(n)})
  have hL : {_memlp(n)}.toLp (hRepr {fns})
      = h.hRepr_memLp.toLp ({NS}.hRepr {pre}) :=
    MemLp.toLp_congr _ _ (Filter.Eventually.of_forall fun ω => congrFun (hRepr_eq {fns}) ω)
  have hd : deriv P {fns} {_memlp(n)} {TOP} = {NS}.derivCLM h {TOP} := by
    simp only [deriv, {NS}.derivCLM, hL]
  rw [hc, hd]
  exact {NS}.nmdp2_value_isEIF h
'''
