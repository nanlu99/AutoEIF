"""The three-stage policy value: the representer, the IR atoms, and the Lean text of the
Markov route.

``ρ(P) = E_P[R · η_0 η_1 η_2]`` over the trajectory ``(S0, A0, S1, A1, S2, A2, R)`` for a
FIXED, KNOWN, Markov evaluation policy ``π^e`` (Kallus and Uehara, JMLR 21(167) 2020;
terminal reward only). The typed derivation (the production builder
:func:`autoeif.policy_targets.trajectory_policy_value_target`, one compiled derivative for
both of Kallus and Uehara's models) returns Theorem 1's function at ``T = 2`` over the printed
denominators ``f_01·f_0123·f_012345``,

    K = λ₂(R − q2) + λ₁(f_01234·g2 − q1) + η₀(f_012·g1 − q0) + f_0·g0,

    η₀ = π^e(A0, S0) f_0/f_01,  η₁ = π^e(A1, S1) f_012/f_0123,  η₂ = π^e(A2, S2) f_01234/f_012345,
    λ₁ = η₀η₁, λ₂ = η₀η₁η₂,

minus the centring atom ``Θ = E[λ₂ R]``, with the derivation's own conditional
expectations as atoms (as they appear on the derived IR):

* ``q2 = E[R | H_a2]`` and ``g2 = E[π^e(A2, S2) R / f_012345 | H_s2]`` (``v2 = f_01234·g2
  = E[η₂ R | H_s2]``);
* ``q1 = E[g2·f_01234 | H_a1] = E[v2 | H_a1]`` and ``g1 = E[g2 f_01234 π^e(A1, S1)/f_0123 |
  H_s1]`` (``v1 = f_012·g1 = E[η₁ v2 | H_s1]``) -- nested, as at two stages;
* ``q0 = E[π^e π^e f_012 f_01234 R/(f_0123 f_012345) | S0, A0] = E[η₁η₂R | H_a0]`` and
  ``g0 = E[λ₂ R / f_0 | S0]`` (``v0 = f_0·g0 = E[λ₂ R | S0]``) -- FLAT: two stages back the
  derivation averages in one step (the importance-weighted spelling).

In Kallus and Uehara's Markov model M2 (model ``mdp``) the efficient influence function
is the projection onto ``T_M2`` (Theorem 3, Eq. (3), at ``T = 2``):

    φ3 = μ₂(R − q2) + μ₁(f_01234·g2 − q1) + η₀(f_012·g1 − q0) + f_0·g0 − Θ,
    μ_t = E[λ_t | S_t, A_t]   (Table 4, p. 36),

built on the IR by :mod:`autoeif.policy_projection` (``μ_t`` the node
``CondExp(λ_t | S_t, A_t)``). The certificate's analytic core is
``lean/proofs/MDP3Value.lean``, inlined: the three-stage full-history prelude
(``AutoEIF.NMDP3Value``: the densities, Assumption 1's η-clause per stage without
division, Assumption 2, the bindings of the atoms above), the Markov-tangent library
(``T_M2`` from M2's factorisation, the projection step ``stage_resid_perp`` derived from
the M2 clauses, the tangent connection for the bounded block tilts as QMD paths), and the
three-stage bridge (``MDP3DensityLaw``: the prelude at the natural filtration plus M2's clauses;
``mdp3_value_isEIF`` via ``candidate_isEIF_of_membership`` on ``T_M2``,
``mdp3_value_isEIF_qmd`` on the closure).

Three bound objects, as for the two-stage routes:

* ``hRepr`` -- rendered from :func:`representer_for` (the ESTIMAND), proved pointwise
  equal to the prelude's ``NMDP3Value.hRepr``;
* ``deriv`` -- ``⟪hRepr, ·⟫``, pinned outside the artifact;
* ``candidate.raw`` -- the projected IR, bound to the prelude's ``cand3Raw`` at the
  prelude's ``target``. Its atoms render as the prelude's ``q2, g2, q1, g1, q0, g0`` and
  ``μ₁``, ``μ₂`` as the prelude's ``mu1``, ``mu2`` (DEFINED as Mathlib's ``P[λ_t | σ(S_t) ⊔
  σ(A_t)]``) -- each only after the node's whole structure is checked. Any other node
  renders as itself, so a wrong candidate reaches the kernel and is rejected there.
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

NS1 = "AutoEIF.NMDP3Value"
NS = "AutoEIF.MarkovTangent.MDP3Value"

#: The trajectory roles, in time order.
_KEYS = ("s0", "a0", "s1", "a1", "s2", "a2")

_RESERVED = frozenset({
    "P", "h", "hω", "hc", "hL", "hd", "hΘ", "hh", "Ω", "ω", "σ", "α", "ν", "μA", "T", "m₀",
    "f0", "f01", "f012", "f0123", "f01234", "f012345", "q2", "g2", "q1", "g1", "q0", "g0",
    "deriv", "hRepr", "candidate", "spec", "hgen", "hsp", "heif",
    "at", "by", "do", "fun", "have", "in", "let", "then", "else", "if", "match", "with",
    "from", "show", "end", "open", "theorem", "def", "variable", "where", "calc",
    "return", "for", "instance", "namespace", "section", "universe", "Type", "Prop",
    "Sort", "local", "macro", "syntax", "structure", "class", "abbrev", "example"})

_PLACEHOLDERS = {"s0": "zzSa", "a0": "zzAa", "s1": "zzSb", "a1": "zzAb", "s2": "zzSc",
                 "a2": "zzAc", "r": "zzRew", "pol": "zzPol"}


def _placeholder_text() -> str:
    """This generator's Lean text with placeholder names: what it binds itself."""
    p = _PLACEHOLDERS
    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "trajectory_policy_value",
                     "stages": [[p["s0"], p["a0"], None], [p["s1"], p["a1"], None],
                                [p["s2"], p["a2"], p["r"]]],
                     "policy": p["pol"]},
        "model": {"kind": "mdp",
                  "observation": [p["s0"], p["a0"], p["s1"], p["a1"], p["s2"], p["a2"],
                                  p["r"]]}})
    rep = representer_for(spec)
    return "\n".join((body(spec, rep), expected_type(spec), candidate_binding(spec, rep),
                      hrepr_binding(spec), deriv_binding(spec)))


#: Measured, not hand-kept: see :mod:`autoeif.formal.lean_names`.
_NAMES = Reservations(_placeholder_text, _PLACEHOLDERS.values(), extra=_RESERVED)

_ROLES = (("first state", "s0"), ("first action", "a0"), ("second state", "s1"),
          ("second action", "a1"), ("third state", "s2"), ("third action", "a2"),
          ("reward", "r"), ("policy", "pol"))


def _ln(name: str) -> str:
    return _NAMES.spell(name)


def names(spec: ProblemSpec) -> Dict[str, Any]:
    p = spec.estimand.params
    (s0, a0, _n0), (s1, a1, _n1), (s2, a2, r) = p["stages"]
    pol = p["policy"]
    raw = {"s0": s0, "a0": a0, "s1": s1, "a1": a1, "s2": s2, "a2": a2, "r": r, "pol": pol}
    traj = [s0, a0, s1, a1, s2, a2]
    out: Dict[str, Any] = dict(raw)
    for k in range(2, 7):
        out["h" + "".join(str(i) for i in range(k))] = "f_" + "_".join(traj[:k])
    out["lean"] = {k: _ln(v) for k, v in raw.items()}
    out["state_measure"] = p["state_measure"]
    return out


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


# ----------------------------------------------------------- the atoms

def _atoms(n) -> Dict[str, IRNode]:
    """The IR atoms of the three-stage derivation, exactly as the typed derivation
    builds them (the structures of the derived IR)."""
    S0, A0, S1, A1, S2, A2, R = (Obs(n[k]) for k in _KEYS + ("r",))
    pe0 = Nuisance(n["pol"], (A0, S0))
    pe1 = Nuisance(n["pol"], (A1, S1))
    pe2 = Nuisance(n["pol"], (A2, S2))
    f0 = Density(n["s0"], S0)
    f01 = Nuisance(n["h01"], (S0, A0))
    f012 = Nuisance(n["h012"], (S0, A0, S1))
    f0123 = Nuisance(n["h0123"], (S0, A0, S1, A1))
    f01234 = Nuisance(n["h01234"], (S0, A0, S1, A1, S2))
    f012345 = Nuisance(n["h012345"], (S0, A0, S1, A1, S2, A2))
    hs = {k: tuple(n[c] for c in _KEYS[:k]) for k in range(1, 7)}
    q2 = CondExp(R, hs[6])
    g2 = CondExp(Mul((Pow(f012345, -1), pe2, R)), hs[5])
    q1 = CondExp(Mul((g2, f01234)), hs[4])
    g1 = CondExp(Mul((g2, Pow(f0123, -1), f01234, pe1)), hs[3])
    q0 = CondExp(Mul((Pow(f0123, -1), Pow(f012345, -1), f012, f01234, pe1, pe2, R)), hs[2])
    g0 = CondExp(Mul((Pow(f01, -1), Pow(f0123, -1), Pow(f012345, -1), f012, f01234,
                      pe0, pe1, pe2, R)), hs[1])
    theta = Expectation(Mul((Pow(f01, -1), Pow(f0123, -1), Pow(f012345, -1), f0, f012,
                             f01234, pe0, pe1, pe2, R)))
    return {"S0": S0, "A0": A0, "S1": S1, "A1": A1, "S2": S2, "A2": A2, "R": R,
            "pe0": pe0, "pe1": pe1, "pe2": pe2, "f0": f0, "f01": f01, "f012": f012,
            "f0123": f0123, "f01234": f01234, "f012345": f012345, "q2": q2, "g2": g2,
            "q1": q1, "g1": g1, "q0": q0, "g0": g0, "theta": theta}


def _ratios(x) -> Dict[str, IRNode]:
    eta0 = Mul((x["pe0"], x["f0"], Pow(x["f01"], -1)))
    eta1 = Mul((x["pe1"], x["f012"], Pow(x["f0123"], -1)))
    eta2 = Mul((x["pe2"], x["f01234"], Pow(x["f012345"], -1)))
    return {"eta0": eta0, "eta1": eta1, "eta2": eta2, "lam1": Mul((eta0, eta1)),
            "lam2": Mul((eta0, eta1, eta2))}


def projection_atoms(spec: ProblemSpec) -> Dict[str, IRNode]:
    """The atoms plus the ratios and the projection's ``μ₁ = CondExp(λ₁ | S1, A1)``,
    ``μ₂ = CondExp(λ₂ | S2, A2)``."""
    n = names(spec)
    x = dict(_atoms(n))
    x.update(_ratios(x))
    x["mu1"] = CondExp(x["lam1"], (n["s1"], n["a1"]))
    x["mu2"] = CondExp(x["lam2"], (n["s2"], n["a2"]))
    return x


def representer_for(spec: ProblemSpec) -> IRNode:
    """``K = λ₂(R − q2) + λ₁(f_01234·g2 − q1) + η₀(f_012·g1 − q0) + f_0·g0`` from the
    ESTIMAND alone: Theorem 1's weighted stage residuals and initial value (Kallus and
    Uehara 2020, Eq. (1) at ``T = 2``), before the centring."""
    x = _atoms(names(spec))
    r = _ratios(x)
    minus = Const(Fraction(-1))
    stage2 = Mul((r["eta0"], r["eta1"], r["eta2"], Add((x["R"], Mul((minus, x["q2"]))))))
    stage1 = Mul((r["eta0"], r["eta1"],
                  Add((Mul((x["f01234"], x["g2"])), Mul((minus, x["q1"]))))))
    stage0 = Mul((r["eta0"], Add((Mul((x["f012"], x["g1"])), Mul((minus, x["q0"]))))))
    return Add((stage2, stage1, stage0, Mul((x["f0"], x["g0"]))))


def projected_candidate(spec: ProblemSpec) -> IRNode:
    """Theorem 3's function at ``T = 2`` on the derivation's atoms:
    ``μ₂(R − q2) + μ₁(f_01234·g2 − q1) + η₀(f_012·g1 − q0) + f_0·g0 − Θ``."""
    x = projection_atoms(spec)
    minus = Const(Fraction(-1))
    stage2 = Mul((x["mu2"], Add((x["R"], Mul((minus, x["q2"]))))))
    stage1 = Mul((x["mu1"], Add((Mul((x["f01234"], x["g2"])), Mul((minus, x["q1"]))))))
    stage0 = Mul((x["eta0"], Add((Mul((x["f012"], x["g1"])), Mul((minus, x["q0"]))))))
    return Add((stage2, stage1, stage0, Mul((x["f0"], x["g0"])), Mul((minus, x["theta"]))))


# ----------------------------------------------------------- the decomposition check

class _Sym:
    """SymPy symbols for the atoms (each IR atom one symbol; the printed denominators'
    inverses separate symbols, tied by ``F·u = 1``)."""

    def __init__(self, x: Dict[str, IRNode]):
        self.x = x
        self.by_key: Dict[str, sp.Symbol] = {}

    def sym(self, key: str) -> sp.Symbol:
        if key not in self.by_key:
            self.by_key[key] = sp.Symbol(f"z_{key}")
        return self.by_key[key]

    def to_sym(self, node: IRNode) -> sp.Expr:
        if isinstance(node, Const):
            return sp.Rational(node.value.numerator, node.value.denominator)
        for key in ("R", "pe0", "pe1", "pe2", "f0", "f01", "f012", "f0123", "f01234",
                    "f012345", "q2", "g2", "q1", "g1", "q0", "g0", "theta", "mu1", "mu2"):
            if key in self.x and node == self.x[key]:
                return self.sym(key)
        if isinstance(node, Add):
            return sp.Add(*[self.to_sym(a) for a in node.args])
        if isinstance(node, Mul):
            return sp.Mul(*[self.to_sym(a) for a in node.args])
        if isinstance(node, Pow):
            for key in ("f01", "f0123", "f012345"):
                if node.base == self.x[key] and node.exp < 0:
                    return self.sym("u_" + key) ** (-node.exp)
            if node.exp > 0:
                return self.to_sym(node.base) ** node.exp
        return self.sym("other_" + serialize(node))


def is_stagewise_representer(spec: ProblemSpec, node: IRNode) -> bool:
    """Whether the derived candidate IS ``K − Θ`` (Theorem 1's function minus the
    centring atom) as rational functions of the IR's atoms up to the three printed
    denominators' inverses: ``node − (K − Θ)`` lies in the ideal of ``F·u − 1`` for
    ``F ∈ {f_01, f_0123, f_012345}`` (exact polynomial division)."""
    x = _atoms(names(spec))
    s = _Sym(x)
    diff = sp.expand(s.to_sym(node) - s.to_sym(representer_for(spec)) + s.sym("theta"))
    if diff == 0:
        return True
    if any(str(v).startswith("z_other_") for v in diff.free_symbols):
        return False
    rel = [s.sym(k) * s.sym("u_" + k) - 1 for k in ("f01", "f0123", "f012345")]
    gens = [s.sym("u_" + k) for k in ("f01", "f0123", "f012345")] + \
        [s.sym(k) for k in ("f01", "f0123", "f012345")]
    gens += sorted((v for v in diff.free_symbols if v not in gens), key=sp.default_sort_key)
    _q, rem = sp.reduced(diff, rel, *gens, order="lex")
    return rem == 0


# ----------------------------------------------------------- the spellings

class _TrajCoords(CoordMap):
    """The seven coordinates, the policy, the six history densities, the six
    regressions and the two marginal ratios -- each spelled only after its IR
    structure is checked; anything else renders as itself."""

    def __init__(self, n, spec: ProblemSpec):
        L = n["lean"]
        super().__init__(
            obs={n[k]: f"({L[k]} {{o}})" for k in _KEYS + ("r",)},
            condexp=self._condexp, density=self._density)
        self.n = n
        self.x = projection_atoms(spec)

    def render_nuisance(self, name, args, omega):
        n = self.n
        heads = {n["h01"]: ("f01", 2), n["h012"]: ("f012", 3), n["h0123"]: ("f0123", 4),
                 n["h01234"]: ("f01234", 5), n["h012345"]: ("f012345", 6)}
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
        c = {k: f"({L[k]} {omega})" for k in _KEYS}
        hist = [c[k] for k in _KEYS]
        regs = {"q2": 6, "g2": 5, "q1": 4, "g1": 3, "q0": 2, "g0": 1}
        for key, k in regs.items():
            if node == self.x[key]:
                return f"({key} {' '.join(hist[:k])})"
        pol = L["pol"]
        if node == self.x["mu1"]:
            return (f"({NS}.mu1 P {pol} f0 f01 f012 f0123 {L['s0']} {L['a0']} {L['s1']} "
                    f"{L['a1']} {omega})")
        if node == self.x["mu2"]:
            return (f"({NS}.mu2 P {pol} f0 f01 f012 f0123 f01234 f012345 {L['s0']} "
                    f"{L['a0']} {L['s1']} {L['a1']} {L['s2']} {L['a2']} {omega})")
        inner = omega + chr(39)
        sigma = self.render_sigma(node.given, inner)
        body_text = lean_expr(node.body, omega=inner, coords=self)
        return f"((P[fun {inner} => {body_text} | {sigma}]) {omega})"


def _coords(spec: ProblemSpec) -> _TrajCoords:
    return _TrajCoords(names(spec), spec)


# ----------------------------------------------------------------- proof search

class _Atoms:
    """SymPy symbols for the Lean atoms of the binding goal after unfolding.

    Plus the Markov route's recognised conditional-expectation shapes: a candidate in
    textbook form writes ``E[λ_t | A_t, S_t]`` with the ratio product in SOME arrangement
    and ``E[R | A2, S2]`` for the compiled ``q2(H_a2)``. Neither is structurally the
    kernel's node, so both render literally and reach Lean as themselves; here they are
    READ as the ``mu1``/``mu2``/``q2`` atoms and each recognised node is recorded so the
    generated proof states and PROVES the identity (``mu*_of_pair_*``: pointwise ``ring`` +
    the σ-algebra identity ``sig_pair``; ``q2_markov_pair_*``: the emission clause, almost
    surely). Nothing is trusted here: a wrong reading makes the generated ``have`` fail."""

    def __init__(self, n, co: _TrajCoords):
        self.n, self.co = n, co
        self.by_key: Dict[Any, sp.Symbol] = {}
        self.lean: Dict[sp.Symbol, str] = {}
        #: recognised ``μ_t`` nodes, ``(node, "mu1" | "mu2")``, in order of first sight
        self.mu_nodes: list = []
        #: recognised ``E[R | A2, S2]`` nodes, in order of first sight
        self.q_nodes: list = []

    def _lam(self, which: str) -> sp.Expr:
        x = self.co.x
        return self.to_sym(x["lam1"] if which == "mu1" else x["lam2"])

    def _markov_atom(self, node: CondExp):
        """The atom a Markov-form conditional expectation stands for, or ``None``."""
        n, x = self.n, self.co.x
        given = set(node.given)
        if len(node.given) != 2:
            return None
        if given == {n["s2"], n["a2"]}:
            if node.body == x["R"]:
                if node not in self.q_nodes:
                    self.q_nodes.append(node)
                return self.atom(("q2",), lean_expr(x["q2"], omega="ω", coords=self.co))
            which = "mu2"
        elif given == {n["s1"], n["a1"]}:
            which = "mu1"
        else:
            return None
        if sp.expand(self.to_sym(node.body) - self._lam(which)) != 0:
            return None
        if (node, which) not in self.mu_nodes:
            self.mu_nodes.append((node, which))
        return self.atom((which,), lean_expr(x[which], omega="ω", coords=self.co))

    def atom(self, key, lean: str) -> sp.Symbol:
        if key not in self.by_key:
            s = sp.Symbol(f"x{len(self.by_key)}")
            self.by_key[key] = s
            self.lean[s] = lean
        return self.by_key[key]

    def target(self):
        return self.atom(("T",), _target(self.n))

    def to_sym(self, node: IRNode) -> sp.Expr:
        x = self.co.x
        if isinstance(node, Const):
            return sp.Rational(node.value.numerator, node.value.denominator)
        for key in ("R", "pe0", "pe1", "pe2", "f0", "f01", "f012", "f0123", "f01234",
                    "f012345", "q2", "g2", "q1", "g1", "q0", "g0", "mu1", "mu2"):
            if node == x[key]:
                return self.atom((key,), lean_expr(node, omega="ω", coords=self.co))
        if node == x["theta"]:
            return self.atom(("Θ",), lean_expr(node, coords=self.co))
        if isinstance(node, CondExp):
            sym = self._markov_atom(node)
            if sym is not None:
                return sym
        if isinstance(node, Add):
            return sp.Add(*[self.to_sym(a) for a in node.args])
        if isinstance(node, Mul):
            return sp.Mul(*[self.to_sym(a) for a in node.args])
        if isinstance(node, Pow):
            for key in ("f01", "f0123", "f012345"):
                if node.base == x[key] and node.exp < 0:
                    return self.atom(("u", key), f"({lean_expr(node.base, omega='ω', coords=self.co)})⁻¹") \
                        ** (-node.exp)
            if node.exp > 0:
                return self.to_sym(node.base) ** node.exp
        return self.atom(("?", serialize(node)), lean_expr(node, omega="ω", coords=self.co))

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


def binding_plan(spec: ProblemSpec, candidate: IRNode) -> Optional[dict]:
    """``{"c", "uses_theta", "mu_nodes", "q_nodes"}`` with ``raw − cand3Raw(target) =
    c·(Θ − target)`` as polynomials in the goal's atoms after the recognised Markov-form
    atoms (:class:`_Atoms`) are read as ``mu1``/``mu2``/``q2``, or ``None`` when the
    difference is not such a multiple (the kernel then refuses whatever is emitted).
    Untrusted proof search; the kernel checks it."""
    n = names(spec)
    co = _coords(spec)
    at = _Atoms(n, co)
    raw = at.to_sym(candidate)
    found = _coefficient(at, co, raw)
    if found is None:
        return None
    c, uses_theta = found
    return {"c": c, "uses_theta": uses_theta, "mu_nodes": list(at.mu_nodes),
            "q_nodes": list(at.q_nodes)}


def binding_coefficient(spec: ProblemSpec, candidate: IRNode) -> Optional[Tuple[str, bool]]:
    """``(c, uses_theta)`` of :func:`binding_plan` (no positivity needed: both sides divide
    by the same densities), or ``None``."""
    plan = binding_plan(spec, candidate)
    return None if plan is None else (plan["c"], plan["uses_theta"])


def _coefficient(at: "_Atoms", co: "_TrajCoords", raw: sp.Expr) -> Optional[Tuple[str, bool]]:
    x = co.x
    s = {k: at.to_sym(x[k]) for k in ("pe0", "f0", "f012", "f01234", "q2", "g2", "q1", "g1",
                                      "q0", "g0", "R", "mu1", "mu2")}
    u01 = at.to_sym(Pow(x["f01"], -1))
    T = at.target()
    eta0 = s["pe0"] * s["f0"] * u01
    cand = (s["mu2"] * (s["R"] - s["q2"]) + s["mu1"] * (s["f01234"] * s["g2"] - s["q1"])
            + eta0 * (s["f012"] * s["g1"] - s["q0"]) + s["f0"] * s["g0"] - T)
    diff = sp.expand(raw - cand)
    th = at.by_key.get(("Θ",))
    if diff == 0:
        return "0", th is not None
    if th is None:
        return None
    c = sp.cancel(diff / (th - T))
    if c.free_symbols & {th, T} or sp.expand(c * (th - T) - diff) != 0:
        return None
    return at.to_lean(sp.expand(c)), True


# ----------------------------------------------------------------- Lean text

#: The reference measures are s-finite (`[SFinite ν] [SFinite μA]`): the standard condition
#: under which the densities w.r.t. ν ⊗ μA disintegrate (Tonelli), used to DERIVE that the
#: stage-2 value is Markov.
_SIG = ("[m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] {σ : Type*} "
        "[MeasurableSpace σ] (ν : Measure σ) {α : Type*} [MeasurableSpace α] (μA : Measure α) "
        "[SFinite ν] [SFinite μA]")
_AMBIENT = "[m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] {σ α : Type*}"


def _sig(n) -> str:
    L = n["lean"]
    return (f"({L['s0']} : Ω → σ) ({L['a0']} : Ω → α) ({L['s1']} : Ω → σ) "
            f"({L['a1']} : Ω → α) ({L['s2']} : Ω → σ) ({L['a2']} : Ω → α) "
            f"({L['r']} : Ω → ℝ) (f0 : σ → ℝ) (f01 : σ → α → ℝ) "
            f"(f012 : σ → α → σ → ℝ) (f0123 : σ → α → σ → α → ℝ) "
            f"(f01234 : σ → α → σ → α → σ → ℝ) (f012345 : σ → α → σ → α → σ → α → ℝ) "
            f"({L['pol']} : α → σ → ℝ) (q2 : σ → α → σ → α → σ → α → ℝ) "
            f"(g2 : σ → α → σ → α → σ → ℝ) (q1 : σ → α → σ → α → ℝ) (g1 : σ → α → σ → ℝ) "
            f"(q0 : σ → α → ℝ) (g0 : σ → ℝ)")


def _coords_text(n) -> str:
    L = n["lean"]
    return " ".join(L[k] for k in _KEYS + ("r",))


def _fns(n) -> str:
    return (f"{_coords_text(n)} f0 f01 f012 f0123 f01234 f012345 {n['lean']['pol']} "
            f"q2 g2 q1 g1 q0 g0")


def _hyp(n) -> str:
    return (f"(h : {NS}.MDP3DensityLaw P ν μA {_coords_text(n)} f0 f01 f012 f0123 f01234 "
            f"f012345 {n['lean']['pol']} q2 g2 q1 g1 q0 g0)")


def _args(n) -> str:
    return f"P ν μA {_fns(n)} h"


def _memlp(n) -> str:
    return f"(hRepr_memLp {_args(n)})"


def _tm3(n) -> str:
    return f"({NS}.TM3 P {_coords_text(n)})"


def _prelude_args(n) -> str:
    """The prelude's order: ``pe f0 … f012345 q2 g2 q1 g1 q0 g0 S0 A0 S1 A1 S2 A2 R``."""
    return (f"{n['lean']['pol']} f0 f01 f012 f0123 f01234 f012345 q2 g2 q1 g1 q0 g0 "
            f"{_coords_text(n)}")


def _cand3_args(n) -> str:
    return f"P {_prelude_args(n)}"


def _target(n) -> str:
    return (f"({NS1}.target P {n['lean']['pol']} f0 f01 f012 f0123 f01234 f012345 "
            f"{_coords_text(n)})")


def _headline(n) -> str:
    L = n["lean"]
    fns, memlp, tm3 = _fns(n), _memlp(n), _tm3(n)
    return (f"Pathwise.IsEfficientInfluenceFunction P {tm3}\n"
            f"      (deriv P {fns} {memlp} {tm3})\n"
            f"      (candidate {_args(n)}).toL2ZeroMean\n"
            f"    ∧ ∃ spec : TangentAbstract.TangentSpec P,\n"
            f"      (∀ x ∈ spec.carrier, ∃ γ : AsymptoticStatistics.Core.QMDPath.QMDPath P,\n"
            f"        γ.score = x ∧ γ.dominating = P ∧ ∀ t, AutoEIF.MarkovTangent.MarkovMDP\n"
            f"          (γ.curve t) 2 ({NS}.σS3 {L['s0']} {L['s1']} {L['s2']} {L['r']}) "
            f"({NS}.σA3 {L['a0']} {L['a1']} {L['a2']})) ∧\n"
            f"      TangentAbstract.tangentSpace spec = {tm3}.topologicalClosure ∧\n"
            f"      Pathwise.IsEfficientInfluenceFunction P (TangentAbstract.tangentSpace spec)\n"
            f"        (deriv P {fns} {memlp} (TangentAbstract.tangentSpace spec))\n"
            f"        (candidate {_args(n)}).toL2ZeroMean")


def expected_type(spec: ProblemSpec) -> str:
    n = names(spec)
    return f"∀ {{Ω : Type*}} {_SIG} {_sig(n)}\n    {_hyp(n)},\n  {_headline(n)}"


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


def _condexp_fn(node: CondExp, co) -> str:
    """The conditional expectation of ``node`` as a FUNCTION, spelled exactly as
    :meth:`_TrajCoords._condexp` spells its application (minus the evaluation point):
    ``P[fun ω' => body | σ]``."""
    inner = "ω" + chr(39)
    sigma = co.render_sigma(node.given, inner)
    body_text = lean_expr(node.body, omega=inner, coords=co)
    return f"P[fun {inner} => {body_text} | {sigma}]"


def _pair_order(node: CondExp, n, t: str) -> str:
    """``"AS"`` when the pair is written ``(A_t, S_t)``, ``"SA"`` for ``(S_t, A_t)``."""
    return "AS" if tuple(node.given) == (n["a" + t], n["s" + t]) else "SA"


def _binding_proof(spec: ProblemSpec, candidate: IRNode) -> str:
    n = names(spec)
    L = n["lean"]
    co = _coords(spec)
    plan = binding_plan(spec, candidate)
    if plan is None:
        plan = {"c": "0", "uses_theta": False, "mu_nodes": [], "q_nodes": []}
    c, uses_theta = plan["c"], plan["uses_theta"]
    pol = L["pol"]
    c4 = f"{L['s0']} {L['a0']} {L['s1']} {L['a1']}"
    c6 = f"{c4} {L['s2']} {L['a2']}"
    at = {k: f"({L[k]} ω)" for k in _KEYS}
    lines = []
    if uses_theta:
        theta = lean_expr(co.x["theta"], coords=co)
        lines.append(
            f"  have hΘ : {theta} = {_target(n)} := by\n"
            f"    unfold {NS1}.target\n"
            f"    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)\n"
            f"    simp only [div_eq_mul_inv, mul_inv]\n"
            f"    ring\n")
    # Markov-form μ_t atoms: `E[g | (A_t, S_t)]` with g ≡ λ_t pointwise IS the prelude's `mu_t`.
    for i, (node, which) in enumerate(plan["mu_nodes"]):
        if which == "mu1":
            head = f"{NS}.mu1 P {pol} f0 f01 f012 f0123 {c4}"
            lemma = f"{NS}.mu1_of_pair_{_pair_order(node, n, '1')} P {pol} f0 f01 f012 f0123 {c4}"
            unfold = f"{NS}.lam1, {NS1}.W0, {NS1}.W1"
        else:
            head = f"{NS}.mu2 P {pol} f0 f01 f012 f0123 f01234 f012345 {c6}"
            lemma = (f"{NS}.mu2_of_pair_{_pair_order(node, n, '2')} P {pol} f0 f01 f012 f0123 "
                     f"f01234 f012345 {c6}")
            unfold = f"{NS}.lam2, {NS1}.W0, {NS1}.W1, {NS1}.W2"
        lines.append(
            f"  have hμ{i} : {_condexp_fn(node, co)} = {head} :=\n"
            f"    {lemma} (by\n"
            f"      funext ω'\n"
            f"      simp only [{unfold}, div_eq_mul_inv, mul_inv]\n"
            f"      ring)\n")
    # Markov-form reward regressions: `E[R | (A2, S2)] = q2(H_a2)` almost surely.
    for i, node in enumerate(plan["q_nodes"]):
        lines.append(
            f"  have hq{i} : ∀ᵐ ω ∂P, ({_condexp_fn(node, co)}) ω = q2 "
            f"{' '.join(at[k] for k in _KEYS)} :=\n"
            f"    h.q2_markov_pair_{_pair_order(node, n, '2')}\n")
    if plan["mu_nodes"]:
        lines.append(f"  rw [{', '.join(f'hμ{i}' for i in range(len(plan['mu_nodes'])))}]\n")
    qs = [f"hq{i}" for i in range(len(plan["q_nodes"]))]
    if qs:
        es = [f"e{i}" for i in range(len(qs))]
        lines.append(f"  filter_upwards [{', '.join(qs)}] with ω {' '.join(es)}\n")
    else:
        es = []
        lines.append("  refine Filter.Eventually.of_forall fun ω => ?_\n")
    lines.append(
        f"  simp only [{NS}.cand3Raw, {NS1}.W0, {NS1}.v2, {NS1}.v1, {NS1}.v0, div_eq_mul_inv"
        f"{''.join(', ' + e for e in es)}]\n")
    lines.append(f"  linear_combination ({c}) * hΘ\n" if uses_theta else "  ring\n")
    return "".join(lines)


def body(spec: ProblemSpec, candidate: IRNode) -> str:
    n = names(spec)
    sig, fns, pre = _sig(n), _fns(n), _prelude_args(n)
    co = _coords(spec)
    h_term = lean_lambda(representer_for(spec), coords=co)
    raw = lean_lambda(candidate, coords=co)
    hyp, args, memlp = _hyp(n), _args(n), _memlp(n)
    return f'''
/-- The compiled derivative's representer, rendered from the canonical IR built
from the ESTIMAND: `λ₂(R − q2) + λ₁(f_01234·g2 − q1) + η₀(f_012·g1 − q0) + f_0·g0`. -/
noncomputable def hRepr {{σ α : Type*}} {sig} : Ω → ℝ :=
  {h_term}

/-- `hRepr` IS the prelude's representer, pointwise. -/
theorem hRepr_eq {{σ α : Type*}} {sig} :
    hRepr {fns} = {NS1}.hRepr {pre} := by
  funext ω
  simp only [hRepr, {NS1}.hRepr, {NS1}.W0, {NS1}.W1, {NS1}.W2, {NS1}.v2, {NS1}.v1, {NS1}.v0]
  ring

/-- Square-integrability of `hRepr`: a CONCLUSION, from the prelude. -/
theorem hRepr_memLp {_SIG} {sig}
    {hyp} :
    MemLp (hRepr {fns}) 2 P := by
  rw [hRepr_eq {fns}]
  exact h.base.hRepr_memLp

/-- **The pathwise derivative**, `dρ(s) = ⟪hRepr, s⟫`, from the COMPILED representer. -/
noncomputable def deriv {_AMBIENT} {sig}
    (hh : MemLp (hRepr {fns}) 2 P) (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (_root_.innerSL ℝ (hh.toLp (hRepr {fns}))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

/-- **AutoEIF's projected candidate IS the prelude's `cand3Raw` at the prelude's target**
(Kallus and Uehara's Theorem 3 at `T = 2`, with `μ_t = P[λ_t | σ(S_t) ⊔ σ(A_t)]`). The
derivation's centring atom is the target by pointwise algebra. -/
theorem candidate_raw_ae_eq {_SIG} {sig}
    {hyp} :
    ({raw}) =ᵐ[P] {NS}.cand3Raw {_cand3_args(n)} {_target(n)} := by
{_binding_proof(spec, candidate)}
/-- AutoEIF's candidate as a StatLean `CandidateIF`: obligations transported. -/
noncomputable def candidate {_SIG} {sig}
    {hyp} : CandidateIF P where
  raw := {raw}
  memLp2 := MemLp.ae_eq (candidate_raw_ae_eq {args}).symm
    h.cand3_memLp_and_mean_zero.1
  mean_zero :=
    (integral_congr_ae (candidate_raw_ae_eq {args})).trans
      h.cand3_memLp_and_mean_zero.2

/-- **Headline.** The derivation's projected candidate is the efficient influence
function of the compiled derivative on the tangent space `T_M2` of Kallus and Uehara's
Markov model M2 at three stages -- derived from M2's factorisation, the projection step
derived from M2's clauses -- AND on its closure, the tangent space of a tangent set every
element of which is the score of a QMD path of laws satisfying the M2 clauses; at every
law satisfying `MDP3DensityLaw` (the M2 clauses, Assumption 1's η-clause per stage and
Assumption 2, as printed), for every fixed evaluation policy. -/
theorem autoeif_certificate {_SIG} {sig}
    {hyp} :
    {_headline(n)} := by
  have hc : (candidate {args}).toL2ZeroMean = h.cand3.toL2ZeroMean :=
    CandidateIF.toL2ZeroMean_eq_of_aeEq (candidate_raw_ae_eq {args})
  have hL : {memlp}.toLp (hRepr {fns})
      = h.base.hRepr_memLp.toLp ({NS1}.hRepr {pre}) :=
    MemLp.toLp_congr _ _ (Filter.Eventually.of_forall fun ω => congrFun (hRepr_eq {fns}) ω)
  have hd : ∀ T : Submodule ℝ ↥(L2ZeroMean P),
      deriv P {fns} {memlp} T = {NS1}.derivCLM h.base T := by
    intro T
    simp only [deriv, {NS1}.derivCLM, hL]
  obtain ⟨spec, hgen, hsp, heif⟩ := h.mdp3_value_isEIF_qmd
  refine ⟨?_, spec, hgen, hsp, ?_⟩
  · rw [hc, hd]
    exact h.mdp3_value_isEIF
  · rw [hc, hd]
    exact heif
'''


__all__ = ["names", "name_clash", "representer_for", "projected_candidate",
           "projection_atoms", "is_stagewise_representer", "expected_type",
           "candidate_binding", "hrepr_binding", "deriv_binding", "body",
           "binding_coefficient", "binding_plan"]
