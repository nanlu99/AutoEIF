"""Lean text for the one-stage policy-value route.

``ρ(P) = E_P[R · π^e(A, S) · f_S(S) / f_{S,A}(S, A)] = E_{π^e}[R]`` for a FIXED, KNOWN
evaluation policy ``π^e`` (Kallus and Uehara 2020, Theorem 3 at one stage). The
analytic core is ``lean/proofs/PolicyValue.lean``, inlined: Assumption 1 (bounded
density ratio) and Assumption 2 (bounded rewards) as the law hypotheses, the weight's
bound and the reward's L² DERIVED, the weighted residual, the initial-value term,
centring iff the constant is ``θ``, representation, the a.s. positivity of the joint
density, and the StatLean adapter. The theorem is general: any
measurable state space with any reference measure ``ν``, any action space with any
reference measure ``μA``, the policies are densities w.r.t. ``μA``; the specification AutoEIF compiles (Lebesgue
state, counting measure on finitely many actions) is the instance the provenance records.

Three bound objects:

* ``hRepr`` -- rendered from :func:`representer_for` (the ESTIMAND):
  ``π^e(A, S) f_S(S) f_{S,A}(S, A)⁻¹ (R − q(S, A)) + f_S(S) g(S)``; proved pointwise
  equal to the prelude's ``hRepr`` (no positivity needed);
* ``deriv`` -- ``⟪hRepr, ·⟫``, pinned outside the artifact;
* ``candidate.raw`` -- the IR the derivation produced (the printed single fraction
  over ``f_{S,A}``); bound to the prelude's ``candidateRaw`` at the prelude's
  ``target`` ALMOST SURELY, through ``PolicyValueLaw.ae_fSA_pos`` -- and only almost
  surely: on the null set ``{f_{S,A}(S, A) = 0}`` Lean's ``x / 0 = 0`` makes the two
  differ. The derivation's centring atom ``E[E[R π^e/f_{S,A} | S] f_S(S)]`` is bound to
  the prelude's ``target`` by ``PolicyValueLaw.vterm_integral`` (the tower property, a
  kernel-checked lemma). The coefficients of the identities the binding needs
  (``f · f⁻¹ = 1``, ``Θ = θ``, and one ``V_k = f_S g`` per value-function atom) are computed here by polynomial division --
  untrusted proof search; the kernel decides.

What the IR atoms MEAN, stated by the law hypothesis ``PolicyValueLaw``:
``f_{S,A}(s, a)`` is ``fSA s a`` (``law``: the law of ``(S, A)`` is
``(ν ⊗ μA).withDensity fSA``); the state's density ``f_S`` is ``fS``, the state marginal
of ``fSA`` (``marginal``); ``E[R | σ(A, S)]`` is ``q (S ω) (A ω)`` (``nuis_q``); and
``E[f_{S,A}⁻¹ π^e R | σ(S)]`` is ``g (S ω)``, bound through the integrable product
``E[W·R | σ(S)] = fS(S)·g(S)`` (``nuis_g``; see the prelude's binding note) -- each
spelling only after the IR node's whole structure is checked. Any other node renders
as itself (a conditional expectation as Mathlib's ``condExp``), so a wrong candidate
reaches the kernel and is rejected there rather than refused here.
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

NS = "AutoEIF.PolicyValue"
TOP = "(⊤ : Submodule ℝ ↥(L2ZeroMean P))"

#: Identifiers the generated text binds itself, and Lean keywords. Every coordinate
#: and the policy are spelled ``obs_<name>`` in Lean, prefixed again while that is one
#: of these names (:mod:`autoeif.formal.lean_names`); the derivation, the IR and the
#: report keep the user's names.
_RESERVED = frozenset({
    "P", "h", "hω", "hne", "hc", "hL", "hd", "hΘ", "hh", "Ω", "ω", "σ", "α", "ν", "μA",
    "T", "m₀", "sSA", "sS", "fSA", "fS", "q", "g", "deriv", "hRepr", "candidate",
    "at", "by", "do", "fun", "have", "in", "let", "then", "else", "if", "match", "with",
    "from", "show", "end", "open", "theorem", "def", "variable", "where", "calc",
    "return", "for", "instance", "namespace", "section", "universe", "Type", "Prop",
    "Sort", "local", "macro", "syntax", "structure", "class", "abbrev", "example"})

_PLACEHOLDERS = {"state": "zzSt", "action": "zzAct", "reward": "zzRew", "policy": "zzPol"}


def _placeholder_text() -> str:
    """This generator's Lean text with placeholder names: what it binds itself."""
    from ..spec import ProblemSpec as _PS

    p = _PLACEHOLDERS
    spec = _PS.from_dict({"estimand": {"kind": "trajectory_policy_value",
                                       "stages": [[p["state"], p["action"], p["reward"]]],
                                       "policy": p["policy"]},
                          "model": {"kind": "nonparametric",
                                    "observation": [p["state"], p["action"], p["reward"]]}})
    rep = representer_for(spec)
    return "\n".join((body(spec, rep), expected_type(spec), candidate_binding(spec, rep),
                      hrepr_binding(spec), deriv_binding(spec)))


#: Measured, not hand-kept: see :mod:`autoeif.formal.lean_names`.
_NAMES = Reservations(_placeholder_text, _PLACEHOLDERS.values(), extra=_RESERVED)


def _ln(name: str) -> str:
    return _NAMES.spell(name)


def names(spec: ProblemSpec) -> Dict[str, Any]:
    p = spec.estimand.params
    (s, a, r), = p["stages"]
    pol = p["policy"]
    lean = {"s": _ln(s), "a": _ln(a), "r": _ln(r), "pol": _ln(pol)}
    return {"s": s, "a": a, "r": r, "pol": pol, "fhead": f"f_{s}_{a}", "lean": lean,
            "state_measure": p["state_measure"]}


def name_clash(spec: ProblemSpec) -> Optional[str]:
    """``None``, or why two objects would be ONE Lean identifier, or why a name cannot
    be spelled in Lean at all. The route declines."""
    n = names(spec)
    for role, key in (("state", "s"), ("action", "a"), ("reward", "r"), ("policy", "pol")):
        if not plain_ascii(n[key]):
            return (f"the {role} name {n[key]!r} is not a plain ASCII identifier; the Lean "
                    f"certificate cannot spell it")
    seen: Dict[str, str] = {}
    for role, key in (("state", "s"), ("action", "a"), ("reward", "r"), ("policy", "pol")):
        ident = n["lean"][key]
        if ident in seen:
            return (f"the {seen[ident]} and the {role} both render to the Lean identifier "
                    f"{ident!r}; a certificate would identify the two")
        seen[ident] = role
    return None


# ----------------------------------------------------------- the representer

def _atoms(n) -> Dict[str, IRNode]:
    S, A, R = Obs(n["s"]), Obs(n["a"]), Obs(n["r"])
    pe = Nuisance(n["pol"], (A, S))
    fSA = Nuisance(n["fhead"], (S, A))
    fS = Density(n["s"], S)
    q = CondExp(R, (n["a"], n["s"]))
    g = CondExp(Mul((Pow(fSA, -1), pe, R)), (n["s"],))
    return {"S": S, "A": A, "R": R, "pe": pe, "fSA": fSA, "fS": fS, "q": q, "g": g,
            "theta": Expectation(Mul((g, fS)))}


def representer_for(spec: ProblemSpec) -> IRNode:
    """``K = π^e(A, S) f_S(S) f_{S,A}(S, A)⁻¹ (R − q(S, A)) + f_S(S) g(S)`` from the
    ESTIMAND alone: the policy-weighted residual and the initial-value term
    (Kallus and Uehara 2020, Theorem 3 at one stage, before the centring)."""
    x = _atoms(names(spec))
    weight = Mul((x["pe"], x["fS"], Pow(x["fSA"], -1)))
    resid = Add((x["R"], Mul((Const(Fraction(-1)), x["q"]))))
    return Add((Mul((weight, resid)), Mul((x["fS"], x["g"]))))


# ----------------------------------------------------------- the spellings

class _PolicyCoords(CoordMap):
    """The coordinates, the policy, ``fSA``, ``fS``, and the two regressions ``q`` and
    ``g`` -- each spelled only after its IR structure is checked; anything else renders
    as itself."""

    def __init__(self, n):
        L = n["lean"]
        super().__init__(
            obs={n["s"]: f"({L['s']} {{o}})", n["a"]: f"({L['a']} {{o}})",
                 n["r"]: f"({L['r']} {{o}})"},
            condexp=self._condexp, density=self._density)
        self.n = n
        self.x = _atoms(n)

    def render_nuisance(self, name, args, omega):
        n = self.n
        if name == n["pol"] and len(args) == 2:
            return f"({n['lean']['pol']} {args[0]} {args[1]})"
        if name == n["fhead"] and len(args) == 2:
            return f"(fSA {args[0]} {args[1]})"
        raise LeanRenderError(f"no rendering for nuisance {name!r} in this route")

    def _density(self, coord, at, omega):
        if coord != self.n["s"]:
            raise LeanRenderError(f"no rendering for the marginal density of {coord!r}: the "
                                  f"route binds the state's density only")
        return f"(fS {at})"

    def _condexp(self, node, omega):
        L = self.n["lean"]
        if node == self.x["q"]:
            return f"(q ({L['s']} {omega}) ({L['a']} {omega}))"
        if node == self.x["g"]:
            return f"(g ({L['s']} {omega}))"
        # Not one of the two bound regressions: render the literal conditional
        # expectation (Mathlib's condExp), which the kernel will then judge.
        inner = omega + chr(39)
        # σ(S) IS the law's `sS` (`nuis_g` is stated against it, `S_meas'` makes `S`
        # `sS`-measurable); a candidate that writes the value function as a
        # conditional expectation given the state is rendered against it, and the
        # statement quantifies over every such `sS`, in particular `comap S`.
        sigma = ("sS" if tuple(node.given) == (self.n["s"],)
                 else self.render_sigma(node.given, inner))
        body_text = lean_expr(node.body, omega=inner, coords=self)
        return f"((P[fun {inner} => {body_text} | {sigma}]) {omega})"


def _coords(spec: ProblemSpec) -> _PolicyCoords:
    return _PolicyCoords(names(spec))


# ----------------------------------------------------------- proof search

class _Atoms:
    """SymPy symbols for the Lean atoms of the binding goal after unfolding."""

    def __init__(self, n, co: _PolicyCoords):
        self.n, self.co = n, co
        self.by_key: Dict[Any, sp.Symbol] = {}
        self.lean: Dict[sp.Symbol, str] = {}
        L = n["lean"]
        self.S, self.A, self.R = f"({L['s']} ω)", f"({L['a']} ω)", f"({L['r']} ω)"
        #: value-function atoms ``E[W q | σ(S)]`` (a conditional expectation of the
        #: weighted regression given the state), symbol -> IR node.
        self.vnodes: Dict[sp.Symbol, IRNode] = {}

    def atom(self, key, lean: str) -> sp.Symbol:
        if key not in self.by_key:
            s = sp.Symbol(f"x{len(self.by_key)}")
            self.by_key[key] = s
            self.lean[s] = lean
        return self.by_key[key]

    def F(self):
        return self.atom(("F",), f"(fSA {self.S} {self.A})")

    def inv(self):
        return self.atom(("u",), f"(fSA {self.S} {self.A})⁻¹")

    def target(self):
        n = self.n
        L = n["lean"]
        return self.atom(("T",), f"({NS}.target P {L['pol']} fS fSA {L['s']} {L['a']} {L['r']})")

    def to_sym(self, node: IRNode) -> sp.Expr:
        x = self.co.x
        L = self.n["lean"]
        if isinstance(node, Const):
            return sp.Rational(node.value.numerator, node.value.denominator)
        if node == x["R"]:
            return self.atom(("R",), self.R)
        if node == x["pe"]:
            return self.atom(("pe",), f"({L['pol']} {self.A} {self.S})")
        if node == x["fSA"]:
            return self.F()
        if node == x["fS"]:
            return self.atom(("fS",), f"(fS {self.S})")
        if node == x["q"]:
            return self.atom(("q",), f"(q {self.S} {self.A})")
        if node == x["g"]:
            return self.atom(("g",), f"(g {self.S})")
        if node == x["theta"]:
            return self.atom(("Θ",), lean_expr(node, coords=self.co))
        if isinstance(node, CondExp) and tuple(node.given) == (self.n["s"],):
            # `E[W q | σ(S)]` in any arrangement of the product: equal almost surely to
            # `fS(S) g(S)` (`PolicyValueLaw.condExp_weight_q`). The body is compared as a
            # polynomial in the atoms; anything else stays an opaque atom the kernel judges.
            body = self.to_sym(node.body)
            want = (self.to_sym(x["q"]) * self.to_sym(x["fS"]) * self.to_sym(x["pe"])
                    * self.inv())
            if sp.expand(body - want) == 0:
                sym = self.atom(("V", serialize(node)), lean_expr(node, coords=self.co))
                self.vnodes[sym] = node
                return sym
        if isinstance(node, Add):
            return sp.Add(*[self.to_sym(a) for a in node.args])
        if isinstance(node, Mul):
            return sp.Mul(*[self.to_sym(a) for a in node.args])
        if isinstance(node, Pow):
            if node.exp < 0 and node.base == x["fSA"]:
                return self.inv() ** (-node.exp)
            if node.exp > 0:
                return self.to_sym(node.base) ** node.exp
        return self.atom(("?", serialize(node)), lean_expr(node, coords=self.co))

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
    """``raw − candidateRaw = c₁·(f f⁻¹ − 1) + c₂·(Θ − θ) + Σ_k d_k·(V_k − fS g)`` as
    polynomials in the goal's atoms, rendered in Lean, or ``None`` when the difference is
    not such a combination (the kernel will then refuse whatever is emitted). ``V_k`` are
    the value-function atoms ``E[W q | σ(S)]`` the candidate writes literally. Untrusted:
    the kernel checks the ``linear_combination``."""
    n = names(spec)
    co = _coords(spec)
    at = _Atoms(n, co)
    raw = at.to_sym(candidate)
    F, u, T = at.F(), at.inv(), at.target()
    pe = at.to_sym(co.x["pe"])
    fS = at.to_sym(co.x["fS"])
    q = at.to_sym(co.x["q"])
    g = at.to_sym(co.x["g"])
    R = at.to_sym(co.x["R"])
    cand = pe * fS * u * (R - q) + fS * g - T
    diff = sp.expand(raw - cand)
    theta_key = ("Θ",)
    uses_theta = theta_key in at.by_key
    vsyms = sorted(at.vnodes, key=sp.default_sort_key)
    special = set(vsyms) | {u, F, T} | ({at.by_key[theta_key]} if uses_theta else set())
    gens = vsyms + [u, F] + ([at.by_key[theta_key]] if uses_theta else []) + [T] + sorted(
        (s for s in diff.free_symbols if s not in special),
        key=sp.default_sort_key)
    polys = ([F * u - 1] + ([at.by_key[theta_key] - T] if uses_theta else [])
             + [v - fS * g for v in vsyms])
    plan: Dict[str, Any] = {"uses_theta": uses_theta, "vnodes": [at.vnodes[v] for v in vsyms]}
    if diff == 0:
        plan.update(c1="0", c2="0", vcoefs=["0"] * len(vsyms))
        return plan
    quotients, rem = sp.reduced(diff, polys, *gens, order="lex")
    if rem != 0:
        return None
    k = 1 + (1 if uses_theta else 0)
    plan["c1"] = at.to_lean(sp.expand(quotients[0]))
    plan["c2"] = at.to_lean(sp.expand(quotients[1])) if uses_theta else "0"
    plan["vcoefs"] = [at.to_lean(sp.expand(quotients[k + i])) for i in range(len(vsyms))]
    return plan


def binding_coefficients(spec: ProblemSpec, candidate: IRNode
                         ) -> Optional[Tuple[str, str, bool]]:
    """``(c₁, c₂, uses_theta)`` of :func:`binding_plan` for a candidate with no value
    function atom (the shape the other routes that share this proof search accept)."""
    plan = binding_plan(spec, candidate)
    if plan is None or plan["vnodes"]:
        return None
    return plan["c1"], plan["c2"], plan["uses_theta"]


# ----------------------------------------------------------------- Lean text

_SIG = ("(sSA sS : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω] (P : Measure Ω) "
        "[IsProbabilityMeasure P] {σ : Type*} [MeasurableSpace σ] (ν : Measure σ) "
        "{α : Type*} [MeasurableSpace α] (μA : Measure α)")
_AMBIENT = "[m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] {σ α : Type*}"


def _sig(n) -> str:
    L = n["lean"]
    return (f"({L['s']} : Ω → σ) ({L['a']} : Ω → α) ({L['r']} : Ω → ℝ) "
            f"(fSA : σ → α → ℝ) (fS : σ → ℝ) ({L['pol']} : α → σ → ℝ) "
            f"(q : σ → α → ℝ) (g : σ → ℝ)")


def _fns(n) -> str:
    L = n["lean"]
    return f"{L['s']} {L['a']} {L['r']} fSA fS {L['pol']} q g"


def _prelude_args(n) -> str:
    """The prelude's order: ``pe fS fSA q g S A R``."""
    L = n["lean"]
    return f"{L['pol']} fS fSA q g {L['s']} {L['a']} {L['r']}"


def _target(n) -> str:
    L = n["lean"]
    return f"({NS}.target P {L['pol']} fS fSA {L['s']} {L['a']} {L['r']})"


def _hyp(n) -> str:
    L = n["lean"]
    return (f"(h : {NS}.PolicyValueLaw sSA sS P ν μA {L['s']} {L['a']} {L['r']} fSA fS "
            f"{L['pol']} q g)")


def _args(n) -> str:
    return f"sSA sS P ν μA {_fns(n)} h"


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


def _binding_proof(spec: ProblemSpec, candidate: IRNode) -> str:
    n = names(spec)
    L = n["lean"]
    co = _coords(spec)
    plan = binding_plan(spec, candidate)
    if plan is None:
        plan = {"c1": "0", "c2": "0", "uses_theta": False, "vnodes": [], "vcoefs": []}
    c1, c2, uses_theta = plan["c1"], plan["c2"], plan["uses_theta"]
    vnodes, vcoefs = plan["vnodes"], plan["vcoefs"]
    lines = []
    if uses_theta:
        theta = lean_expr(co.x["theta"], coords=co)
        lines.append(
            f"  have hΘ : {theta} = {_target(n)} := by\n"
            f"    rw [← h.vterm_integral]\n"
            f"    exact integral_congr_ae (Filter.Eventually.of_forall fun ω => mul_comm _ _)\n")
    names_v = []
    for i, node in enumerate(vnodes):
        inner = lean_expr(node.body, omega="ω'", coords=co)
        lines.append(
            f"  have hv{i} : ∀ᵐ ω ∂P, {lean_expr(node, coords=co)}\n"
            f"      = fS ({L['s']} ω) * g ({L['s']} ω) := by\n"
            f"    have e : (fun ω' => {inner})\n"
            f"        = fun ω' => {NS}.weight {L['pol']} fS fSA {L['s']} {L['a']} ω'\n"
            f"          * q ({L['s']} ω') ({L['a']} ω') := by\n"
            f"      funext ω'\n"
            f"      simp only [{NS}.weight]\n"
            f"      ring\n"
            f"    rw [e]\n"
            f"    exact h.condExp_weight_q\n")
        names_v.append(f"hv{i}")
    filt = ", ".join(["h.ae_fSA_pos"] + names_v)
    withs = " ".join(["hω"] + [f"hvω{i}" for i in range(len(vnodes))])
    lines.append(
        f"  filter_upwards [{filt}] with ω {withs}\n"
        f"  have hne : fSA ({L['s']} ω) ({L['a']} ω) ≠ 0 := hω.ne'\n"
        f"  simp only [{NS}.candidateRaw, {NS}.hRepr, {NS}.weight]\n")
    combo = f"({c1}) * (mul_inv_cancel₀ hne)"
    if uses_theta:
        combo += f" + ({c2}) * hΘ"
    for i, c in enumerate(vcoefs):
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
from the ESTIMAND: `π^e(A, S) f_S(S) f_{{S,A}}(S, A)⁻¹ (R − q(S, A)) + f_S(S) g(S)`. -/
noncomputable def hRepr {{σ α : Type*}} {sig} : Ω → ℝ :=
  {h_term}

/-- `hRepr` IS the prelude's representer, pointwise (no positivity needed: both
divide by the same `f_{{S,A}}(S, A)`). -/
theorem hRepr_eq {{σ α : Type*}} {sig} :
    hRepr {fns} = {NS}.hRepr {pre} := by
  funext ω
  simp only [hRepr, {NS}.hRepr, {NS}.weight]
  ring

/-- Square-integrability of `hRepr`: a CONCLUSION, from the prelude (the reward's L²
is derived there from Kallus and Uehara's bounded rewards). -/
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
almost surely** -- and only almost surely: on the null set `{{f_{{S,A}}(S, A) = 0}}`
Lean's `x / 0 = 0` makes the two differ. The derivation's centring atom is the
target by the tower property (`PolicyValueLaw.vterm_integral`). -/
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
the compiled derivative on the full tangent space, at every law satisfying
`PolicyValueLaw` -- Kallus and Uehara's bounded density ratio (Assumption 1) and
bounded rewards (Assumption 2) -- for every fixed evaluation policy. -/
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
  exact {NS}.policy_value_isEIF h
'''
