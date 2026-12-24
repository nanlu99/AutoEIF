"""Lean text for the transported-mediation route.

``θ^T = E[Σ_{z,m} b(a', z, m, W) q(z | a', W) p(m | a*, W) | S = 0]`` (Rudolph,
Williams & Díaz 2024, Theorem 2): the outcome regression from the SOURCE
population ``S = 1``, every other law from the TARGET ``S = 0``. The analytic core
is ``lean/proofs/TransportedMediation.lean``, inlined as the prelude: three
weighted residuals, each centred by its own regression, and the centring term
``(1 − S)/P(S = 0) · (ū − θ^T)``, centred by θ^T's identification formula. The
``V`` block is centred by ``ū`` because ``v̄ = ū``, which the prelude DERIVES
from Rudolph et al.'s definitions of ``u, ū, v, v̄`` as held iterated
integrals of ``b(a', ·, ·, w)`` against the two target-arm kernels, with Fubini's
integrability condition. The law therefore also takes the covariate ``W``, the
source regression at the active arm ``b(a', ·, ·, ·)``, the heads ``u, ubar, v,
vbar`` themselves, and the kernels ``κZ``, ``κM``, which every bound statement
quantifies over (:data:`_KERNELS`).

Three bound objects:

* ``hRepr`` -- rendered from :func:`representer_for`, which reads the ESTIMAND
  only. θ^T is a ratio (an average GIVEN ``S = 0``), so its derivative carries
  the denominator's term ``−(1 − S)/P(S = 0) · θ^T``: the representer contains
  θ^T itself, as the prelude's ``psi P`` (the identification formula), and has
  mean zero. Proved pointwise equal to the prelude's ``hRepr``;
* ``deriv`` -- ``⟪hRepr, ·⟫``, pinned outside the artifact;
* ``candidate.raw`` -- the IR the derivation produced (the closed derivative in
  its binary normal form over the population and the treatment); proved
  pointwise equal to the prelude's ``candidateRaw`` on all four
  (population, treatment) cells, where the denominators are the selection
  model ``c``, ``r``, ``g``, ``1 − g``, ``e``, ``1 − e`` and ``1 − P(S = 1)``.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Any, Dict, Tuple

import sympy as sp

from ..ir import Add, Const, IRNode, Mul, Nuisance, Obs, Pow, ScalarParam, from_sympy, to_sympy
from ..spec import ProblemSpec
from .lean_codegen import CoordMap, lean_expr, lean_lambda
from .lean_names import Reservations

NS = "AutoEIF.TransportedMediation"
TOP = "(⊤ : Submodule ℝ ↥(L2ZeroMean P))"
NUISANCES = ("b", "c", "t", "g", "q", "r", "e", "u", "ubar", "v", "vbar")
ONE, ZERO, NEG = Const(Fraction(1)), Const(Fraction(0)), Const(Fraction(-1))
PSI = "psi_plug"

#: Identifiers the generated text binds itself (for example a coordinate named ``T`` would be
#: captured by the tangent-subspace binder of ``deriv``). Every
#: coordinate is spelled ``obs_<name>`` in Lean, prefixed again while that is one
#: of these names (:mod:`autoeif.formal.lean_names`). The derivation, the IR and
#: the report keep the user's names.
_RESERVED = frozenset({"T", "P", "h", "hh", "Ω", "ω", "Ψ", "G", "E", "C", "R", "T1",
                       "m", "u1", "u2", "m₀", "deriv", "hRepr", "candidate", "psi",
                       "IA1", "IA0", "wY", "wU", "wV"} | set(NUISANCES))


_PLACEHOLDERS = {"population": "zzPop", "covariate": "zzCov", "treatment": "zzTrt",
                 "intermediate": "zzInt", "mediator": "zzMed", "outcome": "zzOut"}


def _placeholder_text() -> str:
    """This generator's Lean text with placeholder names: what it binds itself."""
    from ..spec import ProblemSpec as _PS

    p = _PLACEHOLDERS
    spec = _PS.from_dict({"estimand": {"kind": "transported_mediation", **p,
                                       "active": 1, "control": 0},
                          "model": {"kind": "nonparametric",
                                    "observation": list(p.values())}})
    rep = representer_for(spec)
    return "\n".join((body(spec, rep), expected_type(spec), candidate_binding(spec, rep),
                      hrepr_binding(spec), deriv_binding(spec)))


#: Measured, not hand-kept: see :mod:`autoeif.formal.lean_names`.
_NAMES = Reservations(_placeholder_text, _PLACEHOLDERS.values(), extra=_RESERVED)


def _ln(name: str) -> str:
    return _NAMES.spell(name)


ROLES = ("s", "w", "a", "z", "m", "y")


def name_clash(spec: ProblemSpec):
    """``None``, or why two coordinates would be ONE Lean identifier, which the
    route declines. Every name is prefixed (``X`` is spelled
    ``obs_X``, ``obs_X`` is spelled ``obs_obs_X``), so only a reservation that itself
    starts with ``obs_`` could make two spellings meet; kept as the guard."""
    n = names(spec)
    seen: Dict[str, str] = {}
    for role in ROLES:
        lean = n["lean"][role]
        if lean in seen:
            return (f"the {seen[lean]} and the {role} coordinates both render to the Lean "
                    f"identifier {lean!r}; a certificate would identify the two")
        seen[lean] = role
    return None


def names(spec: ProblemSpec) -> Dict[str, Any]:
    p = spec.estimand.params
    n = {"s": p["population"], "w": p["covariate"], "a": p["treatment"],
         "z": p["intermediate"], "m": p["mediator"], "y": p["outcome"],
         "a1": int(p["active"]), "a0": int(p["control"])}
    n["lean"] = {k: _ln(n[k]) for k in ROLES}
    return n


def _sub(x: IRNode, y: IRNode) -> IRNode:
    return Add((x, Mul((NEG, y))))


def _div(x: IRNode, y: IRNode) -> IRNode:
    return Mul((x, Pow(y, -1)))


def _pieces(spec: ProblemSpec) -> Dict[str, IRNode]:
    """The representer's pieces, from the ESTIMAND only. Binary pmfs are spelled
    through their level-one value (``P(V = 0 | ·) = 1 − P(V = 1 | ·)``), as the
    conditional-closure pass writes them."""
    n = names(spec)
    S, W, A, Z, M, Y = (Obs(n[k]) for k in ROLES)
    a1 = Const(Fraction(n["a1"]))
    IA1 = A if n["a1"] == 1 else _sub(ONE, A)
    IA0 = _sub(ONE, A) if n["a1"] == 1 else A

    def arm(p1: IRNode, level: int) -> IRNode:      # P(level) of a binary pmf
        return p1 if level == 1 else _sub(ONE, p1)
    c1 = Nuisance("c", (ONE, a1, Z, M, W))
    t1 = Nuisance("t", (ONE,))
    g1 = Nuisance("g", (ONE, W))
    e1 = Nuisance("e", (ONE, M, W))
    q = Nuisance("q", (Z, a1, W))
    r = Nuisance("r", (Z, a1, M, W))
    T = _sub(ONE, t1)
    g_a1, g_a0 = arm(g1, n["a1"]), arm(g1, n["a0"])
    e_a1, e_a0 = arm(e1, n["a1"]), arm(e1, n["a0"])
    odds = _div(_sub(ONE, c1), c1)
    hM = Mul((_div(q, r), _div(g_a1, g_a0), _div(e_a0, e_a1)))
    return {"S": S, "Y": Y, "IA1": IA1, "IA0": IA0, "c": c1, "t1": t1, "g": g1, "e": e1,
            "r": r, "T": T,
            "B": Nuisance("b", (a1, Z, M, W)),
            "U": Nuisance("u", (Z, W)),
            "Ub": Nuisance("ubar", (W,)),
            "V": Nuisance("v", (M, W)),
            "Vb": Nuisance("vbar", (W,)),
            # Each denominator is its OWN inverse factor: an inverse of a product
            # is expanded by ring_nf into one polynomial that field_simp cannot
            # show to be nonzero from the factors' facts.
            "wY": Mul((odds, hM, Pow(T, -1), Pow(g_a1, -1))),
            "wU": Mul((Pow(T, -1), Pow(g_a1, -1))),
            "wV": Mul((Pow(T, -1), Pow(g_a0, -1)))}


def representer_for(spec: ProblemSpec) -> IRNode:
    """``K = S 1{A=a'} w_Y (Y − B) + (1 − S) 1{A=a'} w_U (U − Ū) + (1 − S) 1{A=a*}
    w_V (V − Ū) + (1 − S)/P(S = 0) (Ū − θ^T)``, Theorem 2 (Ū for v̄: Fubini)."""
    p = _pieces(spec)
    notS = _sub(ONE, p["S"])
    return Add((Mul((p["S"], p["IA1"], p["wY"], _sub(p["Y"], p["B"]))),
                Mul((notS, p["IA1"], p["wU"], _sub(p["U"], p["Ub"]))),
                Mul((notS, p["IA0"], p["wV"], _sub(p["V"], p["Ub"]))),
                Mul((notS, Pow(p["T"], -1), _sub(p["Ub"], ScalarParam(PSI))))))


# ----------------------------------------------------------------- Lean text

_SIGS = {"b": "ℝ → ℝ → ℝ → ℝ → ℝ", "c": "ℝ → ℝ → ℝ → ℝ → ℝ → ℝ", "t": "ℝ → ℝ",
         "g": "ℝ → ℝ → ℝ", "q": "ℝ → ℝ → ℝ → ℝ", "r": "ℝ → ℝ → ℝ → ℝ → ℝ",
         "e": "ℝ → ℝ → ℝ → ℝ", "u": "ℝ → ℝ → ℝ", "ubar": "ℝ → ℝ", "v": "ℝ → ℝ → ℝ",
         "vbar": "ℝ → ℝ"}


def _fns(n) -> str:
    L = n["lean"]
    return " ".join(L[k] for k in ROLES) + " " + " ".join(NUISANCES)


def _fn_sig(n) -> str:
    L = n["lean"]
    coords = " ".join(L[k] for k in ROLES)
    nuis = " ".join(f"({k} : {_SIGS[k]})" for k in NUISANCES)
    return f"({coords} : Ω → ℝ) {nuis}"


def _coords(spec: ProblemSpec, with_psi: bool = False) -> CoordMap:
    n = names(spec)
    param = {PSI: psi_text(spec)} if with_psi else {}
    obs = {n[k]: f"({n['lean'][k]} {{o}})" for k in ROLES}
    return CoordMap(obs=obs, param=param)


def _lam(node: IRNode, spec: ProblemSpec, with_psi: bool = False) -> str:
    return lean_lambda(node, coords=_coords(spec, with_psi=with_psi))


def _t1(spec: ProblemSpec) -> str:
    return lean_expr(_pieces(spec)["t1"], coords=_coords(spec))


def psi_text(spec: ProblemSpec) -> str:
    n = names(spec)
    ub = lean_lambda(_pieces(spec)["Ub"], coords=_coords(spec))
    return f"({NS}.psi P {n['lean']['s']} ({ub}))"


#: The two target-arm kernels of the held definitions, ``κZ(w) = P(Z ∈ · | S = 0,
#: A = a', W = w)`` and ``κM(w) = P(M ∈ · | S = 0, A = a*, W = w)``: objects the
#: certificate quantifies over (like ``u1``, ``u2``), not hypotheses.
_KERNELS = "(κZ κM : ℝ → Measure ℝ)"


def law_args(spec: ProblemSpec) -> str:
    """``TransportLaw``'s arguments, every one built from the estimand: the weights
    and regressions at the observation, then the covariate ``W``, the kernels, the
    source regression at the active arm ``(z, m, w) ↦ b(a', z, m, w)`` and the heads
    ``u, ubar, v, vbar`` of the held definitions."""
    p, n = _pieces(spec), names(spec)
    order = ("IA1", "IA0", "c", "r", "g", "e", "wY", "Y", "B", "wU", "U", "Ub", "wV", "V",
             "Vb")
    rest = " ".join(f"({_lam(p[k], spec)})" for k in order)
    a1 = lean_expr(Const(Fraction(n["a1"])))
    held = f"{n['lean']['w']} κZ κM (fun z x w => b {a1} z x w) u ubar v vbar"
    return f"({_t1(spec)}) {n['lean']['s']} {rest} {held}"


def hyp_binder(spec: ProblemSpec) -> str:
    """The kernels, then the ONLY hypothesis: the law (with its positivity and the
    held definitions). It mentions no candidate, influence function, tangent space
    or efficiency."""
    return f"{_KERNELS}\n    (h : {NS}.TransportLaw P u1 u2 {law_args(spec)})"


_SIG = ("(u1 u2 : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω] (P : Measure Ω) "
        "[IsProbabilityMeasure P]")
_AMBIENT = "[m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P]"


def _args(n) -> str:
    return f"u1 u2 P {_fns(n)} κZ κM h"


def _hrepr_args(spec: ProblemSpec) -> str:
    p, n = _pieces(spec), names(spec)
    order = ("IA1", "IA0", "wY", "Y", "B", "wU", "U", "Ub", "wV", "V")
    rest = " ".join(f"({_lam(p[k], spec)})" for k in order)
    return f"P ({_t1(spec)}) {n['lean']['s']} {rest}"


def expected_type(spec: ProblemSpec) -> str:
    n = names(spec)
    return (f"∀ {{Ω : Type*}} {_SIG} {_fn_sig(n)}\n    {hyp_binder(spec)},\n"
            f"  Pathwise.IsEfficientInfluenceFunction\n"
            f"    P {TOP}\n"
            f"    (deriv P {_fns(n)} (hRepr_memLp {_args(n)}) {TOP})\n"
            f"    (candidate {_args(n)}).toL2ZeroMean")


def candidate_binding(spec: ProblemSpec, candidate: IRNode) -> str:
    n = names(spec)
    return (f"∀ {{Ω : Type*}} {_SIG} {_fn_sig(n)}\n    {hyp_binder(spec)},\n"
            f"  (candidate {_args(n)}).raw = "
            f"{lean_lambda(candidate, coords=_coords(spec, with_psi=True))}")


def hrepr_binding(spec: ProblemSpec) -> str:
    n = names(spec)
    return (f"∀ {{Ω : Type*}} {_AMBIENT} {_fn_sig(n)},\n"
            f"  hRepr P {_fns(n)} = {_lam(representer_for(spec), spec, with_psi=True)}")


def deriv_binding(spec: ProblemSpec, scale: str = "") -> str:
    n = names(spec)
    rhs = (f"(_root_.innerSL ℝ (hh.toLp (hRepr P {_fns(n)}))).comp\n"
           f"      ((L2ZeroMean P).subtypeL.comp T.subtypeL)")
    if scale:
        rhs = f"({scale} : ℝ) • ({rhs})"
    return (f"∀ {{Ω : Type*}} {_AMBIENT} {_fn_sig(n)}\n"
            f"    (hh : MemLp (hRepr P {_fns(n)}) 2 P) (T : Submodule ℝ ↥(L2ZeroMean P)),\n"
            f"  deriv P {_fns(n)} hh T = {rhs}")


# ------------------------------------------------------------ the branches

CELLS: Tuple[Tuple[int, int], ...] = ((1, 1), (1, 0), (0, 1), (0, 0))


def split_branches(spec: ProblemSpec, candidate: IRNode) -> Dict[Tuple[int, int], IRNode]:
    """``{(s, a): C}``: the candidate on each (population, treatment) cell."""
    n = names(spec)
    s_ = sp.Symbol(f"{n['s']}_star", real=True)
    a_ = sp.Symbol(f"{n['a']}_star", real=True)
    expr = to_sympy(candidate)
    return {(vs, va): from_sympy(expr.subs({s_: vs, a_: va}), nuisance_names=NUISANCES,
                                 param_names={PSI})
            for vs, va in CELLS}


_ARITH = ("pow_two, mul_one, one_mul, mul_zero, zero_mul, sub_zero, sub_self, add_zero, "
          "zero_add, neg_add_cancel, add_neg_cancel")


def body(spec: ProblemSpec, candidate: IRNode) -> str:
    n = names(spec)
    fns, sig = _fns(n), _fn_sig(n)
    pc = _coords(spec, with_psi=True)
    raw = lean_lambda(candidate, coords=pc)
    raw_body = lean_expr(candidate, coords=pc)
    cells = split_branches(spec, candidate)
    L = n["lean"]
    s, a, z, m, w = (L[k] for k in ("s", "a", "z", "m", "w"))
    a1 = lean_expr(Const(Fraction(n["a1"])))

    def bname(vs, va):
        return f"branch{vs}{va}"

    def ind(vs, va):
        si = f"{s} ω" if vs == 1 else f"(1 - {s} ω)"
        ai = f"{a} ω" if va == 1 else f"(1 - {a} ω)"
        return f"{si} * {ai}"
    split_rhs = " + ".join(f"{ind(vs, va)} * {bname(vs, va)} P {fns} ω" for vs, va in CELLS)
    branch_names = ", ".join(bname(vs, va) for vs, va in CELLS)
    branch_defs = "\n".join(
        f"""/-- AutoEIF's candidate on the cell `{s} = {vs}`, `{a} = {va}`, as the derivation's own IR. -/
noncomputable def {bname(vs, va)} {_AMBIENT} {sig} : Ω → ℝ :=
  {lean_lambda(cells[(vs, va)], coords=pc)}
""" for vs, va in CELLS)
    ct = f"c 1 {a1} ({z} ω) ({m} ω) ({w} ω)"
    rt = f"r ({z} ω) {a1} ({m} ω) ({w} ω)"
    gt = f"g 1 ({w} ω)"
    et = f"e 1 ({m} ω) ({w} ω)"
    tt = "t 1"

    def case(vs, va) -> str:
        return "\n".join([
            f"  · -- {s} = {vs}, {a} = {va}",
            "    have hc := h.c_pos ω",
            "    have hr := h.r_pos ω",
            "    have hg := h.g_pos ω",
            "    have he := h.e_pos ω",
            "    have ht := h.t_pos",
            f"    have hcz : {ct} ≠ 0 := ne_of_gt hc.1",
            f"    have hrz : {rt} ≠ 0 := ne_of_gt hr",
            f"    have hp : {gt} ≠ 0 := ne_of_gt hg.1",
            f"    have hq : 1 - {gt} ≠ 0 := sub_ne_zero.mpr (ne_of_gt hg.2)",
            f"    have hep : {et} ≠ 0 := ne_of_gt he.1",
            f"    have heq : 1 - {et} ≠ 0 := sub_ne_zero.mpr (ne_of_gt he.2)",
            f"    have htq : 1 - {tt} ≠ 0 := sub_ne_zero.mpr (ne_of_gt ht.2)",
            f"    rw [candidate_split {_args(n)} ω]",
            # θ^T sits INSIDE the prelude's representer: unfold first, then
            # generalise it; a cell that is 0 on both sides closes here.
            f"    simp only [{branch_names}, {NS}.candidateRaw, {NS}.hRepr, eS, eA, zero_div, "
            f"{_ARITH}]",
            "    all_goals (",
            f"      generalize hΨ : {psi_text(spec)} = Ψ",
            f"      generalize hC : {ct} = C at hcz ⊢",
            f"      generalize hR : {rt} = R at hrz ⊢",
            f"      generalize hG : {gt} = G at hp hq ⊢",
            f"      generalize hE : {et} = E at hep heq ⊢",
            f"      generalize hT : {tt} = T1 at htq ⊢",
            # One normal form for the goal's denominators and the facts about
            # them; the sign-flipped facts the derivation's spelling needs follow
            # below.
            "      ring_nf at hcz hrz hp hq hep heq htq ⊢)",
            # ring_nf may already close a cell; the rest runs only if it did not.
            "    all_goals (",
            "      have hq' : -1 + G ≠ 0 := fun h0 => hq (by linarith)",
            "      have heq' : -1 + E ≠ 0 := fun h0 => heq (by linarith)",
            "      have htq' : -1 + T1 ≠ 0 := fun h0 => htq (by linarith)",
            # `field_simp` may itself close the cell (an arrangement whose cell
            # is already a normal form): then there is no `ring1` to run, and
            # `field_simp; ring1` would fail with "no goals" on a true cell.
            "      first",
            "        | (field_simp; ring1)",
            "        | (field_simp; done)",
            "        | (field_simp; ring_nf; done))",
        ])
    cases = "\n".join(case(vs, va) for vs, va in CELLS)
    # 1{A = a'} is A (a' = 1) or 1 - A (a' = 0): read A's binarity off it.
    first, second = ("left", "right") if n["a1"] == 1 else ("right", "left")
    bA_proof = "\n".join([
        "    rcases h.IA1_binary ω with hA | hA",
        f"    · {first}",
        "      linarith",
        f"    · {second}",
        "      linarith",
    ])
    return f'''
/-- The compiled derivative's representer, rendered from the canonical IR built
from the ESTIMAND. Never from the candidate. θ^T enters as the prelude's `psi P`
(the identification formula). -/
noncomputable def hRepr {_AMBIENT} {sig} : Ω → ℝ :=
  {_lam(representer_for(spec), spec, with_psi=True)}

/-- `hRepr` IS the prelude's representer at the law's arguments. -/
theorem hRepr_eq {_SIG} {sig}
    {hyp_binder(spec)} :
    hRepr P {fns} = {NS}.hRepr {_hrepr_args(spec)} := by
  funext ω
  simp only [hRepr, {NS}.hRepr]
  ring1

/-- Square-integrability of `hRepr`: a CONCLUSION, from the prelude. -/
theorem hRepr_memLp {_SIG} {sig}
    {hyp_binder(spec)} :
    MemLp (hRepr P {fns}) 2 P := by
  rw [hRepr_eq {_args(n)}]
  exact {NS}.hRepr_memLp h

/-- **The pathwise derivative**, `dθ^T(g) = ⟪hRepr, g⟫`, from the COMPILED
representer only. -/
noncomputable def deriv {_AMBIENT} {sig}
    (hh : MemLp (hRepr P {fns}) 2 P) (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (_root_.innerSL ℝ (hh.toLp (hRepr P {fns}))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

{branch_defs}
/-- The candidate IS the sum over the four (population, treatment) cells of the
cell's indicator times its branch, checked by `ring`. -/
theorem candidate_split {_SIG} {sig}
    {hyp_binder(spec)} (ω : Ω) :
    {raw_body} = {split_rhs} := by
  simp only [{branch_names}]
  ring1

/-- AutoEIF's candidate IS the prelude's candidate, pointwise, on every cell. -/
theorem candidate_raw_eq {_SIG} {sig}
    {hyp_binder(spec)} :
    ({raw}) = {NS}.candidateRaw {_hrepr_args(spec)} := by
  funext ω
  have bS : {s} ω = 0 ∨ {s} ω = 1 := h.S_binary ω
  have bA : {a} ω = 0 ∨ {a} ω = 1 := by
{bA_proof}
  rcases bS with eS | eS <;> rcases bA with eA | eA
{cases}

theorem candidate_raw_ae_eq {_SIG} {sig}
    {hyp_binder(spec)} :
    ({raw}) =ᵐ[P] {NS}.candidateRaw {_hrepr_args(spec)} :=
  Filter.Eventually.of_forall fun ω => congrFun (candidate_raw_eq {_args(n)}) ω

/-- AutoEIF's candidate as a StatLean `CandidateIF`: obligations transported. -/
noncomputable def candidate {_SIG} {sig}
    {hyp_binder(spec)} : CandidateIF P where
  raw := {raw}
  memLp2 := MemLp.ae_eq (candidate_raw_ae_eq {_args(n)}).symm ({NS}.hRepr_memLp h)
  mean_zero :=
    (integral_congr_ae (candidate_raw_ae_eq {_args(n)})).trans ({NS}.hRepr_integral h)

/-- **Headline.** The candidate is the efficient influence function of the
compiled derivative on the full tangent space, at every law satisfying
`TransportLaw`. -/
theorem autoeif_certificate {_SIG} {sig}
    {hyp_binder(spec)} :
    Pathwise.IsEfficientInfluenceFunction P {TOP}
      (deriv P {fns} (hRepr_memLp {_args(n)}) {TOP})
      (candidate {_args(n)}).toL2ZeroMean := by
  have hc : (candidate {_args(n)}).toL2ZeroMean = ({NS}.candidate h).toL2ZeroMean :=
    CandidateIF.toL2ZeroMean_eq_of_aeEq (candidate_raw_ae_eq {_args(n)})
  have hL : (hRepr_memLp {_args(n)}).toLp (hRepr P {fns})
      = ({NS}.hRepr_memLp h).toLp ({NS}.hRepr {_hrepr_args(spec)}) :=
    MemLp.toLp_congr _ _ (Filter.Eventually.of_forall fun ω =>
      congrFun (hRepr_eq {_args(n)}) ω)
  have hd : deriv P {fns} (hRepr_memLp {_args(n)}) {TOP} = {NS}.derivCLM h {TOP} := by
    simp only [deriv, {NS}.derivCLM, hL]
  rw [hc, hd]
  exact {NS}.transported_mediation_isEIF h
'''
