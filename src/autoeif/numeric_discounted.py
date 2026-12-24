"""Exact falsifier for the discounted policy value.

The typed kind ``discounted_policy_value`` -- Kallus and Uehara, Operations Research
70(6) (2022; arXiv:1909.05850v6), Theorem 3: the normalised discounted value of a
FIXED, KNOWN evaluation policy ``π_e`` from a FIXED, KNOWN initial law ``ν0``,
observed through i.i.d. transitions ``(S, A, R, S')`` in the model ``M_3`` of
Definition 3 (``p(s) π_b(a | s) p(r | s, a) p(s' | s, a)``) or ``M_{3,b}`` (``p(s)``
and ``π_b`` fixed) -- has a candidate this layer tries to REFUTE, exactly.

Independence. Nothing here is imported from the derivation passes. ``ρ`` is computed
from its DEFINITION, ``ρ(P) = (1 − γ) Σ_s ν0(s) v(s)`` with ``v = (I − γ M)^{-1} r_{π_e}``
solved by exact Gaussian elimination from the joint law's own marginal kernels
``p(s)``, ``p(s, a)``, ``E[R | s, a]`` and ``P(s' | s, a)`` (the conditional law of the
next state given its declared parents, the reward marginalised). Its derivative along
a path is computed EXACTLY by forward-mode dual numbers through the same function: no
step size, no tolerance. The candidate and the compiled derivative are the canonical
IR the derivation produced, evaluated by :func:`autoeif.numeric.eval_ir` with every
name bound to its DEFINITION computed here (the value ``q`` and ``v`` by the linear
solve, the occupancy ``d = (1 − γ)(I − γ M^T)^{-1} ν0`` and ``w = d/p_S``, the ratio
``η = π_e/π_b``, the joint and state densities divided by the state's reference
measure; a conditional expectation is evaluated as a cell mean of the law).

The battery (stated, reproducible). Laws factorised as ``M_3`` on 3 states × 2 actions
× 3 rewards × 3 next states, every cell positive, rewards STOCHASTIC given (s, a):
a generic law (seed), a law whose state marginal is far from uniform, a law whose
behaviour policy nearly avoids one action at every state, and -- for the first
member of the stated family, at each γ -- a law whose state marginal IS the
occupancy (``w ≡ 1``). Members of the fixed objects
(``π_e`` and ``ν0`` are symbolic in the spec: known but arbitrary, so tested at a
stated family): stochastic, deterministic, state-independent, ``π_e := π_b`` and ``ν0 :=
p_S`` HELD FIXED (catches a fixed object read as moving with ``P``), ``ν0`` concentrated
where ``p_S`` is smallest (a large ``w``), and two near-boundary policies with weight
``1 − ε`` where ``π_b`` is smallest (a large ``η``; ε = 1/10 and 0). A symbolic γ is
tested at ``{0, 1/3, 1/2, 9/10}``; a rational γ at itself. A continuous (Lebesgue)
state is tested under two reference measures, counting and a non-uniform rescaling
(the candidate may depend on the reference only through ratios).

Checks per (law, member, γ, reference measure):

1. ``E_P[φ] = 0`` exactly;
2. REPRESENTATION on a FULL BASIS of the model's tangent space, built here from the
   spec's declared factors (each unrestricted factor ``p(x | parents)`` contributes
   ``1{pa = k}(1{x = j} − P(x = j | pa = k))`` for every parent cell and all but one
   value): ``E_P[φ g] = dρ/dt`` along ``P(1 + t g)``, which stays in the model
   (it rescales one factor). 29 directions for ``M_3``, 24 for ``M_{3,b}``;
3. MEMBERSHIP: ``φ − Π φ = 0``, the projection onto the span of that basis by exact
   normal equations, the projection itself validated (a generic function's residual
   is orthogonal to every basis direction);
4. the COMPILED DERIVATIVE (the representer, before the definitional rewriting)
   equals the candidate at every support point, and its point-mass derivative check:
   ``d/dt ρ((1−t)P + tδ_o) = h(o)`` for the marginal-kernel extension of ``ρ`` -- a
   path that LEAVES ``M_3`` (it breaks ``s' ⟂ r | s, a``), so this checks the
   compiled derivative of the declared extension, not efficiency;
5. where the model compiler supplies the tangent space, its projection agrees with
   the one here (a check on the compiler).

A setting that violates overlap -- ``π_b(a | s) = 0 < π_e(a | s)`` or ``p_S(s) = 0 <
d(s)`` -- is SKIPPED with the reason (``ρ`` is not identified there; Kallus and Uehara
p. 16, "the existence of w(s) is the analogue of overlap"). Never a proof: it can only
refute.
"""
from __future__ import annotations

import dataclasses
import itertools
import random
from fractions import Fraction
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .ir import Density, IRNode, Nuisance
from .numeric import DiscreteLaw, NumericalResult, ZeroMassCell, eval_ir
from .spec import ProblemSpec

__all__ = ["Dual", "TransitionLaw", "Member", "Setting", "transition_laws", "member_family",
           "psi_discounted", "nuisances_of", "tangent_basis", "verify_discounted_value",
           "GAMMA_FAMILY", "LAW_SEED", "STATE_VALUES", "ACTION_VALUES", "REWARD_VALUES",
           "OverlapViolated"]

F = Fraction

STATE_VALUES = (F(0), F(1), F(2))
ACTION_VALUES = (F(0), F(1))
REWARD_VALUES = (F(0), F(1), F(3))
#: The γ values a SYMBOLIC discount is tested at (a rational γ is tested at itself).
GAMMA_FAMILY = (F(0), F(1, 3), F(1, 2), F(9, 10))
LAW_SEED = 20261009
NEAR_BOUNDARY_EPSILONS = (F(1, 10), F(0))


# ---------------------------------------------------------------------------
# exact forward-mode derivative and linear algebra
# ---------------------------------------------------------------------------
class Dual:
    """``a + b·ε`` with ``ε² = 0`` over the rationals: ``b`` carries ``d/dt`` at 0."""

    __slots__ = ("a", "b")

    def __init__(self, a, b=0):
        self.a, self.b = F(a), F(b)

    @staticmethod
    def lift(x) -> "Dual":
        return x if isinstance(x, Dual) else Dual(x)

    def __add__(self, o):
        o = Dual.lift(o)
        return Dual(self.a + o.a, self.b + o.b)

    __radd__ = __add__

    def __sub__(self, o):
        o = Dual.lift(o)
        return Dual(self.a - o.a, self.b - o.b)

    def __rsub__(self, o):
        return Dual.lift(o) - self

    def __neg__(self):
        return Dual(-self.a, -self.b)

    def __mul__(self, o):
        o = Dual.lift(o)
        return Dual(self.a * o.a, self.a * o.b + self.b * o.a)

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = Dual.lift(o)
        if o.a == 0:
            raise ZeroDivisionError("division by a quantity that is zero at the law")
        return Dual(self.a / o.a, (self.b * o.a - self.a * o.b) / (o.a * o.a))

    def __rtruediv__(self, o):
        return Dual.lift(o) / self


def _val(x):
    return x.a if isinstance(x, Dual) else F(x)


def _solve(M: List[List[Any]], b: List[Any]) -> List[Any]:
    """Exact Gaussian elimination (rationals or duals), partial pivoting on the value."""
    n = len(b)
    A = [list(row) + [b[i]] for i, row in enumerate(M)]
    for c in range(n):
        piv = next((r for r in range(c, n) if _val(A[r][c]) != 0), None)
        if piv is None:
            raise ZeroDivisionError("singular system")
        A[c], A[piv] = A[piv], A[c]
        for r in range(n):
            if r != c and _val(A[r][c]) != 0:
                f = A[r][c] / A[c][c]
                A[r] = [A[r][k] - f * A[c][k] for k in range(n + 1)]
    return [A[i][n] / A[i][i] for i in range(n)]


# ---------------------------------------------------------------------------
# laws, members, settings
# ---------------------------------------------------------------------------
Cell = Tuple[Fraction, Fraction, Fraction, Fraction]      # (s, a, r, s')


@dataclasses.dataclass(frozen=True)
class TransitionLaw:
    """A law of ``M_3``: ``p(s) π_b(a | s) p(r | s, a) p(s' | s, a)``, exact."""

    label: str
    pS: Tuple[Tuple[Fraction, Fraction], ...]
    pb: Tuple[Tuple[Tuple[Fraction, Fraction], Fraction], ...]
    prew: Tuple[Tuple[Tuple[Fraction, Fraction, Fraction], Fraction], ...]
    ptr: Tuple[Tuple[Tuple[Fraction, Fraction, Fraction], Fraction], ...]

    def joint(self) -> Dict[Cell, Fraction]:
        pS, pb, prew, ptr = dict(self.pS), dict(self.pb), dict(self.prew), dict(self.ptr)
        out = {}
        for s, a, r, sn in itertools.product(STATE_VALUES, ACTION_VALUES, REWARD_VALUES,
                                              STATE_VALUES):
            m = pS[s] * pb[(s, a)] * prew[(s, a, r)] * ptr[(s, a, sn)]
            if m:
                out[(s, a, r, sn)] = m
        return out


def _simplex(rng: random.Random, k: int, lo: int = 1, hi: int = 6) -> List[Fraction]:
    xs = [F(rng.randint(lo, hi)) for _ in range(k)]
    tot = sum(xs)
    return [x / tot for x in xs]


def _law(label, pS, pb, prew, ptr) -> TransitionLaw:
    return TransitionLaw(
        label,
        tuple(zip(STATE_VALUES, pS)),
        tuple(((s, a), pb[s][i]) for s in STATE_VALUES for i, a in enumerate(ACTION_VALUES)),
        tuple(((s, a, r), prew[(s, a)][k]) for s in STATE_VALUES for a in ACTION_VALUES
              for k, r in enumerate(REWARD_VALUES)),
        tuple(((s, a, sn), ptr[(s, a)][k]) for s in STATE_VALUES for a in ACTION_VALUES
              for k, sn in enumerate(STATE_VALUES)))


def transition_laws(seed: int = LAW_SEED) -> List[TransitionLaw]:
    """The stated battery of ``M_3`` laws (see the module docstring)."""
    rng = random.Random(seed)
    out = []

    def draw():
        prew = {(s, a): _simplex(rng, len(REWARD_VALUES)) for s in STATE_VALUES
                for a in ACTION_VALUES}
        ptr = {(s, a): _simplex(rng, len(STATE_VALUES)) for s in STATE_VALUES
               for a in ACTION_VALUES}
        return prew, ptr

    prew, ptr = draw()
    out.append(_law("generic", _simplex(rng, 3), {s: _simplex(rng, 2) for s in STATE_VALUES},
                    prew, ptr))
    prew, ptr = draw()
    out.append(_law("skewed_state_marginal", [F(6, 10), F(3, 10), F(1, 10)],
                    {F(0): [F(9, 10), F(1, 10)], F(1): [F(1, 2), F(1, 2)],
                     F(2): [F(1, 5), F(4, 5)]}, prew, ptr))
    prew, ptr = draw()
    out.append(_law("behaviour_nearly_avoids_an_action", _simplex(rng, 3),
                    {F(0): [F(19, 20), F(1, 20)], F(1): [F(1, 20), F(19, 20)],
                     F(2): [F(9, 10), F(1, 10)]}, prew, ptr))
    return out


Table = Dict[Tuple[Fraction, Fraction], Fraction]


@dataclasses.dataclass(frozen=True)
class Member:
    """One member of the fixed objects' family: ``π_e(a | s)`` and ``ν0(s)`` (pmfs)."""

    label: str
    pe: Tuple[Tuple[Tuple[Fraction, Fraction], Fraction], ...]       # ((a, s), weight)
    nu0: Tuple[Tuple[Fraction, Fraction], ...]                       # (s, weight)

    def pe_table(self) -> Table:
        return dict(self.pe)

    def nu0_table(self) -> Dict[Fraction, Fraction]:
        return dict(self.nu0)


def _member(label: str, pe: Table, nu0: Mapping[Fraction, Fraction]) -> Member:
    return Member(label, tuple(sorted(pe.items())), tuple(sorted(nu0.items())))


def member_family(law: TransitionLaw) -> List[Member]:
    """The stated family of (π_e, ν0) at ``law`` (see the module docstring)."""
    pS, pb = dict(law.pS), dict(law.pb)
    S, A = STATE_VALUES, ACTION_VALUES
    generic_nu0 = {F(0): F(1, 6), F(1): F(1, 3), F(2): F(1, 2)}
    stoch = {(a, s): F(1 + ((i + 1) * (k + 2)) % 4, 1) for i, s in enumerate(S)
             for k, a in enumerate(A)}
    stoch = {(a, s): w / sum(stoch[(b, s)] for b in A) for (a, s), w in stoch.items()}
    out = [_member("stochastic", stoch, generic_nu0)]
    det = {(a, s): F(1) if a == A[i % len(A)] else F(0) for i, s in enumerate(S) for a in A}
    out.append(_member("deterministic", det, generic_nu0))
    out.append(_member("state_independent",
                       {(a, s): F(k + 1, 3) for s in S for k, a in enumerate(A)},
                       generic_nu0))
    out.append(_member("held_at_behaviour", {(a, s): pb[(s, a)] for s in S for a in A}, pS))
    rare = min(S, key=lambda s: (pS[s], s))
    out.append(_member("initial_law_where_data_is_rare", stoch,
                       {s: (F(9, 10) if s == rare else F(1, 20)) for s in S}))
    least = {s: min(A, key=lambda a: (pb[(s, a)], a)) for s in S}
    for eps in NEAR_BOUNDARY_EPSILONS:
        out.append(_member(f"near_boundary_eps_{eps}",
                           {(a, s): (1 - eps) if a == least[s] else eps / (len(A) - 1)
                            for s in S for a in A}, generic_nu0))
    return out


@dataclasses.dataclass(frozen=True)
class Setting:
    label: str
    joint: Tuple[Tuple[Cell, Fraction], ...]
    member: Member
    gamma: Fraction


def stationary_law(member: Member, gamma: Fraction, base: TransitionLaw) -> TransitionLaw:
    """``base`` with its state marginal REPLACED by the occupancy of (member, γ):
    ``p_S = d``, so ``w ≡ 1``."""
    joint = base.joint()
    k = kernels(joint)
    d = occupancy(k, member.pe_table(), member.nu0_table(), gamma)
    return dataclasses.replace(base, label=f"{base.label}_with_p_S_the_occupancy",
                               pS=tuple((s, _val(d[s])) for s in STATE_VALUES))


# ---------------------------------------------------------------------------
# the estimand, from its definition (numbers or duals)
# ---------------------------------------------------------------------------
def kernels(joint: Mapping[Cell, Any]) -> Dict[str, Any]:
    """The marginal kernels of a joint law: ``p(s)``, ``p(s, a)``, ``E[R | s, a]`` and
    ``P(s' | s, a)`` (the reward marginalised: the next state given its parents)."""
    zero = Dual(0)
    pS: Dict[Fraction, Any] = {s: zero for s in STATE_VALUES}
    pSA: Dict[Tuple, Any] = {(s, a): zero for s in STATE_VALUES for a in ACTION_VALUES}
    rsum: Dict[Tuple, Any] = dict(pSA)
    nsum: Dict[Tuple, Any] = {(s, a, sn): zero for s in STATE_VALUES for a in ACTION_VALUES
                              for sn in STATE_VALUES}
    for (s, a, r, sn), m in joint.items():
        pS[s] = pS[s] + m
        pSA[(s, a)] = pSA[(s, a)] + m
        rsum[(s, a)] = rsum[(s, a)] + m * r
        nsum[(s, a, sn)] = nsum[(s, a, sn)] + m
    rbar = {k: (rsum[k] / pSA[k] if _val(pSA[k]) else zero) for k in pSA}
    P = {(s, a, sn): (nsum[(s, a, sn)] / pSA[(s, a)] if _val(pSA[(s, a)]) else zero)
         for (s, a, sn) in nsum}
    return {"pS": pS, "pSA": pSA, "rbar": rbar, "P": P}


def values(k: Mapping[str, Any], pe: Table, gamma: Fraction) -> Tuple[Dict, Dict]:
    """``v = (I − γ M)^{-1} r_{π_e}`` and ``q = r̄ + γ P v`` (exact)."""
    S, A = STATE_VALUES, ACTION_VALUES
    M = [[sum((pe.get((a, s), F(0)) * k["P"][(s, a, sn)] for a in A), Dual(0)) for sn in S]
         for s in S]
    IgM = [[(1 if i == j else 0) - gamma * M[i][j] for j in range(len(S))]
           for i in range(len(S))]
    rpi = [sum((pe.get((a, s), F(0)) * k["rbar"][(s, a)] for a in A), Dual(0)) for s in S]
    vs = _solve(IgM, rpi)
    v = dict(zip(S, vs))
    q = {(s, a): k["rbar"][(s, a)] + gamma * sum((k["P"][(s, a, sn)] * v[sn] for sn in S),
                                                 Dual(0))
         for s in S for a in A}
    return v, q


def occupancy(k: Mapping[str, Any], pe: Table, nu0: Mapping[Fraction, Fraction],
              gamma: Fraction) -> Dict[Fraction, Any]:
    """The normalised discounted state occupancy ``d = (1 − γ)(I − γ M^T)^{-1} ν0``
    (Kallus and Uehara p. 5, written as its fixed point)."""
    S, A = STATE_VALUES, ACTION_VALUES
    M = [[sum((pe.get((a, s), F(0)) * k["P"][(s, a, sn)] for a in A), Dual(0)) for sn in S]
         for s in S]
    IgMT = [[(1 if i == j else 0) - gamma * M[j][i] for j in range(len(S))]
            for i in range(len(S))]
    ds = _solve(IgMT, [(1 - gamma) * nu0.get(s, F(0)) for s in S])
    return dict(zip(S, ds))


def psi_discounted(joint: Mapping[Cell, Any], pe: Table, nu0: Mapping[Fraction, Fraction],
                   gamma: Fraction):
    """``ρ = (1 − γ) Σ_s ν0(s) v(s)``, from the joint law's kernels."""
    k = kernels(joint)
    v, _q = values(k, pe, gamma)
    return (1 - gamma) * sum((nu0.get(s, F(0)) * v[s] for s in STATE_VALUES), Dual(0))


class OverlapViolated(Exception):
    """``ρ`` is not identified at this (law, member, γ)."""


def overlap(k, pe: Table, d: Mapping[Fraction, Any]) -> Tuple[Fraction, Fraction]:
    """``(max η, max w)`` over the support, or :class:`OverlapViolated`."""
    eta_max, w_max = F(0), F(0)
    for s in STATE_VALUES:
        ps = _val(k["pS"][s])
        if ps == 0:
            if _val(d[s]) != 0:
                raise OverlapViolated(
                    f"the occupancy visits state {s} (d = {_val(d[s])}) which the data never "
                    f"do (p_S = 0): w = d/p_S does not exist and ρ is not identified (Kallus "
                    f"and Uehara p. 16)")
            continue
        w_max = max(w_max, _val(d[s]) / ps)
        for a in ACTION_VALUES:
            want = pe.get((a, s), F(0))
            pb = _val(k["pSA"][(s, a)]) / ps
            if want and pb == 0:
                raise OverlapViolated(
                    f"π_b({a} | {s}) = 0 < π_e({a} | {s}) = {want}: η = π_e/π_b is "
                    f"unbounded and ρ is not identified")
            if want:
                eta_max = max(eta_max, want / pb)
    return eta_max, w_max


# ---------------------------------------------------------------------------
# the names the candidate's IR may use, bound to their DEFINITIONS
# ---------------------------------------------------------------------------
_DENSITY_PREFIX = "__density_of_"


def _remap(node: IRNode, fn: Callable[[IRNode], Optional[IRNode]]) -> IRNode:
    new = fn(node)
    if new is not None:
        return new
    kw: Dict[str, Any] = {}
    for f in dataclasses.fields(node):
        v = getattr(node, f.name)
        if isinstance(v, IRNode):
            kw[f.name] = _remap(v, fn)
        elif isinstance(v, tuple):
            kw[f.name] = tuple(_remap(x, fn) if isinstance(x, IRNode) else x for x in v)
        else:
            kw[f.name] = v
    return type(node)(**kw)


def _densities_as_atoms(node: IRNode) -> IRNode:
    def fn(n):
        if isinstance(n, Density):
            return Nuisance(_DENSITY_PREFIX + n.coord, (_remap(n.at, fn),))
        return None
    return _remap(node, fn)


def nuisances_of(spec: ProblemSpec, joint: Mapping[Cell, Fraction], member: Member,
                 gamma: Fraction, ref: Callable[[Fraction], Fraction]) -> Dict[str, Callable]:
    """Every name the derivation may print, bound to its definition at this law."""
    p = spec.estimand.params
    heads = spec.discounted_heads()
    pe, nu0 = member.pe_table(), member.nu0_table()
    k = kernels(joint)
    v, q = values(k, pe, gamma)
    d = occupancy(k, pe, nu0, gamma)
    pS = {s: _val(x) for s, x in k["pS"].items()}
    pSA = {sa: _val(x) for sa, x in k["pSA"].items()}
    v = {s: _val(x) for s, x in v.items()}
    q = {sa: _val(x) for sa, x in q.items()}
    d = {s: _val(x) for s, x in d.items()}

    def fn(f):
        def call(*args, law):
            return f(*(F(x) for x in args))
        return call

    return {
        p["policy"]: fn(lambda a, s: pe.get((a, s), F(0))),
        p["initial_law"]: fn(lambda s: nu0.get(s, F(0)) / ref(s)),
        heads["f_sa"]: fn(lambda s, a: pSA[(s, a)] / ref(s)),
        _DENSITY_PREFIX + p["state"]: fn(lambda s: pS[s] / ref(s)),
        heads["q"]: fn(lambda s, a: q[(s, a)]),
        heads["v"]: fn(lambda s: v[s]),
        heads["d_S"]: fn(lambda s: d[s] / ref(s)),
        heads["d_e"]: fn(lambda s, a: d[s] * pe.get((a, s), F(0)) / ref(s)),
        heads["w"]: fn(lambda s: d[s] / pS[s]),
        heads["eta"]: fn(lambda s, a: pe.get((a, s), F(0)) / (pSA[(s, a)] / pS[s])),
    }


# ---------------------------------------------------------------------------
# the model's tangent space: a full basis, from the DECLARED factors
# ---------------------------------------------------------------------------
_ROLE_INDEX = {"state": 0, "action": 1, "reward": 2, "next_state": 3}
_ROLE_VALUES = {"state": STATE_VALUES, "action": ACTION_VALUES, "reward": REWARD_VALUES,
                "next_state": STATE_VALUES}


def tangent_basis(spec: ProblemSpec, joint: Mapping[Cell, Fraction]
                  ) -> List[Tuple[str, Dict[Cell, Fraction]]]:
    """A basis of the declared model's tangent space at ``joint``: one block per
    UNRESTRICTED factor ``p(x | parents)`` (a known factor contributes nothing), each
    spanned by ``1{pa = k}(1{x = j} − P(x = j | pa = k))``."""
    p = spec.estimand.params
    role_of = {p[r]: r for r in _ROLE_INDEX}
    out: List[Tuple[str, Dict[Cell, Fraction]]] = []
    for factor in spec.model.factors:
        f = dict(factor)
        if f["status"] != "unrestricted":
            continue
        child = _ROLE_INDEX[role_of[f["of"]]]
        parents = [_ROLE_INDEX[role_of[c]] for c in f["given"]]
        cells: Dict[Tuple, Fraction] = {}
        joint_cells: Dict[Tuple, Fraction] = {}
        for c, m in joint.items():
            key = tuple(c[i] for i in parents)
            cells[key] = cells.get(key, F(0)) + m
            joint_cells[key + (c[child],)] = joint_cells.get(key + (c[child],), F(0)) + m
        values_x = _ROLE_VALUES[role_of[f["of"]]]
        for key, mk in sorted(cells.items()):
            if mk == 0:
                continue
            for j in values_x[:-1]:
                pj = joint_cells.get(key + (j,), F(0)) / mk
                g = {c: ((F(1) if c[child] == j else F(0)) - pj)
                     if tuple(c[i] for i in parents) == key else F(0) for c in joint}
                out.append((f"p({f['of']} | {', '.join(f['given']) or '∅'}) at "
                            f"{dict(zip(f['given'], key))}, {f['of']} = {j}", g))
    return out


def _inner(joint, f, g) -> Fraction:
    return sum((m * f[c] * g[c] for c, m in joint.items()), F(0))


def _orthogonalise(joint, basis) -> List[Tuple[Dict[Cell, Fraction], Fraction]]:
    """A maximal orthogonal family spanning ``basis`` (exact Gram-Schmidt), each with
    its squared norm."""
    ortho: List[Tuple[Dict[Cell, Fraction], Fraction]] = []
    for _label, g in basis:
        r = dict(g)
        for u, uu in ortho:
            k = _inner(joint, r, u) / uu
            if k:
                r = {c: r[c] - k * u[c] for c in joint}
        rr = _inner(joint, r, r)
        if rr != 0:
            ortho.append((r, rr))
    return ortho


def _project(joint, ortho, f) -> Dict[Cell, Fraction]:
    """Orthogonal projection of ``f`` onto the span of the orthogonal family."""
    out = {c: F(0) for c in joint}
    for u, uu in ortho:
        k = _inner(joint, f, u) / uu
        if k:
            out = {c: out[c] + k * u[c] for c in joint}
    return out


# ---------------------------------------------------------------------------
# the verifier
# ---------------------------------------------------------------------------
def _reference_measures(spec: ProblemSpec):
    if spec.estimand.params["state_measure"] == "counting":
        return [("counting", lambda s: F(1))]
    return [("counting", lambda s: F(1)), ("rescaled", lambda s: F(1) + abs(s))]


def _settings(spec: ProblemSpec, laws: Sequence[TransitionLaw],
              members: Optional[Callable[[TransitionLaw], List[Member]]]) -> List[Setting]:
    p = spec.estimand.params
    gammas = list(GAMMA_FAMILY) if p["gamma_symbolic"] else [p["gamma"]]
    fam = members or member_family
    out = []
    for law in laws:
        for mem in fam(law):
            for g in gammas:
                out.append(Setting(f"{law.label}/{mem.label}/γ={g}",
                                   tuple(sorted(law.joint().items())), mem, g))
    # a law whose state marginal is the occupancy (w ≡ 1), for the first member, each γ
    base = laws[0] if laws else None
    if base is not None and members is None:
        mem = fam(base)[0]
        for g in gammas:
            st = stationary_law(mem, g, base)
            out.append(Setting(f"{st.label}/{mem.label}/γ={g}",
                               tuple(sorted(st.joint().items())), mem, g))
    return out


def _discrete_law(spec: ProblemSpec, joint: Mapping[Cell, Fraction], label: str) -> DiscreteLaw:
    p = spec.estimand.params
    coords = tuple(spec.model.observation)
    roles = [p["state"], p["action"], p["reward"], p["next_state"]]
    idx = [roles.index(c) for c in coords]
    support = tuple(tuple(c[i] for i in idx) for c in joint)
    return DiscreteLaw(coords, support, tuple(joint.values()), label)


def verify_discounted_value(spec: ProblemSpec, candidate: IRNode, *,
                            derivative: Optional[IRNode] = None,
                            laws: Sequence[TransitionLaw] = (),
                            members: Optional[Callable[[TransitionLaw], List[Member]]] = None
                            ) -> Tuple[NumericalResult, Dict[str, Any]]:
    """Try to falsify ``candidate`` (and the compiled ``derivative``) for ``spec``.

    Returns the :class:`~autoeif.numeric.NumericalResult` and a membership record
    ``{"membership": IN_TANGENT | NOT_IN_TANGENT | NOT_CHECKED, "max_residual":
    str, "projection_valid": bool, "compiled_tangent": str, "basis_size": int}``.
    """
    p = spec.estimand.params
    stated = not laws
    laws = list(laws) if laws else transition_laws()
    settings = _settings(spec, laws, members)
    node = _densities_as_atoms(candidate)
    der = _densities_as_atoms(derivative) if derivative is not None else None
    measures = _reference_measures(spec)
    gname = p["gamma_name"] if p["gamma_symbolic"] else None
    res = NumericalResult(status="PASS", paths=("model_factor_tilts", "point_mass_extension"),
                          laws=tuple(law.label for law in laws),
                          step_sizes=("exact: forward-mode dual numbers",))
    member_rec: Dict[str, Any] = {"membership": "NOT_CHECKED", "max_residual": "0",
                                  "projection_valid": True, "basis_size": 0,
                                  "compiled_tangent": ""}
    tested, skipped = [], []
    worst = F(0)
    eta_max, w_max = F(0), F(0)
    n_dirs = 0
    try:
        compiled_tangent = spec.model.tangent
        member_rec["compiled_tangent"] = compiled_tangent.describe()
    except Exception as exc:  # noqa: BLE001 -- recorded, this layer's own basis still runs
        compiled_tangent = None
        member_rec["compiled_tangent"] = (f"unavailable ({type(exc).__name__}: "
                                          f"{str(exc)[:200]})")
    rng = random.Random(7)
    for st in settings:
        joint = dict(st.joint)
        pe, nu0, g = st.member.pe_table(), st.member.nu0_table(), st.gamma
        k = kernels(joint)
        d = occupancy(k, pe, nu0, g)
        try:
            e_max, wm = overlap(k, pe, d)
        except OverlapViolated as exc:
            skipped.append(f"[{st.label}] skipped: {exc}")
            continue
        eta_max, w_max = max(eta_max, e_max), max(w_max, wm)
        law = _discrete_law(spec, joint, st.label)
        coords = law.coords
        basis = tangent_basis(spec, joint)
        ortho = _orthogonalise(joint, basis)
        member_rec["basis_size"] = len(basis)
        ders = []
        for _label, gdir in basis:
            duals = {c: Dual(m, m * gdir[c]) for c, m in joint.items()}
            ders.append(Dual.lift(psi_discounted(duals, pe, nu0, g)).b)
        n_dirs += len(basis)
        point_mass = {}
        if der is not None:
            for c in joint:
                duals = {x: Dual(m, (1 if x == c else 0) - m) for x, m in joint.items()}
                point_mass[c] = Dual.lift(psi_discounted(duals, pe, nu0, g)).b
            n_dirs += len(point_mass)
        for mname, ref in measures:
            where = f"[{st.label} / {mname} reference measure]"
            impls = nuisances_of(spec, joint, st.member, g, ref)
            params = {gname: g} if gname else {}
            pts = dict(zip(joint, law.support))
            try:
                phi = {c: eval_ir(node, dict(zip(coords, pts[c])), law, params=params,
                                  nuisances=impls) for c in joint}
                hrep = ({c: eval_ir(der, dict(zip(coords, pts[c])), law, params=params,
                                    nuisances=impls) for c in joint}
                        if der is not None else None)
            except (ZeroMassCell, ZeroDivisionError) as exc:
                # The candidate is undefined at a law where the influence function is
                # defined (every cell positive, overlap holding): that refutes it. Any
                # earlier failure is kept.
                res.failures.append(f"{where} the candidate is undefined at this law "
                                    f"({type(exc).__name__}: {exc})")
                continue
            except (KeyError, TypeError) as exc:
                res.status = "FAIL" if res.failures else "ERROR"
                res.reason = (f"{where} evaluating the candidate: {type(exc).__name__}: {exc} "
                              f"(an atom this layer has no definition for)")
                return res, member_rec
            mean = _inner(joint, phi, {c: F(1) for c in joint})
            if mean != 0:
                res.failures.append(f"{where} E_P[φ] = {mean} ≠ 0")
            for (label, gdir), dv in zip(basis, ders):
                if _inner(joint, phi, gdir) != dv:
                    res.failures.append(f"{where} tangent direction {label}: dρ/dt = {dv} ≠ "
                                        f"E[φ g] = {_inner(joint, phi, gdir)}")
            proj = _project(joint, ortho, phi)
            resid = {c: phi[c] - proj[c] for c in joint}
            r2 = _inner(joint, resid, resid)
            worst = max(worst, r2)
            if r2 != 0:
                res.failures.append(f"{where} φ is NOT in the model's tangent space "
                                    f"(‖φ − Πφ‖² = {r2})")
            f_gen = {c: F(rng.randint(-5, 5)) for c in joint}
            pr = _project(joint, ortho, f_gen)
            rgen = {c: f_gen[c] - pr[c] for c in joint}
            if any(_inner(joint, rgen, gdir) != 0 for _l, gdir in basis):
                member_rec["projection_valid"] = False
                res.failures.append(f"{where} the projection is not orthogonal (a defect of this verifier, not of the candidate)")
            if hrep is not None:
                bad = [c for c in joint if hrep[c] != phi[c]]
                if bad:
                    res.failures.append(
                        f"{where} the compiled derivative differs from the candidate at "
                        f"{len(bad)} support point(s), e.g. {bad[0]}: {hrep[bad[0]]} ≠ "
                        f"{phi[bad[0]]}")
                for c in joint:
                    dv = point_mass[c]
                    if dv != hrep[c]:
                        res.failures.append(
                            f"{where} point mass at {c}: d/dt ρ = {dv} ≠ compiled "
                            f"derivative {hrep[c]}")
            if compiled_tangent is not None:
                try:
                    from .projection import project as _cproject

                    vec = [phi[c] for c in joint]
                    cp = _cproject(compiled_tangent, law, vec)
                    if any(a != b for a, b in zip(cp, (proj[c] for c in joint))):
                        res.failures.append(
                            f"{where} the COMPILED tangent space's projection of φ differs "
                            f"from the declared factors' (a model-compiler discrepancy)")
                except NotImplementedError as exc:
                    member_rec["compiled_tangent"] += f"; no finite-law projection: {exc}"
                    compiled_tangent = None
        tested.append(st.label)
    res.n_directions = n_dirs
    res.exact_arithmetic = True
    member_rec["max_residual"] = str(worst)
    battery = (f"(M_3 laws on 3 states × 2 actions × 3 stochastic rewards × 3 next states, "
               f"seed {LAW_SEED}, plus p_S = the occupancy)" if stated
               else "(supplied by the caller)")
    res.warnings.append(
        f"tested {len(tested)} (law, member, γ) settings exactly {battery}; members "
        f"{'stated family' if members is None else 'supplied by the caller'}; γ "
        f"{'family ' + str([str(x) for x in GAMMA_FAMILY]) if p['gamma_symbolic'] else p['gamma']}; "
        f"state reference measures {[m for m, _r in measures]}; tangent basis of "
        f"{member_rec['basis_size']} directions from the declared factors")
    res.warnings.append(f"largest overlap ratios reached: η = π_e/π_b up to {eta_max}, "
                        f"w = d/p_S up to {w_max}")
    res.warnings.append("the point-mass check is on the marginal-kernel extension of ρ: the "
                        "point mass leaves M_3 (it breaks s' ⟂ r | s, a), so it checks the "
                        "compiled derivative, not efficiency; efficiency is checked by the tangent-basis representation and membership checks")
    res.warnings.extend(skipped)
    if not tested:
        res.status = "ERROR"
        res.reason = "no (law, member, γ) setting satisfied overlap, so nothing was tested"
        return res, member_rec
    member_rec["membership"] = "IN_TANGENT" if worst == 0 else "NOT_IN_TANGENT"
    if res.failures:
        res.status = "FAIL"
        res.reason = (f"{len(res.failures)} identity check"
                      f"{'s contradict' if len(res.failures) != 1 else ' contradicts'} the candidate")
    return res, member_rec
