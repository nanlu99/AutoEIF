"""Shared machinery for family F (RL / off-policy evaluation).

Two halves, both kept free of ``autoeif``:

1. **An exact tabular oracle.** Tiny MDPs (|S| = |A| = 2) with rational
   transition, policy and reward probabilities, so ``q``, ``v``, ``η``, ``λ``,
   ``μ`` and ``ρ^{π^e}`` are computed by direct summation / exact linear
   recursion over a :class:`FiniteLaw`. Everything is derived **from the law**,
   never from the parameters that generated it, so the same code is correct
   along the perturbed laws the von Mises checks walk down.

2. **An evaluator for AutoEIF's raw MDP output.** The finite-horizon MDP
   surface emits un-refolded density algebra — ``f_S0_A0(S0_star, A0_star)``,
   ``Expectation(g, Eq(S0, S0_star))``, ``Integral(g·f, (A0prime, -oo, oo), …)``
   — which :mod:`._atoms` cannot read (it refuses conditional ``Expectation``
   atoms, by design). This module supplies the missing reading, and supplies it
   **literally**: a density printed ``f_S0_S1`` is the joint pmf of ``(S0, S1)``
   evaluated positionally at whatever arguments it was called on, even when
   those arguments are the wrong variables. That is deliberate: an evaluator that
   "helpfully" matched arguments to names would hide a scrambled argument list
   if one occurred.

Measure convention: the support is finite and the dominating measure is
counting measure, so "density" means "pmf" and AutoEIF's ``Integral(·, (v,
-oo, oo))`` is a sum over that coordinate's value set. The densities appear
explicitly in AutoEIF's integrands, so this is the only consistent reading.
"""
from __future__ import annotations

import itertools
import random
from fractions import Fraction
from typing import Callable, Dict, List, Mapping, Sequence, Tuple

import sympy as sp

from ..harness.dgp import FiniteLaw, Obs

__all__ = [
    "transition_law", "transition_tangent_basis",
    "PI_E", "coords_for_horizon", "joint_order_for_horizon",
    "markov_trajectory_laws", "history_trajectory_laws", "bandit_laws", "transition_laws",
    "Traj", "Transition", "RawAtomEvaluator", "UnreadableAtom",
    "markov_tangent_scores", "markov_blocks", "markov_tangent_basis",
    "transition_tangent_scores", "full_tangent_basis",
    "is_history_dependent",
]

F = Fraction


# --------------------------------------------------------------- policy π^e
#: The evaluation policy, fixed and known. AutoEIF's ``pi_e`` is a single free
#: ``Function`` applied as ``pi_e(a_t, s_t)`` at *every* stage, so π^e here is
#: stationary and Markov — a legitimate special case of the paper's π^e_t.
#: Argument order is (action, state), matching AutoEIF's printed form.
_PI_E_ONE = {0: F(1, 3), 1: F(2, 3)}


def PI_E(a, s) -> Fraction:
    """π^e(a | s). Defined on every value pair the printed output can reach.

    An evaluator that matched arguments to names would hide a scrambled
    argument pair such as ``pi_e(S1_star, S0_star)`` if one occurred. Such a
    pair still names numbers in {0, 1}, so this function answers it rather than
    raising — the point is to compute what the printed expression actually says.
    """
    p1 = _PI_E_ONE.get(F(s), F(1, 2))
    return p1 if F(a) == 1 else 1 - p1


# ------------------------------------------------------------ coordinates


def coords_for_horizon(H: int) -> Tuple[str, ...]:
    """``(S0, A0, S1, A1, …, S_{H-1}, A_{H-1}, R)`` — the observed trajectory."""
    out: List[str] = []
    for t in range(H):
        out += [f"S{t}", f"A{t}"]
    return tuple(out + ["R"])


def joint_order_for_horizon(H: int) -> Tuple[str, ...]:
    """Argument order of AutoEIF's full joint density ``f(…)``.

    Read off the emitted expressions, not guessed: H=1 prints ``f(S0, A0, R)``,
    H=2 prints ``f(S0, A0, S1, A1, R)``, H=3 prints
    ``f(S0, A0, S1, A1, S2, A2, R)``.
    """
    return coords_for_horizon(H)


# --------------------------------------------------------- law construction


def _dirichlet_like(rng: random.Random, k: int, denom: int = 2) -> List[Fraction]:
    """A strictly positive rational probability vector summing to exactly 1.

    Small integer weights over their own sum, deliberately, and ``denom = 2`` by
    default so every parameter is one of ``1/3, 1/2, 2/3``. That coarseness is
    forced by the harness, not by the statistics.

    The runner's layer 4 evaluates ``sp.nsimplify(auto_expr.subs(...))``, and
    ``nsimplify`` is **not faithful on exact rationals**: with ``rational=False``
    it runs a PSLQ search and can return a float-equal algebraic surd instead of
    the number it was handed. ``nsimplify(Rational(123456789, 987654321))``
    returns ``1/8``. The result is a ``TypeError`` downstream and a whole row
    marked ``numerical_status: ERROR`` even when every comparison it completed
    gave difference 0.

    The risk rises with the denominator — measured over 200 random rationals per
    scale: 0/200 wrong at 10^3, 1/200 at 10^5 and 10^7, 6/200 at 10^9 and 10^11
    — but it is **not** a size threshold: the one value that tripped this family
    after the coarsening was ``1349/6936``. So the parameters are kept coarse to
    make the event rare, and the one remaining collision was handled by screening
    the seed (see ``F04_infinite_discounted``) rather than by pretending the
    problem is bounded away. Drawing from ``[1, denom]`` also keeps every cell
    strictly positive, so no propensity, density ratio or conditional nuisance is
    ever undefined by accident.
    """
    w = [rng.randint(1, denom) for _ in range(k)]
    tot = sum(w)
    return [F(x, tot) for x in w]


#: Behaviour-policy action probabilities are drawn from this short menu rather
#: than from ``_dirichlet_like``. The reason is numerical, not statistical: the
#: cumulative ratio ``λ_t = Π_k η_k`` multiplies one ``π^e/π^b`` per stage, and
#: with unconstrained draws it reaches ~20, which makes ``ρ^{π^e}`` sharply
#: curved along the point-mass path. The first-order von Mises check then needs
#: a smaller step than the harness's coarsest (1/10) to show its linear trend,
#: and a perfectly correct reference formula looks like it is failing. Keeping
#: overlap moderate (η within [1/2, 2]) keeps the curvature small
#: enough for the check to be meaningful at every step it takes. It does *not*
#: make λ_t and μ_t coincide — that is what the per-stage redraw below prevents,
#: and the run log records the gap it actually produces.
_POLICY_MENU = (F(1, 3), F(1, 2), F(2, 3))


def _behaviour_policy(rng: random.Random, n_actions: int) -> List[Fraction]:
    if n_actions != 2:
        return _dirichlet_like(rng, n_actions)
    p = rng.choice(_POLICY_MENU)
    return [1 - p, p]


def markov_trajectory_laws(
    H: int, n_laws: int = 3, seed: int = 20260918,
    n_states: int = 2, n_actions: int = 2, rewards: Sequence[int] = (0, 1),
) -> List[FiniteLaw]:
    """Finite-horizon **Markov** tabular laws on the terminal-reward trajectory.

    Factorised as
    ``P(s_0) Π_t π^b(a_t | s_t) Π_t P(s_{t+1} | s_t, a_t) · P(R | s_{H-1}, a_{H-1})``
    — i.e. the behaviour policy and the transitions are Markov and the only
    reward is the terminal one. Both of AutoEIF's finite-horizon comparisons
    need laws in the Markov model M_2: it is the model AutoEIF's own refold
    *declares* ("Markov property: future reward depends on history only through
    (S_t, A_t)"), and it is the model of the paper's central Theorem 3.

    The behaviour policy is redrawn per stage so that ``E[η_0 | s_1] ≠ η_0`` in
    general — otherwise λ_1 and μ_1 would coincide by accident and the
    benchmark could not tell Theorem 1 from Theorem 3.
    """
    rng = random.Random(seed)
    coords = coords_for_horizon(H)
    S = list(range(n_states))
    A = list(range(n_actions))
    Rv = [F(r) for r in rewards]
    out: List[FiniteLaw] = []
    for j in range(n_laws):
        p0 = _dirichlet_like(rng, n_states)
        pb = [{s: _behaviour_policy(rng, n_actions) for s in S} for _ in range(H)]
        trans = [{(s, a): _dirichlet_like(rng, n_states) for s in S for a in A}
                 for _ in range(H - 1)]
        prew = {(s, a): _dirichlet_like(rng, len(Rv)) for s in S for a in A}
        mapping: Dict[tuple, Fraction] = {}
        for traj in itertools.product(*([S, A] * H), range(len(Rv))):
            states = traj[0:2 * H:2]
            actions = traj[1:2 * H:2]
            ri = traj[-1]
            m = p0[states[0]]
            for t in range(H):
                m *= pb[t][states[t]][actions[t]]
                if t < H - 1:
                    m *= trans[t][(states[t], actions[t])][states[t + 1]]
            m *= prew[(states[H - 1], actions[H - 1])][ri]
            key = tuple(F(x) for x in traj[:-1]) + (Rv[ri],)
            mapping[key] = mapping.get(key, F(0)) + m
        out.append(FiniteLaw.from_mapping(coords, mapping, name=f"markovH{H}_{j}"))
    return out


def history_trajectory_laws(
    H: int, n_laws: int = 3, seed: int = 20261007,
    n_states: int = 2, n_actions: int = 2, rewards: Sequence[int] = (0, 1),
) -> List[FiniteLaw]:
    """Finite-horizon **history-dependent** tabular laws: inside JMLR's
    non-Markov model M_1 and outside the Markov model M_2.

    Factorised exactly as Kallus and Uehara's NMDP (p. 3) with the terminal reward
    only:
    ``P(s_0) Π_t π^b_t(a_t | H_{s_t}) Π_t P(s_{t+1} | H_{a_t}) · P(R | H_{a_{H-1}})``
    -- every factor after the first reads the WHOLE history, so for ``H ≥ 2`` the
    behaviour policy ``π^b_1``, the transition and the reward all depend on
    ``(s_0, a_0)`` (checked per law by :func:`is_history_dependent`; a draw that
    happened to be Markov would not be the control this family exists for).
    Parameters are drawn from the same coarse menus as
    :func:`markov_trajectory_laws` (overlap moderate, denominators small), with a
    different default seed.
    """
    rng = random.Random(seed)
    coords = coords_for_horizon(H)
    S = list(range(n_states))
    A = list(range(n_actions))
    Rv = [F(r) for r in rewards]
    out: List[FiniteLaw] = []
    j = 0
    while len(out) < n_laws:
        p0 = _dirichlet_like(rng, n_states)
        table: Dict[tuple, List[Fraction]] = {}

        def draw(key, k, policy=False):
            if key not in table:
                table[key] = _behaviour_policy(rng, k) if policy else _dirichlet_like(rng, k)
            return table[key]

        mapping: Dict[tuple, Fraction] = {}
        for path in itertools.product(*([S, A] * H), range(len(Rv))):
            m = p0[path[0]]
            for k in range(1, 2 * H):
                hist = tuple(path[:k])
                if k % 2 == 1:            # an action, given H_{s_t}
                    m *= draw(("pi_b", hist), n_actions, policy=True)[path[k]]
                else:                     # a state, given H_{a_{t-1}}
                    m *= draw(("trans", hist), n_states)[path[k]]
            m *= draw(("reward", tuple(path[:2 * H])), len(Rv))[path[-1]]
            key = tuple(F(x) for x in path[:-1]) + (Rv[path[-1]],)
            mapping[key] = mapping.get(key, F(0)) + m
        law = FiniteLaw.from_mapping(coords, mapping, name=f"historyH{H}_{j}")
        j += 1
        if H < 2 or all(is_history_dependent(law, H).values()):
            out.append(law)
    return out


def is_history_dependent(law: FiniteLaw, H: int) -> Dict[str, bool]:
    """Which factors of ``law`` genuinely read the past beyond the current state
    (and action): ``{"pi_b": …, "transition": …, "reward": …}`` -- each true when
    the full-history conditional differs from the Markov one somewhere on the
    support. The non-Markov two-stage control requires all three. At ``H = 2`` the only transition,
    ``s_1 | (s_0, a_0)``, reads the whole past in either model, so "history-dependent"
    means there that it genuinely depends on the action ``a_0`` (not on ``s_0``
    alone)."""
    t = Traj.__new__(Traj)
    t.law, t.coords = law, law.coords
    t.idx = {c: i for i, c in enumerate(law.coords)}
    t.sup = _sup(law)
    hs = [tuple(c for k in range(u) for c in (f"S{k}", f"A{k}")) + (f"S{u}",)
          for u in range(H)]
    ha = [hs[u] + (f"A{u}",) for u in range(H)]

    def differs(full, short, target):
        a, b = t._cond_table(list(full), target), t._cond_table(list(short), target)
        sub = [full.index(c) for c in short]
        return any(dist != b[tuple(g[i] for i in sub)] for g, dist in a.items())

    return {
        "pi_b": any(differs(hs[u], (f"S{u}",), f"A{u}") for u in range(1, H)),
        "transition": any(differs(ha[u], (f"S{u}", f"A{u}"), f"S{u + 1}")
                          for u in range(1, H - 1)) if H >= 3 else
        differs(ha[0], ("S0",), "S1") if H == 2 else False,
        "reward": differs(ha[H - 1], (f"S{H - 1}", f"A{H - 1}"), "R") if H >= 2 else False,
    }


def bandit_laws(n_laws: int = 4, seed: int = 20260918, n_states: int = 2,
                n_actions: int = 2, rewards: Sequence[int] = (0, 1, 2)
                ) -> List[FiniteLaw]:
    """H = 1 laws on ``(S0, A0, R)``.

    At H = 1 the model is locally nonparametric — *any* strictly positive joint
    on ``(s_0, a_0, r_0)`` is a legal contextual bandit, and the Markov
    restriction buys nothing (JMLR Thm. 4 needs some ``t`` with ``t-1 ≥ 0``).
    So these are unrestricted joints, not a factorised family.
    """
    rng = random.Random(seed)
    coords = coords_for_horizon(1)
    cells = list(itertools.product(range(n_states), range(n_actions),
                                   [F(r) for r in rewards]))
    out = []
    for j in range(n_laws):
        probs = _dirichlet_like(rng, len(cells))
        mapping = {tuple(F(x) for x in c): p for c, p in zip(cells, probs)}
        out.append(FiniteLaw.from_mapping(coords, mapping, name=f"bandit{j}"))
    return out


def transition_laws(n_laws: int = 3, seed: int = 20260918, n_states: int = 2,
                    n_actions: int = 2, rewards: Sequence[int] = (0, 1)
                    ) -> List[FiniteLaw]:
    """Infinite-horizon **transition-sampling** laws on ``(S, A, R, S_next)``.

    Model M_3 of Paper 2 (Definition 3, arXiv v6 p. 16): a law on one
    ``(s, a, r, s')`` quadruple with ``s' ⟂ r | s, a`` and time-invariant
    dynamics. The factorisation below imposes exactly that conditional
    independence, so a law drawn here is in M_3 — which matters, because a
    point-mass mixture is *not*, and the harness is told so.
    """
    rng = random.Random(seed)
    S = list(range(n_states))
    A = list(range(n_actions))
    Rv = [F(r) for r in rewards]
    out = []
    for j in range(n_laws):
        p0 = _dirichlet_like(rng, n_states)
        pb = {s: _behaviour_policy(rng, n_actions) for s in S}
        trans = {(s, a): _dirichlet_like(rng, n_states) for s in S for a in A}
        prew = {(s, a): _dirichlet_like(rng, len(Rv)) for s in S for a in A}
        mapping = {}
        for s, a, ri, sn in itertools.product(S, A, range(len(Rv)), S):
            mapping[(F(s), F(a), Rv[ri], F(sn))] = (
                p0[s] * pb[s][a] * prew[(s, a)][ri] * trans[(s, a)][sn]
            )
        out.append(FiniteLaw.from_mapping(("S", "A", "R", "S_next"), mapping,
                                          name=f"trans{j}"))
    return out


# ------------------------------------------------------- trajectory oracle


def _sup(law: FiniteLaw) -> List[Tuple[tuple, Fraction]]:
    return [(a, m) for a, m in zip(law.atoms, law.masses) if m > 0]


class Traj:
    """Exact nuisances of a finite-horizon trajectory law, by direct summation.

    Everything is computed with the paper's **full-history** definitions —
    ``q_t(H_{a_t})``, ``v_t(H_{s_t})``, ``η_t = π^e_t/π^b_t(a_t | H_{s_t})``,
    ``λ_t = Π_{k≤t} η_k`` (the product index corrected per Remark 8, JMLR p. 12:
    "= Π_{k=0}^{t} η_k(H_{a_k}) = λ_t(H_{a_t})"; the definition on p. 4 and the
    notation table, Table 4 on p. 36, both print ``η_t`` for ``η_k``) and
    ``μ_t = E[λ_t | s_t, a_t]``. At a Markov law the full-history objects equal
    their Markov counterparts, so one implementation serves both Theorem 1 and
    Theorem 3; away from Markov laws only the Theorem 1 objects remain
    meaningful, and only those are used there.

    Terminal reward only: ``r_0 = … = r_{T-1} ≡ 0`` and ``r_T = R``, which is
    the submodel AutoEIF's finite-horizon surface can state. See
    ``references/F_rl.py`` for why that restriction is legitimate and what it
    costs.
    """

    def __init__(self, law: FiniteLaw, H: int) -> None:
        self.law = law
        self.H = H
        self.coords = law.coords
        self.idx = {c: i for i, c in enumerate(law.coords)}
        self.sup = _sup(law)
        self._cache: Dict[tuple, Fraction] = {}
        self._build()

    # -- conditional machinery ------------------------------------------
    def _key(self, atom: tuple, names: Sequence[str]) -> tuple:
        return tuple(atom[self.idx[n]] for n in names)

    def _cond_table(self, given: Sequence[str], target: str
                    ) -> Dict[tuple, Dict[Fraction, Fraction]]:
        """``P(target | given)`` as a nested dict, exact."""
        num: Dict[tuple, Dict[Fraction, Fraction]] = {}
        den: Dict[tuple, Fraction] = {}
        for atom, m in self.sup:
            g = self._key(atom, given)
            v = atom[self.idx[target]]
            num.setdefault(g, {})
            num[g][v] = num[g].get(v, F(0)) + m
            den[g] = den.get(g, F(0)) + m
        return {g: {v: p / den[g] for v, p in d.items()} for g, d in num.items()}

    def _cond_mean(self, given: Sequence[str], fn) -> Dict[tuple, Fraction]:
        num: Dict[tuple, Fraction] = {}
        den: Dict[tuple, Fraction] = {}
        for atom, m in self.sup:
            g = self._key(atom, given)
            o = dict(zip(self.coords, atom))
            num[g] = num.get(g, F(0)) + m * F(fn(o))
            den[g] = den.get(g, F(0)) + m
        return {g: num[g] / den[g] for g in num}

    # -- the nuisances ---------------------------------------------------
    def _build(self) -> None:
        H = self.H
        hs = [tuple(c for t in range(k) for c in (f"S{t}", f"A{t}")) + (f"S{k}",)
              for k in range(H)]                       # H_{s_k}
        ha = [hs[k] + (f"A{k}",) for k in range(H)]    # H_{a_k}
        self._hs, self._ha = hs, ha

        # π^b_t(a_t | H_{s_t}) and η_t.
        self.pb = [self._cond_table(hs[t], f"A{t}") for t in range(H)]

        # q_{H-1}(H_{a_{H-1}}) = E[R | H_{a_{H-1}}]  (terminal reward only).
        self.q: List[Dict[tuple, Fraction]] = [dict() for _ in range(H)]
        self.v: List[Dict[tuple, Fraction]] = [dict() for _ in range(H)]
        self.q[H - 1] = self._cond_mean(ha[H - 1], lambda o: o["R"])
        for t in range(H - 1, -1, -1):
            # v_t(H_{s_t}) = Σ_a π^e(a | s_t) q_t(H_{s_t}, a)
            vt: Dict[tuple, Fraction] = {}
            for key, val in self.q[t].items():
                hkey, a = key[:-1], key[-1]
                s_t = key[self._ha[t].index(f"S{t}")]
                vt[hkey] = vt.get(hkey, F(0)) + PI_E(a, s_t) * val
            self.v[t] = vt
            if t > 0:
                # q_{t-1}(H_{a_{t-1}}) = E[ v_t(H_{a_{t-1}}, S_t) | H_{a_{t-1}} ]
                self.q[t - 1] = self._cond_mean(
                    ha[t - 1],
                    lambda o, t=t: self.v[t][tuple(o[c] for c in self._hs[t])],
                )

        # ρ^{π^e} = E[ v_0(s_0) ].
        self.rho = self.law.expect(lambda o: self.v[0][(o["S0"],)])

        # μ_t = E[λ_t | s_t, a_t]  (JMLR Table 4, p. 36: "Marginal density ratio E[λ_t | s_t, a_t]").
        self.mu = [self._cond_mean([f"S{t}", f"A{t}"],
                                   lambda o, t=t: self.lam(o, t))
                   for t in range(H)]

    # -- per-observation accessors ---------------------------------------
    def eta(self, o: Obs, t: int) -> Fraction:
        key = tuple(o[c] for c in self._hs[t])
        return PI_E(o[f"A{t}"], o[f"S{t}"]) / self.pb[t][key][o[f"A{t}"]]

    def lam(self, o: Obs, t: int) -> Fraction:
        p = F(1)
        for k in range(t + 1):
            p *= self.eta(o, k)
        return p

    def mu_t(self, o: Obs, t: int) -> Fraction:
        return self.mu[t][(o[f"S{t}"], o[f"A{t}"])]

    def q_t(self, o: Obs, t: int) -> Fraction:
        return self.q[t][tuple(o[c] for c in self._ha[t])]

    def v_t(self, o: Obs, t: int) -> Fraction:
        return self.v[t][tuple(o[c] for c in self._hs[t])]


_TRAJ_CACHE: Dict[Tuple[FiniteLaw, int], Traj] = {}


def traj(law: FiniteLaw, H: int) -> Traj:
    key = (law, H)
    if key not in _TRAJ_CACHE:
        if len(_TRAJ_CACHE) > 4000:
            _TRAJ_CACHE.clear()
        _TRAJ_CACHE[key] = Traj(law, H)
    return _TRAJ_CACHE[key]


# ------------------------------------------------------- transition oracle


class Transition:
    """Exact nuisances of an infinite-horizon discounted transition law.

    ``q`` and ``v`` solve the Bellman equations by exact rational linear
    algebra; ``w(s) = p^{(∞)}_{π^e,γ}(s) / p^{(0)}_{π^b}(s)`` uses the
    γ-discounted average visitation frequency
    ``d = (1-γ) p^{(0)}_{π^e} + γ P_{π^e}^{⊤} d``, which is Paper 2's
    normalised limit written as its fixed point. ``p^{(0)}_{π^e}`` is an input,
    not a functional of the data: Paper 2 assumes it known (arXiv v6 p. 5).
    """

    def __init__(self, law: FiniteLaw, gamma: Fraction,
                 p0_e: Mapping[Fraction, Fraction]) -> None:
        self.law, self.gamma, self.p0_e = law, gamma, dict(p0_e)
        self.states = law.values("S")
        self.actions = law.values("A")
        sup = _sup(law)

        pmass: Dict[tuple, Fraction] = {}
        for atom, m in sup:
            pmass[atom] = pmass.get(atom, F(0)) + m
        self.p_s = {s: sum((m for a, m in sup if a[0] == s), F(0))
                    for s in self.states}
        self.pb = {(s, a): sum((m for at, m in sup if at[0] == s and at[1] == a),
                               F(0)) / self.p_s[s]
                   for s in self.states for a in self.actions}
        self.rbar = {}
        self.pnext = {}
        for s in self.states:
            for a in self.actions:
                cell = [(at, m) for at, m in sup if at[0] == s and at[1] == a]
                tot = sum((m for _, m in cell), F(0))
                self.rbar[(s, a)] = sum((m * at[2] for at, m in cell), F(0)) / tot
                self.pnext[(s, a)] = {
                    sn: sum((m for at, m in cell if at[3] == sn), F(0)) / tot
                    for sn in self.states
                }

        # v = r_πe + γ P_πe v, solved exactly.
        n = len(self.states)
        M = sp.zeros(n, n)
        b = sp.zeros(n, 1)
        for i, s in enumerate(self.states):
            b[i] = sp.Rational(sum((PI_E(a, s) * self.rbar[(s, a)]
                                    for a in self.actions), F(0)))
            for jj, sn in enumerate(self.states):
                acc = sum((PI_E(a, s) * self.pnext[(s, a)][sn]
                           for a in self.actions), F(0))
                M[i, jj] = (1 if i == jj else 0) - sp.Rational(gamma) * sp.Rational(acc)
        vsol = M.solve(b)
        self.v = {s: F(sp.Rational(vsol[i])) for i, s in enumerate(self.states)}
        self.q = {
            (s, a): self.rbar[(s, a)] + gamma * sum(
                (self.pnext[(s, a)][sn] * self.v[sn] for sn in self.states), F(0))
            for s in self.states for a in self.actions
        }

        # d = (1-γ) p0_e + γ P_πe^T d  — the γ-discounted visitation frequency.
        D = sp.zeros(n, n)
        c = sp.zeros(n, 1)
        for jj, sn in enumerate(self.states):
            c[jj] = sp.Rational((1 - gamma) * self.p0_e.get(sn, F(0)))
            for i, s in enumerate(self.states):
                acc = sum((PI_E(a, s) * self.pnext[(s, a)][sn]
                           for a in self.actions), F(0))
                D[jj, i] = (1 if i == jj else 0) - sp.Rational(gamma) * sp.Rational(acc)
        dsol = D.solve(c)
        self.d = {s: F(sp.Rational(dsol[i])) for i, s in enumerate(self.states)}
        self.w = {s: self.d[s] / self.p_s[s] for s in self.states}
        self.psi = (1 - gamma) * sum(
            (self.p0_e.get(s, F(0)) * self.v[s] for s in self.states), F(0))

    def eta(self, o: Obs) -> Fraction:
        return PI_E(o["A"], o["S"]) / self.pb[(o["S"], o["A"])]


_TRANS_CACHE: Dict[tuple, Transition] = {}


def transition(law: FiniteLaw, gamma: Fraction, p0_e) -> Transition:
    key = (law, gamma, tuple(sorted(p0_e.items())))
    if key not in _TRANS_CACHE:
        if len(_TRANS_CACHE) > 4000:
            _TRANS_CACHE.clear()
        _TRANS_CACHE[key] = Transition(law, gamma, p0_e)
    return _TRANS_CACHE[key]


# ---------------------------------------------------------- tangent spaces


def _centred_cond(law: FiniteLaw, fn, given: Sequence[str]):
    """``g - E[g | given]`` — a direction in the ``given``-conditional block."""
    t = Traj.__new__(Traj)
    t.law, t.coords = law, law.coords
    t.idx = {c: i for i, c in enumerate(law.coords)}
    t.sup = _sup(law)
    table = t._cond_mean(list(given), fn)
    return lambda o: F(fn(o)) - table[tuple(o[c] for c in given)]


def markov_tangent_scores(law: FiniteLaw, H: int) -> List[Callable[[Obs], Fraction]]:
    """Directions spanning blocks of the **M_2** (Markov) tangent space.

    JMLR's proof of Theorem 1 gives the NMDP tangent space as
    ``⊕_t (A_t ⊕ B_t ⊕ C_t)`` with ``A_t = {g(s_t, H_{a_{t-1}}) : E[g|H_{a_{t-1}}]=0}``,
    ``B_t = {g(a_t, H_{s_t}) : E[g|H_{s_t}]=0}``,
    ``C_t = {g(r_t, H_{a_t}) : E[g|H_{a_t}]=0}``; the MDP restriction shrinks
    each summand to functions of ``(s_{t-1},a_{t-1},s_t)``, ``(s_t,a_t)``,
    ``(s_t,a_t,r_t)``. One bounded direction is taken from each surviving block.

    A tilt ``dP_t/dP = 1 + t·s`` along any of these rescales exactly one
    conditional factor of the Markov factorisation and leaves the others alone,
    so the whole path stays inside M_2 — which a point-mass mixture does not.
    With only a terminal reward the ``C_t`` blocks for ``t < H-1`` are trivial
    and are correctly absent.
    """
    out: List[Callable[[Obs], Fraction]] = []
    # A_0: g(s_0), centred.
    m0 = law.expect(lambda o: F(o["S0"]))
    out.append(lambda o: F(o["S0"]) - m0)
    for t in range(H):
        # B_t: g(s_t, a_t) with E[· | s_t] = 0.
        out.append(_centred_cond(
            law, lambda o, t=t: F(o[f"A{t}"]) * (1 + F(o[f"S{t}"])), [f"S{t}"]))
        if t + 1 < H:
            # A_{t+1}: g(s_t, a_t, s_{t+1}) with E[· | s_t, a_t] = 0.
            out.append(_centred_cond(
                law, lambda o, t=t: F(o[f"S{t+1}"]) * (1 + F(o[f"A{t}"])),
                [f"S{t}", f"A{t}"]))
    # C_{H-1}: g(s_{H-1}, a_{H-1}, r) with E[· | s_{H-1}, a_{H-1}] = 0.
    out.append(_centred_cond(
        law, lambda o: F(o["R"]) * (1 + F(o[f"A{H-1}"])),
        [f"S{H-1}", f"A{H-1}"]))
    return out


def full_tangent_basis(law: FiniteLaw) -> List[Callable[[Obs], Fraction]]:
    """A BASIS of ``L²₀(P)`` for a finite law (G2): the centred indicator of every
    support point but the last, ``1{O = o} − P(o)``.

    The span of these ``|supp| − 1`` directions is every mean-zero function on the
    support, which is the tangent space of a model in which every factor of the
    trajectory is free (JMLR's M_1, the chain blocks ``⊕_t (A_t ⊕ B_t ⊕ C_t)`` of
    p. 40 summing to all of ``L²₀``). Each tilt ``1 + t·s`` with ``|t| ≤ 1/10`` is a
    strictly positive law on the same support.
    """
    pts = [o for o, _m in law.positive_support()]
    out: List[Callable[[Obs], Fraction]] = []
    for o in pts[:-1]:
        key = tuple(o[c] for c in law.coords)
        p = law.expect(lambda x, key=key: F(1) if tuple(x[c] for c in law.coords) == key
                       else F(0))
        out.append(lambda x, key=key, p=p: (F(1) if tuple(x[c] for c in law.coords) == key
                                            else F(0)) - p)
    return out


def markov_blocks(H: int) -> List[Tuple[str, Tuple[str, ...]]]:
    """The factors of the **M_2** factorisation with the terminal reward, as
    ``(child, Markov parents)``: ``s_0``; ``a_t | s_t``; ``s_{t+1} | s_t, a_t``;
    ``R | s_{H-1}, a_{H-1}`` (JMLR p. 3; the tangent blocks of the proof of Theorem 3,
    p. 44, with the trivial intermediate-reward blocks absent)."""
    out: List[Tuple[str, Tuple[str, ...]]] = [("S0", ())]
    for t in range(H):
        if t >= 1:
            out.append((f"S{t}", (f"S{t - 1}", f"A{t - 1}")))
        out.append((f"A{t}", (f"S{t}",)))
    out.append(("R", (f"S{H - 1}", f"A{H - 1}")))
    return out


def markov_tangent_basis(law: FiniteLaw, H: int) -> List[Callable[[Obs], Fraction]]:
    """A BASIS of the **M_2** tangent space ``T_M2 = ⊕ B(v | pa(v))`` at a Markov law
    (the stage-generic registration; G2), where :func:`markov_tangent_scores` takes one direction per block.

    For every factor ``v | pa`` of :func:`markov_blocks`, every parent value ``π`` on
    the support and every value ``x`` of ``v`` there but the last:
    ``1{pa = π, v = x} − P(v = x | pa = π) · 1{pa = π}``. These span each block
    ``{g(v, pa) : E[g | pa] = 0}``, so together they span ``T_M2``. At a Markov law each
    tilt ``1 + t·s`` (``|s| ≤ 1``, ``|t| ≤ 1/10``) rescales the one conditional
    ``P(v | pa)`` -- which there is also ``P(v | whole past)`` -- and leaves every other
    factor alone, so the path stays inside M_2 (a point-mass mixture does not).
    """
    t = Traj.__new__(Traj)
    t.law, t.coords = law, law.coords
    t.idx = {c: i for i, c in enumerate(law.coords)}
    t.sup = _sup(law)
    out: List[Callable[[Obs], Fraction]] = []
    for child, pa in markov_blocks(H):
        table = t._cond_table(list(pa), child)
        for pkey in sorted(table):
            dist = table[pkey]
            for x in sorted(dist)[:-1]:
                px = dist[x]

                def score(o, pa=pa, pkey=pkey, child=child, x=x, px=px):
                    if tuple(o[c] for c in pa) != pkey:
                        return F(0)
                    return (F(1) if o[child] == x else F(0)) - px
                out.append(score)
    return out


def transition_tangent_scores(law: FiniteLaw) -> List[Callable[[Obs], Fraction]]:
    """Directions in the **M_3** tangent space of one ``(s, a, r, s')`` draw.

    Blocks: ``g(s)`` centred; ``g(s,a)`` with ``E[·|s]=0``; ``g(s,a,r)`` and
    ``g(s,a,s')`` each with ``E[·|s,a]=0``. The last two are separate precisely
    because M_3 imposes ``s' ⟂ r | s, a``; tilting along either rescales one
    factor of that product and keeps the independence, whereas a point mass
    destroys it.
    """
    ms = law.expect(lambda o: F(o["S"]))
    return [
        lambda o: F(o["S"]) - ms,
        _centred_cond(law, lambda o: F(o["A"]) * (1 + F(o["S"])), ["S"]),
        _centred_cond(law, lambda o: F(o["R"]) * (1 + F(o["A"])), ["S", "A"]),
        _centred_cond(law, lambda o: F(o["S_next"]) * (2 + F(o["S"])), ["S", "A"]),
    ]


def transition_law(name: str, pS: Mapping, pb: Mapping, prew: Mapping, ptr: Mapping,
                   rewards: Sequence[int]) -> FiniteLaw:
    """One M_3 law on (S, A, R, S_next) from its four factors (exact): ``pS[s]``,
    ``pb[(s, a)]``, ``prew[(s, a)][k]`` over ``rewards`` and ``ptr[(s, a)][s']``."""
    Rv = [F(r) for r in rewards]
    mapping = {}
    for (s, a), pba in pb.items():
        for ri, r in enumerate(Rv):
            for sn, pn in ptr[(s, a)].items():
                m = F(pS[s]) * F(pba) * F(prew[(s, a)][ri]) * F(pn)
                if m:
                    mapping[(F(s), F(a), r, F(sn))] = m
    return FiniteLaw.from_mapping(("S", "A", "R", "S_next"), mapping, name=name)


def transition_tangent_basis(law: FiniteLaw) -> List[Callable[[Obs], Fraction]]:
    """A FULL BASIS of the M_3 tangent space at ``law`` (it replaces the four
    directions of :func:`transition_tangent_scores` in F04's numeric plan).

    One block per factor of Definition 3's ``p(s) π_b(a | s) p(r | s, a) p(s' | s, a)``:
    ``1{s = s₀} − p(s₀)``; ``1{s = s₀}(1{a = a₀} − π_b(a₀ | s₀))``;
    ``1{(s, a) = (s₀, a₀)}(1{r = r₀} − p(r₀ | s₀, a₀))``; and
    ``1{(s, a) = (s₀, a₀)}(1{s' = s'₀} − p(s'₀ | s₀, a₀))`` -- every value but the last
    of each factor's variable, every parent cell of positive mass. A tilt ``1 + t·g``
    along any one of them rescales exactly one factor and keeps ``s' ⟂ r | s, a``, so
    the path stays in M_3 (a point mass does not). Written here, from the paper's
    model, independently of AutoEIF's model compiler.
    """
    sup = _sup(law)
    idx = {c: i for i, c in enumerate(law.coords)}

    def marg(cols):
        out: Dict[tuple, Fraction] = {}
        for atom, m in sup:
            k = tuple(atom[idx[c]] for c in cols)
            out[k] = out.get(k, F(0)) + m
        return out

    dirs: List[Callable[[Obs], Fraction]] = []
    for child, parents in (("S", ()), ("A", ("S",)), ("R", ("S", "A")), ("S_next", ("S", "A"))):
        pa = marg(parents)
        joint = marg(parents + (child,))
        values = law.values(child)
        for key, mk in sorted(pa.items()):
            if mk == 0:
                continue
            for v in values[:-1]:
                pv = joint.get(key + (v,), F(0)) / mk

                def g(o, key=key, v=v, pv=pv, parents=parents, child=child):
                    if tuple(o[c] for c in parents) != key:
                        return F(0)
                    return (F(1) if o[child] == v else F(0)) - pv
                dirs.append(g)
    return dirs


# ------------------------------------------------- AutoEIF's raw-output reader


#: ``{(law, coordinate-names): {value-tuple: mass}}`` — see ``RawAtomEvaluator._marginal``.
_PMF_CACHE: Dict[tuple, Dict[tuple, Fraction]] = {}

#: ``{(law, printed atom, the ``*_star`` values it reads): value}`` — see
#: ``RawAtomEvaluator.mapping``.
_ATOM_CACHE: Dict[tuple, Fraction] = {}


class UnreadableAtom(KeyError):
    """An atom this evaluator has no declared reading for. Reported, not guessed."""


class RawAtomEvaluator:
    """Evaluate AutoEIF's un-refolded MDP output under a finite law.

    Declared readings, all of them literal and positional:

    ``X_star``
        the observed value of coordinate ``X``.
    ``f(x_1, …, x_k)``
        the full joint pmf, arguments in the order AutoEIF prints them
        (``joint_order``).
    ``f_S0_A0(x, y)``
        the joint pmf of the coordinates **named in the symbol**, evaluated
        positionally at the arguments given. If AutoEIF calls it on the wrong
        variables, this returns the wrong number — on purpose.
    ``pi_e(a, s)``
        π^e(a | s), argument order (action, state) as printed.
    ``Expectation(g, Eq(X, x), …)``
        ``E_P[g | X = x, …]``, with every coordinate symbol inside ``g`` bound
        to the integration point.
    ``Integral(g, (v, -oo, oo), …)``
        a sum of ``g`` over the value set of each ``v`` (counting measure; the
        densities are already explicit in ``g``). A primed dummy ``A0prime``
        ranges over the values of ``A0``.

    Anything else raises :class:`UnreadableAtom`, and the runner reports it as
    an unmapped atom rather than treating the comparison as complete.
    """

    def __init__(self, law: FiniteLaw, obs: Obs, joint_order: Sequence[str]) -> None:
        self.law = law
        self.obs = dict(obs)
        self.joint_order = tuple(joint_order)
        self.idx = {c: i for i, c in enumerate(law.coords)}
        self.sup = _sup(law)
        self._vals = {c: law.values(c) for c in law.coords}

    # -- pmf lookups ------------------------------------------------------
    def _marginal(self, names: Tuple[str, ...]) -> Dict[tuple, Fraction]:
        """The full marginal table of ``names``, built once per (law, names).

        Cached because the runner re-evaluates every atom at every support
        point, and the H=3 raw expression contains three multi-fold Integral
        atoms whose integrands call several densities apiece. Recomputing each
        pmf by scanning the support turned that into an O(|support|^2) inner
        loop; the table makes it a dict lookup. Caching a marginal of a fixed
        law changes no value — it is the same sum, computed once.
        """
        key = (self.law, names)
        table = _PMF_CACHE.get(key)
        if table is None:
            table = {}
            cols = [self.idx[n] for n in names]
            for atom, m in self.sup:
                k = tuple(atom[c] for c in cols)
                table[k] = table.get(k, F(0)) + m
            if len(_PMF_CACHE) > 2000:
                _PMF_CACHE.clear()
            _PMF_CACHE[key] = table
        return table

    def _pmf(self, names: Sequence[str], values: Sequence[Fraction]) -> Fraction:
        return self._marginal(tuple(names)).get(tuple(values), F(0))

    def _base(self, name: str) -> str:
        return name[:-5] if name.endswith("prime") else name

    # -- recursive evaluation --------------------------------------------
    def ev(self, expr: sp.Basic, env: Mapping[str, Fraction]) -> Fraction:
        if expr.is_Number:
            return F(sp.Rational(expr))
        if isinstance(expr, sp.Symbol):
            n = expr.name
            if n in env:
                return F(env[n])
            if n.endswith("_star"):
                c = n[:-5]
                if c in self.obs:
                    return F(self.obs[c])
            raise UnreadableAtom(f"symbol {n!r} has no declared reading")
        if isinstance(expr, sp.Add):
            return sum((self.ev(a, env) for a in expr.args), F(0))
        if isinstance(expr, sp.Mul):
            out = F(1)
            for a in expr.args:
                out *= self.ev(a, env)
            return out
        if isinstance(expr, sp.Pow):
            base = self.ev(expr.base, env)
            e = expr.exp
            if not e.is_Integer:
                raise UnreadableAtom(f"non-integer power {expr}")
            return base ** int(e)
        if isinstance(expr, sp.Integral):
            return self._integral(expr, env)
        if isinstance(expr, sp.Function):
            return self._function(expr, env)
        raise UnreadableAtom(f"node {expr} ({type(expr).__name__}) is unreadable")

    def _integral(self, expr: sp.Integral, env) -> Fraction:
        names = [str(l[0]) for l in expr.limits]
        grids = [self._vals[self._base(n)] for n in names]
        total = F(0)
        for combo in itertools.product(*grids):
            e2 = dict(env)
            e2.update(dict(zip(names, combo)))
            total += self.ev(expr.function, e2)
        return total

    def _function(self, expr: sp.Function, env) -> Fraction:
        name = expr.func.__name__
        if name == "pi_e":
            a, s = (self.ev(x, env) for x in expr.args)
            return PI_E(a, s)
        if name == "f":
            if len(expr.args) != len(self.joint_order):
                raise UnreadableAtom(f"{expr}: joint density arity mismatch")
            return self._pmf(self.joint_order, [self.ev(x, env) for x in expr.args])
        if name.startswith("f_"):
            names = name[2:].split("_")
            # ``f_S0_A0`` -> coordinates S0, A0. Names are split on '_', which
            # is unambiguous because every coordinate is <letter><digit>.
            if len(names) != len(expr.args) or any(n not in self.idx for n in names):
                raise UnreadableAtom(f"{expr}: density name/arity not readable")
            return self._pmf(names, [self.ev(x, env) for x in expr.args])
        if name == "Expectation":
            return self._expectation(expr, env)
        raise UnreadableAtom(f"function {name!r} in {expr} has no declared reading")

    def _scope_value(self, name: str, env) -> Fraction:
        """The current value of coordinate ``name``: bound by an enclosing
        integral or expectation if it is, else the observation's."""
        if name in env:
            return F(env[name])
        if name in self.obs:
            return F(self.obs[name])
        raise UnreadableAtom(f"coordinate {name!r} has no value in scope")

    def _expectation(self, expr: sp.Function, env) -> Fraction:
        """``Expectation(g, cond, ...)`` with the same three readings of a
        conditioning term the E-family evaluator uses (``E00_common``): a bare
        coordinate conditions on its value in the enclosing scope, ``Eq(X, x)``
        on the stated value, and ``Held(M)`` holds ``M`` at its enclosing value
        as a parameter -- not conditioned on, not integrated. All three forms are
        read, so the refolded forms the engine emits for this family are never
        reported as unmapped atoms: such a report would be a limitation of this
        evaluator, never a finding about the mathematics."""
        g = expr.args[0]
        conds = []
        held: Dict[str, Fraction] = {}
        for c in expr.args[1:]:
            head = getattr(getattr(c, "func", None), "__name__", "")
            if head == "Held":
                alias = c.args[0]
                coord = c.args[1] if len(c.args) == 2 else alias
                if not (isinstance(coord, sp.Symbol) and str(coord) in self.idx):
                    raise UnreadableAtom(f"{expr}: held term {c} is not a coordinate")
                held[str(alias)] = self._scope_value(str(coord), env)
                continue
            if isinstance(c, sp.Symbol):
                var = str(c)
                if var not in self.idx:
                    raise UnreadableAtom(f"{expr}: conditions on non-coordinate {var}")
                conds.append((var, self._scope_value(var, env)))
                continue
            if not isinstance(c, sp.Equality):
                raise UnreadableAtom(f"{expr}: conditioning term {c} is not readable")
            var = str(c.lhs)
            if var not in self.idx:
                raise UnreadableAtom(f"{expr}: conditions on non-coordinate {var}")
            conds.append((var, self.ev(c.rhs, env)))
        num, den = F(0), F(0)
        for atom, m in self.sup:
            if any(atom[self.idx[v]] != val for v, val in conds):
                continue
            e2 = dict(env)
            e2.update(dict(zip(self.law.coords, atom)))
            # a held coordinate is a parameter here: the enclosing value wins
            e2.update(held)
            den += m
            num += m * self.ev(g, e2)
        if den == 0:
            raise ZeroDivisionError(f"{expr}: conditions on a null event")
        return num / den

    # -- the runner's interface ------------------------------------------
    def mapping(self, atoms) -> Dict[str, Fraction]:
        """``{printed_atom: value}``, memoised on what each atom actually reads.

        The runner rebuilds this mapping at every support point, and twice per
        point (once for the difference, once for ``E_P[φ_auto]``). Most atoms do
        not depend on the whole observation: an ``Expectation`` conditioned on
        ``(S0, S1, S2, A0, A1)`` takes at most 32 distinct values on a 128-point
        support, and the top-level ``Integral`` atoms — which are Ψ-like
        constants — take exactly one. So each atom is keyed by the law, its own
        printed form, and the values of only the ``*_star`` coordinates that
        occur inside it.

        This is memoisation of a pure function, not a shortcut: the key
        determines the value exactly, because a ``*_star`` symbol is the only
        way an atom can see the observation. For the H=3 raw output it removes
        roughly an order of magnitude of repeated work, which is the difference
        between this row running and this row timing out.
        """
        out: Dict[str, Fraction] = {}
        for atom in atoms:
            key = (self.law, str(atom),
                   tuple(sorted((s.name, self.obs.get(s.name[:-5]))
                                for s in atom.free_symbols
                                if s.name.endswith("_star"))))
            if key in _ATOM_CACHE:
                out[str(atom)] = _ATOM_CACHE[key]
                continue
            try:
                value = self.ev(atom, {})
            except (UnreadableAtom, ZeroDivisionError, KeyError, TypeError,
                    ValueError):
                continue
            if len(_ATOM_CACHE) > 20000:
                _ATOM_CACHE.clear()
            _ATOM_CACHE[key] = value
            out[str(atom)] = value
        return out
