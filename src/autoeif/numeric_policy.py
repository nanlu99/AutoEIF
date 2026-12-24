"""Exact falsifier for the value of a fixed, known evaluation policy.

The typed kind ``trajectory_policy_value`` (Kallus and Uehara 2020, Theorem 3 at
one stage) has a SYMBOLIC evaluation policy ``π^e``: known, fixed, but arbitrary. A
Lean certificate covers every policy at once; a numerical test needs numbers. So this
layer tests the candidate at every member of a STATED policy family, on every law of
a stated battery, and every member must pass :

1. a stochastic, state-dependent policy;
2. a deterministic policy, one action per state (``π^e`` zero on some actions);
3. a state-independent policy (catches ``π^e(a | s)`` read as ``π^e(a)``);
4. ``π^e`` equal to the value the behaviour policy takes at the test law, HELD FIXED
   along every path (catches ``π^e`` treated as moving with ``P``: there the wrong
   answer ``R − E[R]`` would look right);
5. a reproducible seeded batch of random policies;
6. near-boundary policies that put their weight where ``π^b`` is smallest, so the
   density ratio ``η_0 = π^e/π^b`` approaches -- and, at the extreme member, attains
   -- its bound ``C`` at the law: a direct stress test of Kallus and Uehara's
   Assumption 1.

The laws are strictly positive tables on 3 states × 3 actions × 3 rewards with exact
rational masses. A law at which a policy violates the bounded ratio --
``π^b(a | s) = 0 < π^e(a | s)`` at a state of positive mass -- is SKIPPED for that
policy, with the reason: the IPW target is not defined there and the law is outside
the certificate's hypotheses, so it is neither evidence nor a counterexample.

Independence. ``Ψ`` is computed from its DEFINITION, the policy value
``Σ_s P(s) Σ_a π^e(a | s) E[R | s, a]`` -- not the importance-weighted integral the
derivation differentiated (the two agree under the bounded ratio, which is what is
being tested). Its derivative along a path is computed EXACTLY, by forward-mode dual
numbers through the same function; no step size, no tolerance. The candidate is the
canonical IR the derivation produced, evaluated by :func:`autoeif.numeric.eval_ir`
with its atoms bound to the law: the policy to the member's table, the joint head of
(state, action) and the state's marginal density to the cell masses divided by the
state's reference measure. For a continuous (Lebesgue) state the reference measure
of a finite law is a modelling choice, and the candidate may depend on it only
through ratios: every check runs under TWO reference measures for the state --
counting measure and a non-uniform rescaling of it -- and both must pass.

Checks per (law, policy, reference measure): ``E_P[φ] = 0`` exactly; the point-mass
identity ``d/dt Ψ((1−t)P + tδ_o)|₀ = φ(o)`` at every support point (the finite
nonparametric model contains every mixture); the score identity
``d/dt Ψ(P(1 + t s))|₀ = E_P[φ s]`` along the model's own spanning scores. Never a
proof; it can only refute.
"""
from __future__ import annotations

import dataclasses
import itertools
import random
from collections import defaultdict
from fractions import Fraction
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .ir import Density, IRNode, Nuisance
from .numeric import DiscreteLaw, NumericalResult, ZeroMassCell, eval_ir
from .spec import ProblemSpec

__all__ = ["Dual", "policy_value_laws", "policy_family", "psi_policy_value",
           "verify_policy_value", "verify_trajectory_value", "trajectory_value_laws",
           "trajectory_policy_family", "psi_trajectory_value", "trajectory_bounded_ratio",
           "markov_value_laws", "verify_markov_trajectory_value", "markov_tangent_result",
           "LAW_SEED", "POLICY_SEED", "N_RANDOM_POLICIES",
           "NEAR_BOUNDARY_EPSILONS", "STATE_VALUES", "ACTION_VALUES", "REWARD_VALUES"]

F = Fraction

#: The prepared support: 3 states × 3 actions × 3 rewards (bounded, nonnegative).
STATE_VALUES = (F(0), F(1), F(2))
ACTION_VALUES = (F(0), F(1), F(2))
REWARD_VALUES = (F(0), F(1), F(3))

#: Seeds and sizes of the stated battery (reproducible).
LAW_SEED = 20261006
POLICY_SEED = 20261007
N_LAWS = 4
N_RANDOM_POLICIES = 5
#: Near-boundary members: weight 1 − ε on the action π^b makes least likely.
NEAR_BOUNDARY_EPSILONS = (F(1, 10), F(1, 100), F(0))


# ---------------------------------------------------------------------------
# exact forward-mode derivative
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

    def __mul__(self, o):
        o = Dual.lift(o)
        return Dual(self.a * o.a, self.a * o.b + self.b * o.a)

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = Dual.lift(o)
        if o.a == 0:
            raise ZeroDivisionError("division by a quantity that is zero at the law")
        return Dual(self.a / o.a, (self.b * o.a - self.a * o.b) / (o.a * o.a))


# ---------------------------------------------------------------------------
# the battery
# ---------------------------------------------------------------------------
def policy_value_laws(coords: Sequence[str], roles: Tuple[str, str, str], *,
                      n_laws: int = N_LAWS, seed: int = LAW_SEED) -> List[DiscreteLaw]:
    """Strictly positive laws on 3 states × 3 actions × 3 rewards, exact masses.

    Each cell's weight is an integer in 1..9 over the total, so every
    (state, action) cell has mass and the behaviour policy is strictly positive.
    ``coords`` is the observation order; ``roles`` names (state, action, reward).
    """
    rng = random.Random(seed)
    s_name, a_name, r_name = roles
    cells = list(itertools.product(STATE_VALUES, ACTION_VALUES, REWARD_VALUES))
    out = []
    for j in range(n_laws):
        weights = [rng.randint(1, 9) for _ in cells]
        total = sum(weights)
        support, probs = [], []
        for (s, a, r), w in zip(cells, weights):
            val = {s_name: s, a_name: a, r_name: r}
            support.append(tuple(val[c] for c in coords))
            probs.append(F(w, total))
        out.append(DiscreteLaw(tuple(coords), tuple(support), tuple(probs),
                               label=f"policy_law{j}"))
    return out


Table = Dict[Tuple[Fraction, Fraction], Fraction]          # (action, state) -> π^e(a | s)


def _cells(law: DiscreteLaw, roles):
    s_name, a_name, r_name = roles
    si, ai, ri = (law.coords.index(c) for c in (s_name, a_name, r_name))
    return si, ai, ri


def _marginals(law: DiscreteLaw, roles):
    si, ai, _ri = _cells(law, roles)
    ps: Dict = defaultdict(F)
    psa: Dict = defaultdict(F)
    for pt, m in zip(law.support, law.probs):
        ps[pt[si]] += m
        psa[(pt[si], pt[ai])] += m
    return ps, psa


def _states_actions(law: DiscreteLaw, roles):
    si, ai, _ri = _cells(law, roles)
    states = sorted({pt[si] for pt in law.support})
    actions = sorted({pt[ai] for pt in law.support})
    return states, actions


def policy_family(law: DiscreteLaw, roles, *, seed: int = POLICY_SEED,
                  n_random: int = N_RANDOM_POLICIES) -> List[Tuple[str, Table]]:
    """The stated family of evaluation policies at ``law`` ."""
    states, actions = _states_actions(law, roles)
    ps, psa = _marginals(law, roles)
    rng = random.Random(seed)
    out: List[Tuple[str, Table]] = []

    def normalised(weights_by_state) -> Table:
        tab: Table = {}
        for s in states:
            ws = weights_by_state[s]
            tot = sum(ws)
            for a, w in zip(actions, ws):
                tab[(a, s)] = F(w) / tot
        return tab

    # 1. stochastic, state-dependent (a fixed table, every action positive)
    out.append(("stochastic_state_dependent",
                normalised({s: [1 + ((i + 1) * (k + 1)) % 5 for k, _a in enumerate(actions)]
                            for i, s in enumerate(states)})))
    # 2. deterministic: one action per state, a different one in each state
    det = {s: actions[(i + 1) % len(actions)] for i, s in enumerate(states)}
    out.append(("deterministic", {(a, s): F(1) if a == det[s] else F(0)
                                  for s in states for a in actions}))
    # 3. state-independent
    base = [F(k + 1) for k in range(len(actions))]
    out.append(("state_independent", {(a, s): w / sum(base)
                                      for s in states for a, w in zip(actions, base)}))
    # 4. the behaviour policy's value at this law, held fixed
    out.append(("fixed_at_behaviour_policy",
                {(a, s): (psa[(s, a)] / ps[s] if ps[s] else F(0))
                 for s in states for a in actions}))
    # 5. a reproducible batch of random policies
    for j in range(n_random):
        while True:
            ws = {s: [rng.randint(0, 5) for _ in actions] for s in states}
            if all(sum(v) > 0 for v in ws.values()):
                break
        out.append((f"random{j}", normalised(ws)))
    # 6. near-boundary: weight 1 - ε on the action the behaviour policy makes least likely
    least = {s: min(actions, key=lambda a: (psa[(s, a)] / ps[s] if ps[s] else F(0), a))
             for s in states}
    for eps in NEAR_BOUNDARY_EPSILONS:
        tab: Table = {}
        for s in states:
            for a in actions:
                tab[(a, s)] = (1 - eps) if a == least[s] else eps / (len(actions) - 1)
        out.append((f"near_boundary_eps_{eps}", tab))
    return out


# ---------------------------------------------------------------------------
# the estimand, from its definition
# ---------------------------------------------------------------------------
class BoundedRatioViolated(Exception):
    """Kallus and Uehara's Assumption 1 fails at this law for this policy."""


def bounded_ratio(law: DiscreteLaw, roles, table: Table) -> Fraction:
    """``C = max η_0 = max π^e(a | s)/π^b(a | s)`` over the states of positive mass,
    or :class:`BoundedRatioViolated` when ``π^b(a | s) = 0 < π^e(a | s)``."""
    states, actions = _states_actions(law, roles)
    ps, psa = _marginals(law, roles)
    C = F(0)
    for s in states:
        if ps[s] == 0:
            continue
        for a in actions:
            w = table.get((a, s), F(0))
            if w == 0:
                continue
            if psa[(s, a)] == 0:
                raise BoundedRatioViolated(
                    f"Kallus and Uehara's Assumption 1 fails at this law: π^b({a} | {s}) = 0 "
                    f"< π^e({a} | {s}) = {w}, so the density ratio η_0 = π^e/π^b is unbounded "
                    f"and the importance-weighted target is not defined there")
            C = max(C, w / (psa[(s, a)] / ps[s]))
    return C


def psi_policy_value(masses: Mapping, coords: Sequence[str], roles, table: Table):
    """``Ψ = Σ_s P(s) Σ_a π^e(a | s) E[R | s, a]`` over cell masses (numbers or
    :class:`Dual`), written from the definition of the policy value."""
    s_name, a_name, r_name = roles
    si, ai, ri = (list(coords).index(c) for c in (s_name, a_name, r_name))
    zero = Dual(0)
    ps: Dict = defaultdict(lambda: zero)
    psa: Dict = defaultdict(lambda: zero)
    rsum: Dict = defaultdict(lambda: zero)
    for pt, m in masses.items():
        s, a, r = pt[si], pt[ai], pt[ri]
        ps[s] = ps[s] + m
        psa[(s, a)] = psa[(s, a)] + m
        rsum[(s, a)] = rsum[(s, a)] + Dual.lift(m) * r
    total = zero
    for s, mass_s in ps.items():
        if Dual.lift(mass_s).a == 0:
            continue
        inner = zero
        for (s2, a), mass_sa in psa.items():
            if s2 != s:
                continue
            w = table.get((a, s), F(0))
            if w == 0:
                continue
            inner = inner + rsum[(s, a)] / mass_sa * w
        total = total + mass_s * inner
    return total


# ---------------------------------------------------------------------------
# the candidate, bound to the law
# ---------------------------------------------------------------------------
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


_DENSITY_PREFIX = "__density_of_"


def _densities_as_atoms(node: IRNode) -> IRNode:
    """Every marginal-density node ``f_c(x)`` as an atom this layer binds to the law."""
    def fn(n):
        if isinstance(n, Density):
            return Nuisance(_DENSITY_PREFIX + n.coord, (_remap(n.at, fn),))
        return None
    return _remap(node, fn)


def _bindings(law: DiscreteLaw, roles, policy: str, table: Table,
              ref: Callable[[Fraction], Fraction]) -> Dict[str, Callable]:
    s_name, a_name, _r = roles
    ps, psa = _marginals(law, roles)

    def pe(a, s, *, law):
        return table.get((F(a), F(s)), F(0))

    def f_sa(s, a, *, law):
        return psa[(F(s), F(a))] / ref(F(s))

    def f_s(s, *, law):
        return ps[F(s)] / ref(F(s))

    return {policy: pe, f"f_{s_name}_{a_name}": f_sa, _DENSITY_PREFIX + s_name: f_s}


# ---------------------------------------------------------------------------
# the verifier
# ---------------------------------------------------------------------------
def _reference_measures(spec: ProblemSpec):
    if spec.estimand.params["state_measure"] == "counting":
        return [("counting", lambda s: F(1))]
    return [("counting", lambda s: F(1)),
            ("rescaled", lambda s: F(1) + abs(s))]


def verify_policy_value(spec: ProblemSpec, candidate: IRNode, *,
                        laws: Sequence[DiscreteLaw] = (),
                        policies: Optional[Callable[[DiscreteLaw], List[Tuple[str, Table]]]]
                        = None) -> NumericalResult:
    """Try to falsify ``candidate`` as the EIF of ``spec`` over the stated battery."""
    p = spec.estimand.params
    if len(p["stages"]) > 1 and spec.model.kind == "mdp":
        return verify_markov_trajectory_value(spec, candidate, laws=laws, policies=policies)
    if len(p["stages"]) > 1:
        return verify_trajectory_value(spec, candidate, laws=laws, policies=policies)
    (s_name, a_name, r_name), = p["stages"]
    roles = (s_name, a_name, r_name)
    coords = tuple(spec.model.observation)
    stated = not laws
    laws = tuple(laws) if laws else tuple(policy_value_laws(coords, roles))
    family = policies or (lambda law: policy_family(law, roles))
    node = _densities_as_atoms(candidate)
    measures = _reference_measures(spec)
    res = NumericalResult(status="PASS", paths=("point_mass", "model_scores"),
                          laws=tuple(law.label for law in laws),
                          step_sizes=("exact: forward-mode dual numbers",))
    tested, skipped = [], []
    max_eta: Dict[str, Fraction] = {}
    n_dirs = 0
    for law in laws:
        if tuple(law.coords) != coords:
            law = DiscreteLaw(coords, tuple(tuple(dict(zip(law.coords, pt))[c] for c in coords)
                                            for pt in law.support), law.probs, law.label)
        masses = dict(zip(law.support, law.probs))
        for pname, table in family(law):
            try:
                C = bounded_ratio(law, roles, table)
            except BoundedRatioViolated as exc:
                skipped.append(f"[{law.label} / {pname}] skipped: {exc}")
                continue
            max_eta[pname] = max(max_eta.get(pname, F(0)), C)
            psi0 = Dual.lift(psi_policy_value(masses, coords, roles, table)).a
            for mname, ref in measures:
                where = f"[{law.label} / {pname} / {mname} reference measure]"
                impls = _bindings(law, roles, p["policy"], table, ref)
                try:
                    phi = {pt: eval_ir(node, dict(zip(coords, pt)), law,
                                       params={spec.estimand.parameter_name: psi0},
                                       nuisances=impls)
                           for pt, m in masses.items() if m > 0}
                except ZeroMassCell as exc:
                    res.status, res.reason = "ERROR", f"{where} evaluating the candidate: {exc}"
                    return res
                except (KeyError, ZeroDivisionError, TypeError) as exc:
                    res.status = "ERROR"
                    res.reason = (f"{where} evaluating the candidate: {type(exc).__name__}: "
                                  f"{exc} (an atom this layer has no ground truth for)")
                    return res
                mean = sum((masses[pt] * v for pt, v in phi.items()), F(0))
                if mean != 0:
                    res.failures.append(f"{where} E_P[φ] = {mean} ≠ 0")
                # point-mass directions, exactly
                for o in phi:
                    duals = {pt: Dual(m, (1 if pt == o else 0) - m) for pt, m in masses.items()}
                    d = Dual.lift(psi_policy_value(duals, coords, roles, table)).b
                    n_dirs += 1
                    if d != phi[o]:
                        res.failures.append(
                            f"{where} point mass at {dict(zip(coords, o))}: dΨ/dt = {d} "
                            f"≠ φ = {phi[o]}")
                # the model's own spanning scores
                for label, scores in spec.model.tangent.score_directions(law):
                    sc = dict(zip(law.support, scores))
                    inner = sum((masses[pt] * sc[pt] * v for pt, v in phi.items()), F(0))
                    duals = {pt: Dual(m, m * sc[pt]) for pt, m in masses.items()}
                    d = Dual.lift(psi_policy_value(duals, coords, roles, table)).b
                    n_dirs += 1
                    if d != inner:
                        res.failures.append(f"{where} score {label}: dΨ/dt = {d} ≠ "
                                            f"E[φ s] = {inner}")
            tested.append(f"{law.label}/{pname}")
    res.n_directions = n_dirs
    res.exact_arithmetic = True
    battery = (f"(strictly positive, 3 states × 3 actions × 3 rewards, seed {LAW_SEED})"
               if stated else "(supplied by the caller)")
    family_text = (
        f"the stated family: stochastic_state_dependent, deterministic, "
        f"state_independent, fixed_at_behaviour_policy, random0..random"
        f"{N_RANDOM_POLICIES - 1} (seed {POLICY_SEED}) and near_boundary at ε ∈ "
        f"{[str(e) for e in NEAR_BOUNDARY_EPSILONS]} (weight 1 − ε where π^b is smallest)"
        if policies is None else "policies supplied by the caller")
    res.warnings.append(
        f"tested {len(tested)} (law, evaluation policy) pairs, exactly: laws "
        f"{[law.label for law in laws]} {battery}; {family_text}; tested pairs "
        f"{tested}; state reference measures {[m for m, _r in measures]}")
    if max_eta:
        res.warnings.append("largest density ratio η_0 = π^e/π^b reached per policy: "
                            + ", ".join(f"{k} {v}" for k, v in sorted(max_eta.items())))
    res.warnings.extend(skipped)
    if not tested:
        res.status = "ERROR"
        res.reason = ("no (law, policy) pair satisfied Kallus and Uehara's bounded density "
                      "ratio, so the candidate was never tested")
        return res
    if res.failures:
        res.status = "FAIL"
        res.reason = (f"{len(res.failures)} identity check"
                      f"{'s contradict' if len(res.failures) != 1 else ' contradicts'} the candidate")
    return res


# ===========================================================================
# Several stages: the two-stage value in the non-Markov model M1
# ===========================================================================
#: The two-stage battery: 2 states × 2 actions per stage, rewards {0, 1, 3}
#: (bounded, nonnegative, three levels: stochastic given the whole history).
TRAJ_STATE_VALUES = (F(0), F(1))
TRAJ_ACTION_VALUES = (F(0), F(1))
TRAJ_REWARD_VALUES = (F(0), F(1), F(3))
TRAJ_LAW_SEED = 20261008
N_HISTORY_LAWS = 3


def _traj_roles(spec: ProblemSpec):
    """``([(state, action), ...], reward)`` in time order."""
    stages = spec.estimand.params["stages"]
    return [(st[0], st[1]) for st in stages], stages[-1][2]


def trajectory_value_laws(coords: Sequence[str], stages, reward, *,
                          n_laws: int = N_HISTORY_LAWS,
                          seed: int = TRAJ_LAW_SEED) -> List[DiscreteLaw]:
    """Strictly positive laws on the trajectory, exact masses.

    ``n_laws`` GENERIC laws -- every cell an independent integer weight in 1..9, so the
    behaviour policy, the transition and the reward all depend on the whole history
    (Kallus and Uehara's M1, outside the Markov model) -- and one MARKOV control law
    whose behaviour policy is STATIONARY and Markov (the same table at every stage),
    transition Markov, reward depending on the last state and action only: with the
    policy member ``fixed_at_behaviour_policy`` it puts ``π^e = π^b`` at EVERY stage,
    so every density ratio is 1 there.
    """
    rng = random.Random(seed)
    names = [n for st in stages for n in st] + [reward]
    H = len(stages)
    grids: List[Tuple[Fraction, ...]] = []
    for _st in stages:
        grids += [TRAJ_STATE_VALUES, TRAJ_ACTION_VALUES]
    grids.append(TRAJ_REWARD_VALUES)
    cells = list(itertools.product(*grids))
    out: List[DiscreteLaw] = []

    def law_from(weights, label):
        total = sum(weights)
        support, probs = [], []
        for cell, w in zip(cells, weights):
            val = dict(zip(names, cell))
            support.append(tuple(val[c] for c in coords))
            probs.append(F(w) / total)
        return DiscreteLaw(tuple(coords), tuple(support), tuple(probs), label=label)

    for j in range(n_laws):
        out.append(law_from([rng.randint(1, 9) for _ in cells], f"history_law{j}"))
    # the Markov control: p(s0) Π π^b(a_t | s_t) Π p(s_{t+1} | s_t, a_t) p(r | s_T, a_T)
    p0 = {s: F(rng.randint(1, 4)) for s in TRAJ_STATE_VALUES}
    pib = {(s, a): F(rng.randint(1, 4)) for s in TRAJ_STATE_VALUES for a in TRAJ_ACTION_VALUES}
    tr = {(s, a, s2): F(rng.randint(1, 4)) for s in TRAJ_STATE_VALUES
          for a in TRAJ_ACTION_VALUES for s2 in TRAJ_STATE_VALUES}
    rw = {(s, a, r): F(rng.randint(1, 4)) for s in TRAJ_STATE_VALUES
          for a in TRAJ_ACTION_VALUES for r in TRAJ_REWARD_VALUES}

    def norm(tab, key, keys):
        return tab[key] / sum(tab[k] for k in keys)

    weights = []
    for cell in cells:
        st = [(cell[2 * t], cell[2 * t + 1]) for t in range(H)]
        r = cell[-1]
        w = norm(p0, st[0][0], list(TRAJ_STATE_VALUES))
        for t, (s, a) in enumerate(st):
            w *= norm(pib, (s, a), [(s, b) for b in TRAJ_ACTION_VALUES])
            if t + 1 < H:
                w *= norm(tr, (s, a, st[t + 1][0]), [(s, a, s2) for s2 in TRAJ_STATE_VALUES])
        s, a = st[-1]
        w *= norm(rw, (s, a, r), [(s, a, x) for x in TRAJ_REWARD_VALUES])
        weights.append(w)
    out.append(law_from(weights, "markov_stationary_control"))
    return out


def _prefix_masses(masses: Mapping, coords: Sequence[str], traj_names: Sequence[str]):
    """``{k: {prefix values: mass}}`` for every history prefix of length ``k``, plus the
    reward sums per full action history (numbers or :class:`Dual`)."""
    idx = [list(coords).index(c) for c in traj_names]
    zero = Dual(0)
    pre: Dict[int, Dict] = {k: defaultdict(lambda: zero) for k in range(1, len(idx))}
    rsum: Dict = defaultdict(lambda: zero)
    for pt, m in masses.items():
        vals = tuple(pt[i] for i in idx)
        for k in range(1, len(idx)):
            pre[k][vals[:k]] = pre[k][vals[:k]] + m
        rsum[vals[:-1]] = rsum[vals[:-1]] + Dual.lift(m) * vals[-1]
    return pre, rsum


def psi_trajectory_value(masses: Mapping, coords: Sequence[str], stages, reward,
                         table: Table):
    """``Ψ = E_{π^e}[R]`` from its DEFINITION (Kallus and Uehara p. 4), full history:
    ``q_T(h_a) = E[R | h_a]``, ``v_t(h_s) = Σ_a π^e(a | s_t) q_t(h_s, a)``,
    ``q_{t-1}(h_a) = Σ_s P(s | h_a) v_t(h_a, s)``, ``Ψ = Σ_{s0} P(s0) v_0(s0)`` -- over
    cell masses (numbers or :class:`Dual`). Not the importance-weighted integral the
    derivation differentiated (the two agree under the bounded ratio)."""
    names = [n for st in stages for n in st] + [reward]
    pre, rsum = _prefix_masses(masses, coords, names)
    H = len(stages)
    L = 2 * H                       # the full action history's length

    def mass(h):
        return pre[len(h)].get(h, Dual(0))

    def q(h):                       # h: an action history of length 2t + 2
        if len(h) == L:
            return rsum[h] / mass(h)
        out = Dual(0)
        for (h2, m2) in pre[len(h) + 1].items():
            if h2[:-1] == h and Dual.lift(m2).a != 0:
                out = out + m2 / mass(h) * v(h2)
        return out

    def v(h):                       # h: a state history of length 2t + 1
        out = Dual(0)
        for a in TRAJ_ACTION_VALUES:
            w = table.get((a, h[-1]), F(0))
            if w == 0 or Dual.lift(mass(h + (a,))).a == 0:
                continue
            out = out + q(h + (a,)) * w
        return out

    total = Dual(0)
    for (h0, m0) in pre[1].items():
        if Dual.lift(m0).a == 0:
            continue
        total = total + m0 * v(h0)
    return total


def _behaviour(law: DiscreteLaw, coords, stages):
    """``{t: {(history H_s(t), action): π^b_t(a | H_s(t))}}``."""
    names = [n for st in stages for n in st]
    masses = dict(zip(law.support, law.probs))
    idx = [list(coords).index(c) for c in names]
    pre: Dict[int, Dict] = {k: defaultdict(F) for k in range(1, len(idx) + 1)}
    for pt, m in masses.items():
        vals = tuple(pt[i] for i in idx)
        for k in range(1, len(idx) + 1):
            pre[k][vals[:k]] += m
    out: Dict[int, Dict] = {}
    for t in range(len(stages)):
        k = 2 * t + 1
        out[t] = {(h[:-1], h[-1]): (pre[k + 1][h] / pre[k][h[:-1]] if pre[k][h[:-1]] else F(0))
                  for h in pre[k + 1]}
    return out


def trajectory_policy_family(law: DiscreteLaw, coords, stages, *, seed: int = POLICY_SEED,
                             n_random: int = N_RANDOM_POLICIES) -> List[Tuple[str, Table]]:
    """The stated family  for a trajectory: ONE table
    ``π^e(a | s)``, applied at every stage (AutoEIF's stationary Markov ``π^e``).
    Item 4 is the STAGE-0 behaviour policy held fixed (at the Markov control law it is
    the behaviour policy of every stage); item 6 puts its weight on the action the
    behaviour policy makes least likely at ANY stage and history ending in that
    state."""
    states, actions = list(TRAJ_STATE_VALUES), list(TRAJ_ACTION_VALUES)
    pib = _behaviour(law, coords, stages)
    rng = random.Random(seed)
    out: List[Tuple[str, Table]] = []

    def normalised(weights_by_state) -> Table:
        tab: Table = {}
        for s in states:
            ws = weights_by_state[s]
            tot = sum(ws)
            for a, w in zip(actions, ws):
                tab[(a, s)] = F(w) / tot
        return tab

    out.append(("stochastic_state_dependent",
                normalised({s: [1 + ((i + 1) * (k + 1)) % 5 for k, _a in enumerate(actions)]
                            for i, s in enumerate(states)})))
    det = {s: actions[(i + 1) % len(actions)] for i, s in enumerate(states)}
    out.append(("deterministic", {(a, s): F(1) if a == det[s] else F(0)
                                  for s in states for a in actions}))
    base = [F(k + 1) for k in range(len(actions))]
    out.append(("state_independent", {(a, s): w / sum(base)
                                      for s in states for a, w in zip(actions, base)}))
    out.append(("fixed_at_behaviour_policy",
                {(a, h[-1]): pr for (h, a), pr in pib[0].items()}))
    for j in range(n_random):
        while True:
            ws = {s: [rng.randint(0, 5) for _ in actions] for s in states}
            if all(sum(v) > 0 for v in ws.values()):
                break
        out.append((f"random{j}", normalised(ws)))
    lowest: Dict[Tuple[Fraction, Fraction], Fraction] = {}
    for t, tab in pib.items():
        for (h, a), pr in tab.items():
            key = (h[-1], a)
            lowest[key] = min(lowest.get(key, pr), pr)
    least = {s: min(actions, key=lambda a: (lowest.get((s, a), F(0)), a)) for s in states}
    for eps in NEAR_BOUNDARY_EPSILONS:
        tab = {}
        for s in states:
            for a in actions:
                tab[(a, s)] = (1 - eps) if a == least[s] else eps / (len(actions) - 1)
        out.append((f"near_boundary_eps_{eps}", tab))
    return out


def trajectory_bounded_ratio(law: DiscreteLaw, coords, stages, table: Table) -> Fraction:
    """``C = max_t max η_t``, ``η_t = π^e(a | s_t)/π^b_t(a | H_s(t))`` over the histories
    of positive mass, or :class:`BoundedRatioViolated`."""
    C = F(0)
    for t, tab in _behaviour(law, coords, stages).items():
        hists = {h for (h, _a) in tab}
        for h in hists:
            for a in TRAJ_ACTION_VALUES:
                w = table.get((a, h[-1]), F(0))
                if w == 0:
                    continue
                pb = tab.get((h, a), F(0))
                if pb == 0:
                    raise BoundedRatioViolated(
                        f"Kallus and Uehara's Assumption 1 fails at this law: "
                        f"π^b_{t}({a} | {', '.join(map(str, h))}) = 0 < π^e({a} | {h[-1]}) "
                        f"= {w}, so the density "
                        f"ratio η_{t} is unbounded and the importance-weighted target is "
                        f"not defined there")
                C = max(C, w / pb)
    return C


def _traj_bindings(law: DiscreteLaw, coords, stages, policy: str, table: Table,
                   ref: Callable[[Fraction], Fraction]) -> Dict[str, Callable]:
    """The policy; every history-prefix head ``f_<c1>_..._<ck>`` (k ≥ 2) and the
    initial state's density, as cell masses over the states' reference measure."""
    names = [n for st in stages for n in st]
    states = {st[0] for st in stages}
    masses = dict(zip(law.support, law.probs))
    idx = [list(coords).index(c) for c in names]
    pre: Dict[int, Dict] = {k: defaultdict(F) for k in range(1, len(idx) + 1)}
    for pt, m in masses.items():
        vals = tuple(pt[i] for i in idx)
        for k in range(1, len(idx) + 1):
            pre[k][vals[:k]] += m

    def pe(a, s, *, law):
        return table.get((F(a), F(s)), F(0))

    def density(k):
        def f(*args, law):
            vals = tuple(F(x) for x in args)
            scale = F(1)
            for n, x in zip(names[:k], vals):
                if n in states:
                    scale *= ref(x)
            return pre[k][vals] / scale
        return f

    out: Dict[str, Callable] = {policy: pe, _DENSITY_PREFIX + names[0]: density(1)}
    for k in range(2, len(idx) + 1):
        out["f_" + "_".join(names[:k])] = density(k)
    return out


def verify_trajectory_value(spec: ProblemSpec, candidate: IRNode, *,
                            laws: Sequence[DiscreteLaw] = (),
                            policies: Optional[Callable[[DiscreteLaw],
                                                        List[Tuple[str, Table]]]] = None
                            ) -> NumericalResult:
    """Try to falsify ``candidate`` as the EIF of a several-stage ``spec``.

    The same checks as the one-stage layer -- ``E_P[φ] = 0``, the point-mass identity
    at EVERY support point (these directions span all of ``L²₀(P)``, the tangent space
    of M1: a full basis), and the model's own score directions -- exactly, by
    forward-mode duals through :func:`psi_trajectory_value`, on the stated battery
    (:func:`trajectory_value_laws`: history-dependent laws and a stationary Markov
    control) for every member of :func:`trajectory_policy_family`, under two reference
    measures for the states when they are continuous.
    """
    stages, reward = _traj_roles(spec)
    coords = tuple(spec.model.observation)
    stated = not laws
    laws = tuple(laws) if laws else tuple(trajectory_value_laws(coords, stages, reward))
    family = policies or (lambda law: trajectory_policy_family(law, coords, stages))
    node = _densities_as_atoms(candidate)
    measures = _reference_measures(spec)
    res = NumericalResult(status="PASS", paths=("point_mass", "model_scores"),
                          laws=tuple(law.label for law in laws),
                          step_sizes=("exact: forward-mode dual numbers",))
    tested, skipped = [], []
    max_eta: Dict[str, Fraction] = {}
    n_dirs = 0
    policy = spec.estimand.params["policy"]
    for law in laws:
        if tuple(law.coords) != coords:
            law = DiscreteLaw(coords, tuple(tuple(dict(zip(law.coords, pt))[c] for c in coords)
                                            for pt in law.support), law.probs, law.label)
        masses = dict(zip(law.support, law.probs))
        for pname, table in family(law):
            try:
                C = trajectory_bounded_ratio(law, coords, stages, table)
            except BoundedRatioViolated as exc:
                skipped.append(f"[{law.label} / {pname}] skipped: {exc}")
                continue
            max_eta[pname] = max(max_eta.get(pname, F(0)), C)
            psi0 = Dual.lift(psi_trajectory_value(masses, coords, stages, reward, table)).a
            for mname, ref in measures:
                where = f"[{law.label} / {pname} / {mname} reference measure]"
                impls = _traj_bindings(law, coords, stages, policy, table, ref)
                memo: dict = {}   # this (law, policy, reference measure) only
                try:
                    phi = {pt: eval_ir(node, dict(zip(coords, pt)), law,
                                       params={spec.estimand.parameter_name: psi0},
                                       nuisances=impls, cache=memo)
                           for pt, m in masses.items() if m > 0}
                except ZeroMassCell as exc:
                    res.status, res.reason = "ERROR", f"{where} evaluating the candidate: {exc}"
                    return res
                except (KeyError, ZeroDivisionError, TypeError) as exc:
                    res.status = "ERROR"
                    res.reason = (f"{where} evaluating the candidate: {type(exc).__name__}: "
                                  f"{exc} (an atom this layer has no ground truth for)")
                    return res
                mean = sum((masses[pt] * v for pt, v in phi.items()), F(0))
                if mean != 0:
                    res.failures.append(f"{where} E_P[φ] = {mean} ≠ 0")
                for o in phi:
                    duals = {pt: Dual(m, (1 if pt == o else 0) - m) for pt, m in masses.items()}
                    d = Dual.lift(psi_trajectory_value(duals, coords, stages, reward, table)).b
                    n_dirs += 1
                    if d != phi[o]:
                        res.failures.append(
                            f"{where} point mass at {dict(zip(coords, o))}: dΨ/dt = {d} "
                            f"≠ φ = {phi[o]}")
                for label, scores in spec.model.tangent.score_directions(law):
                    sc = dict(zip(law.support, scores))
                    inner = sum((masses[pt] * sc[pt] * v for pt, v in phi.items()), F(0))
                    duals = {pt: Dual(m, m * sc[pt]) for pt, m in masses.items()}
                    d = Dual.lift(psi_trajectory_value(duals, coords, stages, reward, table)).b
                    n_dirs += 1
                    if d != inner:
                        res.failures.append(f"{where} score {label}: dΨ/dt = {d} ≠ "
                                            f"E[φ s] = {inner}")
            tested.append(f"{law.label}/{pname}")
    res.n_directions = n_dirs
    res.exact_arithmetic = True
    battery = (f"({N_HISTORY_LAWS} history-dependent laws and a stationary Markov control, "
               f"strictly positive, {len(TRAJ_STATE_VALUES)} states × "
               f"{len(TRAJ_ACTION_VALUES)} actions per stage × rewards "
               f"{[str(r) for r in TRAJ_REWARD_VALUES]}, seed {TRAJ_LAW_SEED})"
               if stated else "(supplied by the caller)")
    family_text = (
        f"the stated family (one table π^e(a | s) at every stage): "
        f"stochastic_state_dependent, deterministic, state_independent, "
        f"fixed_at_behaviour_policy (the stage-0 behaviour policy), random0..random"
        f"{N_RANDOM_POLICIES - 1} (seed {POLICY_SEED}) and near_boundary at ε ∈ "
        f"{[str(e) for e in NEAR_BOUNDARY_EPSILONS]}"
        if policies is None else "policies supplied by the caller")
    res.warnings.append(
        f"tested {len(tested)} (law, evaluation policy) pairs, exactly, over "
        f"{len(stages)} stages: laws {[law.label for law in laws]} {battery}; "
        f"{family_text}; tested pairs {tested}; state reference measures "
        f"{[m for m, _r in measures]}; the point-mass directions at every support point "
        f"span L²₀(P), the tangent space of the model M1")
    if max_eta:
        res.warnings.append("largest density ratio max_t η_t = π^e/π^b_t reached per "
                            "policy: " + ", ".join(f"{k} {v}"
                                                    for k, v in sorted(max_eta.items())))
    res.warnings.extend(skipped)
    if not tested:
        res.status = "ERROR"
        res.reason = ("no (law, policy) pair satisfied Kallus and Uehara's bounded density "
                      "ratio, so the candidate was never tested")
        return res
    if res.failures:
        res.status = "FAIL"
        res.reason = (f"{len(res.failures)} identity check"
                      f"{'s contradict' if len(res.failures) != 1 else ' contradicts'} the candidate")
    return res


# ===========================================================================
# Two stages in the Markov model M2: laws OF the model, a basis of T_M2
# ===========================================================================
#: Seed of the Markov battery (exact rational factor tables).
MARKOV_LAW_SEED = 20261009
N_MARKOV_LAWS = 3


def markov_value_laws(spec: ProblemSpec, *, n_laws: int = N_MARKOV_LAWS,
                      seed: int = MARKOV_LAW_SEED) -> List[DiscreteLaw]:
    """Strictly positive laws OF Kallus and Uehara's Markov model M2.

    Built factor by factor from the factorisation the model compiler derived for the
    spec (``p(s_0) π^b_0(a_0 | s_0) p(s_1 | s_0, a_0) π^b_1(a_1 | s_1) p(R | s_1,
    a_1)``; :func:`autoeif.model_compiler.law_from_conditionals`), every conditional an
    independent integer weight table in 1..9 (seeded): the behaviour policy, the
    transition and the reward law all depend on their parents, so ``η_0`` is
    not constant given ``s_1`` and ``λ_1 ≠ μ_1`` (``λ_1 = η_0 η_1``,
    ``μ_1 = E[λ_1 | S_1, A_1]``; Kallus and Uehara, Table 4). Plus the stationary Markov control of
    :func:`trajectory_value_laws` (``π^e = π^b`` at every stage under the policy member
    ``fixed_at_behaviour_policy``: every density ratio 1, ``λ_1 = μ_1``).
    """
    from .model_compiler import law_from_conditionals

    tangent = spec.model.tangent
    stages, reward = _traj_roles(spec)
    coords = tuple(spec.model.observation)
    values: Dict[str, Tuple[Fraction, ...]] = {}
    for s_name, a_name in stages:
        values[s_name], values[a_name] = TRAJ_STATE_VALUES, TRAJ_ACTION_VALUES
    values[reward] = TRAJ_REWARD_VALUES
    rng = random.Random(seed)
    out: List[DiscreteLaw] = []
    for j in range(n_laws):
        table: Dict[tuple, int] = {}

        def weight(v, x, pa, table=table):
            key = (v, x, tuple(sorted(pa.items())))
            if key not in table:
                table[key] = rng.randint(1, 9)
            return table[key]

        support, probs = law_from_conditionals(tangent.order, values, tangent.factors,
                                               weight)
        idx = [tangent.order.index(c) for c in coords]
        out.append(DiscreteLaw(coords, tuple(tuple(pt[i] for i in idx) for pt in support),
                               tuple(probs), label=f"markov_law{j}"))
    control = trajectory_value_laws(coords, stages, reward)[-1]
    out.append(control)
    return out


def _in_model(spec: ProblemSpec, laws: Sequence[DiscreteLaw]):
    tangent = spec.model.tangent
    kept, skipped = [], []
    for law in laws:
        bad = tangent.law_violations(law)
        if bad:
            skipped.append(f"[{law.label}] skipped: the law is outside the declared Markov "
                           f"model M2, where its tangent space is not the compiled one "
                           f"({bad[0]})")
        else:
            kept.append(law)
    return kept, skipped


def _phi_on(law, node, coords, spec, stages, reward, table, ref, masses):
    policy = spec.estimand.params["policy"]
    psi0 = Dual.lift(psi_trajectory_value(masses, coords, stages, reward, table)).a
    impls = _traj_bindings(law, coords, stages, policy, table, ref)
    memo: dict = {}           # one (law, policy, reference measure): exact memoisation
    return {pt: eval_ir(node, dict(zip(coords, pt)), law,
                        params={spec.estimand.parameter_name: psi0}, nuisances=impls,
                        cache=memo)
            for pt, m in masses.items() if m > 0}


def verify_markov_trajectory_value(spec: ProblemSpec, candidate: IRNode, *,
                                   laws: Sequence[DiscreteLaw] = (),
                                   policies: Optional[Callable[[DiscreteLaw],
                                                               List[Tuple[str, Table]]]] = None
                                   ) -> NumericalResult:
    """Try to falsify ``candidate`` as the EIF of the two-stage value in the Markov model
    M2: at every law of the stated Markov battery (:func:`markov_value_laws`) and
    every member of the policy family, exactly, ``E_P[φ] = 0`` and the derivative's
    representation ``d/dt Ψ(P(1 + t s))|₀ = E_P[φ s]`` along a full BASIS of the
    compiled ``T_M2`` (:meth:`autoeif.model_compiler.FactorizedTangent.tangent_basis`). The point-mass path is NOT used: a point mass leaves M2. Membership
    ``φ ∈ T_M2`` is checked separately (:func:`markov_tangent_result`). A supplied law
    outside M2 is skipped with the violated statement."""
    stages, reward = _traj_roles(spec)
    coords = tuple(spec.model.observation)
    stated = not laws
    laws = tuple(laws) if laws else tuple(markov_value_laws(spec))
    laws, skipped_laws = _in_model(spec, laws)
    family = policies or (lambda law: trajectory_policy_family(law, coords, stages))
    node = _densities_as_atoms(candidate)
    measures = _reference_measures(spec)
    tangent = spec.model.tangent
    res = NumericalResult(status="PASS", paths=("model_scores",),
                          laws=tuple(law.label for law in laws),
                          step_sizes=("exact: forward-mode dual numbers",))
    tested, skipped = [], list(skipped_laws)
    n_dirs = 0
    basis_size = 0
    for law in laws:
        if tuple(law.coords) != coords:
            law = DiscreteLaw(coords, tuple(tuple(dict(zip(law.coords, pt))[c] for c in coords)
                                            for pt in law.support), law.probs, law.label)
        masses = dict(zip(law.support, law.probs))
        basis = tangent.tangent_basis(law)
        basis_size = max(basis_size, len(basis))
        for pname, table in family(law):
            try:
                trajectory_bounded_ratio(law, coords, stages, table)
            except BoundedRatioViolated as exc:
                skipped.append(f"[{law.label} / {pname}] skipped: {exc}")
                continue
            for mname, ref in measures:
                where = f"[{law.label} / {pname} / {mname} reference measure]"
                try:
                    phi = _phi_on(law, node, coords, spec, stages, reward, table, ref,
                                  masses)
                except ZeroMassCell as exc:
                    res.status, res.reason = "ERROR", f"{where} evaluating the candidate: {exc}"
                    return res
                except (KeyError, ZeroDivisionError, TypeError) as exc:
                    res.status = "ERROR"
                    res.reason = (f"{where} evaluating the candidate: {type(exc).__name__}: "
                                  f"{exc} (an atom this layer has no ground truth for)")
                    return res
                mean = sum((masses[pt] * v for pt, v in phi.items()), F(0))
                if mean != 0:
                    res.failures.append(f"{where} E_P[φ] = {mean} ≠ 0")
                for label, scores in basis:
                    sc = dict(zip(law.support, scores))
                    inner = sum((masses[pt] * sc[pt] * v for pt, v in phi.items()), F(0))
                    duals = {pt: Dual(m, m * sc[pt]) for pt, m in masses.items()}
                    d = Dual.lift(psi_trajectory_value(duals, coords, stages, reward,
                                                       table)).b
                    n_dirs += 1
                    if d != inner:
                        res.failures.append(f"{where} T_M2 basis direction {label}: dΨ/dt "
                                            f"= {d} ≠ E[φ s] = {inner}")
            tested.append(f"{law.label}/{pname}")
    res.n_directions = n_dirs
    res.exact_arithmetic = True
    battery = (f"(laws of the Markov model M2 built factor by factor from the compiled "
               f"factorisation, seed {MARKOV_LAW_SEED}, and the stationary Markov control)"
               if stated else "(supplied by the caller)")
    res.warnings.append(
        f"tested {len(tested)} (law, evaluation policy) pairs, exactly, in the Markov model "
        f"M2: laws {[law.label for law in laws]} {battery}; the derivative's "
        f"representation along a full basis of the compiled T_M2 ({basis_size} directions "
        f"per law: {tangent.describe().split(' — ')[0]}); point-mass paths NOT used (they "
        f"leave M2); state reference measures {[m for m, _r in measures]}")
    res.warnings.extend(skipped)
    if not tested:
        res.status = "ERROR"
        if not laws:
            # Every law was outside M2 -- say so, and which
            # statement the first one violated; the ratio bound was never consulted.
            res.reason = (f"every one of the {len(skipped_laws)} law(s) is outside the "
                          f"declared Markov model M2, so the candidate was never tested; "
                          f"first: {skipped_laws[0] if skipped_laws else 'no law supplied'}")
        else:
            res.reason = ("no (law, policy) pair of the Markov model satisfied Kallus and "
                          "Uehara's bounded density ratio, so the candidate was never "
                          "tested")
        return res
    if res.failures:
        res.status = "FAIL"
        res.reason = (f"{len(res.failures)} identity check"
                      f"{'s contradict' if len(res.failures) != 1 else ' contradicts'} the candidate")
    return res


def markov_tangent_result(spec: ProblemSpec, candidate: IRNode, *,
                          laws: Optional[Sequence[DiscreteLaw]] = None):
    """The compiled ``T_M2`` and the candidate's place in it, at laws of the
    Markov model with the policy bound: the projection laws and the excluded
    directions of the compiled tangent (exact), and MEMBERSHIP ``‖φ − Π_T φ‖² = 0``
    for every (law, evaluation policy, reference measure) of the battery."""
    from .projection import inner as l2_inner
    from .projection import tangent_diagnostics
    from .tangent_verify import TangentResult

    tangent = spec.model.tangent
    stages, reward = _traj_roles(spec)
    coords = tuple(spec.model.observation)
    out = TangentResult(status=tangent.status, describe=tangent.describe(),
                        is_full=tangent.is_full,
                        formal_entry_point=tangent.formal_entry_point(),
                        obligations=tuple(tangent.obligations()))
    battery = tuple(laws) if laws else tuple(markov_value_laws(spec))
    battery_in, skipped = _in_model(spec, battery)
    out.warnings.extend(skipped)
    out.laws = tuple(law.label for law in battery_in)
    if not battery_in:
        out.projection_laws = "NOT_CHECKED"
        out.membership = "NOT_CHECKED"
        out.warnings.append("no law of the Markov model was available: neither the "
                            "projection laws nor membership were checked")
        return out
    out.projection_laws = "OK"
    for law in battery_in:
        diag = tangent_diagnostics(tangent, law)
        if not diag.checked and out.projection_laws != "VIOLATED":
            out.projection_laws = "NOT_CHECKED"
            out.warnings.append(f"law {law.label!r}: {diag.reason}")
        if diag.failures:
            out.projection_laws = "VIOLATED"
            out.failures.extend(f"law {law.label!r}: {f}" for f in diag.failures[:3])
        for name, e in tangent.excluded_directions(law):
            out.excluded_directions_checked += 1
            res = [a - b for a, b in zip(e, tangent.project(law, e))]
            if l2_inner(law, res, res) != l2_inner(law, e, e):
                out.failures.append(f"law {law.label!r}: excluded direction {name!r} is not "
                                    f"orthogonal to T")
    node = _densities_as_atoms(candidate)
    measures = _reference_measures(spec)
    worst = F(0)
    checked = 0
    for law in battery_in:
        masses = dict(zip(law.support, law.probs))
        for pname, table in trajectory_policy_family(law, coords, stages):
            try:
                trajectory_bounded_ratio(law, coords, stages, table)
            except BoundedRatioViolated:
                continue
            for mname, ref in measures:
                try:
                    phi = _phi_on(law, node, coords, spec, stages, reward, table, ref,
                                  masses)
                except Exception as exc:  # noqa: BLE001
                    out.membership = "ERROR"
                    out.warnings.append(f"could not evaluate the candidate on law "
                                        f"{law.label!r} / {pname}: {type(exc).__name__}: {exc}")
                    return out
                vec = [phi.get(pt, F(0)) for pt in law.support]
                res = [a - b for a, b in zip(vec, tangent.project(law, vec))]
                r2 = l2_inner(law, res, res)
                checked += 1
                worst = max(worst, r2)
                if r2 != 0:
                    out.failures.append(
                        f"law {law.label!r} / {pname} / {mname}: the candidate is NOT in "
                        f"T_M2 (‖φ − Π_T φ‖² = {r2}), so it is not the "
                        f"efficient influence function of M2")
    if checked == 0:
        out.membership = "NOT_CHECKED"
        out.warnings.append("membership in T_M2 was not checked on any (law, policy) pair")
        return out
    out.max_membership_residual = str(worst)
    out.membership = "IN_TANGENT" if worst == 0 else "NOT_IN_TANGENT"
    out.warnings.append(f"membership in T_M2 checked exactly on {checked} (law, evaluation "
                        f"policy, reference measure) triples at laws of the Markov model")
    return out
