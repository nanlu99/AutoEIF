"""F03 -- the three-stage policy value in Kallus and Uehara's MARKOV model M2,
reached from the shared derivative through the per-stage tangent projection (JMLR
21(167) 2020, Theorem 3, Eq. (3), at T = 2).

It pins, at three stages:

* an INDEPENDENT finite-law oracle (written here; it shares no code with the derivation,
  the benchmark oracle ``Traj`` or the factorisation compiler): the full-history EIF as
  the exact point-mass derivative of the policy value computed from its definition, its
  projection onto T_M2 by exact least squares on an independently built block basis, and
  Theorem 3 from Kallus and Uehara's Markov definitions -- the three agree with AutoEIF's output;
* every stage present exactly once (H = 2, 3, 4), renamed coordinates, binder capture,
  a dropped or misindexed last stage, reductions to shorter horizons (H = 2 is F02 byte
  for byte), an H = 4 structural holdout (tests only), mutants (λ kept, wrong
  conditioning set, a dropped stage), a non-Markov law refused;
* the two-stage guards at three stages (no λ → μ rewrite, model-scoped Markov
  readings, structural projection checks).
"""
from __future__ import annotations

import hashlib
import itertools
import random
from fractions import Fraction
from functools import lru_cache

import pytest
import sympy as sp

F = Fraction

#: F03's output: Theorem 3 at T = 2 after renaming.
H3_PROJECTED_TEXT = (
    "R_star*mu_2(S2_star, A2_star) - psi - Q_0(S0_star, A0_star)*rho_0(A0_star, S0_star) - "
    "Q_1(S1_star, A1_star)*mu_1(S1_star, A1_star) - Q_2(S2_star, A2_star)*mu_2(S2_star, "
    "A2_star) + U(S0_star) + V_1(S1_star)*rho_0(A0_star, S0_star) + V_2(S2_star)*"
    "mu_1(S1_star, A1_star)")
#: The three-stage lowered target and compiled derivative (shared with the full-history model M1).
H3_LOWERED_SHA = "ff8d15c6d10b9be0b4c4de1df58fe8b83e615763154d8265e7ffe3a7f5c39fe2"
H3_DERIVATIVE_SHA = "a9045271067453e968d6043a07ce40c40f29407da06ab9068695c81ea1d9be8f"
#: F02's output (tests/test_markov_projection_two_stage.py, test_policy_value_three_stage.py).
F02_PROJECTED_SREPR_SHA = "577af254ccb183ef39d9410fb5c6ed33f762360118883ed8cc43ce1ce75299e8"


def _sha(e) -> str:
    return hashlib.sha256(sp.srepr(e).encode()).hexdigest()


def _model(**kw):
    from autoeif.mdp import mdp_dr_ope_model
    from autoeif.symbols import reset_registry

    reset_registry()
    return mdp_dr_ope_model(**kw)


def _derive(H, history="markov", rules=True, **kw):
    from autoeif import derive

    m = _model(horizon=H, history=history, **kw)
    return derive(m.estimand, identities=m.identities() if rules else None), m


@lru_cache(maxsize=None)
def _h_cached(H):
    return _derive(H)[0]


def _h(H):
    """The default (Markov) model's derivation at ``H`` stages (cached), with the model
    rebuilt so its coordinates are registered for the caller."""
    return _h_cached(H), _model(horizon=H)


def theorem3_named(coords) -> sp.Expr:
    """Kallus and Uehara's Eq. (3) in the names the Markov bundle and the projection
    print, built from the coordinate record alone: ``U − ψ + ρ_0(V_1 − Q_0) + Σ_{t ≥ 1}
    μ_t(V_{t+1} − Q_t)`` with ``V_H := R`` (two stages and more)."""
    from autoeif.mdp._identities.stagewise import regression_name, value_name

    H = coords.horizon
    st = {rv.name: rv.star() for rv in coords.all_coordinates()}
    s = [st[coords.state(t).name] for t in range(H)]
    a = [st[coords.action(t).name] for t in range(H)]
    out = sp.Function("U")(s[0]) - sp.Symbol("psi")
    for t in range(H):
        w = (sp.Function("rho_0")(a[0], s[0]) if t == 0
             else sp.Function(f"mu_{t}")(s[t], a[t]))
        nxt = (st[coords.reward.name] if t == H - 1
               else sp.Function(value_name(t + 1))(s[t + 1]))
        out += w * (nxt - sp.Function(regression_name(coords, t))(s[t], a[t]))
    return out


# ---------------------------------------------------------------------------
# 1. the output: Theorem 3, every stage once, its record, its statements
# ---------------------------------------------------------------------------
def test_f03s_output_is_theorem_3_projected():
    res, m = _h(3)
    assert str(res.raw) == H3_PROJECTED_TEXT
    assert sp.expand(res.raw - theorem3_named(m.trajectory_coordinates())) == 0
    trace = [t["sha256"] for t in res.dependency_contract()["trace"]]
    assert trace[:2] == [H3_LOWERED_SHA, H3_DERIVATIVE_SHA]
    assert res.dependency_contract()["sources"] == ["fixed:pi_e", "law:P"]
    rec = res.tangent_projection
    assert rec["model"] == "M2"
    assert [st["projected_weight"] for st in rec["stages"]] == [
        "rho_0(A0_star, S0_star)", "mu_1(S1_star, A1_star)", "mu_2(S2_star, A2_star)"]
    assert [st["block"] for st in rec["stages"]] == [
        "B(S1 | S0, A0)", "B(S2 | S1, A1)", "B(R | S2, A2)"]
    assert [n["name"] for n in rec["nuisances"]] == ["mu_1", "mu_2"]
    assert [n["definition"] for n in rec["nuisances"]] == [
        "E_P[ρ_0 · ρ_1 | S1, A1]", "E_P[ρ_0 · ρ_1 · ρ_2 | S2, A2]"]
    # the projected output carries no [unverified] statement; the record and the
    # obligations travel as [projection] lines
    assert not any(a.startswith("[unverified]") for a in res.assumptions), res.assumptions
    assert not any("UNPROJECTED" in a for a in res.assumptions)
    text = "\n".join(res.assumptions)
    assert text.count("[projection obligation]") == 6
    assert "definition: mu_2(S2, A2) = E_P[ρ_0 · ρ_1 · ρ_2 | S2, A2]" in text


def test_the_unprojected_expression_is_theorem_1_in_markov_readings():
    """Before the projection: the stage-generic refold followed by M2's almost-sure
    identities -- Theorem 1 with the Markov readings (cumulative weights)."""
    res, m = _h(3)
    c = m.trajectory_coordinates()
    st = {rv.name: rv.star() for rv in c.all_coordinates()}
    s = [st[f"S{t}"] for t in range(3)]
    a = [st[f"A{t}"] for t in range(3)]
    rho = [sp.Function(f"rho_{t}")(a[t], s[t]) for t in range(3)]
    lam = [rho[0], rho[0] * rho[1], rho[0] * rho[1] * rho[2]]
    want = sp.Function("U")(s[0]) - sp.Symbol("psi")
    nxt = [sp.Function("V_1")(s[1]), sp.Function("V_2")(s[2]), st["R"]]
    for t in range(3):
        want += lam[t] * (nxt[t] - sp.Function(f"Q_{t}")(s[t], a[t]))
    assert sp.expand(res.unprojected - want) == 0
    assert res.unprojected != res.raw


@pytest.mark.parametrize("H", [2, 3, 4])
def test_every_stage_is_present_exactly_once(H):
    from autoeif.mdp._identities.stagewise import regression_name, value_name

    res, m = _h(H)
    c = m.trajectory_coordinates()
    assert sp.expand(res.raw - theorem3_named(c)) == 0
    assert len(sp.Add.make_args(sp.expand(res.raw))) == 2 * H + 2
    heads = [type(f).__name__ for f in res.raw.atoms(sp.Function)]
    for t in range(H):
        assert heads.count(regression_name(c, t)) == 1
        assert heads.count(value_name(t)) == 1
        if t:
            assert heads.count(f"mu_{t}") == 1
    assert heads.count("rho_0") == 1 and not any(h.startswith("rho_") and h != "rho_0"
                                                for h in heads)


def test_the_reduction_to_two_stages_is_f02_byte_for_byte():
    """H = 2 through the same generic path is F02's recorded output, byte for byte, as
    is F02's own builder through the corpus module."""
    from autoeif import derive
    from autoeif.symbols import reset_registry
    from benchmarks.literature_eif.specs import F02_finite_h2_mdp

    res, _m = _h(2)
    assert _sha(res.raw) == F02_PROJECTED_SREPR_SHA
    reset_registry()
    b = F02_finite_h2_mdp.CASE.build()
    assert _sha(derive(b.estimand, identities=b.identities).raw) == F02_PROJECTED_SREPR_SHA


@pytest.mark.parametrize("names", [("X", "B", "Y"), ("St", "Ac", "Rw")])
def test_renamed_coordinates_project_identically(names):
    """Renamed coordinates: the same projected form, built from the renamed record; and
    the default output with the names substituted is the renamed one."""
    nS, nA, nR = names
    res, m = _derive(3, name_S=nS, name_A=nA, name_R=nR)
    assert sp.expand(res.raw - theorem3_named(m.trajectory_coordinates())) == 0
    base, m0 = _h(3)
    ren = {rv.star(): sp.Symbol(rv.star().name.replace("S", nS, 1) if rv.name.startswith("S")
                                else rv.star().name.replace("A", nA, 1)
                                if rv.name.startswith("A") else f"{nR}_star", real=True)
           for rv in m0.trajectory_coordinates().all_coordinates()}
    assert str(base.raw.xreplace(ren)) == str(res.raw)


@pytest.mark.parametrize("bad", ["mu_1", "mu_2"])
def test_a_coordinate_named_like_a_projection_head_is_refused(bad):
    """Binder capture of the projection's own heads: a reward named ``mu_2`` would be
    the projection's marginal ratio."""
    from autoeif.mdp._coordinates import CoordinateContractError

    with pytest.raises(CoordinateContractError, match="head"):
        _model(horizon=3, name_R=bad)


def test_the_raw_path_is_not_projected_and_says_so():
    res, _m = _derive(3, rules=False)
    notes = [a for a in res.assumptions if a.startswith("[unverified]")]
    assert len(notes) == 1 and "NOT projected" in notes[0]
    assert getattr(res, "tangent_projection", None) in (None, {})


# ---------------------------------------------------------------------------
# 2. the projection pass: structural refusals at three stages
# ---------------------------------------------------------------------------
def _project(expr, m):
    from autoeif.mdp._projection import project_onto_markov_tangent

    c = m.trajectory_coordinates()
    return project_onto_markov_tangent(expr, c, c.compile_tangent("M2"))


def test_a_misindexed_last_stage_is_not_projected():
    """The last residual weighted by λ_1 (ρ_2 dropped from its weight): stage 1's
    residual then reads (S2, A2, R), outside B(S2 | S1, A1) -- refused, nothing
    projected."""
    from autoeif.mdp._projection import StageStructureError

    res, m = _h(3)
    rho2 = [f for f in res.unprojected.atoms(sp.Function) if type(f).__name__ == "rho_2"][0]
    with pytest.raises(StageStructureError, match="outside the block"):
        _project(res.unprojected.xreplace({rho2: 1}), m)


def test_a_ratio_on_another_stages_coordinates_is_not_projected():
    """Binder capture in the weight: ρ_2 applied to stage 1's coordinates is not the
    compiled λ_2 -- refused."""
    from autoeif.mdp._projection import StageStructureError

    res, m = _h(3)
    c = m.trajectory_coordinates()
    rho2 = [f for f in res.unprojected.atoms(sp.Function) if type(f).__name__ == "rho_2"][0]
    moved = sp.Function("rho_2")(c.action(1).star(), c.state(1).star())
    with pytest.raises(StageStructureError, match="not to stage 2's own coordinates"):
        _project(res.unprojected.xreplace({rho2: moved}), m)


def test_a_dropped_last_stage_is_projected_structurally_and_refuted_numerically():
    """The projection pass checks structure only: with the last stage dropped it still
    projects the two remaining stages -- and the independent oracle refutes the result
    (representation on T_M2 fails), as the numerical lane would."""
    res, m = _h(3)
    terms = [t for t in sp.Add.make_args(sp.expand(res.unprojected))
             if not any(type(f).__name__ == "rho_2" for f in t.atoms(sp.Function))]
    proj = _project(sp.Add(*terms), m)
    assert len(proj.stages) == 2
    L = OracleLaw(markov_law(3))
    phi = L.read_output(proj.projected)
    assert L.represents(phi) is False


def test_a_rewrite_introducing_mu_is_refused_at_three_stages():
    """the two-stage Markov projection's guard at three stages: an identity that introduces μ_2 itself is refused by
    the identity loop on the model-declaring estimand."""
    from autoeif import derive
    from autoeif.identities._core import ModelIdentity
    from autoeif.identities.equality import ProjectionByRewriteRefused

    m = _model(horizon=3)
    c = m.trajectory_coordinates()
    mu2 = sp.Function("mu_2")(c.state(2).star(), c.action(2).star())

    def lam_to_mu(e):
        return e.replace(lambda n: isinstance(n, sp.Function) and type(n).__name__ == "rho_2",
                         lambda n: mu2)
    rule = ModelIdentity.custom(fn=lam_to_mu, description="λ_2 → μ_2 (a renaming)")
    with pytest.raises(ProjectionByRewriteRefused):
        derive(m.estimand, identities=m.identities() + [rule])


def test_the_markov_readings_are_refused_on_the_full_history_model():
    """Model scope at three stages: M2's almost-sure identities (model="M2") on the M1
    estimand are refused."""
    from autoeif import derive
    from autoeif.mdp._identities.markov import markov_bundle

    m = _model(horizon=3, history="full")
    with pytest.raises(Exception, match="M2"):
        derive(m.estimand, identities=m.identities() + markov_bundle(m.trajectory_coordinates()))


# ---------------------------------------------------------------------------
# 3. the independent oracle
# ---------------------------------------------------------------------------
class D:
    """Forward-mode dual numbers over the rationals."""

    __slots__ = ("a", "b")

    def __init__(self, a, b=0):
        self.a, self.b = F(a), F(b)

    @staticmethod
    def c(x):
        return x if isinstance(x, D) else D(x)

    def __add__(self, o):
        o = D.c(o)
        return D(self.a + o.a, self.b + o.b)
    __radd__ = __add__

    def __sub__(self, o):
        o = D.c(o)
        return D(self.a - o.a, self.b - o.b)

    def __mul__(self, o):
        o = D.c(o)
        return D(self.a * o.a, self.a * o.b + self.b * o.a)
    __rmul__ = __mul__

    def __truediv__(self, o):
        o = D.c(o)
        return D(self.a / o.a, (self.b * o.a - self.a * o.b) / (o.a * o.a))


def PIE(a, s):
    """The evaluation policy of the oracle: π^e(1 | 0) = 1/4, π^e(1 | 1) = 2/3."""
    p1 = F(1, 4) if s == 0 else F(2, 3)
    return p1 if a == 1 else 1 - p1


def markov_law(seed, H=3, history=False, rewards=(0, 1)):
    """A strictly positive law on (S0, A0, …, S_{H-1}, A_{H-1}, R) with binary states and
    actions. Markov (π^b_t(a | s_t), p(s_{t+1} | s_t, a_t), p(R | s_T, a_T)) unless
    ``history``, when every factor reads the whole past."""
    rng = random.Random(seed)

    def draw(k):
        w = [F(rng.randint(1, 5)) for _ in range(k)]
        return [x / sum(w) for x in w]
    tables: dict = {}

    def cond(key, k):
        if key not in tables:
            tables[key] = draw(k)
        return tables[key]
    out = {}
    for path in itertools.product(*([(0, 1), (0, 1)] * H), range(len(rewards))):
        m = cond(("s0",), 2)[path[0]]
        for j in range(1, 2 * H):
            t = j // 2
            if j % 2 == 1:                                  # the action a_t
                key = ("a", t, path[:j] if history else (path[j - 1],))
            else:                                           # the state s_t
                key = ("s", t, path[:j] if history else path[j - 2:j])
            m *= cond(key, 2)[path[j]]
        key = ("r", path[:2 * H] if history else path[2 * H - 2:2 * H])
        m *= cond(key, len(rewards))[path[-1]]
        out[tuple(path[:-1]) + (rewards[path[-1]],)] = m
    return out


class OracleLaw:
    """A finite law and Kallus and Uehara's objects computed from their definitions."""

    def __init__(self, law: dict):
        self.law = law
        self.pts = sorted(law)
        self.p = [law[o] for o in self.pts]
        self.n = len(self.pts)
        self.H = (len(self.pts[0]) - 1) // 2

    # -- the policy value from its definition (full histories) -----------------
    def psi(self, w):
        """Ψ = E_{π^e}[R] by backward recursion over full histories, for rational or
        dual cell masses ``w`` (Kallus and Uehara p. 4)."""
        H = self.H
        mass: dict = {}
        rsum: dict = {}
        for o, x in zip(self.pts, w):
            for k in range(1, 2 * H + 1):
                mass[o[:k]] = mass.get(o[:k], 0) + x
            rsum[o[:2 * H]] = rsum.get(o[:2 * H], 0) + x * o[-1]

        def q(h):                                       # h = H_a(t)
            if len(h) == 2 * H:
                return D.c(rsum[h]) / mass[h]
            return sum((D.c(mass[h + (s,)]) / mass[h] * v(h + (s,))
                        for s in (0, 1) if (h + (s,)) in mass), D(0))

        def v(h):                                       # h = H_s(t)
            return sum((q(h + (a,)) * PIE(a, h[-1]) for a in (0, 1) if (h + (a,)) in mass),
                       D(0))
        return sum((D.c(mass[(s,)]) * v((s,)) for s in (0, 1) if (s,) in mass), D(0))

    def E(self, f):
        return sum((p * x for p, x in zip(self.p, f)), F(0))

    def cond(self, f, idx):
        num, den = {}, {}
        for o, p, x in zip(self.pts, self.p, f):
            k = tuple(o[i] for i in idx)
            num[k] = num.get(k, F(0)) + p * x
            den[k] = den.get(k, F(0)) + p
        return [num[tuple(o[i] for i in idx)] / den[tuple(o[i] for i in idx)]
                for o in self.pts]

    # -- the M1 EIF: the point-mass derivative --------------------------------
    @lru_cache(maxsize=None)
    def phi1(self):
        """φ1(o) = d/dt Ψ((1 − t)P + t δ_o) at 0: the nonparametric (M1) gradient."""
        out = []
        for i in range(self.n):
            w = [D(p, (1 if j == i else 0) - p) for j, p in enumerate(self.p)]
            out.append(self.psi(w).b)
        return tuple(out)

    # -- T_M2: an independent block basis --------------------------------------
    def blocks(self):
        H = self.H
        bl = [(0, ())]
        for t in range(H):
            bl.append((2 * t + 1, (2 * t,)))
            bl.append((2 * t + 2, (2 * t, 2 * t + 1)))   # the next state, or R at t = T
        return bl

    @lru_cache(maxsize=None)
    def basis(self):
        out = []
        for child, par in self.blocks():
            groups: dict = {}
            for i, o in enumerate(self.pts):
                groups.setdefault(tuple(o[j] for j in par), {}).setdefault(o[child], []).append(i)
            for pkey, by_val in sorted(groups.items()):
                vals = sorted(by_val)
                tot = sum(self.p[i] for v in vals for i in by_val[v])
                for x in vals[:-1]:
                    px = sum(self.p[i] for i in by_val[x]) / tot
                    out.append(tuple(((F(1) if o[child] == x else F(0)) - px)
                                     if tuple(o[j] for j in par) == pkey else F(0)
                                     for o in self.pts))
        return tuple(out)

    def deriv(self, s):
        return self.psi([D(p, p * x) for p, x in zip(self.p, s)]).b

    def represents(self, phi) -> bool:
        return self.E(phi) == 0 and all(
            self.E([a * b for a, b in zip(phi, s)]) == self.deriv(s) for s in self.basis())

    def project(self, f):
        """Π_{T_M2} f by exact least squares on the block basis (Gram solve over Q)."""
        B = self.basis()
        k = len(B)
        G = [[self.E([x * y for x, y in zip(B[i], B[j])]) for j in range(k)] + [
            self.E([x * y for x, y in zip(B[i], f)])] for i in range(k)]
        for c in range(k):                              # Gauss-Jordan, exact
            piv = next(r for r in range(c, k) if G[r][c] != 0)
            G[c], G[piv] = G[piv], G[c]
            G[c] = [x / G[c][c] for x in G[c]]
            for r in range(k):
                if r != c and G[r][c] != 0:
                    G[r] = [x - G[r][c] * y for x, y in zip(G[r], G[c])]
        coef = [G[i][k] for i in range(k)]
        return tuple(sum((cf * b[j] for cf, b in zip(coef, B)), F(0)) for j in range(self.n))

    def in_tangent(self, f) -> bool:
        return tuple(f) == self.project(f)

    # -- Theorem 3's objects from Kallus and Uehara's Markov definitions ---------------
    def eta(self, t):
        """η_t = π^e(a_t | s_t)/π^b_t(a_t | H_s(t)) with the FULL-history behaviour policy."""
        mass_a, mass_s = {}, {}
        for o, p in zip(self.pts, self.p):
            mass_a[o[:2 * t + 2]] = mass_a.get(o[:2 * t + 2], F(0)) + p
            mass_s[o[:2 * t + 1]] = mass_s.get(o[:2 * t + 1], F(0)) + p
        return [PIE(o[2 * t + 1], o[2 * t]) * mass_s[o[:2 * t + 1]] / mass_a[o[:2 * t + 2]]
                for o in self.pts]

    def lam(self, t):
        out = [F(1)] * self.n
        for k in range(t + 1):
            out = [x * y for x, y in zip(out, self.eta(k))]
        return out

    def markov_objects(self):
        """q_t(s, a), v_t(s) by conditioning on the current state and action only (the
        Markov definitions, Eq. (3)'s alphabet), μ_t = E[λ_t | s_t, a_t]."""
        H, T = self.H, self.H - 1
        q, v = [None] * H, [None] * H
        q[T] = self.cond([F(o[-1]) for o in self.pts], [2 * T, 2 * T + 1])
        for t in range(T, -1, -1):
            vt = {}
            for o, x in zip(self.pts, q[t]):
                vt[(o[2 * t], o[2 * t + 1])] = x
            v[t] = [sum(PIE(a, o[2 * t]) * vt[(o[2 * t], a)] for a in (0, 1))
                    for o in self.pts]
            if t:
                q[t - 1] = self.cond(v[t], [2 * t - 2, 2 * t - 1])
        mu = [self.cond(self.lam(t), [2 * t, 2 * t + 1]) for t in range(H)]
        return q, v, mu

    def phi3(self):
        q, v, mu = self.markov_objects()
        H = self.H
        psi = self.psi(self.p).a
        out = []
        for i, o in enumerate(self.pts):
            x = -psi + v[0][i]
            for t in range(H):
                w = self.eta(0)[i] if t == 0 else mu[t][i]
                nxt = F(o[-1]) if t == H - 1 else v[t + 1][i]
                x += w * (nxt - q[t][i])
            out.append(x)
        return tuple(out)

    # -- AutoEIF's output, its atoms read at the Markov definitions ------------
    def read_output(self, expr, mu_given=None):
        """Evaluate AutoEIF's projected (or a mutated) expression at every support point:
        ``ρ_t(A_t, S_t)`` as η_t, ``Q_t``, ``V_t``, ``U`` at their Markov definitions,
        ``mu_t`` as E[λ_t | S_t, A_t] (or given the coordinates in ``mu_given[t]``),
        ``psi`` as Ψ."""
        q, v, mu = self.markov_objects()
        H = self.H
        if mu_given:
            mu = list(mu)
            for t, idx in mu_given.items():
                mu[t] = self.cond(self.lam(t), idx)
        eta = [self.eta(t) for t in range(H)]
        psi = self.psi(self.p).a
        out = []
        for i, o in enumerate(self.pts):
            vals = {sp.Symbol("psi"): psi}
            for s in expr.free_symbols:
                if s.name == "R_star":
                    vals[s] = F(o[-1])
            for f in expr.atoms(sp.Function):
                name = type(f).__name__
                t = 0 if name == "U" else int(name.split("_")[1])
                vals[f] = {"rho": eta[t][i], "mu": mu[t][i], "Q": q[t][i], "V": v[t][i],
                           "U": v[0][i]}[name.split("_")[0]]
            out.append(F(sp.Rational(expr.xreplace({k: sp.Rational(x) for k, x in
                                                    vals.items()}))))
        return tuple(out)


@lru_cache(maxsize=None)
def oracle(seed):
    return OracleLaw(markov_law(seed))


SEEDS = (3, 7, 12)


@pytest.mark.parametrize("seed", SEEDS)
def test_the_independent_oracle_agrees_with_theorem_3_and_autoeif(seed):
    """At three Markov laws: the projection of the full-history EIF onto T_M2 (exact least
    squares) IS Theorem 3 from the Markov definitions, which IS AutoEIF's output; Theorem
    3 represents the derivative on the basis and lies in T_M2; the full-history EIF does
    not (λ ≠ μ), and its variance is strictly larger."""
    L = oracle(seed)
    phi1, phi3 = L.phi1(), L.phi3()
    assert L.E(phi1) == 0 and L.E(phi3) == 0
    assert L.project(phi1) == phi3
    assert L.represents(phi3) and L.in_tangent(phi3)
    assert L.represents(phi1) and not L.in_tangent(phi1)
    assert phi1 != phi3
    assert L.E([x * x for x in phi3]) < L.E([x * x for x in phi1])
    res, _m = _h(3)
    assert L.read_output(res.raw) == phi3
    assert len(L.basis()) == 19


@pytest.mark.parametrize("seed", SEEDS[:2])
def test_mutants_are_rejected_by_the_oracle(seed):
    """λ kept (the unprojected expression), μ conditioned on the wrong set (E[λ_2 | S2],
    E[λ_2 | S1, A1], E[λ_1 | S1]), a dropped stage, the last weight misindexed: each
    fails representation, membership or centring wherever it differs from Theorem 3."""
    L = oracle(seed)
    res, m = _h(3)
    phi3 = L.phi3()
    c = m.trajectory_coordinates()
    st = {rv.name: rv.star() for rv in c.all_coordinates()}
    mu1 = sp.Function("mu_1")(st["S1"], st["A1"])
    mu2 = sp.Function("mu_2")(st["S2"], st["A2"])
    stage1 = mu1 * (sp.Function("V_2")(st["S2"]) - sp.Function("Q_1")(st["S1"], st["A1"]))
    mutants = {
        "lambda kept": L.read_output(res.unprojected),
        "mu_2 given S2": L.read_output(res.raw, mu_given={2: [4]}),
        "mu_2 given (S1, A1)": L.read_output(res.raw, mu_given={2: [2, 3]}),
        "mu_1 given S1": L.read_output(res.raw, mu_given={1: [2]}),
        "dropped stage 1": L.read_output(sp.expand(res.raw - stage1)),
        "mu_1 at the last stage": L.read_output(res.raw.xreplace({mu2: mu1})),
    }
    for label, phi in mutants.items():
        assert phi != phi3, label
        assert not (L.represents(phi) and L.in_tangent(phi)), label


def test_at_the_eta_one_control_the_projection_is_the_identity():
    """π^b = π^e at every stage: every ratio is 1, λ_t = μ_t, Theorem 1 = Theorem 3 --
    the equality control (it could have failed: the mutant tests show it does where
    λ ≠ μ)."""
    law = {}
    base = markov_law(5)
    # rebuild with the behaviour policy replaced by π^e: reweight each cell by
    # Π_t π^e(a_t | s_t)/π^b_t(a_t | s_t), the Markov behaviour policy of ``base``
    L0 = OracleLaw(base)
    eta = [L0.eta(t) for t in range(3)]
    for i, o in enumerate(L0.pts):
        law[o] = L0.p[i] * eta[0][i] * eta[1][i] * eta[2][i]
    L = OracleLaw(law)
    assert all(x == 1 for t in range(3) for x in L.eta(t))
    assert L.phi1() == L.phi3()


def test_a_non_markov_law_is_refused_by_the_corpus_map_and_the_typed_falsifier():
    """At a history-dependent law the Markov readings are not Kallus and Uehara's objects: F03's
    notation map refuses the law, and the typed falsifier skips every law outside M2 and
    reports ERROR (never a pass). Control: the oracle shows Theorem 3 in Markov readings
    does not represent the derivative there."""
    from benchmarks.literature_eif.specs import F03_finite_h3_mdp as f03
    from benchmarks.literature_eif.specs.F00_rl_common import (
        coords_for_horizon,
        history_trajectory_laws,
    )

    hist = history_trajectory_laws(3, n_laws=1, seed=20261007)[0]
    plan = f03.CASE.numeric_factory()
    obs = next(iter(hist.positive_support()))[0]
    with pytest.raises(ValueError, match="outside the Markov model"):
        plan.atom_values(hist, obs, ())
    # the typed falsifier at three stages, given only that law
    from autoeif.ir import from_sympy
    from autoeif.numeric import DiscreteLaw
    from autoeif.numeric_policy import verify_markov_trajectory_value
    from autoeif.pipeline import _build_and_derive

    spec = typed_spec("mdp")
    coords = coords_for_horizon(3)
    sup = [o for o, _m in hist.positive_support()]
    law = DiscreteLaw(tuple(coords), tuple(tuple(F(o[c]) for c in coords) for o in sup),
                      tuple(F(m) for _o, m in hist.positive_support()), label="history")
    raw, nuis, params, res = _build_and_derive(spec)
    node = from_sympy(raw, nuisance_names=nuis, param_names=params,
                      density_names={f"f_{n}": n for n in spec.model.observation},
                      density_bindings=res.density_bindings)
    out = verify_markov_trajectory_value(spec, node, laws=[law])
    assert out.status == "ERROR" and "outside the declared Markov model M2" in out.reason
    L = OracleLaw(markov_law(9, history=True))
    assert not L.represents(L.phi3())


# ---------------------------------------------------------------------------
# 4. the four-stage structural holdout (tests only; not a corpus case)
# ---------------------------------------------------------------------------
def test_the_four_stage_holdout_projects_with_the_same_generators():
    """H = 4: the same generators and the same pass give Theorem 3's named form (every
    stage once, above), with no [unverified] statement; at a Markov four-stage law it
    equals Theorem 3 from the Markov definitions at every point."""
    res, m = _h(4)
    assert not any(a.startswith("[unverified]") for a in res.assumptions)
    assert [n["name"] for n in res.tangent_projection["nuisances"]] == ["mu_1", "mu_2", "mu_3"]
    L = OracleLaw(markov_law(21, H=4))
    assert L.read_output(res.raw) == L.phi3()


# ---------------------------------------------------------------------------
# 5. the typed kind at three stages (no Lean)
# ---------------------------------------------------------------------------
def typed_spec(model="mdp", stages=None, policy="pe", state_measure="counting"):
    from autoeif.spec import ProblemSpec

    stages = stages or (("S0", "A0", None), ("S1", "A1", None), ("S2", "A2", "R"))
    obs = [n for st in stages for n in st if n is not None]
    s = ProblemSpec.from_dict({
        "estimand": {"kind": "trajectory_policy_value", "stages": [list(x) for x in stages],
                     "policy": policy, "state_measure": state_measure},
        "model": {"kind": model, "observation": obs}})
    s.validate()
    return s


def test_the_typed_kind_accepts_three_stages_and_refuses_four():
    from autoeif.spec import ProblemSpec, SpecError

    for model in ("mdp", "nmdp"):
        typed_spec(model)
    four = {"estimand": {"kind": "trajectory_policy_value",
                         "stages": [["S0", "A0", None], ["S1", "A1", None],
                                    ["S2", "A2", None], ["S3", "A3", "R"]]},
            "model": {"kind": "mdp", "observation": ["S0", "A0", "S1", "A1", "S2", "A2",
                                                     "S3", "A3", "R"]}}
    with pytest.raises(SpecError, match="4 stages"):
        ProblemSpec.from_dict(four).validate()
    with pytest.raises(SpecError, match="3 stages are supported"):
        typed_spec("nonparametric")


@lru_cache(maxsize=None)
def _typed_node(model="mdp"):
    from autoeif.ir import from_sympy
    from autoeif.pipeline import _build_and_derive
    from autoeif.symbols import reset_registry

    reset_registry()
    spec = typed_spec(model)
    raw, nuis, params, res = _build_and_derive(spec)
    return spec, from_sympy(raw, nuisance_names=nuis, param_names=params,
                            density_names={f"f_{n}": n for n in spec.model.observation},
                            density_bindings=res.density_bindings)


def test_the_typed_candidate_is_theorem_1_and_projects_to_theorem_3():
    """The derived IR is the stagewise representer minus the centring atom (exact
    division); the projection replaces λ_1, λ_2 by μ_1, μ_2 and nothing else; a mutated
    candidate is not projected."""
    from autoeif.formal import mdp3_value_codegen as cg
    from autoeif.ir import Add, Const, Mul
    from autoeif.policy_projection import project_markov

    spec, node = _typed_node()
    assert cg.is_stagewise_representer(spec, node)
    proj = project_markov(spec, node)
    assert proj.ok and proj.node == cg.projected_candidate(spec) and proj.dimension == 3
    assert [s["projected_weight"].split(" ")[0] for s in proj.stages] == ["η₀", "μ₁", "μ₂"]
    x = cg.projection_atoms(spec)
    doubled = Add((node, Mul((Const(F(-1)), x["theta"]))))
    assert not cg.is_stagewise_representer(spec, doubled)
    assert not project_markov(spec, doubled).ok


def test_the_typed_falsifier_passes_theorem_3_and_rejects_mutants():
    """At laws of M2 over the policy family, along a full basis of T_M2: the projected
    candidate passes and lies in T_M2; λ kept (the unprojected candidate), μ_2 given S2
    only, and a dropped stage are refuted."""
    from autoeif.formal import mdp3_value_codegen as cg
    from autoeif.ir import Add, CondExp, Const, Mul
    from autoeif.numeric_policy import markov_tangent_result, verify_markov_trajectory_value
    from autoeif.policy_projection import project_markov

    spec, node = _typed_node()
    good = project_markov(spec, node).node
    res = verify_markov_trajectory_value(spec, good)
    assert res.status == "PASS", (res.reason, res.failures[:3])
    assert markov_tangent_result(spec, good).membership == "IN_TANGENT"
    x = cg.projection_atoms(spec)
    assert markov_tangent_result(spec, node).membership == "NOT_IN_TANGENT"
    wrong_mu = CondExp(x["lam2"], ("S2",))
    stage1 = Mul((x["mu1"], Add((Mul((x["f01234"], x["g2"])), Mul((Const(F(-1)), x["q1"]))))))
    dropped = Add((good, Mul((Const(F(-1)), stage1))))
    for label, cand in (("mu_2 given S2", _replace(good, x["mu2"], wrong_mu)),
                        ("dropped stage 1", dropped)):
        r = verify_markov_trajectory_value(spec, cand)
        assert r.status == "FAIL", label


def _replace(node, old, new):
    """Replace every occurrence of the IR node ``old`` by ``new``."""
    import dataclasses

    if node == old:
        return new
    if dataclasses.is_dataclass(node):
        changes = {}
        for f in dataclasses.fields(node):
            v = getattr(node, f.name)
            if isinstance(v, tuple):
                nv = tuple(_replace(a, old, new) if hasattr(a, "serialize") else a for a in v)
            elif hasattr(v, "serialize"):
                nv = _replace(v, old, new)
            else:
                continue
            if nv != v:
                changes[f.name] = nv
        if changes:
            return dataclasses.replace(node, **changes)
    return node


def test_the_typed_pipeline_at_three_stages_without_lean():
    """model 'mdp': projected, numerically verified on T_M2, membership exact; model
    'nmdp': Theorem 1 on all of L²₀, and no Lean route (refused, with a reason)."""
    import tempfile

    from autoeif.pipeline import Verdict, run
    from autoeif.symbols import reset_registry

    for model in ("mdp", "nmdp"):
        reset_registry()
        with tempfile.TemporaryDirectory() as tmp:
            res = run(typed_spec(model), artifact_dir=tmp, skip_formal=True)
        assert res.numerical.status == "PASS", (model, res.numerical.reason)
        assert res.verdict == Verdict.NUMERICALLY_VERIFIED_ONLY, (model, res.verdict)
        if model == "mdp":
            assert res.projected_from_ir and res.tangent.membership == "IN_TANGENT"
    from autoeif.formal.routes import PolicyValueRoute

    spec, node = _typed_node("nmdp")
    assert not PolicyValueRoute().applies(spec, node)
    assert "three stages in the non-Markov model" in PolicyValueRoute().why_not(spec, node)


def test_f03_lifts_to_the_typed_kind_and_aligns():
    """F03's own input lifts to the typed kind at three stages with model 'mdp'; the
    typed (projected) candidate is the DSL output under its own stated definitions."""
    import importlib
    import tempfile

    from autoeif import derive
    from autoeif.lift import align_candidates, lift_dsl_estimand, run_lifted
    from autoeif.symbols import reset_registry

    reset_registry()
    mod = importlib.import_module("benchmarks.literature_eif.specs.F03_finite_h3_mdp")
    b = mod.CASE.build()
    res = derive(b.estimand, identities=b.identities)
    lift = lift_dsl_estimand(b.estimand)
    assert lift.spec_dict["model"]["kind"] == "mdp"
    assert len(lift.spec_dict["estimand"]["stages"]) == 3
    assert any("Markov model M2" in c for c in lift.checks)
    with tempfile.TemporaryDirectory() as tmp:
        pres = run_lifted(lift, skip_formal=True, artifact_dir=tmp)
    assert pres.numerical.status == "PASS" and pres.tangent.membership == "IN_TANGENT"
    align = align_candidates(lift, res.raw, dict(res.density_bindings or {}),
                             pres.candidate_sympy)
    assert align["aligned"], align
    assert any("almost-sure identities" in i for i in align["identities"])


def test_a_three_stage_full_history_problem_is_not_lifted():
    from autoeif.lift import LiftRefused, lift_dsl_estimand

    m = _model(horizon=3, history="full")
    with pytest.raises(LiftRefused, match="Markov model M2"):
        lift_dsl_estimand(m.estimand)


# ---------------------------------------------------------------------------
# 6. the Lean route (MDP3Value.lean)
# ---------------------------------------------------------------------------
def _lean_available():
    from autoeif.formal.config import DEFAULT_CONFIG

    return DEFAULT_CONFIG.available()


lean_available = pytest.mark.skipif(
    not _lean_available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)

_RENAMED = (("X0", "B0", None), ("X1", "B1", None), ("X2", "B2", "Y"))


@lru_cache(maxsize=None)
def _projected(renamed=False):
    """``(spec, projected node)`` for the default or a renamed (counting) spelling."""
    from autoeif.ir import from_sympy
    from autoeif.pipeline import _build_and_derive
    from autoeif.policy_projection import project_markov
    from autoeif.symbols import reset_registry

    reset_registry()
    spec = typed_spec("mdp", stages=_RENAMED, policy="pe") if renamed else typed_spec(
        "mdp", policy="pi_e", state_measure="lebesgue")
    raw, nuis, params, res = _build_and_derive(spec)
    node = from_sympy(raw, nuisance_names=nuis, param_names=params,
                      density_names={f"f_{n}": n for n in spec.model.observation},
                      density_bindings=res.density_bindings)
    proj = project_markov(spec, node)
    assert proj.ok, proj.reason
    return spec, proj.node


def _lean_mutant(which):
    from autoeif.formal import mdp3_value_codegen as cg
    from autoeif.ir import Add, CondExp, Const, Mul

    spec, node = _projected()
    x = cg.projection_atoms(spec)
    m = Const(F(-1))
    if which == "lambda2_kept":
        return spec, _replace(node, x["mu2"], x["lam2"])
    if which == "mu2_given_S2_only":
        return spec, _replace(node, x["mu2"], CondExp(x["lam2"], ("S2",)))
    if which == "dropped_stage1_residual":
        stage1 = Mul((x["mu1"], Add((Mul((x["f01234"], x["g2"])), Mul((m, x["q1"]))))))
        return spec, Add((node, Mul((m, stage1))))
    if which == "double_centring":
        return spec, Add((node, Mul((m, x["theta"]))))
    raise KeyError(which)


KERNEL_MUTANTS = ("lambda2_kept", "mu2_given_S2_only", "dropped_stage1_residual",
                  "double_centring")


def test_the_route_selects_the_three_stage_markov_prelude():
    from autoeif.formal import routes as R

    s, node = _projected()
    route = R.PolicyValueRoute()
    assert route.applies(s, node), route.why_not(s, node)
    art = route.generate(s, node)
    assert "AutoEIF.MarkovTangent.MDP3Value.MDP3DensityLaw" in art.expected_type
    assert "AutoEIF.MarkovTangent.MDP3Value.TM3" in art.expected_type
    assert "TangentAbstract.tangentSpace spec" in art.expected_type
    assert "AutoEIF.MarkovTangent.MDP3Value.mu2 P" in art.candidate_binding[0]
    assert art.scope.candidate_membership == "PROVED"
    assert art.scope.tangent_connection == "PROVED"
    from autoeif.formal.runner import restricted_language_violation

    assert restricted_language_violation(art.source) is None
    for which in KERNEL_MUTANTS:
        assert _lean_mutant(which)[1] != node, which


def _check(art, tmp_path, name, binding=None):
    from autoeif.formal.runner import check_artifact

    return check_artifact(art.source, art.theorem_name, tmp_path / name, timeout=3000,
                          expected_type=art.expected_type,
                          candidate_binding=binding or art.candidate_binding,
                          prelude_pins=getattr(art, "prelude_pins", ()))


@lean_available
@pytest.mark.parametrize("renamed", [False, True], ids=["default", "counting_renamed"])
def test_the_certificate_verifies_bound(renamed, tmp_path):
    from autoeif.formal import routes as R

    s, node = _projected(renamed)
    art = R.PolicyValueRoute().generate(s, node)
    res = _check(art, tmp_path, "c.lean")
    assert res.status == "VERIFIED", res.to_dict()
    assert res.type_checked and res.candidate_bound and res.derivative_bound
    assert set(res.axioms) <= {"propext", "Classical.choice", "Quot.sound"}


@lean_available
@pytest.mark.parametrize("which", KERNEL_MUTANTS)
def test_a_wrong_candidate_is_rejected_by_the_kernel(which, tmp_path):
    from autoeif.formal import routes as R

    s, cand = _lean_mutant(which)
    art = R.PolicyValueRoute().generate(s, cand)
    res = _check(art, tmp_path, f"{which}.lean")
    assert res.status == "PROOF_FAILED", (which, res.to_dict())


@lean_available
def test_a_tampered_derivative_binding_is_refused(tmp_path):
    from autoeif.formal import routes as R

    s, node = _projected()
    art = R.PolicyValueRoute().generate(s, node)
    b = list(art.candidate_binding)
    b[1] = b[1].replace("(_root_.innerSL ℝ", "(2 : ℝ) • (_root_.innerSL ℝ", 1)
    assert tuple(b) != art.candidate_binding
    res = _check(art, tmp_path, "tamper.lean", binding=tuple(b))
    assert res.status == "REJECTED", res.to_dict()
    assert "binding does not match" in res.reason and "BINDS-ERROR" in res.reason, res.reason


def test_the_witness_includes_the_prelude_byte_for_byte_and_no_sorry():
    import re
    from pathlib import Path

    proofs = Path(__file__).resolve().parents[1] / "lean" / "proofs"
    prelude = (proofs / "MDP3Value.lean").read_text(encoding="utf-8")
    witness = (proofs / "MDP3ValueWitness.lean").read_text(encoding="utf-8")
    assert witness.startswith(prelude)
    tail = witness[len(prelude):]
    assert not any(ln.startswith("import ") for ln in tail.splitlines())
    for name in ("witness_law", "witness_lambda_ne_mu", "witness_lambda2_ne_mu2",
                 "witness_projection_nontrivial", "witness_strict", "witness_isEIF",
                 "witness_isEIF_qmd", "nonMarkov_counterexample"):
        assert f"theorem {name}" in tail, name
    for src in (prelude, tail):
        code = re.sub(r"/-.*?-/", " ", src, flags=re.S)
        code = re.sub(r"--[^\n]*", " ", code)
        for bad in ("sorry", "admit", "native_decide"):
            assert not re.search(rf"(?<![A-Za-z_]){bad}(?![A-Za-z_])", code), bad
        assert not re.search(r"^\s*axiom\s", code, re.M)
        assert not re.search(r"^\s*omit\s", code, re.M)


@lean_available
def test_the_witness_compiles_with_standard_axioms(tmp_path):
    from pathlib import Path

    from autoeif.formal.runner import STANDARD_AXIOMS, check_artifact, parse_axioms

    proofs = Path(__file__).resolve().parents[1] / "lean" / "proofs"
    source = (proofs / "MDP3ValueWitness.lean").read_text(encoding="utf-8")
    res = check_artifact(source, "AutoEIF.MDP3ValueWitness.witness_law",
                         tmp_path / "witness.lean", timeout=3000)
    assert res.status == "VERIFIED", f"{res.status} — {res.reason}\n{res.stderr}"
    out = (res.stdout or "") + "\n" + (res.stderr or "")
    for thm in WITNESS_THEOREMS:
        axioms = parse_axioms(out, thm)
        assert axioms is not None and set(axioms) <= STANDARD_AXIOMS, (thm, axioms)


#: The witness file's statements: MDP3DensityLaw inhabited at the
#: NON-degenerate three-stage Markov law, λ_t ≠ μ_t at both stages, the
#: projection nontrivial, the variance gap strict, both headlines instantiated, and the
#: library's non-Markov counterexample.
WITNESS_THEOREMS = ("AutoEIF.MDP3ValueWitness.witness_law",
                    "AutoEIF.MDP3ValueWitness.witness_lambda_ne_mu",
                    "AutoEIF.MDP3ValueWitness.witness_lambda2_ne_mu2",
                    "AutoEIF.MDP3ValueWitness.witness_projection_nontrivial",
                    "AutoEIF.MDP3ValueWitness.witness_strict",
                    "AutoEIF.MDP3ValueWitness.witness_isEIF",
                    "AutoEIF.MDP3ValueWitness.witness_isEIF_qmd",
                    "AutoEIF.MDPWitness.nonMarkov_counterexample")


@lean_available
def test_f03_reaches_a_bound_certificate_through_the_lift():
    import importlib
    import tempfile

    from autoeif.lift import lift_dsl_estimand, run_lifted
    from autoeif.pipeline import Verdict
    from autoeif.symbols import reset_registry

    reset_registry()
    mod = importlib.import_module("benchmarks.literature_eif.specs.F03_finite_h3_mdp")
    lift = lift_dsl_estimand(mod.CASE.build().estimand)
    with tempfile.TemporaryDirectory() as tmp:
        pres = run_lifted(lift, skip_formal=False, artifact_dir=tmp)
    f = pres.formal
    assert f is not None and f.status == "VERIFIED", getattr(f, "to_dict", lambda: f)()
    assert pres.verdict == Verdict.FORMALLY_VERIFIED, (pres.verdict, pres.warnings)
    assert f.candidate_bound and f.derivative_bound
    assert pres.tangent.membership == "IN_TANGENT"


# ---------------------------------------------------------------------------
# 7. the evaluator memo and the copied library
# ---------------------------------------------------------------------------
def test_the_evaluator_memo_is_bound_to_one_law():
    """The optional exact memo returns the uncached values, and refuses to serve a
    second law, other parameters or other nuisances (it would return the first law's
    conditional expectations)."""
    from autoeif.ir import CondExp, Expectation, Mul, Obs
    from autoeif.numeric import DiscreteLaw, eval_ir

    coords = ("X", "Y")
    pts = ((F(0), F(1)), (F(0), F(3)), (F(1), F(2)), (F(1), F(5)))
    law1 = DiscreteLaw(coords, pts, (F(1, 4),) * 4, label="one")
    law2 = DiscreteLaw(coords, pts, (F(1, 2), F(1, 6), F(1, 6), F(1, 6)), label="two")
    node = Mul((CondExp(Obs("Y"), ("X",)), Expectation(Obs("Y"))))
    for law in (law1, law2):
        memo: dict = {}
        for pt in pts:
            o = dict(zip(coords, pt))
            assert eval_ir(node, o, law, cache=memo) == eval_ir(node, o, law)
    memo = {}
    eval_ir(node, dict(zip(coords, pts[0])), law1, cache=memo)
    with pytest.raises(ValueError, match="another law"):
        eval_ir(node, dict(zip(coords, pts[0])), law2, cache=memo)
    with pytest.raises(ValueError, match="another law"):
        eval_ir(node, dict(zip(coords, pts[0])), law1, params={"t": F(1)}, cache=memo)


def test_the_markov_tangent_library_is_the_two_stage_files_verbatim():
    """MDP3Value.lean (and its witness) carry the Markov-tangent library block of
    MDP2Value.lean byte for byte -- from its header to the end of the attainability
    section, before MDP2's own instance."""
    from pathlib import Path

    proofs = Path(__file__).resolve().parents[1] / "lean" / "proofs"
    m2 = (proofs / "MDP2Value.lean").read_text(encoding="utf-8")
    start = m2.index("/-!\n# Kallus–Uehara M2: tangent-space geometry and the Markov projection")
    end = m2.index("/-! # The H = 2 instance: JMLR M2 at `T = 1`")
    block = m2[start:end].rstrip()
    assert len(block.splitlines()) > 2500
    for name in ("MDP3Value.lean", "MDP3ValueWitness.lean"):
        assert block in (proofs / name).read_text(encoding="utf-8"), name


# ------------------------------------------------- Markov-form (textbook) atoms

def _markov_form3(which):
    """The projected candidate with atoms in the TEXTBOOK (Markov-conditional) spelling:
    ``μ_t = E[g | (A_t, S_t)]`` with the ratio product flattened (either pair order) and
    ``E[R | (A2, S2)]`` for ``q2(H_a2)``; plus mutants that must stay refused."""
    from autoeif.formal import mdp3_value_codegen as cg
    from autoeif.ir import CondExp, Mul, Pow

    spec, node = _projected()
    x = cg.projection_atoms(spec)
    flat1 = Mul((Pow(x["f01"], -1), Pow(x["f0123"], -1), x["f0"], x["f012"], x["pe0"],
                 x["pe1"]))
    flat2 = Mul((Pow(x["f01"], -1), Pow(x["f0123"], -1), Pow(x["f012345"], -1), x["f0"],
                 x["f012"], x["f01234"], x["pe0"], x["pe1"], x["pe2"]))
    q2m = CondExp(x["R"], ("A2", "S2"))
    forms = {
        "mu_flat_AS": _replace(_replace(node, x["mu1"], CondExp(flat1, ("A1", "S1"))),
                               x["mu2"], CondExp(flat2, ("A2", "S2"))),
        "mu_flat_SA": _replace(_replace(node, x["mu1"], CondExp(flat1, ("S1", "A1"))),
                               x["mu2"], CondExp(flat2, ("S2", "A2"))),
        "q2_markov": _replace(node, x["q2"], q2m),
        "all": _replace(_replace(_replace(node, x["mu1"], CondExp(flat1, ("A1", "S1"))),
                                 x["mu2"], CondExp(flat2, ("A2", "S2"))), x["q2"], q2m),
        "mu2_flat_given_S2_only": _replace(node, x["mu2"], CondExp(flat2, ("S2",))),
        "mu2_flat_is_lam1": _replace(node, x["mu2"], CondExp(flat1, ("A2", "S2"))),
    }
    out = forms[which]
    assert out != node, which
    return spec, out


MARKOV_FORMS3 = ("mu_flat_AS", "mu_flat_SA", "q2_markov", "all")
MARKOV_FORM_MUTANTS3 = ("mu2_flat_given_S2_only", "mu2_flat_is_lam1")


def test_markov_form_atoms_are_read_for_the_proof_and_bound_literally_at_three_stages():
    from autoeif.formal import mdp3_value_codegen as cg
    from autoeif.formal import routes as R

    s, node = _markov_form3("all")
    plan = cg.binding_plan(s, node)
    assert plan is not None
    assert [w for _, w in plan["mu_nodes"]] == ["mu2", "mu1"] or \
        [w for _, w in plan["mu_nodes"]] == ["mu1", "mu2"]
    assert len(plan["q_nodes"]) == 1
    art = R.PolicyValueRoute().generate(s, node)
    binding = art.candidate_binding[0]
    assert "MeasurableSpace.comap" in binding
    assert ".mu1 P" not in binding and ".mu2 P" not in binding
    assert "mu1_of_pair_AS" in art.source and "mu2_of_pair_AS" in art.source
    assert "q2_markov_pair_AS" in art.source and "filter_upwards [hq0]" in art.source
    s, node = _markov_form3("mu_flat_SA")
    src = R.PolicyValueRoute().generate(s, node).source
    assert "mu1_of_pair_SA" in src and "mu2_of_pair_SA" in src
    s, own = _projected()
    plan = cg.binding_plan(s, own)
    assert plan is not None and plan["mu_nodes"] == [] and plan["q_nodes"] == []
    for which in MARKOV_FORM_MUTANTS3:
        s, bad = _markov_form3(which)
        assert cg.binding_plan(s, bad) is None, which


@lean_available
@pytest.mark.parametrize("which", MARKOV_FORMS3)
def test_a_markov_form_candidate_certifies_at_three_stages(which, tmp_path):
    from autoeif.formal import routes as R

    s, node = _markov_form3(which)
    art = R.PolicyValueRoute().generate(s, node)
    res = _check(art, tmp_path, f"{which}.lean")
    assert res.status == "VERIFIED", (which, res.to_dict())
    assert res.type_checked and res.candidate_bound and res.derivative_bound
    assert set(res.axioms) <= {"propext", "Classical.choice", "Quot.sound"}


@lean_available
@pytest.mark.parametrize("which", MARKOV_FORM_MUTANTS3)
def test_a_markov_form_mutant_is_rejected_by_the_kernel_at_three_stages(which, tmp_path):
    from autoeif.formal import routes as R

    s, node = _markov_form3(which)
    art = R.PolicyValueRoute().generate(s, node)
    res = _check(art, tmp_path, f"{which}.lean")
    assert res.status == "PROOF_FAILED", (which, res.to_dict())
