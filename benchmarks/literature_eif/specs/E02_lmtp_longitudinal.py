"""E02 — LMTP over two time points (τ = 2), through the sequential-intervention constructor.

Díaz, Williams, Hoffman & Schenck, JASA 118(542):846-857, 2023
(arXiv:2006.01366v4), **Theorem 1** (the sequential-regression identification)
and **Theorem 2** (the EIF ``φ_1(Z) − θ``):

    m_{τ+1} = Y,   m_t(a_t,h_t) = E[m_{t+1}(A^d_{t+1}, H_{t+1}) | A_t=a_t, H_t=h_t],
    θ = E[m_1(A^d_1, L_1)],
    φ_t(z) = Σ_{s=t}^{τ} (Π_{k=t}^{s} r_k(a_k,h_k)) {m_{s+1}(a^d_{s+1}, h_{s+1})
             − m_s(a_s,h_s)} + m_t(a^d_t, h_t).

How the row is stated
---------------------
``build`` states Theorem 1's recursion through the public constructor
``autoeif.sequential_intervention_model``: two stages ``(L_t, A_t)``, the
terminal outcome and the LMTP ``d(a, l) = 1{l = 1} + 1{l = 0} a`` at each stage.
The constructor emits the sequential regressions ``m_1``, ``m_2`` and the
treatment mechanisms ``g_1``, ``g_2`` as parameterised nuisances, and nothing is
unrolled by hand.

How layers 1-3 are attempted
----------------------------------
The reference is Theorem 2 at τ = 2 in the constructor's own named nuisances
(``references.E_modern.E02_REFERENCE``), written on the four exposure cells so
every denominator is that cell's ``g_t``. There is no notation map; the
comparison declares one generic identity, ``compare.declared_conditional_means``,
which names the derivation's remaining conditional-mean atoms by the
registered definitions (the pseudo-outcome pieces of ``m_1``, the propensity
``E[A_t | H_t] = g_t(1, H_t)`` and the density heads through ``g_t``), using
only definitions, the binary support of every coordinate (a pmf on {0, 1}
sums to one) and linearity. An atom it cannot name stays in place.

One transcription decision, stated
----------------------------------
The source defines ``a_t^d`` recursively as ``d(a_t, h_t^d)`` with the *shifted*
history ``h_t^d = (ā^d_{t-1}, l̄_t)``, but writes ``m_{s+1}(a^d_{s+1}, h_{s+1})``
inside φ with the *observed* history ``h_{s+1}``; the reference follows the
paper's φ (observed history). For THIS policy the choice cannot matter:
``d(a_t, h_t)`` reads only ``(a_t, l_t)``, so ``d(a_t, h^d_t) = d(a_t, h_t)``
everywhere, and the only cell where ``a^d_1 ≠ a_1`` is ``(L1, A1) = (1, 0)``,
where ``r_1 = 0``. So the two readings give the same influence-function value
at every support point (checked exactly on both corpus laws by
``test_modified_treatment_policy_longitudinal.py::test_history_readings_coincide``).
The benchmark therefore cannot distinguish the readings; it does not claim to.
"""
from __future__ import annotations

from fractions import Fraction

from ..harness.case import DslBundle, NumericPlan, SymbolicPlan, case
from ..harness.dgp import centred
from .E00_common import small_denominator_laws

COORDS = ("L1", "A1", "L2", "A2", "Y")


def d(a: int, lv: int) -> int:
    """The LMTP: treat everyone with l_t = 1, leave the natural value otherwise.

    Depends on the natural value of treatment (through ``a``) and on the
    history (through ``l``), which is what makes it an LMTP rather than a static
    or covariate-only rule. It is a discrete exposure, so Theorem 2 case (i)
    applies and ``g^d_t(a_t|h_t) = Σ_s 1{d(s,h_t) = a_t} g_t(s|h_t)``.
    """
    return 1 if lv == 1 else a


def _numeric() -> NumericPlan:
    # Support order (L1, A1, L2, A2, Y) in itertools.product order: 2^5 = 32.
    laws = small_denominator_laws(
        list(COORDS), {c: [0, 1] for c in COORDS},
        [[3, 5, 2, 6, 4, 1, 5, 3, 2, 7, 3, 4, 6, 2, 5, 3,
          4, 2, 6, 3, 5, 7, 1, 4, 3, 6, 2, 5, 4, 3, 7, 2],
         [5, 2, 6, 3, 1, 7, 2, 4, 5, 3, 6, 2, 3, 5, 4, 6,
          2, 4, 3, 7, 5, 2, 6, 3, 4, 5, 2, 6, 7, 3, 2, 5]])

    def p(law, **c) -> Fraction:
        return law.marginal_prob(c)

    def m2(law, a2, a1, l1, l2) -> Fraction:
        """m_2(a_2, h_2) = E[Y | A_2=a_2, H_2=(a_1,l_1,l_2)]."""
        return law.cond_expect(
            lambda o: o["Y"],
            lambda o: (o["A2"] == a2 and o["A1"] == a1
                       and o["L1"] == l1 and o["L2"] == l2))

    def g2d(law, a2, a1, l1, l2) -> Fraction:
        """g^d_2(a_2 | h_2) = Σ_s 1{d(s,l_2) = a_2} g_2(s | h_2)."""
        denom = p(law, A1=a1, L1=l1, L2=l2)
        return sum((p(law, A1=a1, L1=l1, L2=l2, A2=s) / denom
                    for s in (0, 1) if d(s, l2) == a2), Fraction(0))

    def g1d(law, a1, l1) -> Fraction:
        denom = p(law, L1=l1)
        return sum((p(law, L1=l1, A1=s) / denom
                    for s in (0, 1) if d(s, l1) == a1), Fraction(0))

    def r2(law, a2, a1, l1, l2) -> Fraction:
        return (g2d(law, a2, a1, l1, l2)
                / (p(law, A1=a1, L1=l1, L2=l2, A2=a2) / p(law, A1=a1, L1=l1, L2=l2)))

    def r1(law, a1, l1) -> Fraction:
        return g1d(law, a1, l1) / (p(law, L1=l1, A1=a1) / p(law, L1=l1))

    def m2_shifted(law, a1, l1, l2) -> Fraction:
        """E[m_2(A^d_2, H_2) | H_2] = Σ_{a2} m_2(a_2,h_2) g^d_2(a_2|h_2)."""
        return sum((m2(law, a2, a1, l1, l2) * g2d(law, a2, a1, l1, l2)
                    for a2 in (0, 1)), Fraction(0))

    def m1(law, a1, l1) -> Fraction:
        """m_1(a_1, l_1) = E[m_2(A^d_2, H_2) | A_1=a_1, L_1=l_1]."""
        denom = p(law, L1=l1, A1=a1)
        return sum((p(law, L1=l1, A1=a1, L2=l2) / denom
                    * m2_shifted(law, a1, l1, l2)
                    for l2 in (0, 1)), Fraction(0))

    def psi(law) -> Fraction:
        """θ = E[m_1(A^d_1, L_1)] = E[Σ_{a1} m_1(a_1,L_1) g^d_1(a_1|L_1)]."""
        return sum((p(law, L1=l1) * m1(law, a1, l1) * g1d(law, a1, l1)
                    for l1 in (0, 1) for a1 in (0, 1)), Fraction(0))

    def phi_ref(law, o) -> Fraction:
        """φ_1(z) − θ, the τ = 2 telescoping sum of Theorem 2."""
        l1, a1, l2, a2, y = (o["L1"], o["A1"], o["L2"], o["A2"], Fraction(o["Y"]))
        w1 = r1(law, a1, l1)
        w2 = w1 * r2(law, a2, a1, l1, l2)
        # s = 1: m_2 at the SHIFTED OBSERVED exposure d(a_2,h_2), not averaged
        # over the exposure law. Averaging also gives E[phi] = 0 by the tower
        # property, so mean-zero alone does not distinguish the two; the von
        # Mises check does, and it rejects the averaged version.
        return (w1 * (m2(law, d(a2, l2), a1, l1, l2) - m1(law, a1, l1))
                + w2 * (y - m2(law, a2, a1, l1, l2))
                + m1(law, d(a1, l1), l1)
                - psi(law))

    def tangent_scores(law):
        return [
            centred(law, lambda o: Fraction(o["Y"]) * Fraction(o["A2"])),
            centred(law, lambda o: Fraction(o["A1"]) * Fraction(o["L2"])),
        ]

    return NumericPlan(
        laws=laws, psi=psi, phi_ref=phi_ref, atom_values=None,
        tangent_scores=tangent_scores, point_mass_path_legal=True,
        approximation_note=(
            "Base plan: the reference self-check of the transcribed two-step "
            "telescoping EIF (E_P[phi] = 0 and the von Mises derivative identity "
            "on two laws). The registered CASE uses _numeric_with_atoms, which "
            "also evaluates AutoEIF's output atom by atom."
        ),
    )


def build() -> DslBundle:
    """The recursion of Theorem 1, stated through the public constructor.

    ``autoeif.sequential_intervention_model`` takes the stages, the terminal
    outcome and the intervention maps ``d_t(a_t, h_t)`` and emits the
    sequential regression ``m_t`` as parameterised nuisances with the next
    stage's regression called inside at the intervened action. Nothing here
    is unrolled by hand and nothing is specific to ``tau = 2``: the same call
    with three stages builds the ``tau = 3`` parameter.
    """
    from autoeif import RV, Stage, sequential_intervention_model

    L1 = RV("L1", continuous=False)
    A1 = RV("A1", continuous=False)
    L2 = RV("L2", continuous=False)
    A2 = RV("A2", continuous=False)
    Y = RV("Y", continuous=True)

    def lmtp(t):
        # d(a, l) = 1 if l == 1 else a, as an expression valued in {0, 1}.
        return lambda a, h, t=t: h[f"L{t}"] + (1 - h[f"L{t}"]) * a

    model = sequential_intervention_model(
        stages=[Stage(covariates=(L1,), action=A1, intervention=lmtp(1)),
                Stage(covariates=(L2,), action=A2, intervention=lmtp(2))],
        outcome=Y)
    return DslBundle(estimand=model.estimand, nuisances=model.nuisances)


def _atom_values_factory():
    """Give the named stage objects their meaning under the law.

    ``m_t(a)`` is the sequential regression at level ``a`` given the history
    read from the enclosing scope; ``g_t(a)`` the treatment mechanism. Both
    are computed from the paper's own definitions in ``_numeric`` (independent
    of AutoEIF) so that the identification is checkable line by line.
    """
    from .E00_common import FiniteEvaluator

    def atom_values(law, o, atoms):
        def p(**c):
            return law.marginal_prob(c)

        def hist(args, sc, names):
            # explicit history arguments follow the level, in `given` order;
            # a bare call reads the history from the enclosing scope
            if len(args) > 1:
                return dict(zip(names, (int(a) for a in args[1:])))
            return {n: sc[n] for n in names}

        def m2(args, sc):
            h = hist(args, sc, ("L1", "A1", "L2"))
            return law.cond_expect(
                lambda oo: oo["Y"],
                lambda oo: (oo["A2"] == int(args[0]) and oo["A1"] == h["A1"]
                            and oo["L1"] == h["L1"] and oo["L2"] == h["L2"]))

        def g2d_at(a2, a1, l1, l2):
            denom = p(A1=a1, L1=l1, L2=l2)
            return sum((p(A1=a1, L1=l1, L2=l2, A2=s) / denom
                        for s in (0, 1) if d(s, l2) == a2), Fraction(0))

        def m1(args, sc):
            a1, l1 = int(args[0]), hist(args, sc, ("L1",))["L1"]
            denom = p(L1=l1, A1=a1)
            total = Fraction(0)
            for l2 in (0, 1):
                inner = sum((m2([a2], {"A1": a1, "L1": l1, "L2": l2}) * g2d_at(a2, a1, l1, l2)
                             for a2 in (0, 1)), Fraction(0))
                total += p(L1=l1, A1=a1, L2=l2) / denom * inner
            return total

        def g1(args, sc):
            h = hist(args, sc, ("L1",))
            return p(L1=h["L1"], A1=int(args[0])) / p(L1=h["L1"])

        def g2(args, sc):
            h = hist(args, sc, ("L1", "A1", "L2"))
            return (p(A1=h["A1"], L1=h["L1"], L2=h["L2"], A2=int(args[0]))
                    / p(A1=h["A1"], L1=h["L1"], L2=h["L2"]))

        return FiniteEvaluator(law, o, functions={"m_1": m1, "m_2": m2, "g_1": g1, "g_2": g2}).mapping(atoms)

    return atom_values


def _symbolic() -> SymbolicPlan:
    from ..harness.compare import declared_conditional_means
    from ..references import E_modern as ref

    # No notation map and no alphabet: atoms are interpreted by the declared
    # identity against the problem's own definitions (module docstring).
    return SymbolicPlan(
        reference=ref.E02_REFERENCE,
        notation_map={},
        alphabet=[],
        reference_centered=ref.E02_CENTERED,
        psi_symbol=ref.E02_THETA,
        extra_identities=[declared_conditional_means(
            binary=("L1", "A1", "L2", "A2"), psi=ref.E02_THETA)],
    )


CASE = case(
    benchmark_id="E02_lmtp_longitudinal",
    surface="dsl",
    build=build,
    symbolic_factory=lambda: _symbolic(),
    numeric_factory=lambda: _numeric_with_atoms(),
)


def _numeric_with_atoms() -> NumericPlan:
    plan = _numeric()
    return NumericPlan(
        laws=plan.laws, psi=plan.psi, phi_ref=plan.phi_ref,
        atom_values=_atom_values_factory(), tangent_scores=plan.tangent_scores,
        point_mass_path_legal=plan.point_mass_path_legal,
        approximation_note=(
            "AutoEIF's output is interpreted atom by atom under the exact finite "
            "law by specs/E00_common.FiniteEvaluator (the alphabet-free layer); "
            "the reference is Theorem 2 transcribed independently."
        ),
    )
