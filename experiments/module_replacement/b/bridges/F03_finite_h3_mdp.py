"""Bridge F03_finite_h3_mdp: reference alphabet -> kernel SymPy (lifted spec, kind trajectory_policy_value, stages
(S0, A0), (S1, A1), (S2, A2, R); model kind mdp = Markov model M_2; policy pi_e known)."""

DOC = r"""
Sources read: grading/refs/F03_finite_h3_mdp.py (atoms, oracle `_atoms`); the system's run on the reference problem
(candidate before and after projection, DensityBinding table).
Definition-first map (PRIMARY), the three-stage analogue of the F02 bridge.  Uniform rules:
  (i)  int pi_e(a|s) g(s,a) sigma(da) := E[g(S_t,A_t) pi_e(A_t|S_t)/pi_b(A_t|S_t) | S_t]  (exact change of measure);
  (ii) 1/pi_b(A_t|S_t) := E[f_{H_t}/f_{H_t,A_t} | A_t, S_t], t = 1, 2  (exact identity, see INV_PB*_M below);
  (iii) TARGET atom -> the kernel's own centring term.

atom  kernel text (dummy form; "@obs" = conditioning arguments starred)       definition
R     R_star
eta0  f_S0*pi_e(A0,S0)/f_S0_A0  @obs                                           pi^e_0/pi^b_0(A0|S0)
eta1  pi_e(A1,S1)*E[f3/f4 | A1,S1]  @obs                                       pi^e_1/pi^b_1(A1|S1)     (rule ii)
eta2  pi_e(A2,S2)*E[f5/f6 | A2,S2]  @obs                                       pi^e_2/pi^b_2(A2|S2)     (rule ii)
q2    E[R | A2,S2]  @obs                                                       E[R|S2,A2]
v2    E[ q2 * eta2 | S2 ]  @obs                                                int pi^e_2 q_2           (rule i)
q1    E[ v2(S2) | A1,S1 ]  @obs                                                E[v_2(S2)|S1,A1]
v1    E[ q1 * eta1 | S1 ]  @obs                                                int pi^e_1 q_1           (rule i)
q0    E[ v1(S1) | A0,S0 ]  @obs                                                E[v_1(S1)|S0,A0]
v0    E[ q0 * eta0 | S0 ]  @obs                                                int pi^e_0 q_0           (rule i)
w1    E[ eta0 | S1 ]  @obs                                                     E[eta0|S1]
w2    E[ eta0*eta1 | S2 ]  @obs                                                E[eta0 eta1|S2]
w2b   E[ eta1 | S2 ]  @obs                                                     E[eta1|S2]   (wrong-only)
mu1   eta1 * w1 ;  mu2 = eta2 * w2                                             definitions
qb0   E[R | A0,S0] ; qb1 = E[R | A1,S1]  @obs                                  behaviour regressions (wrong-only)
vb0   E[ qb0 * eta0 | S0 ] ; vb1 = E[ qb1 * eta1 | S1 ]  @obs                  (rule i; wrong-only)
psi   Expectation(R*f1*f3*f5*pi_e(A0,S0)*pi_e(A1,S1)*pi_e(A2,S2)/(f2*f4*f6))   kernel's own centring term (rule iii)

VARIANT "idiom": the atoms that occur as subterms of the kernel's own projected candidate, written exactly as the
kernel writes them (history-conditional regressions and IPW blocks: q2 = E[R|H2,A2], v2 = f5*E[R pi_e/f6|H2],
q1 = E[E[R pi_e/f6|H2] f5 | H1,A1], v1 = f3*E[E[R pi_e/f6|H2] f5 pi_e/f4 | H1], q0 = E[R eta1^h eta2^h | S0,A0],
v0 = f1*E[R f3 f5 pi_e pi_e pi_e/(f2 f4 f6) | S0], mu1 = E[eta0 eta1^h | A1,S1], mu2 = E[eta0 eta1^h eta2^h | A2,S2]).
They equal the Markov-conditional definitions almost surely at every law of M_2, but differ off the model.
No CELLS (R is the only observed atom).
"""

# ---- kernel-SymPy text fragments (same block in the F02/F03/F05 bridges; kept inline so each bridge is one file)
# Kernel heads (the system's run on the reference problem, DensityBinding table): pi_e(a, s) the known evaluation
# policy; f_S0, f_S0_A0, f_S0_A0_S1, f_S0_A0_S1_A1, (f_.._S2, f_.._S2_A2): joint densities of the history prefixes.
# Dummy (integrated) coordinates are bare names; star() turns a dummy-form text into the at-the-observation form.
import re

F1, F2 = "f_S0(S0)", "f_S0_A0(S0, A0)"
F3, F4 = "f_S0_A0_S1(S0, A0, S1)", "f_S0_A0_S1_A1(S0, A0, S1, A1)"
F5, F6 = "f_S0_A0_S1_A1_S2(S0, A0, S1, A1, S2)", "f_S0_A0_S1_A1_S2_A2(S0, A0, S1, A1, S2, A2)"
#: eta_0 = pi_e(A0|S0)/pi_b(A0|S0), pi_b(a|s) = f_S0_A0/f_S0 (literal).
ETA0 = f"{F1}*pi_e(A0, S0)/{F2}"
#: history ratios pi_e(A_t|S_t)/pi_b(A_t|H_t), pi_b(A_t|H_t) = f_{H_t,A_t}/f_{H_t} (literal).
ETA1_H = f"pi_e(A1, S1)*{F3}/{F4}"
ETA2_H = f"pi_e(A2, S2)*{F5}/{F6}"
#: 1/pi_b(A_t | S_t) (the MARKOV behaviour probability) = E[1/pi_b(A_t|H_t) | A_t, S_t]: exact at every law with
#: pi_b(A_t|H_t) > 0  (sum_h P(h|a,s)/P(a|h) = sum_h P(h|s)/P(a|s) = 1/P(a|s)).  The IR has no other way to write
#: P(A_t = a | S_t = s): KroneckerDelta between two non-literals, and a held A_t* inside an expectation that
#: integrates A_t, are both refused.
INV_PB1_M = f"Expectation({F3}/{F4}, A1, S1)"
INV_PB2_M = f"Expectation({F5}/{F6}, A2, S2)"
ETA1_M = f"pi_e(A1, S1)*{INV_PB1_M}"
ETA2_M = f"pi_e(A2, S2)*{INV_PB2_M}"
_COORD = re.compile(r"\b(S0|A0|S1|A1|S2|A2|R)\b")


def star(text):
    """Dummy-form text -> at the observation. Only for texts WITHOUT an Expectation (inside one, the conditioning
    arguments are starred by Eat() and the body stays in dummies)."""
    assert "Expectation" not in text
    return _COORD.sub(lambda m: m.group(1) + "_star", text)


def E(body, *given):
    """E[body | given] as a function of dummies (for nesting)."""
    return "Expectation(" + ", ".join((body,) + given) + ")"


def Eat(body, *given):
    """E[body | given] evaluated at the observation."""
    return "Expectation(" + ", ".join((body,) + tuple(g + "_star" for g in given)) + ")"
# ---- end of shared fragments

_Q2 = E("R", "A2", "S2")
_V2 = E(f"{_Q2}*{ETA2_M}", "S2")
_Q1 = E(_V2, "A1", "S1")
_V1 = E(f"{_Q1}*{ETA1_M}", "S1")
_Q0 = E(_V1, "A0", "S0")
_QB0 = E("R", "A0", "S0")
_QB1 = E("R", "A1", "S1")
_ETA1_OBS = f"pi_e(A1_star, S1_star)*{Eat(F3 + '/' + F4, 'A1', 'S1')}"
_ETA2_OBS = f"pi_e(A2_star, S2_star)*{Eat(F5 + '/' + F6, 'A2', 'S2')}"

BRIDGE = {
    "R": "R_star",
    "eta0": star(ETA0),
    "eta1": _ETA1_OBS,
    "eta2": _ETA2_OBS,
    "q2": Eat("R", "A2", "S2"),
    "v2": Eat(f"{_Q2}*{ETA2_M}", "S2"),
    "q1": Eat(_V2, "A1", "S1"),
    "v1": Eat(f"{_Q1}*{ETA1_M}", "S1"),
    "q0": Eat(_V1, "A0", "S0"),
    "v0": Eat(f"{_Q0}*{ETA0}", "S0"),
    "w1": Eat(ETA0, "S1"),
    "w2": Eat(f"{ETA0}*{ETA1_M}", "S2"),
    "w2b": Eat(ETA1_M, "S2"),
    "mu1": f"{_ETA1_OBS}*{Eat(ETA0, 'S1')}",
    "mu2": f"{_ETA2_OBS}*{Eat(ETA0 + '*' + ETA1_M, 'S2')}",
    "qb0": Eat("R", "A0", "S0"),
    "qb1": Eat("R", "A1", "S1"),
    "vb0": Eat(f"{_QB0}*{ETA0}", "S0"),
    "vb1": Eat(f"{_QB1}*{ETA1_M}", "S1"),
    "psi": f"Expectation(R*{F1}*{F3}*{F5}*pi_e(A0, S0)*pi_e(A1, S1)*pi_e(A2, S2)/({F2}*{F4}*{F6}))",
}

NOT_EXPRESSIBLE = {}

_IN2 = f"Expectation(R*pi_e(A2, S2)/{F6}, A0, A1, S0, S1, S2)"      # kernel's inner block: v2(H2)/f5
VARIANTS = {
    "idiom": {
        "q2": Eat("R", "A0", "A1", "A2", "S0", "S1", "S2"),
        "v2": f"{star(F5)}*{Eat('R*pi_e(A2, S2)/' + F6, 'A0', 'A1', 'S0', 'S1', 'S2')}",
        "q1": Eat(f"{_IN2}*{F5}", "A0", "A1", "S0", "S1"),
        "v1": f"{star(F3)}*{Eat(_IN2 + '*' + F5 + '*pi_e(A1, S1)/' + F4, 'A0', 'S0', 'S1')}",
        "q0": Eat(f"R*{F3}*{F5}*pi_e(A1, S1)*pi_e(A2, S2)/({F4}*{F6})", "A0", "S0"),
        "v0": f"{star(F1)}*{Eat('R*' + F3 + '*' + F5 + '*pi_e(A0, S0)*pi_e(A1, S1)*pi_e(A2, S2)/(' + F2 + '*' + F4 + '*' + F6 + ')', 'S0')}",
        "mu1": Eat(f"{F1}*{F3}*pi_e(A0, S0)*pi_e(A1, S1)/({F2}*{F4})", "A1", "S1"),
        "mu2": Eat(f"{F1}*{F3}*{F5}*pi_e(A0, S0)*pi_e(A1, S1)*pi_e(A2, S2)/({F2}*{F4}*{F6})", "A2", "S2"),
    },
}
