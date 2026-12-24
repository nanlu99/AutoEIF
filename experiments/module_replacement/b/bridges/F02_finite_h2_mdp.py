"""Bridge F02_finite_h2_mdp: reference alphabet -> kernel SymPy (lifted spec, kind trajectory_policy_value, stages
(S0, A0), (S1, A1, R); model kind mdp = Markov model M_2; policy pi_e known)."""

DOC = r"""
Sources read: grading/refs/F02_finite_h2_mdp.py (atoms, oracle `_atoms`); the system's run on the reference problem
(candidate before and after projection, DensityBinding table).
Definition-first map (PRIMARY).  Uniform rules:
  (i)  int pi_e(a|s) g(s,a) sigma(da) := E[g(S_t,A_t) pi_e(A_t|S_t)/pi_b(A_t|S_t) | S_t]  (exact change of measure);
  (ii) 1/pi_b(A_1|S_1) := E[f_S0_A0_S1/f_S0_A0_S1_A1 | A_1, S_1]  (exact identity, see INV_PB1_M below);
  (iii) TARGET atom -> the kernel's own centring term.

atom  kernel text (dummy form; "@obs" = conditioning arguments starred)       definition
R     R_star
eta0  f_S0*pi_e(A0,S0)/f_S0_A0  @obs                                           pi^e_0/pi^b_0(A0|S0)
eta1  pi_e(A1,S1)*E[f3/f4 | A1,S1]  @obs                                       pi^e_1/pi^b_1(A1|S1)   (rule ii)
q1    E[R | A1,S1]  @obs                                                       E[R|S1,A1]
v1    E[ E[R|A1,S1] * eta1 | S1 ]  @obs                                        int pi^e_1 q_1        (rule i)
q0    E[ v1(S1) | A0,S0 ]  @obs                                                E[v_1(S1)|S0,A0]
v0    E[ q0(S0,A0) * eta0 | S0 ]  @obs                                         int pi^e_0 q_0        (rule i)
w1    E[ eta0 | S1 ]  @obs                                                     E[eta_0|S1]
mu1   eta1 * w1                                                                mu_1 = eta_1 E[eta_0|S1] (definition)
qb0   E[R | A0,S0]  @obs                                                       E[R|S0,A0]
vb0   E[ E[R|A0,S0] * eta0 | S0 ]  @obs                                        int pi^e_0 E[R|S0,a]  (rule i)
psi   Expectation(R*f1*f3*pi_e(A0,S0)*pi_e(A1,S1)/(f2*f4))                     kernel's own centring term (rule iii)

VARIANT "idiom": the atoms that occur as subterms of the kernel's own (projected) candidate, written exactly as
the kernel writes them.  These are the HISTORY-conditional versions (q1 = E[R|S0,A0,S1,A1], v1 = f3*E[R pi_e/f4|H1],
mu1 = E[eta0 eta1^hist | A1,S1], ...); they equal the reference's Markov-conditional definitions almost surely at every
law of M_2 (A1 _||_ (S0,A0) | S1 and R _||_ (S0,A0) | (S1,A1)), but are different functionals off the model.
eta1/w1 stay definitional in "idiom" (the kernel candidate has no such subterm).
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

_Q1 = E("R", "A1", "S1")
_V1 = E(f"{_Q1}*{ETA1_M}", "S1")
_Q0 = E(_V1, "A0", "S0")
_QB0 = E("R", "A0", "S0")
_PSI = f"Expectation(R*{F1}*{F3}*pi_e(A0, S0)*pi_e(A1, S1)/({F2}*{F4}))"

BRIDGE = {
    "R": "R_star",
    "eta0": star(ETA0),
    "eta1": f"pi_e(A1_star, S1_star)*{Eat(F3 + '/' + F4, 'A1', 'S1')}",
    "q1": Eat("R", "A1", "S1"),
    "v1": Eat(f"{_Q1}*{ETA1_M}", "S1"),
    "q0": Eat(_V1, "A0", "S0"),
    "v0": Eat(f"{_Q0}*{ETA0}", "S0"),
    "w1": Eat(ETA0, "S1"),
    "mu1": f"pi_e(A1_star, S1_star)*{Eat(F3 + '/' + F4, 'A1', 'S1')}*{Eat(ETA0, 'S1')}",
    "qb0": Eat("R", "A0", "S0"),
    "vb0": Eat(f"{_QB0}*{ETA0}", "S0"),
    "psi": _PSI,
}

NOT_EXPRESSIBLE = {}

_IN = f"Expectation(R*pi_e(A1, S1)/{F4}, A0, S0, S1)"          # kernel's inner block: v1(H1)/f3
VARIANTS = {
    "idiom": {
        "q1": Eat("R", "A0", "A1", "S0", "S1"),
        "v1": f"{star(F3)}*{Eat('R*pi_e(A1, S1)/' + F4, 'A0', 'S0', 'S1')}",
        "q0": Eat(f"{_IN}*{F3}", "A0", "S0"),
        "v0": f"{star(F1)}*{Eat(_IN + '*' + F3 + '*pi_e(A0, S0)/' + F2, 'S0')}",
        "mu1": Eat(f"{F1}*{F3}*pi_e(A0, S0)*pi_e(A1, S1)/({F2}*{F4})", "A1", "S1"),
    },
}
