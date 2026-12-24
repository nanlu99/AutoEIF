"""Bridge F05_finite_h2_nmdp: reference alphabet -> kernel SymPy (lifted spec, kind trajectory_policy_value, stages
(S0, A0), (S1, A1, R); model kind nmdp = non-Markov M_1 (every factor free, nonparametric); policy pi_e known)."""

DOC = r"""
Sources read: grading/refs/F05_finite_h2_nmdp.py (atoms, oracle `_atoms`); the system's run on the reference problem
(kernel candidate, DensityBinding table).  H1 = (S0, A0, S1).
Definition-first map (PRIMARY).  Uniform rules as in the F02 bridge:
  (i)  int pi_e(a|s) g(.,a) sigma(da) := E[g(H_t,A_t) pi_e(A_t|S_t)/pi_b(A_t|H_t) | H_t]  (exact change of measure);
  (ii) 1/pi_b(A_1|S_1) := E[f_S0_A0_S1/f_S0_A0_S1_A1 | A_1, S_1]  (exact identity; Markov conditional, wrong-only);
  (iii) TARGET atom -> the kernel's own centring term.

atom  kernel text (dummy form; "@obs" = conditioning arguments starred)       definition
R     R_star
eta0  f_S0*pi_e(A0,S0)/f_S0_A0  @obs                                           pi^e_0(A0|S0)/pi^b_0(A0|S0)
eta1  pi_e(A1,S1)*f3/f4  @obs                                                  pi^e_1(A1|S1)/pi^b_1(A1|H1)  (literal)
q1    E[R | A0,A1,S0,S1]  @obs                                                 E[R|H1,A1]
v1    E[ q1(H1,A1) * eta1 | A0,S0,S1 ]  @obs                                   int pi^e_1(a|S1) q1(H1,a)   (rule i)
q0    E[ v1(H1) | A0,S0 ]  @obs                                                E[v_1(H1)|S0,A0]
v0    E[ q0(S0,A0) * eta0 | S0 ]  @obs                                         int pi^e_0 q_0              (rule i)
w1    E[eta0|S1] * E[f3/f4|A1,S1] * f4/f3  @obs                                reference oracle: W1*em1/E1 with em1 the MARKOV
                                                                               ratio pi^e_1/pi^b_1(A1|S1); pi^e_1 cancels, so
                                                                               w1 = E[eta0|S1] * pi_b(A1|H1)/pi_b(A1|S1).  Written
                                                                               cancelled: the uncancelled text divides by eta1,
                                                                               which is 0/0 at a deterministic pi_e member of the
                                                                               kernel's policy family (wrong-only atom)
qm1   E[R | A1,S1]  @obs                                                       E[R|S1,A1]                  (wrong-only)
vm1   E[ qm1(S1,A1) * pi_e(A1,S1) E[f3/f4|A1,S1] | S1 ]  @obs                  int pi^e_1 E[R|S1,a]  (rules i, ii)
qb0   E[R | A0,S0]  @obs                                                       E[R|S0,A0]                  (wrong-only)
vb0   E[ qb0 * eta0 | S0 ]  @obs                                               int pi^e_0 E[R|S0,a]        (rule i)
psi   Expectation(R*f1*f3*pi_e(A0,S0)*pi_e(A1,S1)/(f2*f4))                     kernel's own centring term (rule iii)

VARIANT "idiom": v1, q0, v0 written exactly as the kernel's own candidate writes them (tower property applied and
H_t-measurable density factors pulled out of the conditional expectation; same functions at every law).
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

_Q1 = E("R", "A0", "A1", "S0", "S1")
_V1 = E(f"{_Q1}*{ETA1_H}", "A0", "S0", "S1")
_Q0 = E(_V1, "A0", "S0")
_QB0 = E("R", "A0", "S0")
_QM1 = E("R", "A1", "S1")

BRIDGE = {
    "R": "R_star",
    "eta0": star(ETA0),
    "eta1": star(ETA1_H),
    "q1": Eat("R", "A0", "A1", "S0", "S1"),
    "v1": Eat(f"{_Q1}*{ETA1_H}", "A0", "S0", "S1"),
    "q0": Eat(_V1, "A0", "S0"),
    "v0": Eat(f"{_Q0}*{ETA0}", "S0"),
    "w1": f"{Eat(ETA0, 'S1')}*{Eat(F3 + '/' + F4, 'A1', 'S1')}*{star(F4)}/{star(F3)}",
    "qm1": Eat("R", "A1", "S1"),
    "vm1": Eat(f"{_QM1}*{ETA1_M}", "S1"),
    "qb0": Eat("R", "A0", "S0"),
    "vb0": Eat(f"{_QB0}*{ETA0}", "S0"),
    "psi": f"Expectation(R*{F1}*{F3}*pi_e(A0, S0)*pi_e(A1, S1)/({F2}*{F4}))",
}

NOT_EXPRESSIBLE = {}

_IN = f"Expectation(R*pi_e(A1, S1)/{F4}, A0, S0, S1)"          # kernel's inner block: v1(H1)/f3
VARIANTS = {
    "idiom": {
        "v1": f"{star(F3)}*{Eat('R*pi_e(A1, S1)/' + F4, 'A0', 'S0', 'S1')}",
        "q0": Eat(f"{_IN}*{F3}", "A0", "S0"),
        "v0": f"{star(F1)}*{Eat(_IN + '*' + F3 + '*pi_e(A0, S0)/' + F2, 'S0')}",
    },
}
