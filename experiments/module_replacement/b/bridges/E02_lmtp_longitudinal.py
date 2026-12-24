"""Bridge E02_lmtp_longitudinal -> kernel SymPy (lifted spec, kind modified_treatment_policy_longitudinal;
observation (L1, A1, L2, A2, Y), all binary coordinates; policy d_t(a, l) = 1 if l = 1 else a)."""

DOC = r"""
Sources: grading/refs/E02_lmtp_longitudinal.py (atoms, `_cells`, oracle `_atoms`); src/autoeif/numeric.py
`_MTP2Parts` (g1(a,l1)=P(A1=a|L1), g2(a,l1,a1,l2)=P(A2=a|L1,A1,L2), m2(a2,l1,a1,l2)=E[Y|L1,A1,L2,A2=a2],
m1(a1,l1)=E[m2(d2(A2,L2),H2)|A1=a1,L1=l1]); pipeline `_mtp2_nuisance_impls` (level, then history in `given`
order); the system's run on the reference problem (policy tables: (a,l) -> 1 if l == 1 else a, both
stages -- the reference's d_t with b_t = L_t; the reference oracle also takes X_t absent, so H_1 = B1, H_2 = (B1,A1,B2)).

Principle for atoms "at the observed history/exposure": the reference itself resolves them per support cell
(`cells_spec`); the bridge writes the same resolution as an indicator-weighted sum of the kernel's level
applications (A_t, L_t binary, so 1{A_t=1} = A_t_star as in the kernel's own candidate).

atom    kernel text
Y       Y_star
B1,A1,B2,A2   L1_star, A1_star, L2_star, A2_star
g1      g_1(1, L1_star)
g2      A1*g_2(1,L1*,1,L2*) + (1-A1)*g_2(1,L1*,0,L2*)                 [g_2(1 | H_2), H_2 = (L1, A1, L2)]
Q2_a    A1*m_2(a,L1*,1,L2*) + (1-A1)*m_2(a,L1*,0,L2*)   (a = 1, 0)    [E[Y | A2=a, H_2]]
Q1_a    m_1(a, L1_star)                                 (a = 1, 0)
r1      (1 - L1) + L1*A1/g1         [cells: 1 if b1=0; 1/g1 if b1=1,a1=1; 0 if b1=1,a1=0]
r2      (1 - L2) + L2*A2/g2
Q2_A    A2*Q2_1 + (1-A2)*Q2_0
Q2_d    (L2 + (1-L2)*A2)*Q2_1 + (1-L2)*(1-A2)*Q2_0      [d_2 = 1 iff b2=1 or a2=1]
Q1_A    A1*Q1_1 + (1-A1)*Q1_0
Q1_d    (L1 + (1-L1)*A1)*Q1_1 + (1-L1)*(1-A1)*Q1_0
Q2_avg  L2*Q2_1 + (1-L2)*(g2*Q2_1 + (1-g2)*Q2_0)       [cells_spec of the reference]
theta   psi_plug

Note: the kernel's own candidate never contains m_2(0,...) or m_1(0,...) (they cancel cell by cell); the bridged
reference solution contains them and equals the kernel candidate only after using A^2 = A, L^2 = L on the binary
coordinates.  VARIANT "obsarg" passes the observed A1 as the history argument (g_2(1, L1*, A1*, L2*),
m_2(a, L1*, A1*, L2*)) instead of resolving it by cells.
"""

_g1 = "g_1(1, L1_star)"
_g2 = "(A1_star*g_2(1, L1_star, 1, L2_star) + (1 - A1_star)*g_2(1, L1_star, 0, L2_star))"
_Q21 = "(A1_star*m_2(1, L1_star, 1, L2_star) + (1 - A1_star)*m_2(1, L1_star, 0, L2_star))"
_Q20 = "(A1_star*m_2(0, L1_star, 1, L2_star) + (1 - A1_star)*m_2(0, L1_star, 0, L2_star))"
_Q11, _Q10 = "m_1(1, L1_star)", "m_1(0, L1_star)"


def _make(g2, Q21, Q20):
    return {
        "Y": "Y_star", "B1": "L1_star", "A1": "A1_star", "B2": "L2_star", "A2": "A2_star",
        "g1": _g1, "g2": g2, "Q2_1": Q21, "Q2_0": Q20, "Q1_1": _Q11, "Q1_0": _Q10,
        "r1": f"((1 - L1_star) + L1_star*A1_star/{_g1})",
        "r2": f"((1 - L2_star) + L2_star*A2_star/{g2})",
        "Q2_A": f"(A2_star*{Q21} + (1 - A2_star)*{Q20})",
        "Q2_d": f"((L2_star + (1 - L2_star)*A2_star)*{Q21} + (1 - L2_star)*(1 - A2_star)*{Q20})",
        "Q1_A": f"(A1_star*{_Q11} + (1 - A1_star)*{_Q10})",
        "Q1_d": f"((L1_star + (1 - L1_star)*A1_star)*{_Q11} + (1 - L1_star)*(1 - A1_star)*{_Q10})",
        "Q2_avg": f"(L2_star*{Q21} + (1 - L2_star)*({g2}*{Q21} + (1 - {g2})*{Q20}))",
        "theta": "psi_plug",
    }


BRIDGE = _make(_g2, _Q21, _Q20)
NOT_EXPRESSIBLE = {}
VARIANTS = {"obsarg": _make("g_2(1, L1_star, A1_star, L2_star)", "m_2(1, L1_star, A1_star, L2_star)",
                            "m_2(0, L1_star, A1_star, L2_star)")}


def _ind(name, v):
    return f"{name}_star" if v else f"(1 - {name}_star)"


def _cell(a1, a2):
    # the reference's cells_spec, restricted to the exposure levels (B_t stays a polynomial variable, as in the
    # kernel's candidate): r_t = 1 - B_t + B_t 1{a_t=1}/g_t ; Q_t(d_t) = Q_t(1) if a_t = 1 else B_t Q_t(1) + (1-B_t) Q_t(0)
    subst = {"A1": a1, "A2": a2,
             "r1": f"(1 - B1) + B1*{a1}/g1", "r2": f"(1 - B2) + B2*{a2}/g2",
             "Q2_A": f"Q2_{a2}", "Q1_A": f"Q1_{a1}",
             "Q2_d": "Q2_1" if a2 else "B2*Q2_1 + (1 - B2)*Q2_0",
             "Q1_d": "Q1_1" if a1 else "B1*Q1_1 + (1 - B1)*Q1_0",
             "Q2_avg": "B2*Q2_1 + (1 - B2)*(g2*Q2_1 + (1 - g2)*Q2_0)"}
    over = {"g2": f"g_2(1, L1_star, {a1}, L2_star)", "Q2_1": f"m_2(1, L1_star, {a1}, L2_star)",
            "Q2_0": f"m_2(0, L1_star, {a1}, L2_star)"}
    return subst, _ind("A1", a1) + "*" + _ind("A2", a2), over


# Cell list (read by bridge_lib for the `cells` variant): the four (A1, A2) cells of the kernel's candidate.
CELL_LIST = [_cell(a1, a2) for a1 in (1, 0) for a2 in (1, 0)]
