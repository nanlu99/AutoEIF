"""Bridge E01_lmtp_single_time -> kernel SymPy (lifted spec, kind modified_treatment_policy_mean; observation
(Y, A, L); A levels {0,1,2}, covariate_levels {0,1}; policy d(0)=1, d(1)=2, d(2)=2)."""

DOC = r"""
Sources: grading/refs/E01_lmtp_single_time.py (atoms, CELLS, oracle); the system's run on the reference problem.  The kernel registers NO nuisance for this kind: its vocabulary is the cell
table f_A_L(a, l) = P(A=a, L=l) (density binding: partial marginal of the joint, counting measure),
Expectation(Y, Eq(A, a), Eq(L, l)) = E[Y|A=a,L=l], and the indicators KroneckerDelta(l, L_star),
KroneckerDelta(a, A_star).  The reference's atoms are "at the observed L"; they are written as the L-cell-resolved
sums over the reference problem's covariate levels {0, 1} (the same resolution the kernel's candidate uses).

atom    kernel text (I_l = KroneckerDelta(l, L_star), J_a = KroneckerDelta(a, A_star), p_l = sum_a f_A_L(a,l))
Y       Y_star
A       A_star                                  (numeric exposure value)
g{a}_L  sum_l I_l f_A_L(a,l)/p_l                [P(A=a|L)]
m{a}_L  sum_l I_l Expectation(Y, Eq(A,a), Eq(L,l))
g_A     sum_a J_a g{a}_L ;  m_A = sum_a J_a m{a}_L
m_dA    J_0 m1_L + (J_1 + J_2) m2_L             [reference CELLS]
gd_A    J_1 g0_L + J_2 (g1_L + g2_L)
r_A     J_1 g0_L/g1_L + J_2 (g1_L + g2_L)/g2_L
g_dA    J_0 g1_L + (J_1 + J_2) g2_L             (wrong answers only)
r_unc   J_1 g0_L/g1_L + J_2 g1_L/g2_L           (wrong answers only)
theta   sum_l [f(0,l) m(1,l) + (f(1,l) + f(2,l)) m(2,l)]   -- the kernel has no plug-in scalar for this kind; this
        is its own centring constant (the non-indicator part of its candidate), = E[m(d(A),L)].

Tried and NOT used: the observed-coordinate form
g{a}_L = f_A_L(a, L_star)/f_L(L_star) converts to IR but the kernel's numerical layer cannot evaluate it for this
kind (REQUIRED_CHECKS_INCOMPLETE, discrete layer UNSUPPORTED), so it would turn every answer into "nothing
checked".  m{a}_L = Expectation(Y, Eq(A, a), Eq(L, L_star)) does evaluate and equals the cell-resolved form;
VARIANT "m_obsarg" uses it for the regressions only.
"""

_LV, _AV = (0, 1), (0, 1, 2)


def _I(l): return f"KroneckerDelta({l}, L_star)"
def _J(a): return f"KroneckerDelta({a}, A_star)"
def _p(l): return "(" + " + ".join(f"f_A_L({a}, {l})" for a in _AV) + ")"
def _m(a, l): return f"Expectation(Y, Eq(A, {a}), Eq(L, {l}))"


def _make(g, m):
    out = {"Y": "Y_star", "A": "A_star"}
    for a in _AV:
        out[f"g{a}_L"], out[f"m{a}_L"] = g[a], m[a]
    out["g_A"] = "(" + " + ".join(f"{_J(a)}*{g[a]}" for a in _AV) + ")"
    out["m_A"] = "(" + " + ".join(f"{_J(a)}*{m[a]}" for a in _AV) + ")"
    out["m_dA"] = f"({_J(0)}*{m[1]} + ({_J(1)} + {_J(2)})*{m[2]})"
    out["gd_A"] = f"({_J(1)}*{g[0]} + {_J(2)}*({g[1]} + {g[2]}))"
    out["r_A"] = f"({_J(1)}*{g[0]}/{g[1]} + {_J(2)}*({g[1]} + {g[2]})/{g[2]})"
    out["g_dA"] = f"({_J(0)}*{g[1]} + ({_J(1)} + {_J(2)})*{g[2]})"
    out["r_unc"] = f"({_J(1)}*{g[0]}/{g[1]} + {_J(2)}*{g[1]}/{g[2]})"
    out["theta"] = "(" + " + ".join(
        f"f_A_L(0, {l})*{_m(1, l)} + (f_A_L(1, {l}) + f_A_L(2, {l}))*{_m(2, l)}" for l in _LV) + ")"
    return out


BRIDGE = _make({a: "(" + " + ".join(f"{_I(l)}*f_A_L({a}, {l})/{_p(l)}" for l in _LV) + ")" for a in _AV},
               {a: "(" + " + ".join(f"{_I(l)}*{_m(a, l)}" for l in _LV) + ")" for a in _AV})
NOT_EXPRESSIBLE = {}
VARIANTS = {"m_obsarg": _make({a: "(" + " + ".join(f"{_I(l)}*f_A_L({a}, {l})/{_p(l)}" for l in _LV) + ")" for a in _AV},
                              {a: f"Expectation(Y, Eq(A, {a}), Eq(L, L_star))" for a in _AV})}


def _cell(a, l):
    d = {0: 1, 1: 2, 2: 2}[a]
    # reference CELLS entry for A = a (derived at-observation atoms -> per-level atoms) ...
    subst = {"A": a, "g_A": f"g{a}_L", "m_A": f"m{a}_L", "m_dA": f"m{d}_L",
             "gd_A": {0: "0", 1: "g0_L", 2: "g1_L + g2_L"}[a],
             "r_A": {0: "0", 1: "g0_L/g1_L", 2: "(g1_L + g2_L)/g2_L"}[a],
             "g_dA": f"g{d}_L", "r_unc": {0: "0", 1: "g0_L/g1_L", 2: "g1_L/g2_L"}[a]}
    # ... and the per-level atoms at L = l in the kernel's cell table
    over = {}
    for k in _AV:
        over[f"g{k}_L"] = f"(f_A_L({k}, {l})/{_p(l)})"
        over[f"m{k}_L"] = _m(k, l)
    return subst, f"{_J(a)}*{_I(l)}", over


# Cell list (read by bridge_lib for the `cells` variant): the six (A, L) cells of the kernel's cell table.
CELL_LIST = [_cell(a, l) for a in _AV for l in _LV]
