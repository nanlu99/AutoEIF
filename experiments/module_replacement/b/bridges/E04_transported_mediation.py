"""Bridge E04_transported_mediation: reference alphabet -> kernel SymPy (lifted spec, kind transported_mediation,
active = 1 (a'), control = 0 (a*); observation (S, W, A, Z, M, Y))."""

DOC = r"""
Sources read: grading/refs/E04_transported_mediation.py (atom definitions, oracle `_atoms`);
src/autoeif/numeric.py `_TMParts` (the kernel's DEFINITIONS of b, c, t, g, q, r, e, u, ubar, v, vbar);
src/autoeif/pipeline.py `_tm_nuisance_impls` (argument order: level(s) first, then history);
the system's run on the reference problem (active=1, control=0).

atom    kernel text                                  why (same definition)
Y       Y_star                                       observed outcome
S       S_star                                       kernel's own candidate writes 1{S=1} as S_star (binary S)
I_ap    A_star                                       1{A=a'} with a'=1; the kernel writes it as A_star (binary A)
I_as    1 - A_star                                   1{A=a*} with a*=0; kernel writes (1 - A_star)
b       b(1, Z_star, M_star, W_star)                 _TMParts.b(a,z,m,w) = E[Y|S=1,A=a,Z,M,W] at a=a'=1
c       c(1, 1, Z_star, M_star, W_star)              _TMParts.c(s,a,z,m,w) = P(S=s|A=a,Z,M,W) at s=1, a=a'
t       t(0)                                         reference t = P(S=0); _TMParts.t(s) = P(S=s)
g1_W    g(1, W_star)                                 _TMParts.g(a,w) = P(A=a|S=0,W) at a=a'
g0_W    g(0, W_star)                                 same function at a=a*
h_M     q(Z*,1,W*) e(0,M*,W*) g(1,W*) / (r(Z*,1,M*,W*) e(1,M*,W*) g(0,W*))
        reference: q(Z|a',W) p(M|a*,W) / p(Z,M|a',W), all in S=0.  Kernel: q(z,a,w)=P(Z=z|S=0,A=a,W),
        r(z,a,m,w)=P(Z=z|S=0,A=a,M,W), e(a,m,w)=P(A=a|S=0,M,W), g(a,w)=P(A=a|S=0,W).  Bayes:
        p(M|a,W) = e(a,M,W) P(M|W,S=0)/g(a,W) and p(Z,M|a',W) = r(Z,a',M,W) p(M|a',W); P(M|W,S=0) cancels.
        (composite map: an exact identity between conditional laws of the same P, no modelling assumption)
u       u(Z_star, W_star)                            _TMParts.u(z,w) = sum_m b(a',z,m,w) P(m|a*,w,S=0)
ubar    ubar(W_star)                                 _TMParts.ubar(w) = sum_z q(z,a',w) u(z,w)
v       v(M_star, W_star)                            _TMParts.v(m,w) = sum_z b(a',z,m,w) q(z,a',w)
vbar    vbar(W_star)                                 _TMParts.vbar(w) = sum_m P(m|a*,w,S=0) v(m,w)
theta   psi_plug                                     kernel's plug-in scalar for the target (centring constant)

VARIANT "idiom": only the EXACT applications that occur in the kernel's own candidate
(t(1), g(1,W*), e(1,M*,W*), ubar(W*)): t -> 1 - t(1), g0_W -> 1 - g(1, W_star), e(0,..) -> 1 - e(1,..),
vbar -> ubar(W_star).  The first three use that S and A are binary in the reference problem; the last uses
the Fubini identity ubar = vbar (which the kernel itself uses: its candidate has no vbar).  Logged as an
alternative, because a registered-functions table of the JSON candidate path may admit exact argument lists only.
"""

_H = ("q(Z_star, 1, W_star)*e(0, M_star, W_star)*g(1, W_star)"
      "/(r(Z_star, 1, M_star, W_star)*e(1, M_star, W_star)*g(0, W_star))")
_H_IDIOM = ("q(Z_star, 1, W_star)*(1 - e(1, M_star, W_star))*g(1, W_star)"
            "/(r(Z_star, 1, M_star, W_star)*e(1, M_star, W_star)*(1 - g(1, W_star)))")

BRIDGE = {
    "Y": "Y_star",
    "S": "S_star",
    "I_ap": "A_star",
    "I_as": "1 - A_star",
    "b": "b(1, Z_star, M_star, W_star)",
    "c": "c(1, 1, Z_star, M_star, W_star)",
    "t": "t(0)",
    "g1_W": "g(1, W_star)",
    "g0_W": "g(0, W_star)",
    "h_M": _H,
    "u": "u(Z_star, W_star)",
    "ubar": "ubar(W_star)",
    "v": "v(M_star, W_star)",
    "vbar": "vbar(W_star)",
    "theta": "psi_plug",
}

# wrong-answers-only atoms: no registered nuisance, written literally with the kernel's generic conditional
# expectation (both convert and evaluate):
#   u_Z    = int b(Z,m,W) dP(m|a*,Z,W,S=0)        = E[b(a',Z,M,W) | S=0, A=a*, Z, W] at the observation
#   ubar_Z = int u_Z(z,W) dP(z|a',W,S=0)          = E[ E[b(a',Z,M,W) | S=0, A=a*, Z, W] | S=0, A=a', W ]
BRIDGE["u_Z"] = "Expectation(b(1, Z_star, M, W_star), Eq(S, 0), Eq(A, 0), Eq(Z, Z_star), Eq(W, W_star))"
BRIDGE["ubar_Z"] = ("Expectation(Expectation(b(1, Z, M, W_star), Eq(S, 0), Eq(A, 0), Z, Eq(W, W_star)), "
                    "Eq(S, 0), Eq(A, 1), Eq(W, W_star))")
NOT_EXPRESSIBLE = {}

VARIANTS = {
    "idiom": {"t": "1 - t(1)", "g0_W": "1 - g(1, W_star)", "h_M": _H_IDIOM, "vbar": "ubar(W_star)"},
    "idiom_keep_vbar": {"t": "1 - t(1)", "g0_W": "1 - g(1, W_star)", "h_M": _H_IDIOM},
    "kd": {"S": "KroneckerDelta(1, S_star)", "I_ap": "KroneckerDelta(1, A_star)", "I_as": "KroneckerDelta(0, A_star)"},
}

# Cell list (read by bridge_lib for the `cells` variant): the four
# (population, treatment) cells the kernel's own candidate and its Lean route split on.  The reference's third
# indicator pair (I_ap, I_as) = (0, 0) ("any other level") does not exist in the kernel's binary-A problem.
CELL_LIST = [({"S": s, "I_ap": a, "I_as": 1 - a},
              ("S_star" if s else "(1 - S_star)") + "*" + ("A_star" if a else "(1 - A_star)"), {})
             for s in (1, 0) for a in (1, 0)]
