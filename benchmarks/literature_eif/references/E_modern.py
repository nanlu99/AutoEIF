"""Family E — published EIFs of modern causal estimands, transcribed by hand.

Every formula here comes from the authors' own arXiv LaTeX e-print source.
Nothing in this module imports ``autoeif``: it is the independent half of the
benchmark, and a disagreement with AutoEIF has to be capable of meaning
something.

A note on the canonical alphabet
--------------------------------
The cases in this family enter through the **DSL** surface, where the estimand
is a g-formula over the joint density and the output comes back in *primitive*
form — joint densities ``f_A_L(a, l)``, conditional expectations
``Expectation(Y, Eq(A, 1), Eq(L, L_star))``, marginalising ``Integral``s. The
papers, by contrast, write their formulas in terms of derived nuisances:
``r = g^d/g``, ``m = E[Y|A,L]``, ``e(a|z,w)``, ``h_M``. Those two vocabularies
are not in conflict — each paper *defines* its nuisances as ratios of exactly
these primitives — but a machine comparison has to pick one, and it has to be
the one AutoEIF's atoms can be mapped into without inventing anything.

So each reference expression below is the published formula **rewritten in the
primitives**, with every substitution written out in the module so a reader can
check it against the paper line by line. The ``notation_map`` in the case module
then does nothing but name AutoEIF's printed atoms; it never performs a
statistical identification that is not already visible here.

The exception is **E02**. Its case states the model through
``sequential_intervention_model``, whose nuisances ``m_1, m_2, g_1, g_2`` are
DECLARED, so its reference is written in those named nuisances at AutoEIF's own
observation symbols, with no notation map; the case's comparison declares the
generic identity ``declared_conditional_means`` instead. E02's source of record
is the arXiv e-print itself, arXiv:2006.01366v4 (Theorem 1; case (i) of g^d;
r_t; Theorem 2).
"""
from __future__ import annotations

import sympy as sp

__all__ = [
    "E01_REFERENCE", "E01_LATEX", "E01_CENTERED", "E01_ALPHABET",
    "E02_REFERENCE", "E02_LATEX", "E02_CENTERED", "E02_THETA", "e02_d",
    "E03_REFERENCE", "E03_LATEX", "E03_CENTERED", "E03_ALPHABET", "E03_NAMED_REFERENCE",
    "E03_EPSILON",
    "E04_REFERENCE", "E04_LATEX", "E04_CENTERED", "E04_ALPHABET", "E04_NAMED_REFERENCE",
    "e04_named_reference",
    "E06_REFERENCE", "E06_LATEX", "E06_CENTERED", "E06_ALPHABET",
    "E08_REFERENCE", "E08_LATEX", "E08_CENTERED", "E08_ALPHABET",
]


# =====================================================================
# E01 — LMTP, single time point (tau = 1), discrete exposure
# Díaz, Williams, Hoffman & Schenck, JASA 118(542):846-857, 2023
# (arXiv:2006.01366v4), Theorem 2 together with the authors' own tau = 1
# specialisation stated in the sentence immediately following it.
# =====================================================================

#: Verbatim, with the source's macros expanded (``\D`` prints as φ, ``\Q`` as m):
#:
#:   "Note that if $\tau=1$, then $\D_1(Z)-\theta$ reduces to the efficient
#:    influence function for a single time point intervention presented by
#:    \cite{Diaz12}, equal to $\r(A, L)[Y - \Q(A,L)] + \Q(\d(A,L), L) -\theta$."
E01_LATEX = (
    r"\phi_P(Z) = \mathsf{r}(A, L)\,\bigl[\,Y - \mathsf{m}(A,L)\,\bigr] "
    r"+ \mathsf{m}\bigl(\mathbbm{d}(A,L),\,L\bigr) - \theta,\qquad "
    r"\mathsf{r}(a,l) = \frac{\mathsf{g}^{\mathbbm{d}}(a\mid l)}{\mathsf{g}(a\mid l)},"
    r"\quad \theta = \mathsf{E}[\mathsf{m}(\mathbbm{d}(A,L),L)]"
)
E01_CENTERED = True   # the printed object explicitly subtracts θ

# -- the canonical alphabet, and what each symbol means -----------------
# Both observed coordinates are discrete and both are enumerated: the exposure
# on {0, 1, 2} and the covariate on {0, 1}.  The intervention is the paper's
# Example 2 shift with δ = 1, capped at the conditional upper support point
# u(l) = 2:  d(a, l) = a + 1 for a ≤ 1, d(2, l) = 2.  Theorem 2 case (i)
# ("A_t is a discrete random variable for all t") applies, and the
# post-intervention pmf is the paper's own discrete display
#     g^d(a|l) = Σ_s 1{d(s,l) = a} g(s|l),
# so g^d(0|l) = 0, g^d(1|l) = g(0|l), g^d(2|l) = g(1|l) + g(2|l).
E01_LEVELS = (0, 1, 2)      # exposure support
E01_COVARIATE = (0, 1)      # covariate support


def e01_d(a: int) -> int:
    """The intervention, in one place: Example 2's shift with δ = 1, capped."""
    return a + 1 if a <= 1 else 2


E01_Y = sp.Symbol("Y_obs")                                  # Y at the observation
#: 1{A = a} — AutoEIF prints the discrete indicator as a Kronecker delta.
E01_IND_A = {a: sp.Symbol(f"ind_A{a}") for a in E01_LEVELS}
#: 1{L = l}
E01_IND_L = {l: sp.Symbol(f"ind_L{l}") for l in E01_COVARIATE}
#: P(A = a, L = l).  g(a|l) = P(a,l)/P(l), and the marginal P(l) cancels from
#: every ratio the formula uses, so only the joint pmfs appear.
E01_P = {(a, l): sp.Symbol(f"p_A{a}_L{l}")
         for a in E01_LEVELS for l in E01_COVARIATE}
#: m(a, l) = E[Y | A = a, L = l].  Only a ∈ {1, 2} is ever needed: d maps into
#: {1, 2}, and r(0,l) = 0 kills the A = 0 residual.
E01_M = {(a, l): sp.Symbol(f"m_A{a}_L{l}")
         for a in (1, 2) for l in E01_COVARIATE}


def _e01_r(a: int, l: int):
    """r(a,l) = g^d(a|l)/g(a|l) = Σ_s 1{d(s)=a} P(s,l) / P(a,l)."""
    shifted = sum((E01_P[(s, l)] for s in E01_LEVELS if e01_d(s) == a),
                  sp.Integer(0))
    return shifted / E01_P[(a, l)]


#: θ = E[m(d(A,L), L)] = Σ_{a,l} P(a,l) m(d(a), l).
_E01_THETA = sum(E01_P[(a, l)] * E01_M[(e01_d(a), l)]
                 for a in E01_LEVELS for l in E01_COVARIATE)

#: φ = r(A,L)[Y − m(A,L)] + m(d(A,L), L) − θ, written stratum by stratum. The
#: A = 0 stratum contributes no residual term because r(0,l) = 0 — a feature of
#: the shift, not an omission: nothing is shifted *into* the lowest level.
E01_REFERENCE = (
    sum(E01_IND_L[l] * (
        sum(E01_IND_A[a] * _e01_r(a, l) * (E01_Y - E01_M[(a, l)])
            for a in (1, 2))
        + sum(E01_IND_A[a] * E01_M[(e01_d(a), l)] for a in E01_LEVELS))
        for l in E01_COVARIATE)
    - _E01_THETA
)

E01_ALPHABET = ([E01_Y] + list(E01_IND_A.values()) + list(E01_IND_L.values())
                + list(E01_P.values()) + list(E01_M.values()))


# =====================================================================
# E06 — LMTP, single time point, CONTINUOUS exposure, shift d(a,l) = a + δ
# Same paper, same theorem; this is the positive member of the E05/E06 pair.
# =====================================================================

E06_LATEX = (
    r"\phi_P(Z) = \mathsf{r}(A, L)\,\bigl[\,Y - \mathsf{m}(A,L)\,\bigr] "
    r"+ \mathsf{m}\bigl(\mathbbm{d}(A,L),\,L\bigr) - \theta,\qquad "
    r"\mathbbm{d}(a,l) = a + \delta,\quad "
    r"\mathsf{r}(a,l) = \frac{\mathsf{g}(a-\delta\mid l)}{\mathsf{g}(a\mid l)}"
    r"\;\bigl(|\mathbbm{b}'| = 1\bigr)"
)
E06_CENTERED = True

# Assumption 4 with a single piece J(l) = 1: b(a,l) = a − δ, |b'(a,l)| = 1, so
# the paper's g^d_t(a_t|h_t) = Σ_j 1_{t,j}{b_j} g_t{b_j} |b_j'| collapses to
# g^d(a|l) = g(a − δ|l).
E06_Y = sp.Symbol("Y_obs")
E06_G_SHIFTED = sp.Symbol("f_AL_shifted")   # f_{A,L}(A − δ, L) ∝ g(A − δ|L)
E06_G_NATURAL = sp.Symbol("f_AL_natural")   # f_{A,L}(A, L)     ∝ g(A|L)
E06_M_NATURAL = sp.Symbol("m_A_L")          # m(A, L)      = E[Y | A, L]
E06_M_SHIFTED = sp.Symbol("m_Ashift_L")     # m(A + δ, L)  = E[Y | A = A+δ, L]
E06_THETA = sp.Symbol("theta_lmtp")         # θ = E[m(A + δ, L)]

E06_REFERENCE = ((E06_G_SHIFTED / E06_G_NATURAL) * (E06_Y - E06_M_NATURAL)
                 + E06_M_SHIFTED - E06_THETA)

E06_ALPHABET = [E06_Y, E06_G_SHIFTED, E06_G_NATURAL, E06_M_NATURAL,
                E06_M_SHIFTED, E06_THETA]


# =====================================================================
# E02 — LMTP over two time points (tau = 2), binary exposures and covariates
# Díaz, Williams, Hoffman & Schenck, JASA 118(542):846-857, 2023
# (arXiv:2006.01366v4), Theorem 1 (the sequential regression) and Theorem 2
# (the EIF phi_1(Z) - theta), at tau = 2 with Theorem 2 case (i) (discrete
# exposure: g^d_t(a | h) = sum_s 1{d(s, h) = a} g_t(s | h)).
# =====================================================================

E02_LATEX = (
    r"\phi_1(Z) - \theta = \sum_{s=1}^{2}\Bigl(\prod_{k=1}^{s}\mathsf{r}_k(A_k,H_k)\Bigr)"
    r"\bigl\{\mathsf{m}_{s+1}(A^{\mathbbm{d}}_{s+1},H_{s+1})-\mathsf{m}_s(A_s,H_s)\bigr\}"
    r" + \mathsf{m}_1(A^{\mathbbm{d}}_1,L_1) - \theta,\qquad \mathsf{m}_3 = Y,\quad "
    r"\mathsf{r}_k(a,h)=\frac{\mathsf{g}^{\mathbbm{d}}_k(a\mid h)}{\mathsf{g}_k(a\mid h)}"
)
E02_CENTERED = True


def e02_d(a, lv):
    """The case's LMTP, d(a, l) = 1{l = 1} + 1{l = 0} a, as a polynomial in a
    binary ``l`` (valued in {0, 1} whenever a and l are)."""
    return lv + (1 - lv) * a


#: The observation, in AutoEIF's own point-mass symbols; the nuisances as the
#: case declares them through ``sequential_intervention_model``: the level
#: first, then the history in ``given`` order --
#: ``m_2(a2, l1, a1, l2) = E[Y | A2 = a2, L1 = l1, A1 = a1, L2 = l2]``,
#: ``m_1(a1, l1) = E[m_2(A2^d, H2) | A1 = a1, L1 = l1]`` (Theorem 1),
#: ``g_1(a, l1) = P(A1 = a | L1 = l1)``, ``g_2(a, l1, a1, l2) = P(A2 = a | H2)``.
_E02 = {n: sp.Symbol(f"{n}_star", real=True) for n in ("L1", "A1", "L2", "A2", "Y")}
_m1, _m2, _g1, _g2 = (sp.Function(n) for n in ("m_1", "m_2", "g_1", "g_2"))

#: theta, named (it is E[m_1(A1^d, L1)]).
E02_THETA = sp.Symbol("theta_lmtp", real=True)


def _e02_ind(v, a):
    """1{v = a} for v and a in {0, 1}, as a polynomial in v."""
    return v if a == 1 else 1 - v


def _e02_gd(g, a, lv):
    """g^d(a | h) = sum_s 1{d(s, l) = a} g(s | h) (Theorem 2, case (i)), with the
    case's policy ``e02_d``: at l = 1 every s maps to 1; at l = 0, d is the
    identity."""
    return sum(_e02_ind(e02_d(s, lv), a) * g(s) for s in (0, 1))


def _e02_on(a1: int, a2: int) -> sp.Expr:
    """Theorem 2 at tau = 2 on the cell A1 = a1, A2 = a2 (L1, L2 kept symbolic)."""
    L1, L2, Y = _E02["L1"], _E02["L2"], _E02["Y"]

    def g1(a):
        return _g1(a, L1)

    def g2(a):
        return _g2(a, L1, a1, L2)

    def m2(b):
        return _m2(b, L1, a1, L2)

    def m1(b):
        return _m1(b, L1)

    r1 = _e02_gd(g1, a1, L1) / g1(a1)
    r2 = _e02_gd(g2, a2, L2) / g2(a2)
    # m_t at the shifted exposure: sum_b 1{d(a_t, l_t) = b} m_t(b, ...)
    m2d = sum(_e02_ind(e02_d(a2, L2), b) * m2(b) for b in (0, 1))
    m1d = sum(_e02_ind(e02_d(a1, L1), b) * m1(b) for b in (0, 1))
    return r1 * (m2d - m1(a1)) + r1 * r2 * (Y - m2(a2)) + m1d


#: Theorem 2 at tau = 2, centred, written on the four exposure cells so every
#: denominator is that cell's g_t(a_t | h_t).
E02_REFERENCE = sp.Add(*[
    (_E02["A1"] if a1 else 1 - _E02["A1"]) * (_E02["A2"] if a2 else 1 - _E02["A2"])
    * _e02_on(a1, a2) for a1 in (1, 0) for a2 in (1, 0)]) - E02_THETA


# =====================================================================
# E03 — stochastic interventional mediation, θ(δ) = E{Y(A_δ, Z)}
# Díaz & Hejazi, JRSS-B 82(3):661-683, 2020 (arXiv:1901.02776v2),
# Theorem 2 with the D^A term of **Lemma 2** (the exponential tilt).
# =====================================================================

E03_LATEX = (
    r"D_{\eta,\delta}(o) = D^Y_{\eta,\delta}(o) + D^A_{\eta,\delta}(o) "
    r"+ D^{Z,W}_{\eta,\delta}(o) - \theta(\delta),\qquad "
    r"D^Y_{\eta, \delta}(o) = \frac{g_{\delta}(a \mid w)}{e(a \mid z, w)}\{y - m(a,z,w)\},\quad "
    r"D^{Z, W}_{\eta, \delta}(o) = \int m(a,z,w) g_{\delta}(a \mid w)\,\mathrm{d}\kappa(a),\quad "
    r"D^A_{\eta, \delta}(o) = \frac{g_\delta(a \mid w)}{g(a \mid w)}"
    r"\left\{\phi(a, w) - \int \phi(a, w) g_\delta(a\mid w)\,\mathrm{d}\kappa(a)\right\},\quad "
    r"\phi(a,w) = \int m(a, z,w) r(z\mid w)\,\mathrm{d}\nu(z)"
)
E03_CENTERED = True   # the sum subtracts θ(δ); the three pieces are not

# -- primitives (binary exposure A ∈ {0,1}; κ = counting measure) -------
E03_Y = sp.Symbol("Y_obs")
E03_EPS = sp.Symbol("epsilon")          # δ' = exp(δ): the paper's own
                                        # reparameterisation of the tilt
E03_IND0 = sp.Symbol("ind_A0")          # 1{A = 0}
E03_IND1 = sp.Symbol("ind_A1")          # 1{A = 1}
E03_GW0 = sp.Symbol("p_A0_W")           # P(A = 0, W = w)
E03_GW1 = sp.Symbol("p_A1_W")           # P(A = 1, W = w)
E03_E0 = sp.Symbol("p_A0_Z_W")          # P(A = 0, Z = z, W = w)
E03_E1 = sp.Symbol("p_A1_Z_W")          # P(A = 1, Z = z, W = w)
E03_M0 = sp.Symbol("m_0_Z_W")           # m(0,z,w) = E[Y | A=0, Z=z, W=w]
E03_M1 = sp.Symbol("m_1_Z_W")           # m(1,z,w) = E[Y | A=1, Z=z, W=w]
E03_PHI0 = sp.Symbol("phi_0_W")         # φ(0,w) = Σ_z m(0,z,w) r(z|w)
E03_PHI1 = sp.Symbol("phi_1_W")         # φ(1,w) = Σ_z m(1,z,w) r(z|w)
E03_PHIBAR = sp.Symbol("phi_bar_W")     # Σ_a φ(a,w) g_δ(a|w)
E03_THETA = sp.Symbol("theta_delta")    # θ(δ)

# g(a|w) = P(A=a,W=w)/P(W=w); the marginal P(W=w) cancels in every ratio the
# formula uses, so only the joint pmfs appear:
_E03_GD1 = E03_EPS * E03_GW1 / (E03_EPS * E03_GW1 + E03_GW0)   # g_δ(1|w)
_E03_GD0 = E03_GW0 / (E03_EPS * E03_GW1 + E03_GW0)             # g_δ(0|w)
_E03_E_AT_A = E03_IND0 * E03_E0 / (E03_E0 + E03_E1) + \
    E03_IND1 * E03_E1 / (E03_E0 + E03_E1)                      # e(a|z,w) at a = A
_E03_GD_AT_A = E03_IND0 * _E03_GD0 + E03_IND1 * _E03_GD1       # g_δ(a|w) at a = A
_E03_M_AT_A = E03_IND0 * E03_M0 + E03_IND1 * E03_M1            # m(a,z,w) at a = A
_E03_PHI_AT_A = E03_IND0 * E03_PHI0 + E03_IND1 * E03_PHI1      # φ(a,w) at a = A
# g_δ(a|w)/g(a|w) — the extra ratio that Lemma 2 carries and Lemma 1 does not,
# because the tilt is a functional of g.  P(W=w) cancels here too.
_E03_TILT_RATIO = (E03_IND0 * _E03_GD0 * (E03_GW0 + E03_GW1) / E03_GW0
                   + E03_IND1 * _E03_GD1 * (E03_GW0 + E03_GW1) / E03_GW1)

_E03_DY = _E03_GD_AT_A / _E03_E_AT_A * (E03_Y - _E03_M_AT_A)
_E03_DA = _E03_TILT_RATIO * (_E03_PHI_AT_A - E03_PHIBAR)
_E03_DZW = E03_M0 * _E03_GD0 + E03_M1 * _E03_GD1

E03_REFERENCE = _E03_DY + _E03_DA + _E03_DZW - E03_THETA

E03_ALPHABET = [E03_Y, E03_EPS, E03_IND0, E03_IND1, E03_GW0, E03_GW1,
                E03_E0, E03_E1, E03_M0, E03_M1, E03_PHI0, E03_PHI1,
                E03_PHIBAR, E03_THETA]

# -- the same theorem in the source's NAMED objects ---------------
# At AutoEIF's own observation symbols, with the paper's nuisances as functions:
#   m(a, z, w) = E[Y | A = a, Z = z, W = w],   g(a, w) = P(A = a | W = w),
#   e(a, z, w) = P(A = a | Z = z, W = w),      phi(a, w) = E[m(a, Z, W) | W = w],
# arguments in that order. Written on the two exposure cells so each
# denominator is that cell's g or e; g_δ is the tilt written with BOTH g(0, w)
# and g(1, w), exactly as the paper's normalisation reads. Independently checked
# against E03_REFERENCE (the primitive transcription) at every support point
# (tests/test_stochastic_mediation.py).
_E03N = {n: sp.Symbol(f"{n}_star", real=True) for n in ("Y", "A", "Z", "W")}
E03_EPSILON = sp.Symbol("epsilon", positive=True)
_e03m, _e03g, _e03e, _e03phi = (sp.Function(n) for n in ("m", "g", "e", "phi"))


def _e03_gd(a):
    w = _E03N["W"]
    den = E03_EPSILON * _e03g(1, w) + _e03g(0, w)
    return (E03_EPSILON * _e03g(1, w) if a == 1 else _e03g(0, w)) / den


def _e03_cell(a):
    y, z, w = _E03N["Y"], _E03N["Z"], _E03N["W"]
    phibar = sum(_e03phi(b, w) * _e03_gd(b) for b in (0, 1))
    d_y = _e03_gd(a) / _e03e(a, z, w) * (y - _e03m(a, z, w))
    d_a = _e03_gd(a) / _e03g(a, w) * (_e03phi(a, w) - phibar)
    d_zw = sum(_e03m(b, z, w) * _e03_gd(b) for b in (0, 1))
    return d_y + d_a + d_zw


E03_NAMED_REFERENCE = (_E03N["A"] * _e03_cell(1) + (1 - _E03N["A"]) * _e03_cell(0)
                       - E03_THETA)


# =====================================================================
# E04 — transported interventional (in)direct effect component θ^T
# Rudolph, Williams & Díaz, Biostatistics 25(4):997-1014, 2024
# (arXiv:2212.08164v1), Theorem 2 [arXiv v1 numbering; published in the
# Supplementary Material, §S5].
# =====================================================================

E04_LATEX = (
    r"D_{\mathsf{P},\theta^T}(o) = "
    r"\frac{\mathds{1}\{s=1,a=a'\}}{\mathsf{t}\,\mathsf{g}(a'\mid w)}"
    r"\frac{1-\mathsf{c}(a,z,m,w)}{\mathsf{c}(a,z,m,w)}\,"
    r"\mathsf{h}_M(z,m,w,S{=}0)\{y-\mathsf{b}(a',z,m,w,S{=}1)\} "
    r"+ \frac{\mathds{1}\{s=0,a=a'\}}{\mathsf{t}\,\mathsf{g}(a'\mid w)}"
    r"\{\mathsf{u}(z,w)-\bar{\mathsf{u}}(w)\} "
    r"+ \frac{\mathds{1}\{s=0,a=a^{\star}\}}{\mathsf{t}\,\mathsf{g}(a^{\star}\mid w)}"
    r"\{\mathsf{v}(m,w)-\bar{\mathsf{v}}(w)\} "
    r"+ \frac{\mathds{1}\{s=0\}}{\mathsf{t}}\{\bar{\mathsf{v}}(w)-\theta^T\}"
)
E04_CENTERED = True   # centred via 1{s=0}/t, not by a bare −θ^T

# a' = 1, a* = 0.  Primitives are joint pmfs of the named coordinates.
E04_Y = sp.Symbol("Y_obs")
E04_IND_S1A1 = sp.Symbol("ind_S1_A1")     # 1{S = 1, A = a'}
E04_IND_S0A1 = sp.Symbol("ind_S0_A1")     # 1{S = 0, A = a'}
E04_IND_S0A0 = sp.Symbol("ind_S0_A0")     # 1{S = 0, A = a*}
E04_IND_S0 = sp.Symbol("ind_S0")          # 1{S = 0}
E04_T = sp.Symbol("t_S0")                 # t = P(S = 0)
E04_PW_A1 = sp.Symbol("p_S0_W_A1")        # P(S=0, W=w, A=a')
E04_PW_A0 = sp.Symbol("p_S0_W_A0")        # P(S=0, W=w, A=a*)
E04_P_Z = sp.Symbol("p_S0_W_A1_Z")        # P(S=0, W=w, A=a', Z=z)
E04_P_M = sp.Symbol("p_S0_W_A0_M")        # P(S=0, W=w, A=a*, M=m)
E04_P_ZM_A1 = sp.Symbol("p_S0_W_A1_Z_M")  # P(S=0, W=w, A=a', Z=z, M=m)
E04_P_M_A1 = sp.Symbol("p_S0_W_A1_M")     # P(S=0, W=w, A=a', M=m)
E04_P1_ZM = sp.Symbol("p_S1_W_A1_Z_M")    # P(S=1, W=w, A=a', Z=z, M=m)
E04_B = sp.Symbol("b_source")             # b(a',z,m,w,S=1)
E04_U = sp.Symbol("u_Z_W")                # u(z,w)
E04_UBAR = sp.Symbol("u_bar_W")           # ū(w)
E04_V = sp.Symbol("v_M_W")                # v(m,w)
E04_VBAR = sp.Symbol("v_bar_W")           # v̄(w)
E04_THETA = sp.Symbol("theta_T")          # θ^T

# Nuisances in terms of the primitives (all within S = 0 except b and c):
#   g(a'|w)          = P(S=0,W,A=a') / P(S=0,W)
#   q(z|a',w,S=0)    = P(S=0,W,A=a',Z=z) / P(S=0,W,A=a')
#   r(z|a',m,w,S=0)  = P(S=0,W,A=a',Z=z,M=m) / P(S=0,W,A=a',M=m)
#   e(a|m,w,S=0)     = P(S=0,W,A=a,M=m) / P(S=0,W,M=m)
#   (1−c)/c at (a',z,m,w) = P(S=0,W,A=a',Z=z,M=m) / P(S=1,W,A=a',Z=z,M=m)
_E04_PW = E04_PW_A1 + E04_PW_A0                       # P(S=0, W=w)
_E04_G1 = E04_PW_A1 / _E04_PW                         # g(a'|w)
_E04_G0 = E04_PW_A0 / _E04_PW                         # g(a*|w)
_E04_HZ = (E04_P_Z / E04_PW_A1) / (E04_P_ZM_A1 / E04_P_M_A1)     # h_Z
_E04_HM = _E04_HZ * (_E04_G1 / _E04_G0) * (E04_P_M / E04_P_M_A1)  # h_M
_E04_ODDS = E04_P_ZM_A1 / E04_P1_ZM                   # (1 − c)/c

E04_REFERENCE = (
    E04_IND_S1A1 / (E04_T * _E04_G1) * _E04_ODDS * _E04_HM * (E04_Y - E04_B)
    + E04_IND_S0A1 / (E04_T * _E04_G1) * (E04_U - E04_UBAR)
    + E04_IND_S0A0 / (E04_T * _E04_G0) * (E04_V - E04_VBAR)
    + E04_IND_S0 / E04_T * (E04_VBAR - E04_THETA)
)

E04_ALPHABET = [E04_Y, E04_IND_S1A1, E04_IND_S0A1, E04_IND_S0A0, E04_IND_S0,
                E04_T, E04_PW_A1, E04_PW_A0, E04_P_Z, E04_P_M, E04_P_ZM_A1,
                E04_P_M_A1, E04_P1_ZM, E04_B, E04_U, E04_UBAR, E04_V,
                E04_VBAR, E04_THETA]

# -- the same theorem in the source's NAMED objects ---------------
# At AutoEIF's own observation symbols, with a' = 1, a* = 0 and the paper's
# objects as functions, level first for a pmf, then its conditioning coordinates:
#   b(a, z, m, w)    = E[Y | S=1, A=a, Z=z, M=m, W=w]            SOURCE population
#   c(s, a, z, m, w) = P(S=s | A=a, Z=z, M=m, W=w)                pooled (selection)
#   t(s)             = P(S=s)                                     pooled
#   g(a, w)          = P(A=a | W=w, S=0)                          TARGET
#   q(z, a, w)       = P(Z=z | A=a, W=w, S=0)                     TARGET
#   r(z, a, m, w)    = P(Z=z | A=a, M=m, W=w, S=0)                TARGET
#   e(a, m, w)       = P(A=a | M=m, W=w, S=0)                     TARGET
#   u(z, w)          = E[b(a', z, M, w) | S=0, A=a*, W=w], z HELD (product measure)
#   ubar(w)          = E[u(Z, W) | S=0, A=a', W=w]
#   v(m, w)          = E[b(a', Z, m, w) | S=0, A=a', W=w], m HELD (product measure)
#   vbar(w)          = E[v(M, W) | S=0, A=a*, W=w]
#   theta_T          = E[vbar(W) | S=0]
# h_Z = q/r and h_M = h_Z g(a')/g(a*) e(a*)/e(a') are the paper's weights; the
# paper defines u and v in regression form with them, which equals the held
# forms above (checked exactly on finite laws by tests/test_transported_mediation.py). The centring
# is the population-weighted 1{S=0}/t (vbar - theta), NOT a bare -theta.
# Independently checked against E04_REFERENCE (the primitive transcription) at
# every support point of four laws (tests/test_transported_mediation.py).
_E04N = {n: sp.Symbol(f"{n}_star", real=True) for n in ("S", "W", "A", "Z", "M", "Y")}
_E04F = {n: sp.Function(n) for n in ("b", "c", "t", "g", "q", "r", "e", "u", "ubar", "v",
                                     "vbar")}


def e04_named_reference(*, a1=1, a0=0, centring="population", odds=True, r_head="r",
                        u_head="u", v_head="v", vbar_head="vbar", b_head="b"):
    """Theorem 2 in the named objects. The defaults are the paper's statement;
    the keyword switches build the mutants that tests/test_transported_mediation.py checks against
    (``centring="bare"``: a bare -theta; ``odds=False``: no transport odds;
    ``r_head="q_as_r"``: the marginal q in place of the conditional r;
    ``u_head``/``v_head``/``b_head``: other heads; ``vbar_head="ubar"``: the
    Fubini-equal spelling; swapping ``a1``/``a0``: an arm swap)."""
    s, w, a, z, m, y = (_E04N[n] for n in ("S", "W", "A", "Z", "M", "Y"))
    b, c, t, g, q, e = (_E04F[n] for n in ("b", "c", "t", "g", "q", "e"))
    bb, u, v = sp.Function(b_head), sp.Function(u_head), sp.Function(v_head)
    ubar, vbar = _E04F["ubar"], sp.Function(vbar_head)
    T = t(0)

    def rr(z_, a_, m_, w_):
        return q(z_, a_, w_) if r_head == "q_as_r" else _E04F["r"](z_, a_, m_, w_)
    hZ = q(z, a1, w) / rr(z, a1, m, w)
    hM = hZ * g(a1, w) / g(a0, w) * e(a0, m, w) / e(a1, m, w)
    od = (1 - c(1, a1, z, m, w)) / c(1, a1, z, m, w) if odds else sp.Integer(1)
    ind_a1 = a if a1 == 1 else 1 - a
    ind_a0 = 1 - ind_a1
    out = (s * ind_a1 / (T * g(a1, w)) * od * hM * (y - bb(a1, z, m, w))
           + (1 - s) * ind_a1 / (T * g(a1, w)) * (u(z, w) - ubar(w))
           + (1 - s) * ind_a0 / (T * g(a0, w)) * (v(m, w) - vbar(w)))
    if centring == "population":
        return out + (1 - s) / T * (vbar(w) - E04_THETA)
    if centring == "bare":
        return out + (1 - s) / T * vbar(w) - E04_THETA
    raise ValueError(centring)


E04_NAMED_REFERENCE = e04_named_reference()


# =====================================================================
# E08 — the stochastic-intervention surrogate ψ of the continuous-treatment
# dose-response problem. Kennedy, Ma, McHugh & Small, JRSS-B 79(4):1229-1245,
# 2017 (arXiv:1507.00747v3), **Theorem 1**. Positive member of the E07/E08 pair;
# E07 (θ(a) at a point) is the negative member, stated in the same paper.
# =====================================================================

#: Verbatim: "Under a nonparametric model, the efficient influence function for
#: ψ defined in (eq:psi) is  ξ(Z;π,μ) − ψ + ∫_A {μ(L,a) − ∫_L μ(l,a) dP(l)} ϖ(a) da,
#: where  ξ(Z;π,μ) = [(Y − μ(L,A))/π(A|L)] ∫_L π(A|l) dP(l) + ∫_L μ(l,A) dP(l)."
E08_LATEX = (
    r"\mathrm{EIF}_\psi(\mathbf{Z}) = \xi(\mathbf{Z};\pi,\mu) - \psi "
    r"+ \int_{\mathcal{A}}\Bigl\{\mu(\mathbf{L},a)-\int_{\mathcal{L}}\mu(\mathbf{l},a)\,dP(\mathbf{l})\Bigr\}\varpi(a)\,da,"
    r"\qquad \xi(\mathbf{Z};\pi,\mu) = \frac{Y-\mu(\mathbf{L},A)}{\pi(A \mid \mathbf{L})}"
    r"\int_{\mathcal{L}} \pi(A \mid \mathbf{l})\,dP(\mathbf{l}) + \int_{\mathcal{L}} \mu(\mathbf{l},A)\,dP(\mathbf{l})"
)
#: CENTERED **as a whole**. ``ξ`` alone is NOT: ``E{ξ} = ψ``, and its stated
#: property is *conditional*, ``E{ξ(Z;π̄,μ̄) | A = a} = θ(a)`` under one-sided
#: correctness. Reporting ξ as "the EIF" would be reporting the uncentred doubly
#: robust mapping AND dropping the third term.
E08_CENTERED = True

E08_Y = sp.Symbol("Y_obs")
E08_VARPI = sp.Symbol("varpi_A")       # ϖ(A), the MARGINAL treatment density
E08_FL = sp.Symbol("f_L_obs")          # f_L(L)
E08_FAL = sp.Symbol("f_AL_obs")        # f_{A,L}(A, L); π(A|L) = f_AL/f_L
E08_MU = sp.Symbol("mu_L_A")           # μ(L, A)
E08_T_A = sp.Symbol("int_mu_dP_at_A")  # ∫ μ(l, A) dP(l)
E08_T_L = sp.Symbol("int_mu_varpi_at_L")  # ∫ μ(L, a) ϖ(a) da
E08_PSI = sp.Symbol("psi_kennedy")     # ψ = ∫∫ μ(l,a) ϖ(a) dP(l) da

# Two rewrites, both the paper's own and both recorded here rather than done
# silently inside a notation map:
#   (1) ∫ π(A|l) dP(l) = ϖ(A) by the tower property, so ξ's weight is
#       ϖ(A)/π(A|L);
#   (2) the third term expands as ∫ μ(L,a) ϖ(a) da − ψ, since
#       ∫∫ μ(l,a) dP(l) ϖ(a) da is exactly ψ.
# Hence EIF = (ϖ(A)/π(A|L))(Y − μ(L,A)) + ∫μ(l,A)dP(l) + ∫μ(L,a)ϖ(a)da − 2ψ,
# and the coefficient −2 on ψ is the audible signature of the third term: a
# deriver that treated ϖ as a fixed known intervention density would return −1ψ.
E08_REFERENCE = ((E08_VARPI * E08_FL / E08_FAL) * (E08_Y - E08_MU)
                 + E08_T_A + E08_T_L - 2 * E08_PSI)

E08_ALPHABET = [E08_Y, E08_VARPI, E08_FL, E08_FAL, E08_MU, E08_T_A, E08_T_L,
                E08_PSI]
