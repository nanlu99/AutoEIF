"""E04_transported_mediation: O = (S, W, A, Z, M, SY), Y observed only when S = 1;
theta = int b(z,m,w) P(dm|a*,w,S=0) P(dz|a',w,S=0) P(dw|S=0),
b = E[Y|S=1,A=a',Z,M,W].

EIF (case record; Rudolph et al. Thm 2):
  1{S=1,A=a'}/(t g(a'|W)) (1-c)/c h_M (Y - b) + 1{S=0,A=a'}/(t g(a'|W)) (u - ubar)
  + 1{S=0,A=a*}/(t g(a*|W)) (v - vbar) + 1{S=0}/t (vbar - theta),
t = P(S=0), g(a|w) = P(A=a|W,S=0), c = P(S=1|A=a',Z,M,W),
h_M = q(z|a',w) p(m|a*,w) / p(z,m|a',w) (target-population laws),
u = int b dP(m|a*,w,S=0), ubar = int u dP(z|a',w,S=0), v = int b dP(z|a',w,S=0),
vbar = int v dP(m|a*,w,S=0) (= ubar).
Canonical: a' = 1, a* = 0 (A binary in the oracle; the record allows a finite
A with two fixed levels -- other levels only enter through the indicators, so
the binary cells are exhaustive for the indicators 1{A=a'}, 1{A=a*}).
Canonical indicator atoms I_ap = 1{A=a'}, I_as = 1{A=a*} and g(a*|W) as its
own atom (no identity g(a*|W) = 1 - g(a'|W) is assumed); support cells
(I_ap, I_as) in {(1,0), (0,1), (0,0)}; the oracle uses binary A (a member of the model).
Audit: literature_eif E_modern.E04_NAMED_REFERENCE (agrees; verified numerically).
"""
from ._base import CENTERING_ERROR, MISSING_TERM, OTHER_ERROR, WRONG_MODEL, CaseRef, NumericOracle
from ._common import S, ctrl, law_family, no_eif, nui, obs, tgt

(Y, Sv, Iap, Ias, b, c, t, g1, g0, hM, u, ub, v, vb, uz, ubz, theta) = S(
    "Y", "S", "I_ap", "I_as", "b", "c", "t", "g1_W", "g0_W", "h_M", "u", "ubar", "v", "vbar", "u_Z",
    "ubar_Z", "theta")


def _build(u_=u, ub_=ub, odds=True, inv_t=True, centre="pop", swap=False, scores=True):
    tt = t if inv_t else 1
    o = (1 - c) / c if odds else 1
    out = Sv * Iap / (tt * g1) * o * hM * (Y - b)
    if scores:
        zt, mt = ((1 - Sv) * Iap / (tt * g1), (1 - Sv) * Ias / (tt * g0))
        if swap:
            zt, mt = (1 - Sv) * Ias / (tt * g0), (1 - Sv) * Iap / (tt * g1)
        out += zt * (u_ - ub_) + mt * (v - vb)
        if centre == "pop":
            out += (1 - Sv) / tt * (vb - theta)
        elif centre == "bare":
            out += vb - theta
        elif centre == "outside":
            out += (1 - Sv) / tt * vb - theta
    return out


REF = _build()


def _laws():
    return law_family(["S", "W", "A", "Z", "M", "Y"],
                      {k: [0, 1] for k in ("S", "W", "A", "Z", "M", "Y")}, [831, 832, 833],
                      exclude=lambda o: o["S"] == 0 and o["Y"] != 0)


def _p(L, **kw):
    return L.prob(**kw)


def _b(L, z, m, w):
    return L.cond_E(lambda o: o["Y"], S=1, A=1, Z=z, M=m, W=w)


def _q(L, z, w):  # P(Z=z | A=a', W=w, S=0)
    return _p(L, S=0, W=w, A=1, Z=z) / _p(L, S=0, W=w, A=1)


def _pm(L, m, w):  # P(M=m | A=a*, W=w, S=0)
    return _p(L, S=0, W=w, A=0, M=m) / _p(L, S=0, W=w, A=0)


def _pzm(L, z, m, w):  # P(Z=z, M=m | A=a', W=w, S=0)
    return _p(L, S=0, W=w, A=1, Z=z, M=m) / _p(L, S=0, W=w, A=1)


def _pmz(L, m, z, w):  # P(M=m | A=a*, Z=z, W=w, S=0) (wrong answers only)
    return _p(L, S=0, W=w, A=0, Z=z, M=m) / _p(L, S=0, W=w, A=0, Z=z)


def _u(L, z, w):
    return sum(_pm(L, m, w) * _b(L, z, m, w) for m in (0, 1))


def _ubar(L, w):
    return sum(_q(L, z, w) * _u(L, z, w) for z in (0, 1))


def _v(L, m, w):
    return sum(_q(L, z, w) * _b(L, z, m, w) for z in (0, 1))


def _vbar(L, w):
    return sum(_pm(L, m, w) * _v(L, m, w) for m in (0, 1))


def _theta(L):
    t0 = _p(L, S=0)
    return sum(_p(L, S=0, W=w) / t0 * _vbar(L, w) for w in (0, 1))


def _atoms(L, o):
    s, w, a, z, m = o["S"], o["W"], o["A"], o["Z"], o["M"]
    uz_ = sum(_pmz(L, mm, z, w) * _b(L, z, mm, w) for mm in (0, 1))
    ubz_ = sum(_q(L, zz, w) * sum(_pmz(L, mm, zz, w) * _b(L, zz, mm, w) for mm in (0, 1)) for zz in (0, 1))
    return {"Y": o["Y"], "S": s, "I_ap": 1.0 if a == 1 else 0.0, "I_as": 1.0 if a == 0 else 0.0,
            "g0_W": _p(L, S=0, W=w, A=0) / _p(L, S=0, W=w), "b": _b(L, z, m, w),
            "c": _p(L, S=1, A=1, Z=z, M=m, W=w) / _p(L, A=1, Z=z, M=m, W=w),
            "t": _p(L, S=0), "g1_W": _p(L, S=0, W=w, A=1) / _p(L, S=0, W=w),
            "h_M": _q(L, z, w) * _pm(L, m, w) / _pzm(L, z, m, w),
            "u": _u(L, z, w), "ubar": _ubar(L, w), "v": _v(L, m, w), "vbar": _vbar(L, w),
            "u_Z": uz_, "ubar_Z": ubz_, "theta": _theta(L)}


CASE = CaseRef(
    original_id="E04_transported_mediation", family="E_modern", category="EIF_POSITIVE",
    title="Transported interventional mediation component",
    atoms=[obs("Y", "outcome (observed when S = 1; coded 0 otherwise)"),
           obs("S", "population indicator (1 = source)", support=[0, 1]),
           obs("I_ap", "1{A = a'}", r"\mathbb{1}\{A=a'\}"),
           obs("I_as", "1{A = a*}", r"\mathbb{1}\{A=a^\star\}"),
           nui("b", "b(Z,M,W) = E[Y|S=1,A=a',Z,M,W]", r"b(Z,M,W)", r"E[Y \mid S=1, A=a', Z, M, W]"),
           nui("c", "c(a',Z,M,W) = P(S=1|A=a',Z,M,W)", r"c(a',Z,M,W)", r"P(S=1 \mid A=a', Z, M, W)"),
           nui("t", "t = P(S=0)", r"t", r"P(S=0)"),
           nui("g1_W", "g(a'|W) = P(A=a'|W,S=0)", r"g(a' \mid W)", r"P(A=a' \mid W, S=0)"),
           nui("g0_W", "g(a*|W) = P(A=a*|W,S=0)", r"g(a^\star \mid W)", r"P(A=a^\star \mid W, S=0)"),
           nui("h_M", "h_M = q(Z|a',W) p(M|a*,W)/p(Z,M|a',W)", r"h_M(Z,M,W)",
               r"\frac{q(Z \mid a',W)\, p(M \mid a^\star,W)}{p(Z,M \mid a',W)}"),
           nui("u", "u(Z,W) = int b(Z,m,W) dP(m|a*,W,S=0)", r"u(Z,W)", r"\int b(Z,m,W)\,dP(m \mid a^\star,W,S=0)"),
           nui("ubar", "ubar(W) = int u(z,W) dP(z|a',W,S=0)", r"\bar u(W)", r"\int u(z,W)\,dP(z \mid a',W,S=0)"),
           nui("v", "v(M,W) = int b(z,M,W) dP(z|a',W,S=0)", r"v(M,W)", r"\int b(z,M,W)\,dP(z \mid a',W,S=0)"),
           nui("vbar", "vbar(W) = int v(m,W) dP(m|a*,W,S=0)", r"\bar v(W)", r"\int v(m,W)\,dP(m \mid a^\star,W,S=0)"),
           nui("u_Z", "int b(Z,m,W) dP(m|a*,Z,W,S=0) (wrong answers only)", r"\tilde u(Z,W)", r"\int b(Z,m,W)\,dP(m \mid a^\star,Z,W,S=0)"),
           nui("ubar_Z", "int u_Z(z,W) dP(z|a',W,S=0) (wrong answers only)", r"\tilde{\bar u}(W)", r"\int \tilde u(z,W)\,dP(z \mid a',W,S=0)"),
           tgt("theta", "theta(P)", r"\theta")],
    reference=REF,
    reference_latex=r"(see module docstring; case record E04 reference)",
    centered=True, target=["theta"],
    # A finite with two fixed levels a', a*: indicator pairs (1,0), (0,1), (0,0) (any other level)
    cells_spec=[{"S": s, "I_ap": ia, "I_as": ib} for s in (0, 1) for ia, ib in ((1, 0), (0, 1), (0, 0))],
    controls=[
        ctrl("bare_theta_centering", CENTERING_ERROR, "centring term vbar - theta without 1{S=0}/t",
             _build(centre="bare")),
        ctrl("theta_outside_indicator", CENTERING_ERROR, "1{S=0} vbar/t - theta", _build(centre="outside")),
        ctrl("missing_1_over_t", MISSING_TERM, "all 1/t factors dropped", _build(inv_t=False)),
        ctrl("no_transport_odds", MISSING_TERM, "outcome residual without (1-c)/c", _build(odds=False)),
        ctrl("mediator_given_Z", WRONG_MODEL, "mediator law conditioned on Z (natural-effect style)",
             _build(u_=uz, ub_=ubz)),
        ctrl("arms_swapped", OTHER_ERROR, "Z-term on A=a*, M-term on A=a'", _build(swap=True)),
        ctrl("known_target_laws", WRONG_MODEL, "target laws treated as known: outcome term only",
             _build(scores=False, centre="none")),
        no_eif("spurious_obstruction"),
    ],
    oracle=NumericOracle(True, "binary S, W, A, Z, M; Y binary, observed only when S = 1", _laws, _theta,
                         _atoms),
    audit="Agrees with literature_eif E_modern.E04_NAMED_REFERENCE and the case record.",
    literature_reference="benchmarks/literature_eif/references/E_modern.py:E04_NAMED_REFERENCE",
)
