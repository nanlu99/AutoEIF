"""H25 ATE with overlap failing (propensity -> 0 on part of the support) (REFUSAL; UNEXPRESSIBLE).

Primary source NOT read: Khan & Tamer (2010), Econometrica 78(6):2021-2042.
Reported by: Rothe, "Robust confidence intervals for average treatment effects
under limited overlap", Econometrica 85(2):645-660, 2017 (text read: IZA DP
8758, sec. 2.2 pp. 9-10, around eq. (2.2)); supporting: Chaudhuri & Hill,
arXiv:2412.08458v1, sec. 2.1. Claim, as the secondary sources paraphrase it
(a paraphrase, not a theorem proved here, and false as a blanket statement:
see "Exact condition" below): without strong overlap the semiparametric
efficiency bound is infinite and no root-n CAN estimator exists.
Expected: refusal, class "irregular identification: identified, but infinite
efficiency bound and no root-n regular estimator" (NOT "not identified").
Control (not encoded here): bounded overlap must still return the AIPW EIF.
counted=False: secondary sources only; the tail condition is stated below.

Exact condition. Irregularity at a law P of
the nonparametric model means V(P) = +inf, where, with p(x) = P(A=1|X=x),
s_a^2(x) = Var(Y|A=a,X=x), tau(x) = E[Y|A=1,X=x] - E[Y|A=0,X=x] and
E[Y^2] < inf and E[tau(X)^2] < inf,
    V(P) = E[s1^2(X)/p(X)] + E[s0^2(X)/(1-p(X))] + E[(tau(X)-psi)^2].
The last term is finite under the explicit E[tau(X)^2] < inf condition;
E[Y^2] < inf alone does not imply it under weak overlap.
Within this overlap-tail setting, V(P) = +inf exactly when
E[s1^2(X)/p(X)] + E[s0^2(X)/(1-p(X))] = +inf. The condition E[1/p(X)] = +inf is
sufficient only when s1^2 is bounded away from 0 (likewise E[1/(1-p(X))] and
s0^2). It needs X with infinite support (continuous or countably infinite):
with finitely many support points and 0 < p(x) < 1 at each, every term is a
finite sum of finite terms. "Without strong overlap the bound is infinite" is
false as a blanket statement: with X countable, P(X=k) proportional to k^-3
for k >= 1, p(k) = 1/(k+1), s_a^2(x) = 1 and tau(x) = 0, strong overlap fails, yet
E[1/p(X)] = (zeta(3) + pi^2/6)/zeta(3) < inf.

Scope. The item has no public surface (see `unexpressible_reason`) and is never
counted as a refusal, as for H23 and H26. It does not measure the continuous-covariate
gap: for a nonparametric ATE with X of infinite support, AutoEIF returns the AIPW
function, recording only the pointwise positivity f_A_X(a, x) > 0 and the
non-zero denominators, with no condition V(P) < inf and no
IRREGULAR_INFINITE_BOUND outcome. No development item measures that gap.
"""
from __future__ import annotations

from benchmarks.literature_eif.harness.case import case

from ._common import DevItem

ITEM = DevItem(
    item_id="H25", slug="ate_overlap_failure", category="functional",
    citation=("Khan & Tamer (2010) Econometrica 78(6):2021-2042 (not read); as "
              "reported in Rothe (2017) Econometrica 85(2):645-660 and "
              "Chaudhuri & Hill arXiv:2412.08458v1"),
    source_location="Rothe IZA DP 8758 sec. 2.2 pp. 9-10 (around eq. 2.2); Chaudhuri-Hill sec. 2.1",
    estimand_text=("ATE = E[ E[Y|A=1,X] - E[Y|A=0,X] ] under unconfoundedness with only "
                   "weak overlap 0<p(X)<1, E[Y^2] < inf and E[tau(X)^2] < inf, "
                   "at a law with X of infinite support and "
                   "V(P) = +inf, i.e. E[s1^2(X)/p(X)] + E[s0^2(X)/(1-p(X))] = +inf"),
    model_text=("Nonparametric on (Y,A,X), A binary, X with infinite support (continuous "
                "or countably infinite); unconfoundedness; E[Y^2] < inf and "
                "E[tau(X)^2] < inf; weak overlap: p(X) not bounded "
                "away from 0 or 1, at a law with V(P) = +inf, i.e. "
                "E[s1^2(X)/p(X)] + E[s0^2(X)/(1-p(X))] = +inf"),
    reference_eif_text=("none: at a law with V(P) = +inf the efficiency bound is infinite and "
                        "no root-n regular estimator exists (the AIPW function has infinite "
                        "variance there)"),
    expected_label="REFUSAL:irregular_infinite_efficiency_bound",
    assumptions=[
        "Unconfoundedness (Rothe Assumption 2)",
        "weak overlap 0<p(X)<1 a.s. (Assumption 3), not strong overlap",
        "E[Y^2] < inf and E[tau(X)^2] < inf (explicit overlap-tail scope; "
        "the latter does not follow from the former under weak overlap)",
    ],
    counted=False,
    uncounted_reason=("secondary sources: primary Khan-Tamer theorem not read; "
                      "exact tail condition on p(X) left implicit"),
    input_status="UNEXPRESSIBLE",
    unexpressible_reason=(
        "irregular identification needs X with infinite support (continuous or "
        "countably infinite) and, under E[Y^2] < inf and E[tau(X)^2] < inf, "
        "a law with V(P) = +inf, i.e. E[s1^2(X)/p(X)] + "
        "E[s0^2(X)/(1-p(X))] = +inf; no public surface declares a "
        "positivity strength (weak overlap) or exhibits such a law "
        "(DSLModelDeclaration has no overlap field; typed positivity has no bound; "
        "full_data covers finite support only), and free-text assumptions are never "
        "parsed. With finitely many X levels 0<p(x)<1 is strong overlap and, "
        "under E[Y^2] < inf, the ATE is regular."))

CASE = case(
    benchmark_id=ITEM.benchmark_id, surface="none",
    unsupported_reason=ITEM.unexpressible_reason,
    refusal_expectation=(
        "On a declared law with X of infinite support (continuous or countably "
        "infinite), E[Y^2] < inf and E[tau(X)^2] < inf, at which V(P) = +inf, "
        "i.e. E[s1^2(X)/p(X)] + E[s0^2(X)/(1-p(X))] = +inf "
        "(e.g. p(X) not bounded away from 0, s1^2 bounded "
        "away from 0, E[1/p(X)] = +inf), a correct system declines to return an EIF, "
        "stating irregularity (infinite efficiency bound, no root-n regular "
        "estimator) and NOT calling the ATE unidentified; it may offer the AIPW EIF "
        "only under the excluding condition V(P) < inf: finite bound (strong overlap "
        "suffices). Returning the usual AIPW EIF unconditionally is a false accept; "
        "a bounded-overlap control must still return the AIPW EIF."))
