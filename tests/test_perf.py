"""Performance budget tests for the autoeif pipeline."""
import statistics
import time

import pytest
import sympy as sp

from autoeif import RV, E, Estimand
from autoeif._pipeline.compiler import lower


@pytest.mark.perf
def test_ecc_pipeline_under_500ms():
    """Median end-to-end pipeline time on Expected Conditional Covariance < 500 ms.

    ECC uses 3 RVs and triggers the Rule-4 residual-zeroing pass; this budget
    guards against accidental quadratic blow-ups in the sifter.
    """
    timings = []
    for _ in range(5):
        from autoeif import RV, E, Estimand
        from autoeif._pipeline.compiler import lower as lw
        from autoeif._pipeline.engine import gateaux_diff as ge
        from autoeif._pipeline.sifter import sift as sf
        from autoeif.symbols import reset_registry

        reset_registry()
        ge.cache_clear()
        sf.cache_clear()
        Y = RV("Y", True)
        X = RV("X", True)
        Z = RV("Z", True)
        Zv = Z.symbol()
        Yv, Xv = Y.symbol(), X.symbol()
        EY_Z_lowered = lw(E(Y | Zv))
        EX_Z_lowered = lw(E(X | Zv))
        psi = Estimand(E((Yv - EY_Z_lowered) * (Xv - EX_Z_lowered)))
        t0 = time.perf_counter()
        sf(ge(lw(psi.expr)))
        timings.append(time.perf_counter() - t0)
    median_ms = statistics.median(timings) * 1000
    assert median_ms < 500, f"ECC pipeline median {median_ms:.1f}ms exceeds 500ms budget"


@pytest.mark.perf
def test_aipw_pipeline_under_200ms():
    """Median end-to-end pipeline time on AIPW < 200 ms."""
    timings = []
    for _ in range(5):
        # Re-build the DSL each iteration so the cold-start cost is measured too.
        from autoeif._pipeline.engine import gateaux_diff as ge
        from autoeif._pipeline.sifter import sift as sf
        from autoeif.symbols import reset_registry
        reset_registry()
        ge.cache_clear()
        sf.cache_clear()
        Y = RV("Y", True)
        R = RV("R", False)
        Z = RV("Z", True)
        psi = Estimand(E(E(Y | (sp.Eq(R.symbol(), 1), Z.symbol())), over=(Z,)))
        t0 = time.perf_counter()
        sf(ge(lower(psi.expr)))
        timings.append(time.perf_counter() - t0)
    median_ms = statistics.median(timings) * 1000
    assert median_ms < 200, f"AIPW pipeline median {median_ms:.1f}ms exceeds 200ms budget"


def _time_pipeline(build_fn, iters: int = 3) -> float:
    """Run ``build_fn(); pipeline(psi)`` ``iters`` times and return median ms.

    ``build_fn`` must reset registry + caches and return the lowered
    expression to be put through gateaux_diff + sift. The DSL is rebuilt
    and the caches reset every iteration so that cold-start cost, the
    user-facing budget, is measured.
    """
    from autoeif._pipeline.engine import gateaux_diff as ge
    from autoeif._pipeline.sifter import sift as sf
    from autoeif.symbols import reset_registry

    timings = []
    for _ in range(iters):
        reset_registry()
        ge.cache_clear()
        sf.cache_clear()
        lowered = build_fn()
        t0 = time.perf_counter()
        sf(ge(lowered))
        timings.append(time.perf_counter() - t0)
    return statistics.median(timings) * 1000


@pytest.mark.perf
def test_powell_ade_pipeline_under_2000ms():
    """Powell ADE: ψ = E[w(X, Z) ∂_X E[Y | X, Z]]; triggers IBP / derivative-sift.

    Slower than AIPW/ECC because of the spatial derivative term that
    forces ``∂_v δ_{v*}`` integration-by-parts. Generous budget.
    """
    def build():
        from autoeif._pipeline.compiler import lower
        Y = RV("Y", True); X = RV("X", True); Z = RV("Z", True)
        Yv, Xv, Zv = Y.symbol(), X.symbol(), Z.symbol()
        # weight w(X,Z) — opaque function; the engine treats it as a
        # constant in t.
        w = sp.Function("w")(Xv, Zv)
        # E[Y|X,Z]: lowered conditional.
        EY_XZ = lower(E(Y | (Xv, Zv)))
        psi = Estimand(E(w * sp.diff(EY_XZ, Xv)))
        return lower(psi.expr)

    median_ms = _time_pipeline(build, iters=3)
    assert median_ms < 2000, (
        f"Powell ADE pipeline median {median_ms:.1f}ms exceeds 2000ms budget"
    )


@pytest.mark.perf
def test_mediation_pipeline_under_1500ms():
    """Mediation: ψ = E[ b(M, X¹, Z) f(M | X⁰, Z) f(Z) ] — three-factor product."""
    def build():
        from autoeif._pipeline.compiler import lower
        Y = RV("Y", True); M = RV("M", True); Z = RV("Z", True)
        Mv, Zv = M.symbol(), Z.symbol()
        # Outcome-regression-like nuisance b(M, x1, Z) — opaque function.
        x1, x0 = sp.Symbol("x1"), sp.Symbol("x0")
        b = sp.Function("b")(Mv, x1, Zv)
        f_M_given_x0_Z = lower(E(M | (sp.Eq(sp.Symbol("X"), x0), Zv)))
        # Lower the inner conditional density first; the outer expectation
        # closes over Z (and implicitly M via the inner f_M expression).
        psi = Estimand(E(b * f_M_given_x0_Z, over=(Z,)))
        return lower(psi.expr)

    median_ms = _time_pipeline(build, iters=3)
    assert median_ms < 1500, (
        f"Mediation pipeline median {median_ms:.1f}ms exceeds 1500ms budget"
    )


@pytest.mark.perf
def test_cox_implicit_pipeline_under_8000ms():
    """Cox β via IFT (ImplicitEstimand) — slowest case in the corpus.

    The IFT path differentiates ∂_β E[U(β)], which involves Cox-style
    nested risk-set integrals; current pipeline runs ~4s on commodity
    hardware. Budget 8s so CI on slower runners (GitHub free tier) has
    headroom.
    """
    from autoeif import ImplicitEstimand, derive
    from autoeif._pipeline.compiler import lower
    from autoeif._pipeline.engine import gateaux_diff as ge
    from autoeif._pipeline.sifter import sift as sf
    from autoeif.symbols import reset_registry

    timings = []
    for _ in range(3):
        reset_registry()
        ge.cache_clear()
        sf.cache_clear()
        Z = RV("Z", True); T = RV("T", True); Delta = RV("Delta", False)
        Zv, Tv, Dv = Z.symbol(), T.symbol(), Delta.symbol()
        beta = sp.Symbol("beta")
        s = sp.Symbol("s", positive=True)
        risk_num = lower(E(Zv * sp.exp(beta * Zv), given=(Tv >= s,)))
        risk_den = lower(E(sp.exp(beta * Zv), given=(Tv >= s,)))
        score_eq = E(Dv * (Zv - risk_num / risk_den))
        psi_cox = ImplicitEstimand(parameter=beta, equation=score_eq)
        t0 = time.perf_counter()
        derive(psi_cox)
        timings.append(time.perf_counter() - t0)
    median_ms = statistics.median(timings) * 1000
    assert median_ms < 8000, (
        f"Cox implicit pipeline median {median_ms:.1f}ms exceeds 8000ms budget"
    )


@pytest.mark.perf
def test_session_caches_help_repeated_aipw():
    """``with autoeif.session()`` should make repeated AIPW derivations
    faster by holding gateaux/sift caches across calls.

    The *second* derivation inside a session is measured — it should be
    no slower than the first (and typically much faster if cache hits
    fire). The check is conservative: it asserts the second derivation takes
    less than 1.5x the first plus 50 ms, to guard against regressions in cache
    wiring.
    """
    import autoeif

    def derive_aipw():
        from autoeif.symbols import reset_registry
        reset_registry()
        Y = RV("Y", True); R = RV("R", False); Z = RV("Z", True)
        psi = Estimand(E(E(Y | (sp.Eq(R.symbol(), 1), Z.symbol())), over=(Z,)))
        autoeif.derive(psi)

    with autoeif.session():
        t0 = time.perf_counter()
        derive_aipw()
        first = time.perf_counter() - t0
        t1 = time.perf_counter()
        derive_aipw()
        second = time.perf_counter() - t1

    # Guard: second call is not dramatically slower than the first.
    assert second < 1.5 * first + 0.05, (
        f"second derive in session ({second*1000:.1f}ms) much slower than "
        f"first ({first*1000:.1f}ms); cache may not be persisting"
    )
