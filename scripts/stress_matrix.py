"""Generality stress matrix — where does the architecture stop being general?

Runs heterogeneous statistical functionals through each layer of the pipeline
and records which layer refuses. The point is NOT to collect passes; it is to
turn "unsupported" from a vague label into a precise, per-layer blocker that can
be designed against.

Layers probed, in order:

    derivation      AutoEIF produces a candidate at all
    canonical IR    the candidate fits the closed constructor set
    numeric         an independent Psi evaluator exists for the estimand
    route           a formal proof route claims applicability
    formal          the generated Lean certificate checks

Run:  PYTHONPATH=src python scripts/stress_matrix.py [--formal] [--only KEY]
"""
from __future__ import annotations

import argparse
import sys
import traceback
from dataclasses import dataclass, field
from typing import Callable, Optional

import sympy as sp

import autoeif
from autoeif import RV, Density, E, Estimand, ImplicitEstimand, Nuisance, Prob
from autoeif._pipeline.compiler import lower
from autoeif.ir import UnsupportedConstruct, from_sympy, serialize
from autoeif.symbols import reset_registry


@dataclass
class Probe:
    key: str
    category: str
    description: str
    build: Callable[[], tuple]
    spec_kind: Optional[str] = None


@dataclass
class Outcome:
    key: str
    category: str
    derivation: str = "-"
    ir: str = "-"
    numeric: str = "-"
    route: str = "-"
    formal: str = "-"
    blocker: str = ""
    layer: str = ""
    candidate: str = ""
    notes: list = field(default_factory=list)


def _rv(*names, discrete=()):
    reset_registry()
    return [RV(n, continuous=(n not in discrete)) for n in names]


# ---------------------------------------------------------------------------
# Probes
# ---------------------------------------------------------------------------
def p_constant():
    _rv("Y")
    return Estimand(E(sp.Integer(1))), set(), set()


def p_null():
    _rv("Y")
    return Estimand(E(sp.Integer(0))), set(), set()


def p_mean():
    (Y,) = _rv("Y")
    return Estimand(E(Y.symbol())), set(), set()


def p_second_moment():
    (Y,) = _rv("Y")
    return Estimand(E(Y.symbol() ** 2)), set(), set()


def p_cubic_moment():
    (Y,) = _rv("Y")
    return Estimand(E(Y.symbol() ** 3)), set(), set()


def p_variance():
    (Y,) = _rv("Y")
    y = Y.symbol()
    return Estimand(E((y - lower(E(y))) ** 2)), set(), set()


def p_covariance():
    Y, Z = _rv("Y", "Z")
    y, z = Y.symbol(), Z.symbol()
    return Estimand(E((y - lower(E(y))) * (z - lower(E(z))))), set(), set()


def p_ratio_of_means():
    Y, Z = _rv("Y", "Z")
    y, z = Y.symbol(), Z.symbol()
    return Estimand(lower(E(y)) / lower(E(z))), set(), set()


def p_density_at_point():
    (Y,) = _rv("Y")
    return Estimand(E(Density(Y))), {"fY"}, set()


def p_conditional_mean_functional():
    Y, Z = _rv("Y", "Z")
    z = Z.symbol()
    return Estimand(E(E(Y | z), over=(Z,))), set(), set()


def p_expected_cond_variance():
    Y, X = _rv("Y", "X")
    y, x = Y.symbol(), X.symbol()
    return Estimand(E((y - lower(E(Y | x))) ** 2)), set(), set()


def p_mar_aipw():
    Y, R, Z = _rv("Y", "R", "Z", discrete=("R",))
    rs, zs = R.symbol(), Z.symbol()
    est = Estimand(E(E(Y | (sp.Eq(rs, 1), zs)), over=(Z,)))
    nuis = [Nuisance("mu1", E(Y | (sp.Eq(rs, 1), zs))),
            Nuisance("pi", Prob(sp.Eq(rs, 1), given=(zs,))),
            Nuisance("fZ", ("marginal", (Z,)))]
    return (est, nuis), {"mu1", "pi", "fZ"}, {"psi_plug"}


def p_cdf_at_point():
    (Y,) = _rv("Y")
    y = Y.symbol()
    q = sp.Symbol("q", real=True)
    # Heaviside's second argument pins the value at zero. SymPy defaults to
    # 1/2, which is a different function from 1{x >= 0}; the canonical IR
    # refuses that convention rather than equating them silently.
    return Estimand(E(sp.Heaviside(q - y, 1))), set(), {"q"}


def p_quantile():
    (Y,) = _rv("Y")
    y = Y.symbol()
    q = sp.Symbol("q", real=True)
    # The closed convention 1{Y <= q}, stated explicitly: SymPy's default
    # Heaviside is the half convention, which the canonical IR refuses.
    return (ImplicitEstimand(parameter=q,
                             equation=E(sp.Heaviside(q - y, 1) - sp.Rational(1, 2))),
            set(), {"q"})


def p_late_wald():
    Y, A, Zi = _rv("Y", "A", "Zi", discrete=("A", "Zi"))
    z = Zi.symbol()
    num = lower(E(Y | sp.Eq(z, 1))) - lower(E(Y | sp.Eq(z, 0)))
    den = lower(E(A | sp.Eq(z, 1))) - lower(E(A | sp.Eq(z, 0)))
    return Estimand(num / den), set(), set()


def p_cox_implicit():
    T, D, X = _rv("T", "D", "X", discrete=("D",))
    beta = sp.Symbol("beta", real=True)
    t = sp.Symbol("t_time", real=True)
    xs, ts, ds = X.symbol(), T.symbol(), D.symbol()
    # The at-risk indicator is the SAME `Step` primitive the CDF uses --
    # 1{T >= t} -- with the closed convention stated explicitly.
    rn = lower(E(xs * sp.exp(beta * xs), given=(ts >= t,)))
    rd = lower(E(sp.exp(beta * xs), given=(ts >= t,)))
    return ImplicitEstimand(parameter=beta, equation=E(ds * (xs - rn / rd))), set(), set()


def p_multi_rv_mean():
    Y, Z, W = _rv("Y", "Z", "W")
    return Estimand(E(Y.symbol())), set(), set()


def p_mean_plus_zero():
    (Y,) = _rv("Y")
    return Estimand(E(Y.symbol() + 0)), set(), set()


def p_mean_scaled():
    (Y,) = _rv("Y")
    return Estimand(lower(E(2 * Y.symbol())) / 2), set(), set()


def p_mean_shuffled():
    Y, Z = _rv("Y", "Z")
    y, z = Y.symbol(), Z.symbol()
    return Estimand(E((y - z) + z)), set(), set()


def p_variance_expanded():
    (Y,) = _rv("Y")
    y = Y.symbol()
    return Estimand(lower(E(y ** 2)) - lower(E(y)) ** 2), set(), set()


def p_third_central_moment():
    (Y,) = _rv("Y")
    y = Y.symbol()
    m = lower(E(y))
    return Estimand(E((y - m) ** 3)), set(), set()


def p_scaled_mean():
    (Y,) = _rv("Y")
    return Estimand(2 * lower(E(Y.symbol()))), set(), set()


def p_mdp_h2():
    reset_registry()
    m = autoeif.mdp_dr_ope_model(horizon=2)
    idents = (autoeif.mdp_dr_ope_identities(model=m)
              + autoeif.mdp_dr_ope_textbook_form(model=m))
    return (m.estimand, idents, "identities"), set(), set()


PROBES = [
    Probe("constant", "1 constant", "E[1]", p_constant, "constant"),
    Probe("null", "18 degenerate", "E[0]", p_null, "constant"),
    Probe("mean", "2 linear", "E[Y]", p_mean, "mean"),
    Probe("second_moment", "3 polynomial", "E[Y^2]", p_second_moment, "moment2"),
    Probe("cubic_moment", "3 polynomial", "E[Y^3]", p_cubic_moment, "moment3"),
    Probe("variance", "4 variance", "Var(Y)", p_variance, "variance"),
    Probe("covariance", "4 covariance", "Cov(Y,Z)", p_covariance, "covariance"),
    Probe("ratio_of_means", "5 ratio", "E[Y]/E[Z]", p_ratio_of_means, "ratio_of_means"),
    Probe("density_at_point", "6 density", "E[f(Y)]", p_density_at_point),
    Probe("cond_mean_functional", "7 conditional", "E[E[Y|Z]]",
          p_conditional_mean_functional, "iterated_mean"),
    Probe("expected_cond_variance", "7 conditional", "E[(Y-E[Y|X])^2]",
          p_expected_cond_variance),
    Probe("mar_aipw", "8/9/10 nuisance+coarsening", "E[E[Y|R=1,Z]]",
          p_mar_aipw, "mar_mean"),
    Probe("cdf_at_point", "13 CDF", "P(Y<=q)", p_cdf_at_point, "cdf"),
    Probe("quantile", "14 quantile", "q: F(q)=1/2", p_quantile,
          "quantile_estimating_equation"),
    Probe("late_wald", "15 LATE/IV", "Wald ratio", p_late_wald),
    Probe("cox_implicit", "12 implicit", "Cox beta", p_cox_implicit),
    Probe("mdp_h2", "16 longitudinal", "MDP DR-OPE H=2", p_mdp_h2),
    Probe("multi_rv_mean", "20 multi-RV", "E[Y], 3 RVs", p_multi_rv_mean,
          "poly_mean_3rv"),
    Probe("mean_plus_zero", "19 equivalent", "E[Y+0]", p_mean_plus_zero,
          "poly_mean"),
    Probe("mean_scaled", "19 equivalent", "E[2Y]/2", p_mean_scaled, "poly_mean"),
    Probe("mean_shuffled", "19 equivalent", "E[(Y-Z)+Z]", p_mean_shuffled,
          "poly_mean_diff"),
    Probe("variance_expanded", "19 equivalent", "E[Y^2]-E[Y]^2",
          p_variance_expanded, "poly_variance"),
    Probe("third_central_moment", "3 polynomial", "E[(Y-EY)^3]",
          p_third_central_moment, "poly_third_central"),
    Probe("scaled_mean", "2 linear", "2E[Y]", p_scaled_mean, "poly_mean_scaled"),
]

_SPEC_MAP = {
    "constant": {"estimand": {"kind": "constant", "value": 1},
                 "model": {"kind": "nonparametric", "observation": ["Y"]}},
    "mean": {"estimand": {"kind": "mean", "of": "Y"},
             "model": {"kind": "nonparametric", "observation": ["Y"]}},
    "variance": {"estimand": {"kind": "variance", "of": "Y"},
                 "model": {"kind": "nonparametric", "observation": ["Y"]}},
    "moment2": {"estimand": {"kind": "moment", "of": "Y", "power": 2},
                "model": {"kind": "nonparametric", "observation": ["Y"]}},
    "moment3": {"estimand": {"kind": "moment", "of": "Y", "power": 3},
                "model": {"kind": "nonparametric", "observation": ["Y"]}},
    "covariance": {"estimand": {"kind": "covariance", "of": "Y", "other": "Z"},
                   "model": {"kind": "nonparametric", "observation": ["Y", "Z"]}},
    "ratio_of_means": {"estimand": {"kind": "ratio_of_means", "numerator": "Y",
                                    "denominator": "Z"},
                       "model": {"kind": "nonparametric",
                                 "observation": ["Y", "Z"]}},
    "cdf": {"estimand": {"kind": "cdf", "of": "Y", "at": "1/2"},
            "model": {"kind": "nonparametric", "observation": ["Y"]}},
    "mar_mean": {"estimand": {"kind": "mar_mean", "outcome": "Y",
                              "indicator": "R", "covariate": "Z"},
                 "model": {"kind": "nonparametric",
                           "observation": ["Y", "R", "Z"]}},
    # `polynomial_moment` is the general linear-combination-of-moments family.
    # It is what makes the rows below reachable from the public input layer
    # without adding a bespoke estimand kind for each spelling.
    "poly_mean": {"estimand": {"kind": "polynomial_moment",
                               "terms": [{"coeff": 1, "moments": [{"Y": 1}]}]},
                  "model": {"kind": "nonparametric", "observation": ["Y"]}},
    "poly_mean_scaled": {"estimand": {"kind": "polynomial_moment",
                                      "terms": [{"coeff": 2,
                                                 "moments": [{"Y": 1}]}]},
                         "model": {"kind": "nonparametric",
                                   "observation": ["Y"]}},
    "poly_mean_3rv": {"estimand": {"kind": "polynomial_moment",
                                   "terms": [{"coeff": 1,
                                              "moments": [{"Y": 1}]}]},
                      "model": {"kind": "nonparametric",
                                "observation": ["Y", "Z", "W"]}},
    "poly_mean_diff": {"estimand": {"kind": "polynomial_moment",
                                    "terms": [{"coeff": 1,
                                               "moments": [{"Y": 1}]},
                                              {"coeff": -1,
                                               "moments": [{"Z": 1}]},
                                              {"coeff": 1,
                                               "moments": [{"Z": 1}]}]},
                       "model": {"kind": "nonparametric",
                                 "observation": ["Y", "Z"]}},
    "poly_variance": {"estimand": {"kind": "polynomial_moment",
                                   "terms": [{"coeff": 1,
                                              "moments": [{"Y": 2}]},
                                             {"coeff": -1,
                                              "moments": [{"Y": 1}, {"Y": 1}]}]},
                      "model": {"kind": "nonparametric", "observation": ["Y"]}},
    "poly_third_central": {
        "estimand": {"kind": "polynomial_moment",
                     "terms": [{"coeff": 1, "moments": [{"Y": 3}]},
                               {"coeff": -3, "moments": [{"Y": 2}, {"Y": 1}]},
                               {"coeff": 2, "moments": [{"Y": 1}, {"Y": 1},
                                                        {"Y": 1}]}]},
        "model": {"kind": "nonparametric", "observation": ["Y"]}},
    "iterated_mean": {"estimand": {"kind": "iterated_mean", "of": "Y",
                                   "given": "Z"},
                      "model": {"kind": "nonparametric",
                                "observation": ["Y", "Z"]}},
    "quantile_estimating_equation": {
        "estimand": {"kind": "estimating_equation", "parameter": "q",
                     "bracket": [-2, 2],
                     "score": [{"indicators": [{"of": "Y", "op": "<=",
                                                "at": "parameter"}]},
                               {"coeff": "-1/2"}]},
        "model": {"kind": "nonparametric", "observation": ["Y"]}},
}


def _derive(built):
    obj = built[0]
    if isinstance(obj, tuple) and len(obj) == 3 and obj[2] == "identities":
        return autoeif.derive(obj[0], identities=obj[1])
    if isinstance(obj, tuple) and len(obj) == 2:
        return autoeif.derive(obj[0], nuisances=obj[1])
    return autoeif.derive(obj)


def run_probe(probe: Probe, do_formal: bool) -> Outcome:
    out = Outcome(key=probe.key, category=probe.category)
    try:
        built = probe.build()
        nuis_names, params = built[1], built[2]
    except Exception as exc:
        out.derivation = "FAIL"
        out.layer = "input/model construction"
        out.blocker = f"{type(exc).__name__}: {str(exc)[:170]}"
        return out

    try:
        raw = _derive(built).raw
        out.derivation = "ok"
    except Exception as exc:
        out.derivation = "FAIL"
        out.layer = "symbolic derivation"
        out.blocker = f"{type(exc).__name__}: {str(exc)[:170]}"
        return out

    try:
        from autoeif.pipeline import _name_marginal_densities
        from autoeif.symbols import all_rvs

        psi = sp.Symbol("psi_plug", real=True)
        raw2 = raw.xreplace({it: psi for it in raw.atoms(sp.Integral)})
        # Every registered coordinate has a marginal density `f_<name>`; a
        # derivation that produced one (a threshold moving with a parameter)
        # reaches the IR as a `Density` node, as it does in the pipeline.
        density_names = {f"f_{rv.name}": rv.name for rv in all_rvs()}
        node = from_sympy(_name_marginal_densities(raw2), nuisance_names=nuis_names,
                          param_names=set(params) | {"psi_plug"},
                          density_names=density_names)
        out.ir = "ok"
        out.candidate = serialize(node)[:100]
    except UnsupportedConstruct as exc:
        out.ir = "UNSUPPORTED"
        out.layer = "canonical IR"
        out.blocker = str(exc)[:200]
        return out
    except Exception as exc:
        out.ir = "FAIL"
        out.layer = "canonical IR"
        out.blocker = f"{type(exc).__name__}: {str(exc)[:170]}"
        return out

    if probe.spec_kind is None:
        out.numeric = out.route = out.formal = "n/a"
        out.layer = "input layer"
        out.blocker = ("derivable and canonicalisable; no typed specification is "
                       "registered for this probe in this matrix, so the input "
                       "layer, numerics and routes are not exercised here")
        return out

    from autoeif.formal.routes import select_route, unsupported_reason
    from autoeif.numeric import DiscreteLayerInapplicable, psi_evaluator
    from autoeif.spec import ProblemSpec

    spec = ProblemSpec.from_dict(_SPEC_MAP[probe.spec_kind])
    spec.validate()
    try:
        psi_evaluator(spec)
        out.numeric = "ok"
    except NotImplementedError as exc:
        out.numeric = "UNSUPPORTED"
        out.layer = "numerical evaluator"
        out.blocker = str(exc)[:170]
    except DiscreteLayerInapplicable as exc:
        # Structural, not missing: the discrete layer declines by design and
        # the continuous layer carries the falsification.
        out.numeric = "continuous only"
        out.notes.append(str(exc)[:170])

    route = select_route(spec, node)
    if route is None:
        out.route = "none"
        if not out.blocker:
            out.layer = "proof-route selection"
            out.blocker = unsupported_reason(spec, node)[:200]
    else:
        out.route = route.name

    if do_formal and route is not None:
        from autoeif.pipeline import run as run_pipeline
        r = run_pipeline(spec, artifact_dir=f"build/stress/{probe.key}")
        out.formal = r.formal.status if r.formal else "-"
        out.numeric = r.numerical.status
        if r.verdict != "FORMALLY_VERIFIED":
            out.layer = out.layer or "formal verification"
            out.blocker = out.blocker or r.verdict
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--formal", action="store_true", help="also run Lean (slow)")
    ap.add_argument("--only", help="run a single probe key")
    args = ap.parse_args()

    probes = [p for p in PROBES if not args.only or p.key == args.only]
    results = []
    for p in probes:
        try:
            results.append(run_probe(p, args.formal))
        except Exception:
            traceback.print_exc()
            o = Outcome(key=p.key, category=p.category)
            o.blocker = "probe harness error"
            results.append(o)

    hdr = (f"{'case':24} {'category':26} {'deriv':7} {'IR':12} {'num':10} "
           f"{'route':30} {'formal':9}")
    print(hdr)
    print("-" * len(hdr))
    for o in results:
        print(f"{o.key:24} {o.category:26} {o.derivation:7} {o.ir:12} "
              f"{o.numeric:10} {o.route:30} {o.formal:9}")

    print("\n\nBLOCKERS (layer that refused)\n" + "=" * 70)
    for o in results:
        if o.blocker:
            print(f"\n{o.key}  [{o.layer}]\n    {o.blocker}")

    d_ok = sum(1 for o in results if o.derivation == "ok")
    i_ok = sum(1 for o in results if o.ir == "ok")
    print(f"\n\nderivation ok: {d_ok}/{len(results)};  canonical IR ok: {i_ok}/{len(results)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
