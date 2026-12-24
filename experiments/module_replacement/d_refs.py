"""Reference typed specs for the 35 certifiable cases, the accepted alternates, and the structural comparator.

The reference specs are shipped in data/ref_specs/ (typed cases = the example/benchmark spec files of the repository,
lifted cases = the output of autoeif.lift.lift_dsl_estimand). TYPED below lists which cases are typed-direct.
"""
from __future__ import annotations

import copy
import json
from fractions import Fraction
from pathlib import Path

PKG = Path(__file__).resolve().parent
REF_SPECS = PKG / "data" / "ref_specs"   # the 35 reference typed specs (+ accepted alternates)

TYPED = {
    "A01_constant": "examples/specs/constant_functional.json",
    "A02_mean": "examples/specs/nonparametric_mean.json",
    "A03_second_moment": "examples/specs/second_moment.json",
    "A04_third_moment": "benchmarks/literature_eif/specs/json/third_moment.json",
    "A05_variance": "examples/specs/variance.json",
    "A06_covariance": "examples/specs/covariance.json",
    "A07_ratio_of_means": "examples/specs/ratio_of_means.json",
    "A08_cdf_at_point": "examples/specs/cdf_at_point.json",
    "A09_quantile": "examples/specs/quantile_estimating_equation.json",
    "A10_mar_mean": "examples/specs/mar_mean_aipw.json",
    "A11_potential_outcome_mean": "examples/specs/potential_outcome_mean.json",
    "A12_ate": "examples/specs/ate_aipw.json",
    "A13_iterated_mean": "examples/specs/iterated_mean.json",
    "A15_score_span_mean": "examples/specs/restricted_score_span_mean.json",
    "A16_factorized_known_propensity": "examples/specs/factorized_known_propensity.json",
    "B03_frangakis_mar_mean_typed": "examples/specs/mar_mean_aipw.json",
}
LIFTED = ["B01_reference_population_mean", "B02_frangakis_mar_mean", "B07_reference_population_mean_discrete",
          "C01_cox_beta_ift", "C02_cox_beta_score_operator", "D01_ipsi_single", "D02_ipsi_longitudinal",
          "D03_ipsi_delta_one", "E01_lmtp_single_time", "E02_lmtp_longitudinal", "E03_stochastic_mediation",
          "E04_transported_mediation", "E06_lmtp_shift_continuous", "E08_stochastic_dose_response",
          "F01_bandit_h1", "F02_finite_h2_mdp", "F03_finite_h3_mdp", "F04_infinite_discounted",
          "F05_finite_h2_nmdp"]
NO_CERT = ["B04_average_density_value", "B05_optimal_rule_value_exceptional", "B06_max_of_two_means_exceptional",
           "E05_lmtp_threshold_negative", "E07_dose_response_point_negative"]
OBSTRUCTION = ["B05_optimal_rule_value_exceptional", "B06_max_of_two_means_exceptional",
               "E05_lmtp_threshold_negative", "E07_dose_response_point_negative"]
ALL_CASES = sorted(list(TYPED) + LIFTED + NO_CERT)
assert len(ALL_CASES) == 40


def group(case: str) -> str:
    return "typed16" if case in TYPED else "lifted19" if case in LIFTED else "nocert5"


def _strip(d):
    d = copy.deepcopy(d)
    d.pop("_comment", None)
    for v in d.values():
        if isinstance(v, dict):
            v.pop("_comment", None)
    return d


def reference(case: str) -> dict:
    return _strip(json.loads((REF_SPECS / f"{case}.json").read_text()))


def alternates(case: str) -> dict:
    """name -> spec. Extra specs that are ALSO run through the kernel; a translation whose candidate
    hash equals the candidate hash of an alternate that the kernel certifies counts as correct
    (method 'hash:<name>'). Each alternate is a reading of the PACKET that the reference spec does not
    cover (the reference fixes something the packet leaves open, or names it differently)."""
    ref = reference(case)
    out = {}
    e = ref["estimand"]
    if case == "B01_reference_population_mean":
        a = copy.deepcopy(ref); a["estimand"].pop("density_table_sha256", None); out["no_digest"] = a
    if case == "B07_reference_population_mean_discrete":
        a = copy.deepcopy(ref); a["estimand"].pop("density_table_sha256", None); a["estimand"].pop("reference_law", None)
        out["no_reference_law"] = a      # the packet gives no numbers for g_0; the prompt does not advertise reference_law
    if case in ("C01_cox_beta_ift", "C02_cox_beta_score_operator"):
        t, d, x = e["time"], e["event"], e["covariate"]
        if e["kind"] == "cox_score_root":
            out["cox_model_form"] = {"estimand": {"kind": "cox_ph_score_operator", "time": t, "event": d,
                                                  "covariate": x, "parameter": "theta"},
                                     "model": {"kind": "cox_proportional_hazards", "observation": [t, d, x]}}
        else:
            out["score_root_form"] = {"estimand": {"kind": "cox_score_root", "time": t, "event": d,
                                                   "covariate": x, "parameter": "w"},
                                      "model": {"kind": "nonparametric", "observation": [t, d, x]}}
    if case == "E03_stochastic_mediation":
        a = copy.deepcopy(ref); a["estimand"]["epsilon"] = 2; out["epsilon_2"] = a   # the packet fixes e^delta = 2
    if case == "F04_infinite_discounted":
        # NOTE: the kernel REQUIRES model.conditional_independence = "declared" here, a field the
        # translation prompt does not advertise; a spec without it is invalid (interface property).
        b = copy.deepcopy(ref); b["estimand"]["next_state"] = "S_prime"
        b["model"]["observation"] = ["S", "A", "R", "S_prime"]; b["model"]["factors"][3]["of"] = "S_prime"
        out["Sprime"] = b
    if case == "F01_bandit_h1":
        a = copy.deepcopy(ref); a["estimand"]["stages"] = [["S", "A", "R"]]; a["model"]["observation"] = ["S", "A", "R"]
        out["packet_names"] = a
    if case in ("F01_bandit_h1", "F02_finite_h2_mdp", "F03_finite_h3_mdp", "F05_finite_h2_nmdp"):
        a = copy.deepcopy(out.get("packet_names", ref)); a["estimand"]["state_measure"] = "counting"
        out["counting_states"] = a
    if case == "F01_bandit_h1":
        a = copy.deepcopy(out["packet_names"]); a["model"]["kind"] = "nmdp"; out["packet_names_nmdp"] = a
    if case == "E01_lmtp_single_time":
        a = copy.deepcopy(ref); a["estimand"]["covariate_levels"] = [0, 1, 2]; out["three_covariate_levels"] = a
    if case == "A09_quantile":
        a = copy.deepcopy(ref); a["estimand"]["bracket"] = [-10, 10]; out["bracket_10"] = a
    if case == "A01_constant":
        a = copy.deepcopy(ref); a["estimand"].pop("value", None); out["no_value"] = a
        b = copy.deepcopy(ref); b["estimand"]["value"] = 0; out["value_0"] = b
    if case == "D03_ipsi_delta_one":
        a = copy.deepcopy(ref); a["estimand"]["delta"] = 1; out["delta_int"] = a
    return out


# ---------------------------------------------------------------------------------------------
# Structural comparison (method 'spec'): same question up to names and packet-open fields.
# ---------------------------------------------------------------------------------------------
#: estimand fields that only NAME a nuisance / parameter symbol, or record provenance
NAME_ONLY = {"reference_density", "selected_density", "regression", "policy", "initial_law",
             "density_table_sha256"}
#: (case prefix, field) pairs the PACKET leaves open; any value is accepted there
OPEN = {
    "A01": {"value"},                 # c is an unspecified constant
    "A09": {"bracket", "parameter"},  # no bracket in the packet
    "B07": {"reference_law"},         # no numbers for g_0 in the packet
    "E01": {"covariate_levels"},      # L is a general covariate in the packet
    "E04": {"active", "control"},     # a', a* are unnamed levels (must still be two distinct values)
    "F01": {"state_measure"}, "F02": {"state_measure"}, "F03": {"state_measure"},
    "F04": {"state_measure"}, "F05": {"state_measure"},   # 'general measurable space'
    "C01": {"parameter"}, "C02": {"parameter"},
}
#: fields holding a symbolic-or-numeric scalar where the reference is symbolic
SCALAR_ACCEPT = {
    "E03": {"epsilon": ["epsilon", "2", "eps", "e_delta", "exp_delta"]},   # packet: e^delta = 2
    "D01": {"delta": None}, "D02": {"delta": None}, "E06": {"delta": None},  # None = any identifier
}


def _num(x):
    if isinstance(x, bool):
        return x
    if isinstance(x, (int, Fraction)):
        return str(Fraction(x))
    if isinstance(x, float):
        return repr(x)
    if isinstance(x, str):
        try:
            return str(Fraction(x.strip()))
        except Exception:  # noqa: BLE001
            return x
    return x


def _canon(x, ren):
    if isinstance(x, dict):
        return {(ren.get(k, k) if isinstance(k, str) else k): _canon(v, ren) for k, v in sorted(x.items())}
    if isinstance(x, (list, tuple)):
        return [_canon(v, ren) for v in x]
    if isinstance(x, str):
        return ren.get(x, _num(x))
    return _num(x)


def _coords(spec):
    return list(spec.get("model", {}).get("observation", []) or [])


def _collect_roles(e, path=()):
    """(path, value) for every string leaf of the estimand (role -> coordinate name)."""
    out = []
    if isinstance(e, dict):
        for k in sorted(e):
            out += _collect_roles(e[k], path + (k,))
    elif isinstance(e, (list, tuple)):
        for i, v in enumerate(e):
            out += _collect_roles(v, path + (i,))
    elif isinstance(e, str):
        out.append((path, e))
    return out


_DEFAULTS = {"stochastic_dose_response": {"intervention_density": "marginal"},
             "fixed_reference_selected_mean": {"reference_measure": "lebesgue"}}


def structural_equal(case: str, trans: dict, ref: dict) -> tuple[bool, str]:
    """True iff `trans` is `ref` up to (i) a consistent renaming of coordinates, (ii) name-only fields,
    (iii) fields the packet leaves open, (iv) free text, typed assumption entries and observation order."""
    pre = case[:3]
    try:
        # Comparator rules:
        # (1) estimand-level free text `_comment` is ignored; (2) a field whose explicit value equals the schema default
        # is equal to the field being absent (E08 intervention_density="marginal"; B01 reference_measure="lebesgue").
        te, re_ = dict(trans["estimand"]), dict(ref["estimand"])
        for _e in (te, re_):
            _e.pop("_comment", None)
            for _k, _v in _DEFAULTS.get(_e.get("kind"), {}).items():
                _e.setdefault(_k, _v)
        tm, rm = dict(trans["model"]), dict(ref["model"])
    except Exception:  # noqa: BLE001
        return False, "not a spec"
    if te.get("kind") != re_.get("kind"):
        return False, f"estimand kind {te.get('kind')!r} != {re_.get('kind')!r}"
    if te.get("scale", "hazard_ratio") != re_.get("scale", "hazard_ratio") and te.get("kind") == "cox_score_root":
        # a different reporting scale is a different target (C01: the reference is the beta scale, scale 'log'; a
        # 'cox_score_root' written without `scale` is the hazard-ratio w = e^beta problem): flagged as a mismatch
        return False, f"estimand scale {te.get('scale', 'hazard_ratio')!r} != {re_.get('scale', 'hazard_ratio')!r}"
    if tm.get("kind") != rm.get("kind"):
        return False, f"model kind {tm.get('kind')!r} != {rm.get('kind')!r}"
    drop = NAME_ONLY | OPEN.get(pre, set())
    scal = SCALAR_ACCEPT.get(pre, {})
    for f, allowed in scal.items():
        tv, rv = te.get(f), re_.get(f)
        if tv is None:
            return False, f"missing {f}"
        if allowed is None:
            ok = isinstance(tv, str) and tv.isidentifier() if (isinstance(rv, str) and rv.isidentifier()) else _num(tv) == _num(rv)
        else:
            ok = str(_num(tv)) in [str(_num(a)) for a in allowed]
        if not ok:
            return False, f"{f}={tv!r} not accepted"
    te = {k: v for k, v in te.items() if k not in drop and k not in scal}
    re2 = {k: v for k, v in re_.items() if k not in drop and k not in scal}
    if pre == "E04":
        a, c = trans["estimand"].get("active"), trans["estimand"].get("control")
        if {str(_num(a)), str(_num(c))} != {"0", "1"}:
            return False, "active/control are not the two levels 0 and 1"
    # consistent coordinate renaming: positions of coordinate names in the two estimands must agree
    tcoords, rcoords = set(_coords(trans)), set(_coords(ref))
    ren = {}
    tr, rr = _collect_roles(te), _collect_roles(re2)
    if [p for p, _ in tr] != [p for p, _ in rr]:
        return False, "estimand fields differ"
    for (p, tv), (_, rv) in zip(tr, rr):
        if rv in rcoords:
            if tv not in tcoords:
                return False, f"{'.'.join(map(str, p))}: {tv!r} is not an observed coordinate"
            if ren.setdefault(tv, rv) != rv:
                return False, "inconsistent coordinate roles"
    if len(set(ren.values())) != len(ren):
        return False, "two coordinates mapped to one"
    if _canon(te, ren) != _canon(re2, {}):
        return False, "estimand parameters differ"
    # model: same coordinates (after renaming; unnamed extras must match by name), same structure
    tobs = sorted(ren.get(c, c) for c in tcoords)
    if tobs != sorted(rcoords):
        return False, f"observation {sorted(tcoords)} != {sorted(rcoords)}"
    for key in ("generator", "factors"):
        tv, rv = tm.get(key), rm.get(key)
        if (tv or None) is None and (rv or None) is None:
            continue
        if key == "factors":
            def norm(fs):
                return sorted(json.dumps({"of": ren.get(f.get("of"), f.get("of")),
                                          "given": sorted(ren.get(g, g) for g in (f.get("given") or [])),
                                          "status": f.get("status", "unrestricted")}, sort_keys=True)
                              for f in (fs or []))
            if norm(tv) != norm(rv):
                return False, "model.factors differ"
        elif _canon(tv, ren) != _canon(rv, {}):
            return False, f"model.{key} differs"
    return True, "spec-equal"
