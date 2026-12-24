"""Shared helpers of the notation bridge (candidate formula -> kernel candidate, checked by the kernel). Experiment-only; nothing here touches the repo."""
import json, os, sys, time, traceback, hashlib
from pathlib import Path

# Work directory $MR_WORK/b (raw/b/{candidates,results,...} are written there); frozen inputs are in <package>/data/.
# WT = the kernel checkout whose spec files and benchmarks/ are read (default: the repository root; env B_WT overrides).
PKG = Path(__file__).resolve().parent.parent
BJ = Path(os.environ.get("MR_WORK", "work")).resolve() / "b"
DATA = PKG / "data"
DATA_B = DATA / "b"          # frozen bridge case list (frozen_cases.txt) and exclusions (excluded_cases.json)
WT = Path(os.environ.get("B_WT", str(PKG.parent.parent)))

#: benchmark id -> typed reference spec in the kernel checkout (16 typed cases).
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
#: cases reached through the DSL -> typed semantic lift (benchmark harness path).
LIFTED = ["B01_reference_population_mean", "B02_frangakis_mar_mean", "B07_reference_population_mean_discrete",
          "C01_cox_beta_ift", "C02_cox_beta_score_operator", "D01_ipsi_single", "D02_ipsi_longitudinal",
          "D03_ipsi_delta_one", "E01_lmtp_single_time", "E02_lmtp_longitudinal", "E03_stochastic_mediation",
          "E04_transported_mediation", "E06_lmtp_shift_continuous", "E08_stochastic_dose_response",
          "F01_bandit_h1", "F02_finite_h2_mdp", "F03_finite_h3_mdp", "F04_infinite_discounted",
          "F05_finite_h2_nmdp"]
#: no typed reference problem exists (B04: coverage; the other four: non-regular targets).
NOSPEC = ["B04_average_density_value", "B05_optimal_rule_value_exceptional",
          "B06_max_of_two_means_exceptional", "E05_lmtp_threshold_negative",
          "E07_dose_response_point_negative"]


#: Packet-faithful reference problems.
#: E03: the packet fixes e^delta = 2; the lifted benchmark spec keeps epsilon symbolic and the kernel then tests
#: epsilon in {1/2, 1, 2, 5}. The reference problem of the bridge is the same lifted spec with epsilon = 2.
SPEC_PATCH = {"E03_stochastic_mediation": [(("estimand", "epsilon"), 2)]}
#: module-defined bridge variant that goes with the patched spec (always applied for the case)
DEFAULT_NAMED = {"E03_stochastic_mediation": "eps2",
                 # E04: the reference problem has binary S and A, and the kernel's transported-mediation route
                 # states ONLY the level-one nuisances (t(1), g(1, W), e(1, M, W)) with the complements
                 # P(V=0|.) = 1 - P(V=1|.) and vbar = ubar (Fubini) built in (transported_mediation_codegen
                 # ._pieces); the kernel has no hypothesis relating g(0, .), e(0, ., .), t(0), vbar to them. The
                 # literal level-0 applications of the "primary" map are exact identities of the same law, but
                 # the Lean statement cannot see them, so a CORRECT reference was rejected_lean. The "idiom"
                 # variant writes the same quantities through the level-one nuisances (bridges/E04 DOC).
                 "E04_transported_mediation": "idiom",
                 # F02/F03: the "idiom" map writes the atoms as the Markov-form conditional expectations the kernel's own
                 # projected candidate contains (bridges/F02, bridges/F03 DOC); the cells (density-ratio) form stays unsupported.
                 "F02_finite_h2_mdp": "idiom", "F03_finite_h3_mdp": "idiom"}


def load_spec(case_id):
    """Reference ProblemSpec for a case. Typed: the JSON file. Lifted: stored spec dict
    written by the lift of the reference problem."""
    from autoeif.spec import ProblemSpec
    if case_id in TYPED:
        d = json.loads((WT / TYPED[case_id]).read_text())
    else:
        d = json.loads((DATA / "ref_specs" / f"{case_id}.json").read_text())   # reference spec of the lifted case
    for path, value in SPEC_PATCH.get(case_id, []):
        t = d
        for k in path[:-1]:
            t = t[k]
        t[path[-1]] = value
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


class Capture:
    """Records the keyword arguments of the pipeline's own ``from_sympy`` calls so that an
    override candidate is converted to IR with EXACTLY the names the kernel admits for the
    reference problem (no name is admitted that the kernel did not admit itself)."""
    def __init__(self):
        self.calls = []
    def install(self):
        import autoeif.pipeline as P
        self._orig = P.from_sympy
        cap = self
        def wrapped(expr, **kw):
            cap.calls.append((expr, dict(kw)))
            return cap._orig(expr, **kw)
        P.from_sympy = wrapped
        return self
    def uninstall(self):
        import autoeif.pipeline as P
        P.from_sympy = self._orig


def result_record(res):
    """Flat, JSON-safe summary of a PipelineResult (kernel outcome of one candidate)."""
    rec = {}
    rec["verdict"] = str(getattr(res, "verdict", ""))
    rec["route"] = getattr(res, "route", "")
    rec["error"] = getattr(res, "error", "")
    rec["route_unsupported_reason"] = getattr(res, "route_unsupported_reason", "")
    rec["formal_not_completed_reason"] = getattr(res, "formal_not_completed_reason", "")
    rec["formal_not_completed_detail"] = getattr(res, "formal_not_completed_detail", "")
    rec["candidate_sha"] = getattr(res, "candidate_sha", "")
    rec["candidate_ir"] = getattr(res, "candidate_ir", "")
    rec["warnings"] = [str(w) for w in getattr(res, "warnings", [])]
    num = getattr(res, "numerical", None)
    rec["numerical_status"] = getattr(num, "status", None) if num is not None else None
    rec["numerical_detail"] = {k: (str(getattr(num, k))[:400]) for k in
                               ("reason", "max_abs_error", "max_error", "tolerance", "message", "detail")
                               if num is not None and hasattr(num, k)}
    numc = getattr(res, "numerical_continuous", None)
    rec["numerical_continuous_status"] = getattr(numc, "status", None) if numc is not None else None
    tan = getattr(res, "tangent", None)
    rec["tangent_status"] = getattr(tan, "status", None) if tan is not None else None
    rec["tangent_membership"] = getattr(tan, "membership", None) if tan is not None else None
    rec["numerical_failures"] = [str(x)[:300] for x in (getattr(num, "failures", None) or [])][:5] if num is not None else None
    rec["numerical_incomplete_check"] = getattr(num, "incomplete_check", None) if num is not None else None
    rec["numerical_errors"] = {k: getattr(num, k, None) for k in ("max_mean_zero_error", "max_derivative_error", "max_relative_error")} if num is not None else None
    try:
        rec["gate_reasons"] = list((getattr(res, "candidate_withheld", None) or {}).get("reason_codes", []))
    except Exception:
        rec["gate_reasons"] = None
    f = getattr(res, "formal", None)
    rec["formal_status"] = getattr(f, "status", None) if f is not None else None
    rec["formal_reason"] = (str(getattr(f, "reason", ""))[:2000]) if f is not None else None
    rec["formal_type_checked"] = getattr(f, "type_checked", None) if f is not None else None
    rec["formal_artifact_path"] = str(getattr(f, "artifact_path", "")) if f is not None else None
    sc = getattr(res, "proof_scope", None)
    try:
        rec["certification_basis"] = sc.to_dict().get("certification_basis") if sc is not None else None
    except Exception:
        rec["certification_basis"] = None
    try:
        from autoeif.execution import _certified
        rec["certified"] = bool(_certified(res))
    except Exception as e:
        rec["certified"] = None
        rec["certified_error"] = repr(e)
    rec["candidate_withheld"] = getattr(res, "candidate_withheld", None)
    cb = getattr(res, "contract_binding", None) or {}
    rec["candidate_is_derived"] = cb.get("candidate_is_derived")
    rec["projected"] = cb.get("projected")
    return rec


def jdump(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)
