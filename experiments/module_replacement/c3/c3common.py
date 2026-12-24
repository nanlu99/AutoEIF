"""Shared helpers for arm C3 (M3 removed: the model projects). Experiment-only; nothing here touches the repo.

Environment: MR_WORK (work dir; outputs go to $MR_WORK/c3), MR_RAW (collect.py output; replies at $MR_RAW/C3/<model>/<case>__r<k>.json),
C3_WT (kernel checkout; default = the repository root, whose spec files and benchmarks/ the harness reads), C3_COMMIT (label only).
Run the scripts from C3_WT with PYTHONPATH=$C3_WT/src:$C3_WT:<this directory>."""
import json, os, sys, hashlib, time, traceback
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
WT = Path(os.environ.get("C3_WT", str(PKG.parent.parent)))   # kernel checkout (repo root by default)
C3 = Path(os.environ.get("MR_WORK", "work")).resolve() / "c3"
OUTR = Path(os.environ.get("C3_OUT", str(C3)))             # facts/ controls/ scored/ scored_artifacts/ root
MANIFEST = PKG / "prompts" / "c3" / "MANIFEST.json"
RAWROOT = Path(os.environ.get("MR_RAW", "runs")).resolve() / "C3"
C3.mkdir(parents=True, exist_ok=True)

CASES = ["A15_score_span_mean", "A16_factorized_known_propensity", "C02_cox_beta_score_operator",
         "F02_finite_h2_mdp", "F03_finite_h3_mdp", "F04_infinite_discounted"]
TYPED = {"A15_score_span_mean": "examples/specs/restricted_score_span_mean.json",
         "A16_factorized_known_propensity": "examples/specs/factorized_known_propensity.json"}


def jdump(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str, sort_keys=False))
    os.replace(tmp, path)


def sha256(text):
    return hashlib.sha256(text.encode() if isinstance(text, str) else text).hexdigest()


def load_spec_dict(case):
    """Typed spec dict of the reference problem: typed cases from examples/specs, lifted from facts/<case>/spec.json
    (written once by facts.py after lifting the DSL case at the pinned commit)."""
    if case in TYPED:
        return json.loads((WT / TYPED[case]).read_text())
    return json.loads((OUTR / "facts" / case / "spec.json").read_text())


def load_spec(case):
    from autoeif.spec import ProblemSpec
    s = ProblemSpec.from_dict(load_spec_dict(case)); s.validate()
    return s


def lift_case(case):
    """DSL case -> lifted typed spec dict (typed spec lifted from the DSL case as in `benchmarks/literature_eif`)."""
    from benchmarks.literature_eif.harness.schema import Manifest
    from benchmarks.literature_eif.harness.runner import load_case, _derive_dsl
    from autoeif.lift import lift_dsl_estimand, check_density_table_binding
    man = Manifest.load(WT / "benchmarks/literature_eif/manifest.yaml")
    d = _derive_dsl(load_case(man.by_id(case)))
    res0, bundle = d.get("eif_result"), d.get("bundle")
    lift = lift_dsl_estimand(bundle.estimand, density_bindings=dict(res0.density_bindings or {}))
    check_density_table_binding(lift, dict(res0.density_bindings or {}))
    from autoeif import symbols
    symbols._snapshot_state()
    return lift.spec_dict, lift.spec()
