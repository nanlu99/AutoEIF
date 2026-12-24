"""Every law-dependent scalar is resolved per law, by every checker.

Every checker resolves the law-dependent scalars per law: the tangent-membership
check receives Ψ(P) and the per-arm centring scalars ψ₁, ψ₀ an ATE candidate
mentions. Under a model with a known propensity a correct candidate (Hahn 1998:
the AIPW influence function lies in the smaller tangent space) is therefore
checked, not left at FORMAL_VERIFICATION_UNSUPPORTED.

The class is guarded by an exhaustive sweep: every estimand kind (one known-valid
spec each, ``nl.EXAMPLE_SPECS``) crossed with every model kind, each model built
from the spec's own observation. A pair the spec layer refuses must say why; a
pair it accepts must run to a verdict without raising, and its membership check
must never error.
"""
from __future__ import annotations

import copy
import json
import os
import signal
import time
from fractions import Fraction

import pytest

from autoeif import nl
from autoeif import numeric as NUM
from autoeif import pipeline as PL
from autoeif.spec import SUPPORTED_ESTIMANDS, SUPPORTED_MODELS, ProblemSpec, SpecError

IID = "Observations are i.i.d. draws from P."


def _ate(propensity_status: str) -> ProblemSpec:
    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "ate", "outcome": "Y", "treatment": "X", "covariate": "Z",
                     "levels": [1, 0]},
        "model": {"kind": "factorized", "observation": ["Z", "X", "Y"],
                  "factors": [{"of": "Z", "given": [], "status": "unrestricted"},
                              {"of": "X", "given": ["Z"], "status": propensity_status},
                              {"of": "Y", "given": ["Z", "X"], "status": "unrestricted"}],
                  "assumptions": [IID]}})
    spec.validate()
    return spec


def test_law_scalars_carries_psi_and_every_arm():
    spec = _ate("known")
    for law in NUM.default_laws(spec):
        s = NUM.law_scalars(spec, law)
        assert set(s) == {"psi_plug", "psi_1", "psi_0"}
        assert s["psi_plug"] == NUM.psi_evaluator(spec)(law)
        assert s["psi_plug"] == s["psi_1"] - s["psi_0"]


def test_law_scalars_keeps_a_supplied_psi():
    spec = _ate("known")
    law = NUM.default_laws(spec)[0]
    assert NUM.law_scalars(spec, law, Fraction(7))["psi_plug"] == Fraction(7)


def test_a_law_hash_is_cached_and_never_pickled():
    """The law's hash is computed once (per-law caches are hit on every nuisance
    call), equals the hash of an equal law, and is dropped on pickling because
    string hashes differ between processes."""
    import pickle

    law = NUM.default_laws(_ate("known"))[0]
    twin = NUM.DiscreteLaw(law.coords, law.support, law.probs, law.label)
    assert hash(law) == hash(twin) and law == twin
    assert "_hash" in law.__dict__
    clone = pickle.loads(pickle.dumps(law))
    assert "_hash" not in clone.__dict__ and clone == law and hash(clone) == hash(law)


def test_a_broken_scalar_source_is_an_error_not_a_skipped_law(tmp_path, monkeypatch):
    """Only "Ψ is undefined at this law" may skip a law. Any other failure while
    computing the law-dependent scalars is a bug and must surface as membership
    ERROR, not as a quiet NOT_CHECKED. The control is
    the same check with the real scalar source."""
    import autoeif.tangent_verify as tv

    spec = _ate("known")
    out = PL.run(spec, artifact_dir=tmp_path, skip_formal=True, skip_continuous=True)
    nuis = PL._nuisance_impls(spec)
    assert tv.verify_tangent(spec, out.candidate_node, nuisances=nuis).membership == "IN_TANGENT"

    def broken(spec, law, psi_value=None):
        raise KeyError("covariate")
    monkeypatch.setattr(tv, "law_scalars", broken)
    res = tv.verify_tangent(spec, out.candidate_node, nuisances=nuis)
    assert res.membership == "ERROR", res.to_dict()
    assert any("KeyError" in w for w in res.warnings), res.warnings


@pytest.mark.slow
def test_ate_with_known_propensity_is_in_the_tangent_space(tmp_path):
    out = PL.run(_ate("known"), artifact_dir=tmp_path, skip_formal=True)
    assert out.tangent.membership == "IN_TANGENT", out.tangent.warnings
    assert out.tangent.max_membership_residual == "0"
    assert out.numerical.status == "PASS"
    assert out.verdict == PL.Verdict.NUMERICALLY_VERIFIED_ONLY


# --------------------------------------------------------------------------
# Exhaustive (estimand kind x model kind) sweep
# --------------------------------------------------------------------------
def _models(observation):
    """Every model kind (not every status combination), built from the spec's
    own observation coordinates.

    ``factorized`` appears as the all-unrestricted chain and with each non-root
    factor known in turn; the other kinds take the observation as it stands.
    """
    obs = list(observation)
    chain = [{"of": v, "given": obs[:j], "status": "unrestricted"} for j, v in enumerate(obs)]
    out = [("nonparametric", {"kind": "nonparametric", "observation": obs})]
    out.append(("factorized/unrestricted",
                {"kind": "factorized", "observation": obs, "factors": chain}))
    for j in range(1, len(obs)):
        known = copy.deepcopy(chain)
        known[j]["status"] = "known"
        out.append((f"factorized/{obs[j]}-known",
                    {"kind": "factorized", "observation": obs, "factors": known}))
    out.append(("score_span", {"kind": "score_span", "observation": obs,
                               "generator": {"of": obs[-1]}}))
    for kind in ("nmdp", "mdp", "cox_proportional_hazards"):
        out.append((kind, {"kind": kind, "observation": obs}))
    gaussian_coords = list(obs[:4])
    while len(gaussian_coords) < 4:
        extra = f"GaussianExtra{len(gaussian_coords)}"
        while extra in gaussian_coords:
            extra += "_"
        gaussian_coords.append(extra)
    # Scalar targets are refused by this point-specific model, with a reason.
    # Positive coverage is in the public Gaussian matrix-route tests.
    out.append(("gaussian_fixed_rank", {
        "kind": "gaussian_fixed_rank", "version": 1, "observation": gaussian_coords,
        "shape": [2, 2], "rank": 1,
        "entry_layout": [[name, list(divmod(i, 2))]
                         for i, name in enumerate(gaussian_coords)],
        "known_covariance": [[int(i == j) for j in range(4)] for i in range(4)]}))
    for _label, m in out:
        m["assumptions"] = [IID]
    return out


def test_the_sweep_covers_every_kind():
    assert set(nl.EXAMPLE_SPECS) == set(SUPPORTED_ESTIMANDS)
    covered = {m["kind"] for d in nl.EXAMPLE_SPECS.values()
               for _l, m in _models(d["model"]["observation"])}
    assert covered == set(SUPPORTED_MODELS)


_PAIRS = [(kind, label, model)
          for kind, d in sorted(nl.EXAMPLE_SPECS.items())
          for label, model in _models(d["model"]["observation"])]


#: Exception types that mean "the code broke", not "the problem was refused".
#: `run` turns every derivation exception into DERIVATION_FAILED, so the sweep
#: reads the exception type back out of `out.error` to tell the two apart.
_CRASH_TYPES = ("KeyError", "AttributeError", "TypeError", "IndexError", "NameError",
                "AssertionError", "UnboundLocalError", "RecursionError", "TimeoutError")

#: Wall-clock budget per pair: a pair that does not finish within it fails,
#: exactly like a crash.
PAIR_BUDGET_S = 600


def _over_budget(signum, frame):
    raise TimeoutError(f"pair exceeded its {PAIR_BUDGET_S} s budget")


def _log(row):
    """Append one outcome row to $AUTOEIF_SWEEP_LOG when it is set, so the
    verdict mix is on record and a drift toward refusals is visible."""
    path = os.environ.get("AUTOEIF_SWEEP_LOG")
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, sort_keys=True) + "\n")


@pytest.mark.sweep
@pytest.mark.parametrize("kind,label,model", _PAIRS,
                         ids=[f"{k}-{lab}" for k, lab, _m in _PAIRS])
def test_no_estimand_model_pair_crashes(kind, label, model, tmp_path):
    d = copy.deepcopy(nl.EXAMPLE_SPECS[kind])
    d["model"] = model
    try:
        spec = ProblemSpec.from_dict(d)
        spec.validate()
    except SpecError as exc:
        _log({"kind": kind, "model": label, "verdict": "SPEC_REFUSED", "reason": str(exc)})
        assert str(exc).strip(), "a refused pair must say why"
        return
    start = time.monotonic()
    previous = signal.signal(signal.SIGALRM, _over_budget)
    signal.alarm(PAIR_BUDGET_S)
    try:
        out = PL.run(spec, artifact_dir=tmp_path, skip_formal=True)
    except TimeoutError:
        _log({"kind": kind, "model": label, "verdict": "TIMEOUT",
              "seconds": round(time.monotonic() - start)})
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    seconds = time.monotonic() - start
    membership = getattr(out.tangent, "membership", None)
    _log({"kind": kind, "model": label, "verdict": out.verdict, "membership": membership,
          "numerical": getattr(out.numerical, "status", None), "error": out.error,
          "seconds": round(seconds)})
    assert seconds <= PAIR_BUDGET_S, f"{kind} x {label}: {seconds:.0f} s"
    assert out.verdict in vars(PL.Verdict).values()
    assert membership != "ERROR", out.tangent.warnings
    assert not out.error.startswith(_CRASH_TYPES), f"{kind} x {label}: {out.error}"
    if out.verdict != PL.Verdict.NUMERICALLY_VERIFIED_ONLY:
        # `route_unsupported_reason` is left out: with skip_formal it always
        # says "skipped by caller", which would make this check vacuous.
        reasons = [out.error, *out.warnings,
                   getattr(out.numerical, "reason", "") or "",
                   *(getattr(out.tangent, "warnings", None) or []),
                   *(getattr(out.tangent, "failures", None) or [])]
        assert any(str(r).strip() for r in reasons), (
            f"{kind} x {label}: verdict {out.verdict} with no reason")
