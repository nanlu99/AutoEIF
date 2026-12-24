"""the DSL → typed lift is semantic, strict, and changes nothing else.

B02 (Frangakis eq. (3) on the DSL) and B03 (the same estimand as a typed
``mar_mean`` spec) must be aligned by what they MEAN. `autoeif.lift` accepts a
DSL estimand as ``mar_mean`` only after checking its structure on the DSL
objects, that AutoEIF's own lowering maps both to the same functional of P, and
-- once both are derived -- that the candidates cancel under the definitions of
the refolded nuisances. These tests pin each check from both sides.
"""
from __future__ import annotations

import importlib
import pathlib
import sys
import tempfile

import pytest
import sympy as sp

REPO = pathlib.Path(__file__).resolve().parents[1]
for _p in (str(REPO), str(REPO / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from autoeif import RV, E, Estimand, Nuisance  # noqa: E402
from autoeif.lift import (  # noqa: E402
    LiftRefused,
    align_candidates,
    lift_dsl_estimand,
    run_lifted,
)
from autoeif.symbols import all_nuisance_atoms, reset_registry  # noqa: E402

SPECS = REPO / "benchmarks" / "literature_eif" / "specs"


def _case(stem: str):
    return importlib.import_module(f"benchmarks.literature_eif.specs.{stem}").CASE


def _b02():
    reset_registry()
    return _case("B02_frangakis_mar_mean").build()


def _problem(*, event=1, cond_cov=True, extra_rv=False, r_continuous=False,
             weight=None, nuisance_at=None):
    """A B02-shaped DSL problem with exactly one thing changed."""
    reset_registry()
    X = RV("X", continuous=True)
    R = RV("R", continuous=r_continuous)
    Y = RV("Y", continuous=True)
    if extra_rv:
        RV("W", continuous=True)
    given = (sp.Eq(R.symbol(), event), X.symbol()) if cond_cov else (sp.Eq(R.symbol(), event),)
    if not cond_cov:
        # Conditioning on the event alone: not E[Y | R=1, X].
        y = Nuisance("y", E(Y | (sp.Eq(R.symbol(), event),)))
        return Estimand(E(y(), over=[X]))
    y = Nuisance("y", E(Y | given))
    call = y(nuisance_at if nuisance_at is not None else X.symbol())
    body = call if weight is None else weight * call
    return Estimand(E(body, over=[X]))


# ---------------------------------------------------------------------------
# Check 1 + 2: recognition is structural and the functionals must agree
# ---------------------------------------------------------------------------
def test_b02_is_lifted_to_mar_mean():
    lift = lift_dsl_estimand(_b02().estimand)
    assert lift.spec_dict == {
        "estimand": {"kind": "mar_mean", "outcome": "Y", "indicator": "R",
                     "covariate": "X"},
        "model": {"kind": "nonparametric", "observation": ["X", "R", "Y"]}}
    assert lift.nuisance == "y"
    assert any(c.startswith("structure:") for c in lift.checks)
    assert any(c.startswith("functional:") for c in lift.checks)
    lift.spec()  # validates


def test_the_hand_built_twin_of_b02_is_lifted_too():
    assert lift_dsl_estimand(_problem()).spec_dict["estimand"]["kind"] == "mar_mean"


@pytest.mark.parametrize("change,kwargs", [
    ("event R = 0", dict(event=0)),
    ("no covariate in the conditioning", dict(cond_cov=False)),
    ("an extra observed coordinate", dict(extra_rv=True)),
    ("a continuous indicator", dict(r_continuous=True)),
    ("a weight on the integrand", dict(weight=sp.Integer(2))),
])
def test_anything_else_is_refused_with_a_reason(change, kwargs):
    with pytest.raises(LiftRefused) as exc:
        lift_dsl_estimand(_problem(**kwargs))
    assert str(exc.value), change


def test_b01_is_not_lifted_to_mar_mean():
    """B01 differs from B02 by the factor p_0(X)/p(X); it is a different
    functional and is never read as the MAR mean (the fixed-reference route lifts it to its own
    kind instead)."""
    reset_registry()
    bundle = _case("B01_reference_population_mean").build()
    lift = lift_dsl_estimand(bundle.estimand)
    assert lift.spec_dict["estimand"]["kind"] == "fixed_reference_selected_mean"
    assert lift.spec_dict["estimand"]["reference_measure"] == "lebesgue"
    assert "reference_law" not in lift.spec_dict["estimand"]


def test_b07_is_lifted_with_its_declared_reference_law():
    reset_registry()
    bundle = _case("B07_reference_population_mean_discrete").build()
    lift = lift_dsl_estimand(bundle.estimand)
    est = lift.spec_dict["estimand"]
    assert est["kind"] == "fixed_reference_selected_mean"
    assert est["reference_measure"] == "counting"
    assert est["reference_law"] == {"points": ["0", "1", "2"],
                                    "weights": ["1/2", "1/4", "1/4"]}
    assert any(c.startswith("functional:") for c in lift.checks)
    lift.spec()


def test_a_plain_function_reference_density_is_not_lifted():
    """p_0 must be DECLARED fixed: an undeclared head is not known not to move."""
    reset_registry()
    X = RV("X", continuous=False)
    R = RV("R", continuous=False)
    Y = RV("Y", continuous=True)
    y = Nuisance("y", E(Y | (sp.Eq(R.symbol(), 1), X.symbol())))
    from autoeif import Density
    p0 = sp.Function("p_0")
    est = Estimand(E(p0(X.symbol()) / Density(X).at(X.symbol()) * y(X.symbol()), over=[X]))
    with pytest.raises(LiftRefused):
        lift_dsl_estimand(est)


def test_b07_typed_and_dsl_candidates_are_equal():
    import autoeif

    reset_registry()
    bundle = _case("B07_reference_population_mean_discrete").build()
    lift = lift_dsl_estimand(bundle.estimand)
    res = autoeif.derive(bundle.estimand)
    pres = run_lifted(lift, skip_formal=True, skip_continuous=True,
                      artifact_dir=pathlib.Path(tempfile.mkdtemp()))
    out = align_candidates(lift, res.raw, dict(res.density_bindings), pres.candidate_sympy)
    assert out["aligned"] is True, out
    assert pres.numerical.status == "PASS", pres.numerical.to_dict()


def test_only_the_recognised_cases_are_lifted_across_the_corpus():
    """Every DSL and MDP case is offered to the lift (the MDP rows too, because the
    lift tries every typed kind against every case); B02 (MAR mean), B01/B07
    (fixed-reference mean), D01/D03 (incremental propensity mean),
    D02 (two-stage incremental propensity), E01 (single-time modified
    treatment policy), E02 (two-stage modified treatment policy), E03
    (stochastic mediation under an exponential tilt), E04 (transported
    mediation), E06 (continuous shift),
    E08 (stochastic dose response), C02 (the Cox coefficient through the
    score operator), F01 (one-stage policy value), F02 (two-stage policy
    value in the Markov model), F03 (three-stage policy value in the Markov model,
    the three-stage Markov projection), F05 (two-stage policy value in the non-Markov model) and F04 (the
    discounted policy value) are accepted, nothing else. (C01, the Cox score root, is a typed-surface
    row; its DSL spelling is lifted in test_cox_score_root_*.py.)"""
    from benchmarks.literature_eif.harness.case import EntrySurface

    lifted, offered = [], 0
    for path in sorted(SPECS.glob("[A-F][0-9][0-9]_*.py")):
        mod = importlib.import_module(f"benchmarks.literature_eif.specs.{path.stem}")
        case = getattr(mod, "CASE", None)  # E00_common etc. are shared helpers
        if case is None or case.surface not in (EntrySurface.DSL, EntrySurface.MDP):
            continue
        offered += 1
        reset_registry()
        try:
            bundle = case.build()
            lift_dsl_estimand(bundle.estimand)
        except LiftRefused:
            continue
        except Exception:  # a case the lift cannot even read is not lifted
            continue
        lifted.append(case.benchmark_id)
    assert offered > 5
    assert lifted == ["B01_reference_population_mean", "B02_frangakis_mar_mean",
                      "B07_reference_population_mean_discrete",
                      "C02_cox_beta_score_operator", "D01_ipsi_single",
                      "D02_ipsi_longitudinal", "D03_ipsi_delta_one",
                      "E01_lmtp_single_time", "E02_lmtp_longitudinal",
                      "E03_stochastic_mediation", "E04_transported_mediation",
                      "E06_lmtp_shift_continuous", "E08_stochastic_dose_response",
                      "F01_bandit_h1", "F02_finite_h2_mdp", "F03_finite_h3_mdp",
                      "F04_infinite_discounted", "F05_finite_h2_nmdp"], lifted


# ---------------------------------------------------------------------------
# Check 3: the candidates agree under the definitions, and only then
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def derived_pair(tmp_path_factory):
    import autoeif

    bundle = _b02()
    lift = lift_dsl_estimand(bundle.estimand)
    res = autoeif.derive(bundle.estimand, nuisances=bundle.nuisances or None,
                         identities=bundle.identities or None)
    before = set(all_nuisance_atoms().values())
    pres = run_lifted(lift, skip_formal=True, skip_continuous=True,
                      artifact_dir=tmp_path_factory.mktemp("lift"))
    after = set(all_nuisance_atoms().values())
    return lift, res, pres, before, after


def test_the_dsl_registry_survives_the_typed_run(derived_pair):
    _lift, _res, _pres, before, after = derived_pair
    assert before and before == after


def test_b02_and_the_typed_candidate_align(derived_pair):
    lift, res, pres, _b, _a = derived_pair
    out = align_candidates(lift, res.raw, dict(res.density_bindings), pres.candidate_sympy)
    assert out["aligned"] is True, out
    assert out["difference"] == "0"
    assert any(i.startswith("pi(X) = f_X_R(X, 1)/f_X(X)") for i in out["identities"])


def test_a_wrong_typed_candidate_does_not_align(derived_pair):
    lift, res, pres, _b, _a = derived_pair
    out = align_candidates(lift, res.raw, dict(res.density_bindings),
                           2 * pres.candidate_sympy)
    assert out["aligned"] is False and out["reason"]


def test_mislabelled_density_bindings_do_not_align(derived_pair):
    """The propensity identity is checked against the bindings, not assumed:
    swap what the two heads mean and the alignment is refused."""
    lift, res, pres, _b, _a = derived_pair
    b = dict(res.density_bindings)
    b["f_X"], b["f_X_R"] = b["f_X_R"], b["f_X"]
    out = align_candidates(lift, res.raw, b, pres.candidate_sympy)
    assert out["aligned"] is False and "marginals" in out["reason"]


# ---------------------------------------------------------------------------
# The formal lane: B02 reaches a bound certificate through the lift
# ---------------------------------------------------------------------------
from autoeif.formal.config import DEFAULT_CONFIG as _PINNED  # noqa: E402

lean_available = pytest.mark.skipif(
    not _PINNED.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)


@lean_available
def test_b02_reaches_a_bound_certificate_through_the_lift(tmp_path):
    import json

    sys.path.insert(0, str(REPO / "scripts"))
    import run_literature_eif_benchmarks as runner

    shard = tmp_path / "B02.json"
    assert runner.run_one("B02_frangakis_mar_mean", shard, gate=True, formal=True) == 0
    row = json.loads(shard.read_text())
    assert row["entry_surface"] == "dsl"
    assert row["formal_status"] == "FORMALLY_VERIFIED", row["formal"]
    formal = row["formal"]
    assert formal["bound_certificate"] is True, formal
    assert formal["route"] == "mar_mean_library_adapter"
    lifted = formal["lifted_from_dsl"]
    assert lifted["spec"]["estimand"]["kind"] == "mar_mean"
    assert lifted["alignment"]["aligned"] is True
    assert any(c.startswith("functional:") for c in lifted["checks"])


@lean_available
def test_b07_reaches_a_bound_certificate_through_the_lift(tmp_path):
    """B07 on the DSL, through the fixed-reference lift, its declared G_0
    giving the independent numerical layer something to evaluate."""
    import json

    sys.path.insert(0, str(REPO / "scripts"))
    import run_literature_eif_benchmarks as runner

    shard = tmp_path / "B07.json"
    assert runner.run_one("B07_reference_population_mean_discrete", shard, gate=True,
                          formal=True) == 0
    row = json.loads(shard.read_text())
    assert row["entry_surface"] == "dsl"
    formal = row["formal"]
    assert row["formal_status"] == "FORMALLY_VERIFIED", formal
    assert formal["bound_certificate"] is True, formal
    assert formal["route"] == "fixed_reference_selected_mean"
    assert formal["candidate_sha"] == ("2eb68de47451f270eba22fbb90e9a010d0dc8c2d9016c5eae9be4e"
                                       "13709f58dd")
    assert formal["lifted_from_dsl"]["spec"]["estimand"]["reference_measure"] == "counting"


@lean_available
def test_b01_reaches_a_bound_certificate_through_the_lift(tmp_path):
    """B01 (continuous covariate, generic G_0) through the lift; the
    mixed-law layer tests the identity over a stated family of reference
    densities, which is what corroborates the certificate."""
    import json

    sys.path.insert(0, str(REPO / "scripts"))
    import run_literature_eif_benchmarks as runner

    shard = tmp_path / "B01.json"
    assert runner.run_one("B01_reference_population_mean", shard, gate=True,
                          formal=True) == 0
    row = json.loads(shard.read_text())
    formal = row["formal"]
    assert row["formal_status"] == "FORMALLY_VERIFIED", formal
    assert formal["bound_certificate"] is True, formal
    assert formal["lifted_from_dsl"]["spec"]["estimand"]["reference_measure"] == "lebesgue"
