"""A coordinate named like an identifier of the generated Lean file.

A certificate takes the user's coordinate, nuisance and parameter names as Lean
identifiers and also binds identifiers of its own (the measure ``Q``, the tangent
space ``T``, the score ``s``, hypotheses such as ``hh`` and ``hk0``, ...). A name
equal to one of those is captured and the file does not typecheck, although the
candidate is right. ``autoeif.formal.lean_names.lean_name`` spells such a name with
a suffix and every other name as it is.

* The mapping: injective, deterministic, the identity on a name the certificate does
  not use, and never a spelling the certificate uses.
* The reserved sets are the generators' own identifiers: a re-measurement of the
  generators finds nothing that the stored sets lack.
* For every estimand family: with every natural name for a coordinate, a certificate
  is generated, the run reaches Lean, and the text is the text of a clash-free name
  with that name replaced (so no site spells a name on its own).
* With Lean: a representative subset compiles and certifies, including every name
  that coincides with an identifier of the generated certificate.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _name_clash_support as S  # noqa: E402

from autoeif.formal import lean_names as N  # noqa: E402
from autoeif.formal import lean_reserved as D  # noqa: E402
from autoeif.spec import SpecError  # noqa: E402

#: Cases whose generation takes long: the natural-name sweep uses fewer names there, and the
#: tests of these cases are in the ``sweep`` gate (``pytest -m sweep tests/test_lean_name_clash.py``).
SLOW = {"mtp_longitudinal", "optimal_rule_value", "ratio_squared_correlation",
        "incremental_propensity_longitudinal", "stochastic_mediation", "transported_mediation",
        "cox_score_root", "trajectory_policy_value", "mtp_mean", "ratio_partial_covariance",
        "ratio_of_polynomials", "potential_outcome_mean", "potential_outcome_mean_arm0", "ate",
        "mar_mean", "mean_factorized", "slope_equation", "smooth_equation",
        "incremental_propensity_mean", "incremental_propensity_mean_symbolic",
        "stochastic_mediation_symbolic", "shifted_policy_mean", "stochastic_dose_response",
        "selected_product"}
SLOW_NAMES = S.FAILED_NAMES + ("A", "Y", "x", "psi", "using", "m0", "X1")


# ---------------------------------------------------------------------------
# The mapping
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("route", sorted(D.NAMES))
def test_the_mapping_is_injective_and_never_lands_on_a_reserved_name(route):
    names = list(S.NATURAL_NAMES) + sorted(D.NAMES[route])[:80]
    with N.naming_scope(route):
        spelled = [N.lean_name(n) for n in names]
        assert len(set(spelled)) == len(set(names))
        for n, out in zip(names, spelled):
            if out != n:
                assert out == n + N.RENAME_SUFFIX
            assert not N.is_reserved(out, route), (route, n, out)
            used = (N.is_reserved(n, route) or N.is_reserved(_strip(n), route)
                    or n in D.FUNCTIONS.get(route, ()) or _strip(n) in D.FUNCTIONS.get(route, ()))
            assert (out == n) == (not used), (route, n, out)


def _strip(name):
    while name.endswith(N.RENAME_SUFFIX) and len(name) > len(N.RENAME_SUFFIX):
        name = name[:-len(N.RENAME_SUFFIX)]
    return name


def test_a_name_that_is_already_a_spelling_is_extended_so_two_names_never_share_one():
    with N.naming_scope("representer_full_tangent"):
        assert N.lean_name("Q") == "Q_c"
        assert N.lean_name("Q_c") == "Q_c_c"
        assert N.lean_name("Q_c_c") == "Q_c_c_c"
        assert N.lean_name("Qx") == "Qx"
        assert N.lean_name("hk0") == "hk0_c" and N.lean_name("hk17") == "hk17_c"


def test_the_spelling_is_recorded_for_the_header_only_when_a_rename_happened():
    with N.naming_scope("representer_full_tangent") as seen:
        N.lean_name("Y")
        assert seen == {}
        N.lean_name("Q")
        assert seen == {"Q": "Q_c"}
    note = N.spelling_note("/-\n  StatLean rev  : abc\n-/\nimport X\n", {"Q": "Q_c", "T": "T_c"})
    assert "  Lean spelling : Q -> Q_c, T -> T_c" in note.split("\n")[2]
    assert N.spelling_note("a\n", {"Q": "Q_c"}).startswith("/-\n  Lean spelling : Q -> Q_c\n-/\na")


def test_outside_a_scope_only_lean_tokens_are_reserved():
    assert N.lean_name("Q") == "Q"
    assert N.lean_name("using") == "using_c" and N.lean_name("at") == "at_c"


def test_no_reserved_name_ends_with_the_suffix():
    for route, names in D.NAMES.items():
        assert not [n for n in names if n.endswith(N.RENAME_SUFFIX)], route
    assert not [t for t in D.TOKENS if t.endswith(N.RENAME_SUFFIX)]


def test_the_certificate_identifiers_a_user_trial_hit_are_reserved():
    with N.naming_scope("representer_full_tangent"):
        for n in S.FAILED_NAMES:
            if n != "hden":
                assert N.lean_name(n) == n + "_c", n
    # `hden` is the declared denominator's hypothesis of the ratio certificate
    with N.naming_scope("representer_full_tangent"):
        assert N.lean_name("hden") == "hden_c"


# ---------------------------------------------------------------------------
# The reserved sets are the generators' own identifiers
# ---------------------------------------------------------------------------
QUICK_CASES = ("mean", "variance", "covariance", "ratio_of_polynomials", "polynomial_moment",
               "iterated_mean", "ate", "potential_outcome_mean_arm0", "mar_mean",
               "expression_difference", "expression_definitions", "constant", "cdf",
               "mean_span", "quantile_equation")


@pytest.mark.parametrize("case", QUICK_CASES)
def test_a_remeasurement_of_the_generators_finds_nothing_the_stored_sets_lack(case):
    _spec, modes = S.CORPUS[case]
    for mode in modes:
        measured = S.measured_identifiers(case, mode)
        assert measured["routes"], (case, mode)
        for route, tokens in measured["routes"].items():
            for token in tokens:
                if not token.isascii() or not token.replace("_", "a").isalnum():
                    continue
                assert N.is_reserved(token, route), (case, route, token)
            assert set(measured["functions"][route]) <= set(D.FUNCTIONS[route]), (case, route)


# ---------------------------------------------------------------------------
# Every kind, every natural name
# ---------------------------------------------------------------------------
def _sweep(case, names):
    spec, modes = S.CORPUS[case]
    roles = S.roles_of(case)
    # the first and the last coordinate: a clash is not specific to a position
    chosen = [roles[0]] + ([roles[-1]] if len(roles) > 1 else [])
    chosen += [r for r in roles if r not in chosen and r not in spec['model']['observation']]
    parameters = set(S.role_names(spec)) - set(spec["model"]["observation"])
    system_functions = set().union(*D.FUNCTIONS.values())
    for mode in modes:
        for role in chosen:
            for name in names:
                if name in S.role_names(spec):
                    continue
                if role in parameters and name in system_functions:
                    # A symbolic parameter named like a nuisance function the derivation
                    # names itself (`pi`, `mu1`, ...) is the one name left unspelled apart:
                    # `docs/getting-started.md`, "Coordinate names".
                    continue
                try:
                    arts = S.generated_sources(S.rename_spec(spec, {role: name}), mode)
                except SpecError:
                    # The specification itself refuses the name, with its own message
                    # (a function symbol of the builder, say): not a Lean-spelling matter.
                    continue
                assert arts, (case, mode, role, name, "no certificate generated")
                assert S.generated_sources.reached_lean, (case, mode, role, name)
                for route, source, artifact in arts:
                    assert not S.binder_collisions(source), (
                        case, role, name, S.binder_collisions(source))


def _cases(exclude=()):
    return [pytest.param(c, marks=pytest.mark.sweep) if c in SLOW else c
            for c in sorted(S.CORPUS) if c not in exclude]


@pytest.mark.parametrize("case", _cases())
def test_every_natural_name_generates_a_clash_free_certificate(case):
    _sweep(case, SLOW_NAMES if case in SLOW else S.NATURAL_NAMES)


@pytest.mark.parametrize("case", _cases(("mean_factorized", "cox_score_root")))
def test_every_place_that_spells_a_name_uses_the_one_mapping(case):
    """The text generated with a reserved name is the clash-free text of a stand-in with
    the stand-in replaced by the name's spelling (see ``spelling_difference``)."""
    _spec, modes = S.CORPUS[case]
    roles = S.roles_of(case)[:1] if case in SLOW else S.roles_of(case)[:2]
    names = ("Q",) if case in SLOW else ("Q", "T", "hk0")
    for mode in modes:
        for role in roles:
            for name in names:
                assert S.spelling_difference(case, mode, role, name) is None, (case, mode, role, name)


def test_the_binder_check_sees_the_failure_it_stands_for():
    clash = ("noncomputable def psiNum (Q : Measure Ω) (Q R : Ω → ℝ) : ℝ :=\n  0\n\n"
             "theorem a (P : Measure Ω) (T : Submodule ℝ ↥(L2ZeroMean P)) (T : Ω → ℝ) :\n  True := trivial\n")
    assert S.binder_collisions(clash) == ["Q", "T"]
    ok = "noncomputable def psiNum (Q : Measure Ω) (Q_c R : Ω → ℝ) : ℝ :=\n  0\n"
    assert S.binder_collisions(ok) == []


def test_the_spelling_of_a_clashing_name_reaches_the_text_and_the_header():
    spec, _ = S.CORPUS["ratio_of_polynomials"]
    arts = S.generated_sources(S.rename_spec(spec, {"Y": "Q", "X": "T"}), "default")
    route, source, _artifact = arts[0]
    assert "(Q_c T_c W : Ω → ℝ)" in source
    assert "  Lean spelling : Q -> Q_c, T -> T_c" in source
    assert "(Q : Measure Ω) (Q :" not in source and "(Q : Measure Ω) (Q T" not in source
    assert "(Q : Measure Ω) (Q_c T_c W : Ω → ℝ)" in source
    # the header keeps the user's names in the candidate it displays
    assert "(obs Q)" in source and "(obs T)" in source
    clean = S.generated_sources(S.rename_spec(spec, {"Y": "Yx", "X": "Xx"}), "default")[0][1]
    assert "Lean spelling" not in clean


# ---------------------------------------------------------------------------
# With Lean
# ---------------------------------------------------------------------------
from autoeif.formal.config import DEFAULT_CONFIG  # noqa: E402

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)

LEAN_CASES = (
    ("ratio_of_polynomials", "Y", "T"), ("ratio_of_polynomials", "Y", "Q"),
    ("ratio_of_polynomials", "X", "hden"), ("polynomial_moment", "W", "P"),
    ("polynomial_moment", "Y", "M"), ("mean", "Y", "t"), ("variance", "Y", "T"),
    ("covariance", "Y", "h"), ("ratio_of_means", "Y", "hh"), ("iterated_mean", "Z", "hk0"),
    ("ate", "Y", "Q"), ("ate", "X", "T"), ("ate", "Z", "P"),
    ("potential_outcome_mean_arm0", "Y", "s"), ("mar_mean", "Y", "M"),
    ("expression_difference", "Y", "Q"), ("incremental_propensity_mean", "Y", "T"),
    ("mtp_mean", "Y", "Q"), ("mtp_longitudinal", "L1", "T"), ("mtp_longitudinal", "Y", "Q"),
    ("stochastic_mediation", "Y", "T"),
)


@lean_available
@pytest.mark.slow
@pytest.mark.parametrize("case,role,name", LEAN_CASES)
def test_a_clashing_name_certifies(case, role, name, tmp_path):
    from autoeif.pipeline import Verdict, run
    from autoeif.spec import ProblemSpec

    spec_dict, modes = S.CORPUS[case]
    spec = ProblemSpec.from_dict(S.rename_spec(spec_dict, {role: name}))
    spec.validate()
    result = run(spec, artifact_dir=str(tmp_path), skip_continuous=True)
    assert result.verdict == Verdict.FORMALLY_VERIFIED, (result.verdict, result.formal.stdout[-1500:]
                                                         if result.formal else "")
