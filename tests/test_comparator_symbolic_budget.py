"""The symbolic comparison's budget: a soft deadline, and a size guard on the split.

Very large candidates from the generalisation benchmark (a 16-case support split on a candidate
of about 325k operations) can outlast the runner's 600 s alarm inside the
comparator's support split, which runs before the numerical layer; two rows that
agree numerically must not end as TIMEOUT. So:

* ``compare_symbolic(..., deadline=)`` checks a soft deadline between layers,
  between normalisers, between identity applications and between support
  cases, and once it has passed returns INCORRECT at level E with
  ``SYMBOLIC_BUDGET_EXHAUSTED`` -- no exception, never a promotion;
* a split whose estimated work (cases x operations) exceeds
  ``SPLIT_WORK_LIMIT`` is not attempted (``SPLIT_SKIPPED_WORK_LIMIT``);
* under a deadline, a difference above ``WHOLE_DIFFERENCE_OPS_LIMIT`` skips
  the whole-difference layers 3a-3c (one uninterruptible SymPy call each) and
  goes straight to the split decision (``WHOLE_DIFFERENCE_SKIPPED_SIZE_LIMIT``
  when undecided); without a deadline every layer runs;
* the runner always runs the numerical layer, so such a row is level D when
  the numbers agree, and the generalisation-benchmark runner passes the deadline.

Synthetic and fast: the clock is driven by hand and no AutoEIF derivation runs.
"""
from __future__ import annotations

import importlib.util
import signal
import time
from pathlib import Path

import pytest
import sympy as sp

from autoeif.rational_dag import RationalDAGLimits
from benchmarks.literature_eif.harness import compare as cmp_mod
from benchmarks.literature_eif.harness import dgp, runner
from benchmarks.literature_eif.harness.case import NumericPlan, SymbolicPlan, case
from benchmarks.literature_eif.harness.runner import CaseResult, _score_positive
from benchmarks.literature_eif.harness.schema import BenchmarkRow
from benchmarks.literature_eif.harness.status import (
    PASS_SEVERITIES,
    ComparisonStatus,
    EntrySurface,
    EquivalenceLevel,
    ExpectedBehavior,
    FormalStatus,
    NumericalStatus,
    Severity,
)

REPO = Path(__file__).resolve().parents[1]
KD = sp.KroneckerDelta
Expectation = sp.Function("Expectation")
f_A = sp.Function("f_A")

SPLIT = cmp_mod.SUPPORT_CASE_SPLIT
EXHAUSTED = cmp_mod.SYMBOLIC_BUDGET_EXHAUSTED
SKIPPED = cmp_mod.SPLIT_SKIPPED_WORK_LIMIT
OVERSIZED = cmp_mod.WHOLE_DIFFERENCE_SKIPPED_SIZE_LIMIT
FAR = 1e12          # a deadline (monotonic seconds) that is never reached
NOT_REFUSED = {"refused": False}
#: The level-D fixture of ``benchmarks/literature_eif/tests/test_harness.py``.
NUMBERS_AGREE = {"status": NumericalStatus.PASS.value, "max_abs_difference": 0.0}
NUMBERS_DISAGREE = {"status": NumericalStatus.FAIL.value, "max_abs_difference": 0.25}

# AutoEIF's own symbols carry ``real=True``; a reference's never do.
Y = sp.Symbol("Y", real=True)
Y_STAR = sp.Symbol("Y_star", real=True)
X_STAR = sp.Symbol("X_star", real=True)
Y_REF, E_Y = sp.symbols("Yr E_Y")

#: ``sum_x 1[X* = x] = 1`` on {0, 1, 2}: invisible to algebra, decided by a
#: three-case split at level B.
PARTITION = Y_STAR * (KD(0, X_STAR) + KD(1, X_STAR) + KD(2, X_STAR)) - Expectation(Y)
PARTITION_REF = Y_REF - E_Y
PARTITION_KW = dict(notation_map={"Y_star": Y_REF, "Expectation(Y)": E_Y},
                    alphabet=[Y_REF, E_Y], discrete_support={"X": (0, 1, 2)})


#: Exact fallback limits under which it declines at once; used by the tests of
#: a split above SPLIT_WORK_LIMIT that stays undecided (level D on agreeing
#: numbers). With the default limits that split closes exactly at level B
#: (``test_a_split_above_the_work_limit_closes_by_the_exact_fallback``).
NO_FALLBACK_WORK = RationalDAGLimits(products=0)
FALLBACK_DECLINED = "cumulative multiplication limit"


class _Clock:
    """The soft deadline's clock (``compare._clock``), advanced by hand."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch):
    driven = _Clock()
    monkeypatch.setattr(cmp_mod, "_clock", driven)
    return driven


def _assert_level_d_never_a_pass(res) -> None:
    sev, lvl, _ = _score_positive(res, NUMBERS_AGREE, NOT_REFUSED)
    assert (sev, lvl) == (Severity.REPRESENTATION_FAILURE, EquivalenceLevel.D)
    sev, lvl, _ = _score_positive(res, NUMBERS_DISAGREE, NOT_REFUSED)
    assert (sev, lvl) == (Severity.REFERENCE_MISMATCH, EquivalenceLevel.E)


# ----------------------------------------------------------------- deadline


def test_the_partition_closes_at_level_B_without_a_deadline():
    """Control for the tests below: the split decides this pair."""
    res = cmp_mod.compare_symbolic(PARTITION, PARTITION_REF, **PARTITION_KW)
    assert res.level is EquivalenceLevel.B
    assert res.stage == SPLIT
    assert res.budget == {}
    assert "budget" not in res.to_dict()


def test_a_deadline_passing_mid_split_stops_it_at_level_E_with_the_reason(clock,
                                                                         monkeypatch):
    calls = []
    real = cmp_mod._case_cancels

    def first_case_then_time_is_up(diff, budget=None):
        calls.append(diff)
        verdict = real(diff, budget)
        clock.now = 100.0          # the deadline passes while case 1 is decided
        return verdict

    monkeypatch.setattr(cmp_mod, "_case_cancels", first_case_then_time_is_up)
    res = cmp_mod.compare_symbolic(PARTITION, PARTITION_REF, deadline=10.0,
                                   **PARTITION_KW)

    assert len(calls) == 1
    assert res.status is ComparisonStatus.INCORRECT
    assert res.level is EquivalenceLevel.E
    assert res.stage == SPLIT
    assert EXHAUSTED in res.detail
    assert res.budget["reason"] == EXHAUSTED
    assert res.budget["stage"] == SPLIT
    assert res.budget["cases"] == 3
    assert res.budget["cases_decided"] == 1
    assert res.budget["estimate"] == 3 * res.budget["ops"]
    assert res.to_dict()["budget"] == res.budget
    _assert_level_d_never_a_pass(res)


def test_a_deadline_already_passed_stops_before_layer_1_and_never_promotes(clock):
    x = sp.Symbol("x")
    assert cmp_mod.compare_symbolic((x + 1) ** 2, x**2 + 2 * x + 1).level is EquivalenceLevel.A

    clock.now = 50.0
    res = cmp_mod.compare_symbolic((x + 1) ** 2, x**2 + 2 * x + 1, deadline=10.0)
    assert res.status is ComparisonStatus.INCORRECT
    assert res.level is EquivalenceLevel.E
    assert res.stage == ""
    assert res.budget == {"reason": EXHAUSTED, "stage": "notation_alignment"}
    assert EXHAUSTED in res.detail
    _assert_level_d_never_a_pass(res)


def test_a_deadline_passing_between_identities_stops_layer_3b(clock):
    a, b = sp.symbols("a b")

    def tick(expr):
        clock.now = 100.0
        return expr

    identities = (cmp_mod.Identity(name="tick", statement="", apply=tick),
                  cmp_mod.Identity(name="swap", statement="a = b",
                                   apply=lambda e: e.subs(a, b),
                                   assumptions=("a equals b",)))
    assert cmp_mod.compare_symbolic(a + 1, b + 1,
                                    identities=identities).level is EquivalenceLevel.B

    clock.now = 0.0
    res = cmp_mod.compare_symbolic(a + 1, b + 1, identities=identities, deadline=10.0)
    assert res.level is EquivalenceLevel.E
    assert res.budget == {"reason": EXHAUSTED, "stage": "generic_identities"}
    assert res.identities_used == []         # ``swap`` never ran


def test_an_exhausted_budget_tries_no_normaliser_and_is_not_memoised(clock):
    x = sp.Symbol("x")
    zero_by_cancel = x / (x + 1) + 1 / (x + 1) - 1
    assert cmp_mod._zero_by_algebra(zero_by_cancel) is True

    clock.now = 1.0
    spent = cmp_mod._Budget(0.0)
    assert cmp_mod._zero_by_algebra(zero_by_cancel, budget=spent) is False
    memo = cmp_mod._AlgebraMemo(spent)
    assert memo.zero_by_algebra(zero_by_cancel) is False
    assert zero_by_cancel not in memo.zero     # an answer about the clock
    assert cmp_mod._case_cancels(zero_by_cancel, spent) is None


#: Pairs covering every outcome of the comparison, for the no-deadline check.
_UNCHANGED = {
    "split_level_B": (PARTITION, PARTITION_REF, PARTITION_KW),
    "split_fails_at_a_case": (
        KD(0, X_STAR) * Expectation(Y, sp.Eq(sp.Symbol("X", real=True), 0)),
        sp.Symbol("Xr") * sp.Symbol("M1"),
        dict(notation_map={"X_star": sp.Symbol("Xr")}, discrete_support={"X": (0, 1)})),
    "split_declaration_refused": (PARTITION, PARTITION_REF,
                                  dict(PARTITION_KW, discrete_support={"X": (0, 0)})),
    "algebra_level_A": (sp.Symbol("x") ** 2 - 1,
                        (sp.Symbol("x") - 1) * (sp.Symbol("x") + 1), {}),
    "mismatch": (sp.Symbol("x") ** 2, sp.Symbol("x"), {}),
}


@pytest.mark.parametrize("name", sorted(_UNCHANGED))
def test_no_deadline_and_an_unreached_deadline_change_nothing(name, monkeypatch):
    auto, reference, kwargs = _UNCHANGED[name]
    default = cmp_mod.compare_symbolic(auto, reference, **kwargs).to_dict()
    assert cmp_mod.compare_symbolic(auto, reference, deadline=None,
                                    **kwargs).to_dict() == default
    far = time.monotonic() + 1e6
    assert cmp_mod.compare_symbolic(auto, reference, deadline=far,
                                    **kwargs).to_dict() == default
    assert "budget" not in default
    # Without a deadline the size guards on layers 3a-3c do not apply at all.
    monkeypatch.setattr(cmp_mod, "WHOLE_DIFFERENCE_OPS_LIMIT", 0)
    assert cmp_mod.compare_symbolic(auto, reference, **kwargs).to_dict() == default


# ------------------------------------------- oversized whole difference


def _no_whole_difference_algebra(monkeypatch):
    calls = []
    real_zero, real_fixed = cmp_mod._zero_by_algebra, cmp_mod._fixed_point

    def zero(diff, **kwargs):
        calls.append("zero_by_algebra")
        return real_zero(diff, **kwargs)

    def fixed(expr, identities, *args, **kwargs):
        calls.append("fixed_point")
        return real_fixed(expr, identities, *args, **kwargs)

    monkeypatch.setattr(cmp_mod, "_zero_by_algebra", zero)
    monkeypatch.setattr(cmp_mod, "_fixed_point", fixed)
    return calls


def test_an_oversized_difference_skips_layers_3a_to_3c_under_a_deadline(monkeypatch):
    x = sp.Symbol("x")
    auto, ref = x**2 - 1, (x - 1) * (x + 1)
    assert cmp_mod.compare_symbolic(auto, ref).level is EquivalenceLevel.A   # control

    monkeypatch.setattr(cmp_mod, "WHOLE_DIFFERENCE_OPS_LIMIT", 1)
    assert cmp_mod.compare_symbolic(auto, ref).level is EquivalenceLevel.A   # no deadline
    calls = _no_whole_difference_algebra(monkeypatch)
    res = cmp_mod.compare_symbolic(auto, ref, deadline=FAR)

    assert calls == []
    assert res.status is ComparisonStatus.INCORRECT
    assert res.level is EquivalenceLevel.E
    assert res.stage == ""
    assert res.budget == {"reason": OVERSIZED, "stage": "algebra",
                          "ops": cmp_mod._size(auto - ref), "limit": 1}
    assert OVERSIZED in res.detail
    assert res.to_dict()["budget"] == res.budget
    _assert_level_d_never_a_pass(res)


def test_an_oversized_difference_goes_straight_to_the_split(monkeypatch):
    """The skipped layers cannot close this pair anyway; the split still can."""
    monkeypatch.setattr(cmp_mod, "WHOLE_DIFFERENCE_OPS_LIMIT", 1)
    calls = _no_whole_difference_algebra(monkeypatch)
    res = cmp_mod.compare_symbolic(PARTITION, PARTITION_REF, deadline=FAR,
                                   **PARTITION_KW)
    assert calls == []
    assert res.level is EquivalenceLevel.B
    assert res.stage == SPLIT
    assert res.budget == {}


def test_an_oversized_difference_and_split_degrade_with_both_reasons(monkeypatch):
    monkeypatch.setattr(cmp_mod, "WHOLE_DIFFERENCE_OPS_LIMIT", 1)
    monkeypatch.setattr(cmp_mod, "SPLIT_WORK_LIMIT", 5)
    monkeypatch.setattr(cmp_mod, "RATIONAL_DAG_LIMITS", NO_FALLBACK_WORK)
    res = cmp_mod.compare_symbolic(PARTITION, PARTITION_REF, deadline=FAR,
                                   **PARTITION_KW)
    assert res.status is ComparisonStatus.INCORRECT
    assert res.level is EquivalenceLevel.E
    assert res.stage == SPLIT
    assert res.budget["reason"] == OVERSIZED and res.budget["stage"] == "algebra"
    then = res.budget["then"]
    assert then["reason"] == SKIPPED and then["stage"] == SPLIT
    assert then["cases"] == 3 and then["limit"] == 5
    assert OVERSIZED in res.detail and SKIPPED in res.detail
    assert FALLBACK_DECLINED in res.detail
    _assert_level_d_never_a_pass(res)


def test_a_deadline_passing_after_an_oversized_skip_nests_the_stop(clock, monkeypatch):
    real = cmp_mod._size

    def measuring_takes_the_rest_of_the_time(expr):
        clock.now = 100.0
        return real(expr)

    monkeypatch.setattr(cmp_mod, "WHOLE_DIFFERENCE_OPS_LIMIT", 1)
    monkeypatch.setattr(cmp_mod, "_size", measuring_takes_the_rest_of_the_time)
    res = cmp_mod.compare_symbolic(PARTITION, PARTITION_REF, deadline=10.0,
                                   **PARTITION_KW)
    assert res.level is EquivalenceLevel.E
    assert res.stage == SPLIT
    assert res.budget["reason"] == OVERSIZED
    assert res.budget["then"] == {"reason": EXHAUSTED, "stage": SPLIT}
    assert OVERSIZED in res.detail and EXHAUSTED in res.detail


def test_the_default_whole_difference_limit_keeps_closing_items_and_skips_h19_h20():
    """Calibration (compare.WHOLE_DIFFERENCE_OPS_LIMIT): the largest closing
    candidate (15,671 operations) is below it; the two largest candidates (325,791) above."""
    assert 15_671 * 2 < cmp_mod.WHOLE_DIFFERENCE_OPS_LIMIT < 325_791


# --------------------------------------------------------------- size guard


def test_the_size_guard_skips_the_split_with_the_estimate(monkeypatch):
    calls = []
    monkeypatch.setattr(cmp_mod, "_case_cancels",
                        lambda diff, budget=None: calls.append(diff))
    monkeypatch.setattr(cmp_mod, "SPLIT_WORK_LIMIT", 5)
    monkeypatch.setattr(cmp_mod, "RATIONAL_DAG_LIMITS", NO_FALLBACK_WORK)
    res = cmp_mod.compare_symbolic(PARTITION, PARTITION_REF, **PARTITION_KW)

    assert calls == []                       # no case was enumerated
    assert res.status is ComparisonStatus.INCORRECT
    assert res.level is EquivalenceLevel.E
    assert res.stage == SPLIT
    record = res.budget
    assert record["reason"] == SKIPPED and record["stage"] == SPLIT
    assert record["cases"] == 3 and record["cases_decided"] == 0
    assert record["limit"] == 5
    assert record["estimate"] == 3 * record["ops"] > 5
    assert SKIPPED in res.detail
    assert f"= {record['estimate']} exceeds SPLIT_WORK_LIMIT = 5" in res.detail
    assert FALLBACK_DECLINED in res.detail   # the exact fallback declined
    _assert_level_d_never_a_pass(res)


def test_a_split_above_the_work_limit_closes_by_the_exact_fallback(monkeypatch):
    """Same pair and limit, default fallback limits: per-case cancel is still
    never called, and the exact rational-DAG fallback proves every case."""
    calls = []
    monkeypatch.setattr(cmp_mod, "_case_cancels",
                        lambda diff, budget=None: calls.append(diff))
    monkeypatch.setattr(cmp_mod, "SPLIT_WORK_LIMIT", 5)
    res = cmp_mod.compare_symbolic(PARTITION, PARTITION_REF, **PARTITION_KW)
    assert calls == []
    assert res.status is ComparisonStatus.SYMBOLICALLY_EQUIVALENT_AFTER_REFOLD
    assert res.level is EquivalenceLevel.B
    assert res.stage == SPLIT and res.budget == {}
    assert res.certificate["method"] == cmp_mod.RATIONAL_DAG_METHOD
    assert res.certificate["cases"] == res.certificate["zero_differences"] == 3
    assert "X takes values in {0, 1, 2}" in res.assumptions_used


def test_the_default_work_limit_runs_the_closing_splits_and_skips_h19_h20():
    """Calibration (compare.SPLIT_WORK_LIMIT): the largest declared closing split
    (18 cases) on the largest closing difference (~16k operations) runs; 16
    cases on the ~325k-operation candidate do not."""
    assert 18 * 16_000 < cmp_mod.SPLIT_WORK_LIMIT < 16 * 325_000


# ------------------------------------------------------- per-case decisions


def test_a_case_is_decided_by_cancel_together_alone_first(monkeypatch):
    calls = []
    real = cmp_mod._zero_by_algebra

    def counting(diff, **kwargs):
        calls.append(kwargs)
        return real(diff, **kwargs)

    monkeypatch.setattr(cmp_mod, "_zero_by_algebra", counting)
    x = sp.Symbol("x")
    assert cmp_mod._case_cancels(x / (x + 1) + 1 / (x + 1) - 1) is True
    assert cmp_mod._case_cancels(x - 1) is False
    assert calls == []      # rational functions: cancel(together(.)) is final
    # Not a rational function of its atoms: the other normalisers follow, without
    # repeating cancel(together(.)).
    assert cmp_mod._case_cancels(sp.sin(x) ** 2 + sp.cos(x) ** 2 - 1) is True
    assert len(calls) == 1 and calls[0]["cancel_tried"] is True


def test_identical_case_differences_are_decided_once(monkeypatch):
    """Each of the three cases leaves ``(Y - m)/p - Y/p + m/p``: one decision."""
    calls = []
    real = cmp_mod._case_cancels

    def counting(diff, budget=None):
        calls.append(diff)
        return real(diff, budget)

    monkeypatch.setattr(cmp_mod, "_case_cancels", counting)
    auto = (Y_STAR - Expectation(Y)) / f_A(1) * (KD(0, X_STAR) + KD(1, X_STAR)
                                                 + KD(2, X_STAR))
    p = sp.Symbol("p")
    res = cmp_mod.compare_symbolic(
        auto, Y_REF / p - E_Y / p, notation_map={"Y_star": Y_REF, "Expectation(Y)": E_Y},
        discrete_support={"X": (0, 1, 2)}, definitions={"p": "f_A(1)"})
    assert res.level is EquivalenceLevel.B
    assert res.stage == SPLIT
    assert len(calls) == 1


# ------------------------------------------------------------------ runner


def _row() -> BenchmarkRow:
    return BenchmarkRow(
        benchmark_id="Z90_budget_probe", short_name="budget_probe", family="Z",
        source_type="adversarial", source_citation=None, source_location="synthetic",
        observed_data="O = (X, Y)", statistical_model="nonparametric", estimand="E[Y]",
        model_restrictions=[], nuisance_functions={}, reference_eif=None, assumptions=[],
        expected_behavior=ExpectedBehavior.DERIVE_AND_MATCH, symbolic_features=[],
        difficulty=None, entry_surface=EntrySurface.DSL,
        autoeif_input_file="synthetic", case_module="synthetic")


def _psi(law):
    return law.expect(lambda o: o["Y"])


def _atom_values(law, o):
    return {"Y_star": o["Y"], "Expectation(Y)": _psi(law),
            **{f"KroneckerDelta({v}, X_star)": int(o["X"] == v) for v in (0, 1, 2)}}


@pytest.fixture
def synthetic_case(monkeypatch):
    """A positive row whose 'derivation' is ``PARTITION``, scored by the real
    comparison and the real numerical layer on exact laws of (X, Y)."""
    case_def = case(
        benchmark_id="Z90_budget_probe", surface="dsl", build=lambda: None,
        symbolic=SymbolicPlan(reference=PARTITION_REF, **PARTITION_KW),
        numeric=NumericPlan(
            laws=dgp.random_laws(["X", "Y"], {"X": [0, 1, 2], "Y": [0, 1, 2]},
                                 n_laws=2, seed=11),
            psi=_psi, phi_ref=lambda law, o: o["Y"] - _psi(law),
            atom_values=_atom_values))
    derived = {"expr": PARTITION, "raw_text": str(PARTITION), "latex": "",
               "assumptions": [], "warnings": [], "error": "", "traceback": "",
               "seconds": 0.0, "refused": False, "dependency_contract": {}}
    monkeypatch.setattr(runner, "load_case", lambda row: case_def)
    monkeypatch.setattr(runner, "_derive", lambda case_def, repo_root, formal=False: derived)
    return _row()


def test_runner_control_the_split_closes_at_level_B(synthetic_case):
    res = runner.run_case(synthetic_case, REPO, with_profile=False)
    assert res.severity is Severity.PASS_EQUIVALENT_FORM
    assert res.equivalence_level is EquivalenceLevel.B
    assert res.numerical_status is NumericalStatus.PASS
    assert "budget" not in res.comparison
    assert not any("symbolic comparison incomplete" in n for n in res.notes)


def test_runner_a_skipped_split_is_level_D_on_agreeing_numbers(synthetic_case,
                                                               monkeypatch):
    monkeypatch.setattr(cmp_mod, "SPLIT_WORK_LIMIT", 5)
    monkeypatch.setattr(cmp_mod, "RATIONAL_DAG_LIMITS", NO_FALLBACK_WORK)
    res = runner.run_case(synthetic_case, REPO, with_profile=False)
    assert res.comparison_status is ComparisonStatus.INCORRECT
    assert res.comparison["budget"]["reason"] == SKIPPED
    assert res.numerical_status is NumericalStatus.PASS
    assert res.numerical["max_abs_difference"] == 0.0
    assert res.severity is Severity.REPRESENTATION_FAILURE
    assert res.severity not in PASS_SEVERITIES
    assert res.equivalence_level is EquivalenceLevel.D
    notes = [n for n in res.notes if "symbolic comparison incomplete" in n]
    assert len(notes) == 1 and SKIPPED in notes[0]
    # The note is not a stated obstruction for the development metrics.
    assert _load_dev_runner().reasons_of(res.to_dict()) == []


def test_runner_a_split_above_the_work_limit_closes_exactly_at_level_B(synthetic_case,
                                                                       monkeypatch):
    monkeypatch.setattr(cmp_mod, "SPLIT_WORK_LIMIT", 5)
    res = runner.run_case(synthetic_case, REPO, with_profile=False, deadline=FAR)
    assert res.severity is Severity.PASS_EQUIVALENT_FORM
    assert res.equivalence_level is EquivalenceLevel.B
    assert res.numerical_status is NumericalStatus.PASS
    assert "budget" not in res.comparison
    assert res.comparison["certificate"]["method"] == cmp_mod.RATIONAL_DAG_METHOD
    assert not any("symbolic comparison incomplete" in n for n in res.notes)


def test_runner_an_oversized_difference_and_split_are_level_D(synthetic_case,
                                                                monkeypatch):
    monkeypatch.setattr(cmp_mod, "WHOLE_DIFFERENCE_OPS_LIMIT", 1)
    monkeypatch.setattr(cmp_mod, "SPLIT_WORK_LIMIT", 5)
    monkeypatch.setattr(cmp_mod, "RATIONAL_DAG_LIMITS", NO_FALLBACK_WORK)
    res = runner.run_case(synthetic_case, REPO, with_profile=False, deadline=FAR)
    assert res.comparison["budget"]["reason"] == OVERSIZED
    assert res.comparison["budget"]["then"]["reason"] == SKIPPED
    assert res.numerical_status is NumericalStatus.PASS
    assert res.severity is Severity.REPRESENTATION_FAILURE
    assert res.equivalence_level is EquivalenceLevel.D
    notes = [n for n in res.notes if "symbolic comparison incomplete" in n]
    assert len(notes) == 1 and OVERSIZED in notes[0] and SKIPPED in notes[0]
    assert _load_dev_runner().reasons_of(res.to_dict()) == []


def test_runner_runs_the_numerical_layer_after_the_deadline(synthetic_case):
    res = runner.run_case(synthetic_case, REPO, with_profile=False,
                          deadline=time.monotonic() - 1.0)
    assert res.comparison["budget"] == {"reason": EXHAUSTED, "stage": "notation_alignment"}
    assert res.numerical_status is NumericalStatus.PASS
    assert isinstance(res.phase_seconds["numeric"], float)
    assert res.reference_selfcheck == "PASS"
    assert res.severity is Severity.REPRESENTATION_FAILURE
    assert res.equivalence_level is EquivalenceLevel.D


# ------------------------------------------------- the benchmark runner


def _load_dev_runner():
    path = REPO / "scripts/run_generalisation_dev.py"
    spec = importlib.util.spec_from_file_location("generalisation_dev_runner_budget", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("budget, offset", [
    (600, 450.0), (1000, 750.0), (200, 140.0), (100, 50.0), (30, 15.0)])
def test_the_reserve_is_a_quarter_at_least_60_s_and_at_most_half(budget, offset):
    dev = _load_dev_runner()
    assert dev.symbolic_deadline(1000.0, budget) == pytest.approx(1000.0 + offset)


def test_the_development_runner_passes_the_soft_deadline(monkeypatch):
    dev = _load_dev_runner()
    seen = {}

    def fake_run_case(row_in, root, *, formal=False, verdict_ready=None,
                      with_profile=True, deadline=None):
        seen["deadline"], seen["now"] = deadline, time.monotonic()
        result = CaseResult(
            benchmark_id=row_in.benchmark_id, severity=Severity.PASS_REFERENCE_MATCH,
            equivalence_level=EquivalenceLevel.A,
            comparison_status=ComparisonStatus.EXACT_REFERENCE_FORM,
            numerical_status=NumericalStatus.PASS,
            formal_status=FormalStatus.NOT_ATTEMPTED, entry_surface="dsl",
            raw_output="phi", reference_selfcheck="PASS")
        verdict_ready(result)
        return result

    monkeypatch.setattr(runner, "run_case", fake_run_case)
    previous = signal.getsignal(signal.SIGALRM)
    before = time.monotonic()
    try:
        row = dev.run_item("benchmarks.generalisation.dev.H02_att", False, 600)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    after = time.monotonic()

    assert row["error"] == ""
    assert isinstance(seen["deadline"], float)
    # 600 s budget: 150 s (25 %) held back for the numerical layer.
    assert before + 450.0 <= seen["deadline"] <= after + 450.0
    assert seen["deadline"] > seen["now"]


@pytest.mark.parametrize("fallback", [False, True])
def test_development_rows_retain_exact_certificates_and_domain(
    synthetic_case, monkeypatch, fallback
):
    if fallback:
        monkeypatch.setattr(cmp_mod, "SPLIT_WORK_LIMIT", 5)
    result = runner.run_case(synthetic_case, REPO, with_profile=False, deadline=FAR)
    monkeypatch.setattr(runner, "run_case", lambda *args, **kwargs: result)
    row = _load_dev_runner().run_item("benchmarks.generalisation.dev.H02_att", False, 600)
    assert row["error"] == ""
    assert row["harness"]["equivalence_level"] == "B"
    if fallback:
        assert row["comparison"] == result.comparison
        assert row["comparison"]["certificate"]["zero_differences"] == 3
        assert "nonzero" in " ".join(row["comparison"]["assumptions_used"])
    else:
        assert "comparison" not in row
