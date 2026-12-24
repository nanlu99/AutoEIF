"""Forty public Gaussian matrix cases checked against the independent exact oracle.

The oracle of test_gaussian_public_adversarial is reused unchanged with new parameters.
"""
from __future__ import annotations

import copy
import hashlib
import json
from fractions import Fraction as F

import pytest
from test_gaussian_public_adversarial import _check_positive, _run, _source

from autoeif.matrix_pipeline import replay_matrix_report
from autoeif.spec import SpecError

CASE_IDS = (
    *(f"F{i:02d}" for i in range(1, 29)),
    *(f"I{i:02d}" for i in range(1, 5)),
    *(f"D{i:02d}" for i in range(1, 5)),
    *(f"B{i:02d}" for i in range(1, 5)),
)
FACTORS = (
    ((F(3, 2), F(-5, 3)), (F(7, 4), F(11, 5))),
    ((F(-7, 5), F(9, 4)), (F(5, 3), F(-13, 6))),
    ((F(11, 6), F(4, 5)), (F(-3, 2), F(17, 7))),
    ((F(5, 7), F(-8, 3)), (F(19, 5), F(2, 9))),
    ((F(-9, 8), F(-13, 5)), (F(7, 3), F(-11, 4))),
    ((F(14, 9), F(5, 6)), (F(-17, 8), F(23, 10))),
    ((F(-4, 3), F(16, 7)), (F(13, 9), F(29, 6))),
)


def _fixture(case):
    number = int(case[1:]) - 1
    family, variant = divmod(number, 4)
    k = family + 1
    u, v = FACTORS[family]
    mean = tuple(tuple(a * b for b in v) for a in u)
    s = (-1) ** k
    lower = (
        (F(1), F(0), F(0), F(0)),
        (F(s, 2), F(1), F(0), F(0)),
        (F(k, 3), F(-1, 2), F(1), F(0)),
        (F(1, 3), F(k + 1, 4), F(s, 2), F(1)),
    )
    diagonal = (1 + F(k, 2), 2 + F(k, 3), 3 + F(k, 4), 4 + F(k, 5))
    noise = tuple(tuple(
        sum((lower[i][h] * lower[j][h] for h in range(4)), F(0))
        + (diagonal[i] if i == j else F(0))
        for j in range(4)) for i in range(4))
    contrast = (F(k), F(-(k + 1), 2), F(k + 2, 3), F(-(k + 3), 4))
    names = tuple(f"fr{k:02d}_y{i}{j}" for i in range(2) for j in range(2))
    rows = columns = (0, 1)
    if variant == 1:
        names = tuple(f"fr{k:02d}_{suffix}" for suffix in (
            "northwest", "northeast", "southwest", "southeast"))
        rows = columns = (1, 0)
    elif variant == 2:
        p = (0, 2, 1, 3)
        mean = tuple(tuple(mean[j][i] for j in range(2)) for i in range(2))
        noise = tuple(tuple(noise[i][j] for j in p) for i in p)
        names = tuple(names[i] for i in p)
        contrast = tuple(contrast[i] for i in p)
        rows = (1, 0)
    elif variant == 3:
        units = (F(1), F(10, 3), F(-3), F(-10))
        mean = tuple(tuple(mean[i][j] * units[2 * i + j]
                           for j in range(2)) for i in range(2))
        noise = tuple(tuple(units[i] * noise[i][j] * units[j]
                            for j in range(4)) for i in range(4))
        contrast = tuple(value / unit for value, unit in zip(contrast, units))
        columns = (1, 0)
    return dict(names=names, mean=mean, noise=noise, contrast=contrast,
                rows=rows, columns=columns)


def _digest(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False).encode("utf-8")).hexdigest()


def _rehash_outer(report):
    report["matrix_record_sha256"] = _digest({
        key: value for key, value in report.items() if key != "matrix_record_sha256"})


def _assert_refusal(result):
    report = result.to_dict()
    assert report["gaussian_record"] is None and report["components"] == []
    assert report["formal_verification"]["status"] == "UNSUPPORTED"
    for flag in ("matrix_efficiency_established", "clt_established",
                 "confidence_interval_validity_established"):
        assert report[flag] is False
    with pytest.raises(ValueError):
        replay_matrix_report(report)


@pytest.mark.parametrize("case", CASE_IDS, ids=CASE_IDS)
def test_gaussian_public_cases(case):
    if case.startswith("F"):
        fixture = _fixture(case)
        source, result = _run(fixture)
        _check_positive(fixture, source, result, frobenius=case == "F01")
        return

    fixture = _fixture("F01")
    if case.startswith("I"):
        source = _source(fixture)
        if case == "I01":
            del source["model"]["known_covariance"]
            reason = "known_covariance"
        elif case == "I02":
            source["model"]["shape"] = [2, 3]
            reason = "shape"
        elif case == "I03":
            source["model"]["rank"] = 2
            reason = "rank"
        else:
            source["model"]["known_covariance"] = [
                [str((1 if i < 3 else -1) if i == j else 0)
                 for j in range(4)] for i in range(4)]
            reason = "covariance|SPD|positive"
        with pytest.raises(SpecError, match=reason):
            _run(fixture, source)
        return

    if case == "D01":
        fixture["mean"] = ((F(0), F(7, 3)), (F(0), F(-11, 5)))
        _, result = _run(fixture)
        assert result.status == "ERROR" and any(
            word in result.error for word in ("pivot", "chart"))
        _assert_refusal(result)
        fixture["columns"] = (1, 0)
        source, recharted = _run(fixture)
        _check_positive(fixture, source, recharted)
        return
    if case == "D02":
        source = _source(fixture)
        entries = source["estimand"]["program"]["body"]["body"]["args"]
        entries[0] = {"op": "pow", "base": entries[0], "power": 2}
        _, result = _run(fixture, source)
        assert result.status == "UNSUPPORTED" and "linear matrix mean" in result.error
        assert result.to_dict()["source_spec"] == source
        _assert_refusal(result)
        return
    if case in ("D03", "D04"):
        kwargs = {"laws": ()} if case == "D03" else {"candidate_overrides": (None,) * 4}
        _, result = _run(fixture, **kwargs)
        reason = "finite laws" if case == "D03" else "overrides"
        assert result.status == "UNSUPPORTED" and reason in result.error
        _assert_refusal(result)
        return

    _, original = _run(fixture)
    assert original.status == "PASS", original.to_dict()
    replay_matrix_report(original.to_dict())
    report = copy.deepcopy(original.to_dict())
    if case == "B01":
        _, donor = _run(_fixture("F05"))
        assert donor.status == "PASS", donor.to_dict()
        replay_matrix_report(donor.to_dict())
        report["gaussian_record"] = donor.to_dict()["gaussian_record"]
    else:
        flag = {
            "B02": "matrix_efficiency_established",
            "B03": "clt_established",
            "B04": "confidence_interval_validity_established",
        }[case]
        assert report[flag] is False
        report[flag] = True
    _rehash_outer(report)
    with pytest.raises(ValueError):
        replay_matrix_report(report)
