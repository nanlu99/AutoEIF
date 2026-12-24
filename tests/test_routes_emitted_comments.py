"""Comments emitted into generated certificates describe the file they are in.

Two generator properties, checked on the generated source (no Lean needed):

* the influence-function clause's doc names a second clause of the headline
  only when the headline actually has one, and otherwise says what binds
  `hRepr` (the audit's outside equation);
* the contrast-of-arms summary lists each arm's own nuisance binders by role,
  read from that arm's representer, and never a placeholder.
"""
from __future__ import annotations

import pytest

from autoeif.formal import routes as R
from autoeif.pipeline import run
from autoeif.spec import ProblemSpec

MEAN = {"estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "nonparametric", "observation": ["Y"]}}
ATE = {"estimand": {"kind": "ate", "outcome": "Y", "treatment": "X",
                    "covariate": "Z", "levels": [1, 0]},
       "model": {"kind": "nonparametric", "observation": ["Y", "X", "Z"]}}


def _spec(d):
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


def _candidate(payload, tmp_path):
    return run(_spec(payload), artifact_dir=tmp_path, skip_formal=True,
               skip_continuous=True).candidate_node


def _eif_doc(source: str) -> str:
    end = source.index("theorem eif_clause")
    return source[source.rindex("/--", 0, end):end]


def test_plain_headline_doc_has_no_second_clause(tmp_path):
    spec = _spec(MEAN)
    art = R.RepresenterFullTangent().generate(spec, _candidate(MEAN, tmp_path))
    head = art.source[art.source.index("theorem autoeif_certificate"):]
    assert "∧" not in head[:head.index(":=")]
    doc = _eif_doc(art.source)
    assert "second clause" not in doc
    assert "The audit binds `hRepr`" in doc


def test_strong_headline_doc_names_its_second_clause(tmp_path, monkeypatch):
    spec = _spec(MEAN)
    node = _candidate(MEAN, tmp_path)
    monkeypatch.setattr(R, "STRONG_BRIDGE_HEADLINE", True)
    art = R.RepresenterFullTangent().generate(spec, node)
    head = art.source[art.source.index("theorem autoeif_certificate"):]
    assert "∧" in head[:head.index(":= by")]
    assert "second clause of `autoeif_certificate`" in _eif_doc(art.source)


@pytest.mark.parametrize("levels", [[1, 0], [0, 1]])
def test_contrast_arm_summary_names_each_arms_nuisances(levels, tmp_path):
    payload = {**ATE, "estimand": {**ATE["estimand"], "levels": levels}}
    art = R.ContrastOfArms().generate(_spec(payload), _candidate(payload, tmp_path))
    start = art.source.index("## The two arms, and what distinguishes them")
    block = art.source[start:art.source.index("-/", start)]
    assert "?" not in block
    lines = [ln for ln in block.splitlines() if ln.strip().startswith(("treated arm",
                                                                         "control arm"))]
    assert len(lines) == 2
    for line in lines:
        assert "regression m" in line and "propensity pi" in line
    treated, control = lines
    # Each line names that arm's own binders, which the arm's theorems take.
    t_reg = treated.split("regression ")[1].split(",")[0]
    c_reg = control.split("regression ")[1].split(",")[0]
    assert t_reg != c_reg
    assert "hRepr1 P" in art.source and t_reg in art.source and c_reg in art.source
