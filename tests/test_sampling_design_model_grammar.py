"""Where a sampling design can and cannot be declared.

A sampling design is declared in the top-level ``sampling_design`` field of a
problem (see ``tests/test_sampling_design.py``). These tests check the
neighbouring grammar:

* ``ModelSpec`` has no field that carries how the data were collected;
* a cell-indexed counterfactual ``theta_{i,t}(a)``, which indexes which
  observation is meant rather than a coordinate of one, is outside the estimand
  grammar and is refused with the list of supported kinds.
"""
from __future__ import annotations

import pytest

from autoeif.spec import ModelSpec, ProblemSpec, SpecError

DESIGN_WORDS = ("design", "sampl", "iid", "adaptive", "sequential", "depend")


def test_the_model_grammar_has_no_field_for_a_sampling_design():
    """No `ModelSpec` field can carry how the data were collected.

    The model describes the law of one observation; the design belongs to the
    problem's top-level ``sampling_design`` field.
    """
    fields = set(ModelSpec.__dataclass_fields__)
    # `conditional_independence` (a declared factorisation of the law) matches "depend"
    # lexically but declares a conditional independence OF THE LAW (a factor's
    # parents), not how the data were collected: it carries no sampling design.
    not_design = {"conditional_independence"}
    carriers = {f for f in fields - not_design
                if any(w in f.lower() for w in DESIGN_WORDS)}
    assert carriers == set(), (
        f"a model field that could carry a sampling design exists: {carriers}")


def test_a_cell_indexed_counterfactual_is_refused_with_its_reason():
    """`theta_{i,t}(a)` indexes WHICH observation, not a coordinate of one.

    Every supported estimand kind is a functional of a single observation, so
    this is outside the grammar rather than merely unimplemented. The refusal
    names the kind and lists the supported ones.
    """
    with pytest.raises(SpecError) as excinfo:
        ProblemSpec.from_dict({
            "estimand": {"kind": "cell_counterfactual_mean", "outcome": "Y",
                         "treatment": "A", "level": 1},
            "model": {"kind": "nonparametric", "observation": ["L", "A", "Y"]},
        })
    msg = str(excinfo.value)
    assert "unsupported estimand kind" in msg
    assert "cell_counterfactual_mean" in msg
    # The message must list what IS supported, or the refusal is unhelpful.
    assert "potential_outcome_mean" in msg
