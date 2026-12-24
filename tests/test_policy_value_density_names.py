"""Policy-value names: genuine density aliases, not underscores in one name.

These are parser/contract checks only; no statistical formula is involved.
"""
from __future__ import annotations

import pytest
from test_sampling_finite_contract import _input as _finite_input

from autoeif.sampling_finite_contract import compile_finite_history_contract
from autoeif.spec import ProblemSpec, SpecError


def _source(stages, *, policy="eta_fixed", observation=None):
    names = [name for stage in stages for name in stage if name is not None]
    return {
        "estimand": {
            "kind": "trajectory_policy_value",
            "stages": [list(stage) for stage in stages],
            "policy": policy,
            "state_measure": "counting",
        },
        "model": {
            "kind": "nonparametric" if len(stages) == 1 else "nmdp",
            "observation": names if observation is None else list(observation),
        },
    }


@pytest.mark.parametrize("stages", [
    (("trial_context", "A", "Y"),),
    (("X", "assigned_arm", "total_reward"),),
    (("first_context", "first_action", "first_outcome"),),
    (("assigned_arm", "trial_context", "total_reward"),),
    (("context_0", "arm_0", None), ("context_1", "arm_1", "reward_total")),
    (("context_0", "arm_0", None), ("context_1", "arm_1", None),
     ("context_2", "arm_2", "reward_total")),
])
def test_supported_role_names_with_underscores_are_preserved(stages):
    spec = ProblemSpec.from_dict(_source(stages))
    spec.validate()
    assert spec.estimand.params["stages"] == stages
    assert spec.estimand.params["policy"] == "eta_fixed"
    assert tuple(spec.model.observation) == tuple(
        name for stage in stages for name in stage if name is not None)


@pytest.mark.parametrize("roles", [
    ("context_with_underscore", "A", "Y"),
    ("X", "assigned_arm", "total_reward"),
    ("renamed_context", "renamed_action", "renamed_outcome"),
])
@pytest.mark.parametrize("order", [(0, 1, 2), (2, 0, 1)])
def test_underscored_roles_reach_the_actual_finite_history_contract(roles, order):
    data = _finite_input(horizon=1, roles=roles)
    data["model"]["observation"] = [roles[i] for i in order]
    spec = ProblemSpec.from_dict(data)
    spec.validate()
    contract = compile_finite_history_contract(spec)
    assert (contract.roles.context, contract.roles.action, contract.roles.outcome) == roles
    assert contract.to_definition() == data["sampling_design"]["policy"]["definition"]
    assert tuple(spec.model.observation) == tuple(roles[i] for i in order)


@pytest.mark.parametrize("stages", [
    (("S0", "A0", "S0_A0"),),
    (("S0", "A0", "A0_S0"),),
    (("trial_context", "assigned_arm", "trial_context_assigned_arm"),),
    (("trial_context", "assigned_arm", "assigned_arm_trial_context"),),
    (("S0", "A0", None), ("S0_A0", "A1", "R")),
    (("S0", "A0", None), ("S1", "A1", "S0_A0_S1")),
    (("S0", "A0", None), ("S1", "A1", "S0_A0_S1_A1")),
    (("context_0", "arm_0", None),
     ("context_1", "arm_1", "context_0_arm_0_context_1")),
])
def test_genuine_joint_history_density_aliases_are_still_rejected(stages):
    with pytest.raises(SpecError, match="joint density head"):
        ProblemSpec.from_dict(_source(stages))


@pytest.mark.parametrize("policy", [
    "f", "trial_context", "f_trial_context", "f_assigned_arm",
    "f_total_reward", "f_trial_context_assigned_arm",
])
def test_policy_cannot_reuse_coordinates_or_actual_density_heads(policy):
    stages = (("trial_context", "assigned_arm", "total_reward"),)
    with pytest.raises(SpecError, match="coordinate or a density head"):
        ProblemSpec.from_dict(_source(stages, policy=policy))


@pytest.mark.parametrize("policy", ["eta-fixed", "eta fixed"])
def test_malformed_policy_identifiers_are_still_rejected(policy):
    stages = (("trial_context", "assigned_arm", "total_reward"),)
    with pytest.raises(SpecError, match="estimand.policy"):
        ProblemSpec.from_dict(_source(stages, policy=policy))


@pytest.mark.parametrize("stages", [
    (("trial_context", "trial_contextprime", "total_reward"),),
    (("trial_context", "assigned_arm", "assigned_armprime"),),
])
def test_primed_integration_dummy_capture_is_still_rejected(stages):
    with pytest.raises(SpecError, match="integration variables"):
        ProblemSpec.from_dict(_source(stages))


def test_multistage_model_keeps_its_trajectory_order_requirement():
    stages = (("context_0", "arm_0", None), ("context_1", "arm_1", "reward_total"))
    source = _source(stages, observation=(
        "arm_0", "context_0", "context_1", "arm_1", "reward_total"))
    spec = ProblemSpec.from_dict(source)
    with pytest.raises(SpecError, match="time order"):
        spec.validate()
