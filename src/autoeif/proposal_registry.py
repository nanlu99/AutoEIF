"""AutoEIF's registered functions for one candidate-proposal task.

A candidate proposal may reference a named nuisance (``pi1(Z)``) or a marginal
density (``f_Y(q)``) only if AutoEIF's own derivation registered that function
for the problem. This module builds that closed table (an
:class:`ir.FunctionRegistry`) from the derivation's own records and nothing else:

* the applications are read from the independently retained derivative
  ``DΨ`` (never from the candidate, so a blind task reveals nothing about it);
* the meaning of each named head is taken from the derivation's own
  registration for the problem: the derivation's declared nuisances (structural definition
  key, as the retained-template bridge computes it), its recorded density
  bindings, and its declared fixed objects. The derivation is re-run from the
  frozen source to obtain them, and the re-run must reproduce the baseline's
  dependency contract hash exactly, or no registry (and no task) is built;
* a :class:`ir.Density` node needs no lookup: the node itself means "the
  marginal density of one declared observation coordinate under ``P``".

The definitions are shown to the proposer and hashed; they do not drive any
check. Each definition record carries the source-spec hash, so a row's
``definition_sha256`` names "this definition record for this problem" (the
same head name in another problem, e.g. a fixed reference law with other
weights, gets another hash). It is not a semantic identity of the function;
replay across tasks is stopped by the task hash. Every downstream check reads the
decoded node's name exactly as it reads the derivation's own node, so a proposal
that binds can only reuse the derivation's functions at its own argument lists.
"""
from __future__ import annotations

import hashlib
import json
import threading
from typing import Any

from .ir import FunctionRegistry, registered_applications

#: The re-derivation resets process-global DSL/provenance registries; two
#: concurrent re-derivations would read each other's state. Serialised here.
_REDERIVATION_LOCK = threading.Lock()


def _nuisance_definitions(result: Any) -> dict[str, dict]:
    """The derivation's registrations of the problem's named heads, by name."""
    from . import provenance
    from .formal.retained_template_bridge import definition_signature
    from .pipeline import _build_and_derive

    try:
        with _REDERIVATION_LOCK:
            _raw, _names, _params, derived = _build_and_derive(result.spec)
            contracts = {derived.dependency_contract().get("contract_sha256"),
                         derived.dependency_contract(structural_order="none").get("contract_sha256")}
            # Read under the same lock, right after this derivation.
            fixed = dict(provenance.fixed_atoms())
    except Exception as exc:  # refuse: no registry is built from a failed re-run
        raise ValueError("AutoEIF's nuisance registrations could not be rebuilt for this "
                         f"problem ({type(exc).__name__})") from exc
    baseline = (result.dependency_contract or {}).get("contract_sha256")
    if not baseline or baseline not in contracts:
        raise ValueError("AutoEIF's nuisance registrations were not reproduced for this "
                         "problem (dependency contract differs); no registry is offered")
    out: dict[str, dict] = {}

    def register(name: str, definition: dict) -> None:
        if name in out:
            raise ValueError(f"conflicting registrations for {name!r}")
        out[name] = definition

    for nuisance in getattr(derived, "nuisances", None) or ():
        name = getattr(nuisance, "name", None)
        if not isinstance(name, str) or tuple(getattr(nuisance, "params", ()) or ()):
            continue  # parameterised families are not offered
        signature = definition_signature(getattr(nuisance, "expr", None))
        if signature is None:
            continue
        kind, head, given = signature
        register(name, {"kind": "conditional_expectation" if kind == "E" else "conditional_probability",
                        ("target" if kind == "E" else "event"): str(head),
                        "given": sorted(str(item) for item in given), "law": "P"})
    for name, binding in (getattr(derived, "density_bindings", None) or {}).items():
        register(str(name), {"kind": "density_binding", "binding": binding.to_json()})
    for meta in fixed.values():
        register(meta.name, {"kind": "fixed_known_function", "arity": int(meta.arity),
                             "description": str(meta.description),
                             "law": "fixed; does not vary with P (declared in source_spec)"})
    return out


def kernel_function_registry(result: Any) -> FunctionRegistry | None:
    """The registry of ``result``'s retained derivative, or ``None`` if it needs none.

    ``None`` exactly when the derivative contains no :class:`ir.Nuisance` and no
    :class:`ir.Density` node: such tasks use the version-1 task format.
    Raises ``ValueError`` when an application cannot be bound to a
    registration of the derivation.
    """
    applications = registered_applications(result.derivative_node)
    if not applications:
        return None
    from .bundle import spec_record

    # The same hash the task lists as source_spec_sha256.
    problem = hashlib.sha256(json.dumps(spec_record(result.spec), sort_keys=True, separators=(",", ":"),
                                        allow_nan=False).encode()).hexdigest()
    observation = tuple(result.spec.model.observation)
    definitions: dict = {}
    named = None
    for op, key in applications:
        if op == "marginal_density":
            if key not in observation:
                raise ValueError(f"density coordinate {key!r} is not a declared observation coordinate")
            definitions[(op, key)] = {"kind": "marginal_density", "coordinate": key, "law": "P",
                                      "meaning": "marginal density of the declared observation "
                                                 "coordinate under the current law P"}
            continue
        if named is None:
            named = _nuisance_definitions(result)
        if key in named:
            definitions[(op, key)] = named[key]
    definitions = {key: {**value, "source_spec_sha256": problem} for key, value in definitions.items()}
    return FunctionRegistry.from_definitions(applications, definitions)
