"""Data types shared by the statement generators, ``emit`` and ``check``."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Tuple


class TaskRefusal(ValueError):
    """The spec is not covered by a statement template, with the reason."""


def sha256(data) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


#: The scope values a PASS can establish (see ``formal/scope.py``).
SCOPE_NONPARAMETRIC = "PROVED_BOUNDED_SCORE_PATH_CLASS"
SCOPE_IN_MODEL = "PROVED_BOUNDED_SCORE_PATH_CLASS_IN_MODEL"


@dataclass(frozen=True)
class FrozenStatement:
    """One generated frozen statement file and everything ``check`` needs about it."""

    #: ``incremental_propensity_mean`` | ``modified_treatment_policy_mean`` |
    #: ``quantile_threshold`` | ``factorized_known_mechanism_mean``
    kind: str
    #: The whole ``Statement.lean`` (proof region holds the stub).
    text: str
    #: Byte offsets (UTF-8) of the proof region inside ``text``: ``[region_start, region_end)``.
    region_start: int
    region_end: int
    #: Fully qualified name of the joined theorem the audit binds.
    joined_theorem: str
    #: The ∀-type the joined theorem is declared to have (the audit re-elaborates it
    #: OUTSIDE the artifact).
    expected_type: str
    #: Generated names the declared type may mention (beyond the heads of the bindings).
    statement_names: Tuple[str, ...]
    #: Binding equations the audit elaborates by ``rfl`` outside the artifact.
    bindings: Tuple[str, ...]
    #: Scope value a PASS establishes.
    scope_value: str
    #: Human-readable statement of the frozen theorem(s), hypotheses and caveats.
    statement_in_words: str
    hypotheses: Tuple[str, ...]
    caveats: Tuple[str, ...]
    #: Lean lemmas of ``lean/proofs`` worth reading, ``(file, what)``.
    reusable: Tuple[Tuple[str, str], ...]
    #: What the proof region must contain, in one sentence for the brief.
    region_rule: str
    #: Names of the theorems the prover must prove (informational; the gate is Lean).
    prover_theorems: Tuple[str, ...]
    #: Whether the template covers this instance (always true: an uncovered instance is refused).
    statement_pinned: bool = True
    notes: Tuple[str, ...] = field(default_factory=tuple)

    @property
    def data(self) -> bytes:
        return self.text.encode("utf-8")

    @property
    def prefix(self) -> bytes:
        return self.data[: self.region_start]

    @property
    def region(self) -> bytes:
        return self.data[self.region_start: self.region_end]

    @property
    def suffix(self) -> bytes:
        return self.data[self.region_end:]
