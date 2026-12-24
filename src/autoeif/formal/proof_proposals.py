"""Untrusted proof bodies for independently fixed generated obligations.

The only editable region is the final headline proof body of a generated
artifact. Its statement, definitions, source bindings, expected external type,
prelude pins and runner inputs remain those of deterministic generation.
The ordinary contained kernel replay and axiom audit still decide acceptance.
"""
from __future__ import annotations

import hashlib
import json
import re
import textwrap
from dataclasses import asdict, dataclass, replace
from typing import Any

from .routes import GeneratedArtifact


class ProposalError(ValueError):
    """An untrusted proposal does not match the frozen public contract."""


def _hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class ProofTask:
    task_sha256: str
    source: str
    theorem: str
    expected_type: str
    candidate_sha256: str
    derivative_sha256: str
    source_spec_sha256: str
    body_start: int
    body_end: int
    artifact_sha256: str

    @classmethod
    def from_artifact(cls, artifact: GeneratedArtifact, *, derivative_sha256: str,
                      source_spec_sha256: str) -> ProofTask:
        for name, value in (("candidate", artifact.candidate_sha),
                            ("retained derivative", derivative_sha256),
                            ("source specification", source_spec_sha256)):
            if type(value) is not str or not re.fullmatch(r"[0-9a-f]{64}", value):
                raise ProposalError(f"missing or malformed independently retained {name} hash")
        short_name = artifact.theorem_name.rsplit(".", 1)[-1]
        # Generated source is trusted input here. Refuse unfamiliar layouts;
        # this is a bounded proposal interface, not a general Lean parser.
        matches = list(re.finditer(r"(?m)^theorem " + re.escape(short_name)
                                  + r"\b[\s\S]*?:=", artifact.source))
        bindings = artifact.candidate_binding
        if (len(matches) != 1 or not artifact.expected_type or len(bindings) < 2
                or any(type(binding) is not str or not binding.strip() for binding in bindings[:2])):
            raise ProposalError("no unique independently bound headline proof slot")
        start = matches[0].end()
        following = re.search(r"(?m)^(?:#print axioms |end(?:\s|$))", artifact.source[start:])
        if following is None:
            raise ProposalError("generated headline lacks a bounded proof-body terminator")
        end = start + following.start()
        if re.search(r"(?m)^(?:theorem|lemma|def|axiom|abbrev|instance|namespace|section)\b",
                     artifact.source[start:end]):
            raise ProposalError("headline proof slot contains a sibling declaration")
        artifact_sha = _hash(asdict(artifact))
        contract = {"artifact_sha256": artifact_sha, "derivative": derivative_sha256,
                    "spec": source_spec_sha256}
        return cls(_hash(contract), artifact.source, artifact.theorem_name,
                   artifact.expected_type, artifact.candidate_sha, derivative_sha256,
                   source_spec_sha256, start, end, artifact_sha)

    def to_dict(self) -> dict[str, Any]:
        return {"schema": "autoeif_fixed_proof_task_v1", "task_sha256": self.task_sha256,
                "source": self.source, "theorem": self.theorem, "expected_type": self.expected_type,
                "candidate_sha256": self.candidate_sha256, "derivative_sha256": self.derivative_sha256,
                "source_spec_sha256": self.source_spec_sha256,
                "artifact_sha256": self.artifact_sha256,
                "allowed_change": "headline proof body only; no assumptions or statement changes"}

    def apply(self, artifact: GeneratedArtifact, proposal: dict[str, Any]) -> GeneratedArtifact:
        if (type(proposal) is not dict or set(proposal) != {"task_sha256", "proof_body"}
                or proposal["task_sha256"] != self.task_sha256):
            raise ProposalError("proof proposal is not bound to this exact task")
        body = proposal["proof_body"]
        if type(body) is not str or not body.strip() or len(body.encode()) > 65536 or "\x00" in body:
            raise ProposalError("proof body must be a bounded nonempty string")
        if _hash(asdict(artifact)) != self.artifact_sha256:
            raise ProposalError("generated artifact contract changed after the proof task froze")
        # Even adversarial tactic/command text still goes through the full
        # contained runner, independently elaborated statement and axiom audit.
        # Some deterministic routes use a proof term (:= existing_theorem)
        # rather than a tactic block. Replacing only the RHS with `by ...`
        # preserves the same theorem signature and external checker inputs.
        source = (self.source[:self.body_start] + " by\n"
                  + textwrap.indent(body.rstrip(), "  ") + "\n\n" + self.source[self.body_end:])
        return replace(artifact, source=source)


DETERMINISTIC_PROOF_BODIES = (
    "  first | assumption | rfl | simp_all",
    "  aesop",
)
