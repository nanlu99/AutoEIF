"""The public interface, pinned against a checked-in snapshot.

``docs/public-interface.md`` lists what AutoEIF promises to keep stable while the
project is Beta. This test pins the machine-checkable part of that list
in ``tests/fixtures/public_interface_snapshot.json``:

* the ``derive-report`` exit-code tables in :mod:`autoeif.cli` (``_EXIT``,
  ``_EXIT_GUARDED``, ``_EXIT_ADJUDICATED`` and the named codes beside them),
  :data:`autoeif.adjudication.EXIT_CODES`, the ``solve`` status table
  (``execution_cli._SYSTEM_STATUS_EXIT``), the withheld-candidate rule, and the
  verdict names of :class:`autoeif.pipeline.Verdict`;
* the version fields of the data formats (``spec_version``,
  ``report_schema_version``, ``bundle_layout_version``, the proof-scope
  ``contract_version``);
* the bundle manifest fields, the scope contract and bundle layout the bundle
  verifier understands, and the verifier's documented exit codes;
* every CLI subcommand and each one's option strings;
* the names in ``autoeif.__all__``.

Meaning-by-meaning checks of individual exit codes stay where they are
(``tests/test_proof_scope_cli.py`` and the command tests); this file only
detects that the surface changed at all.

To regenerate the snapshot after an intended change::

    AUTOEIF_UPDATE_INTERFACE_SNAPSHOT=1 python -m pytest tests/test_public_interface_contract.py

and record the change in ``CHANGELOG.md`` (under "Breaking
changes" when it is incompatible; see ``docs/versioning.md``).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
from pathlib import Path

import autoeif
from autoeif import adjudication, cli, execution_cli, report, spec
from autoeif.bundle import BUNDLE_LAYOUT_VERSION, BundleManifest
from autoeif.formal import requirement
from autoeif.formal.scope import SCOPE_CONTRACT_VERSION
from autoeif.pipeline import Verdict

ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT = ROOT / "tests" / "fixtures" / "public_interface_snapshot.json"
VERIFIER = ROOT / "scripts" / "verify_bundle.sh"
UPDATE_ENV = "AUTOEIF_UPDATE_INTERFACE_SNAPSHOT"

MESSAGE = ("public interface changed — if intended, update the snapshot and record it "
           f"in CHANGELOG (regenerate with {UPDATE_ENV}=1; see docs/versioning.md)")


def _verdict_names() -> list:
    return sorted(v for k, v in vars(Verdict).items()
                  if not k.startswith("_") and isinstance(v, str))


def _exit_codes() -> dict:
    return {
        "verdict_exit": dict(sorted(cli._EXIT.items())),
        "guarded_exit": dict(sorted(cli._EXIT_GUARDED.items())),
        "adjudicated_exit": dict(sorted(cli._EXIT_ADJUDICATED.items())),
        "adjudication_exit_codes": dict(sorted(adjudication.EXIT_CODES.items())),
        # solve / replay-solve: record status -> exit (default 20, not delivered).
        "solve_status_exit": dict(sorted(execution_cli._SYSTEM_STATUS_EXIT.items())),
        "named": {
            "partial_certificate": cli._EXIT_PARTIAL_CERTIFICATE,
            "missing_resource": cli._EXIT_MISSING_RESOURCE,
            "formal_not_completed": cli._EXIT_FORMAL_NOT_COMPLETED,
            "end_to_end_required": cli._EXIT_END_TO_END_REQUIRED,
            "required_checks_incomplete": cli._EXIT_REQUIRED_CHECKS_INCOMPLETE,
            "scope_unavailable": cli._EXIT_SCOPE_UNAVAILABLE,
        },
        # The withheld-candidate rule, as a table over every code above: a run
        # that released no candidate never exits below the failure band.
        "lean_required_exit": requirement.EXIT_LEAN_REQUIRED,
        "withheld_exit": {str(c): cli._withheld_exit(c, True) for c in sorted(
            set(cli._EXIT.values()) | {cli._EXIT_PARTIAL_CERTIFICATE,
                                       cli._EXIT_FORMAL_NOT_COMPLETED, 1})},
    }


def _verifier_exit_codes() -> dict:
    """The ``EXIT CODES`` block of ``verify_bundle.sh``'s header comment."""
    text = VERIFIER.read_text(encoding="utf-8")
    block = text.split("# EXIT CODES", 1)[1]
    codes = {}
    for line in block.splitlines()[1:]:
        if not line.startswith("#"):
            break
        m = re.match(r"#\s+(\d+)\s+(\S.*)$", line)
        if m:
            codes[m.group(1)] = m.group(2).split("—")[0].split(" (")[0].strip().rstrip(".")
    return codes


def _verifier_understands(name: str) -> int:
    m = re.search(rf"^{name}=(\d+)$", VERIFIER.read_text(encoding="utf-8"), re.M)
    return int(m.group(1)) if m else None


def _cli() -> dict:
    parser = cli.build_parser()
    out = {}
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, sub in sorted(action.choices.items()):
                out[name] = sorted(
                    opt for a in sub._actions for opt in a.option_strings
                    if opt not in ("-h", "--help"))
    return out


def _formats() -> dict:
    return {
        "spec_version": spec.SPEC_VERSION,
        "report_schema_version": report.REPORT_SCHEMA_VERSION,
        "bundle_layout_version": BUNDLE_LAYOUT_VERSION,
        "proof_scope_contract_version": SCOPE_CONTRACT_VERSION,
        "verify_bundle_understands_scope_contract":
            _verifier_understands("SCOPE_CONTRACT_UNDERSTOOD"),
        "verify_bundle_understands_bundle_layout":
            _verifier_understands("BUNDLE_LAYOUT_UNDERSTOOD"),
        "bundle_manifest_fields": sorted(f.name for f in dataclasses.fields(BundleManifest)),
    }


def current_surface() -> dict:
    return {
        "verdicts": _verdict_names(),
        "derive_report_exit_codes": _exit_codes(),
        "verify_bundle_exit_codes": _verifier_exit_codes(),
        "data_formats": _formats(),
        "cli": _cli(),
        "python_all": sorted(autoeif.__all__),
    }


def _normalise(obj):
    return json.loads(json.dumps(obj, sort_keys=True))


def test_public_interface_matches_snapshot():
    surface = _normalise(current_surface())
    if os.environ.get(UPDATE_ENV) == "1":
        SNAPSHOT.write_text(json.dumps(surface, indent=2, sort_keys=True,
                                       ensure_ascii=False) + "\n", encoding="utf-8")
    pinned = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    for key in sorted(set(pinned) | set(surface)):
        assert surface.get(key) == pinned.get(key), f"{MESSAGE}: section {key!r}"


def test_every_verdict_has_a_documented_exit():
    """Each verdict reaches a defined exit: a table entry, the guarded or
    adjudicated table, 14 (not completed), or 24 via the withheld rule."""
    mapped = (set(cli._EXIT) | set(cli._EXIT_GUARDED) | set(cli._EXIT_ADJUDICATED)
              | {Verdict.FORMAL_VERIFICATION_NOT_COMPLETED})
    # CANDIDATE_NOT_EFFICIENT_FOR_MODEL is always withheld, hence 24.
    unmapped = set(_verdict_names()) - mapped
    assert unmapped == {Verdict.CANDIDATE_NOT_EFFICIENT_FOR_MODEL}, MESSAGE


def test_snapshot_sections_are_not_empty():
    pinned = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    assert pinned["cli"] and pinned["python_all"] and pinned["verdicts"]
    assert pinned["verify_bundle_exit_codes"], "EXIT CODES block of verify_bundle.sh not parsed"
