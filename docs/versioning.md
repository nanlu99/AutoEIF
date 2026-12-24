# Versioning and deprecation policy

## Status

AutoEIF is **Beta** (`Development Status :: 4 - Beta` in `pyproject.toml`). The
version number stays 0.x until a 1.0 release. Beta means that the items in the
[public interface contract](public-interface.md) change only under the rules
below. Every change is recorded in
[`CHANGELOG.md`](changelog.md).

## Rules

* **Semantic versioning.** Versions follow
  [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html). While the
  version is 0.x, a breaking change increases the minor version (0.5 to 0.6)
  and a compatible change the patch version; from 1.0 on, a breaking change
  increases the major version.
* **What is a breaking change.** Any incompatible change to an item listed in
  the [public interface contract](public-interface.md): removing or renaming a
  CLI subcommand or option, changing the meaning of a verdict or exit code,
  removing or renaming a name in `autoeif.__all__` or a documented function or
  class, changing a documented data format or report field incompatibly, or
  changing a format without changing its version field. Changes to internal
  code (everything that page declares internal) are not breaking changes.
* **Format versions.** The typed problem spec (`spec_version`), the
  `derive-report` JSON report (`report_schema_version`) and the proof bundle
  (`bundle_layout_version` in `manifest.json`) each carry a version, which is
  1. An incompatible change to a format increases its version; readers refuse a
  version they do not know rather than guess. A spec or bundle without the
  field is version 1. Adding an optional spec field or an additive report field
  (for example `estimand.scale`, `treatment_levels`, `formal_unsupported_code`, the
  assist block) does not change a version; the versions are 1.
* **Deprecation before removal.** A public item is deprecated for at least one
  minor release before it is removed or changed incompatibly. During that
  release, using it emits a deprecation warning (a `DeprecationWarning` in
  Python, a message on standard error at the command line) that names the
  replacement.
* **Changelog.** A release that contains a breaking change or a deprecation lists
  each one in a "Breaking changes" subsection of its entry in `CHANGELOG.md`. An
  entry without that subsection contains none.

## How a change to the public interface is detected

`tests/test_public_interface_contract.py` compares the public surface with
`tests/fixtures/public_interface_snapshot.json` and fails with "public interface
changed — if intended, update the snapshot and record it in CHANGELOG". To
accept an intended change, regenerate the snapshot:

```sh
AUTOEIF_UPDATE_INTERFACE_SNAPSHOT=1 python -m pytest tests/test_public_interface_contract.py
```

commit the updated snapshot together with the change, and add the change to
`CHANGELOG.md`.
