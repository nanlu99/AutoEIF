"""Case-ID literal ratchet plus adversarial controls for deterministic triage.

The explicit SHA-256 allowlist lives in scripts/audit_hardcoding.py. It includes
known control violations, not just legitimate documentation. Passing
this guard means no *new* case literals; it does not mean a clean semantic audit.
No corpus cases or production formulas are executed by these tests.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('audit_hardcoding', ROOT / 'scripts/audit_hardcoding.py')
assert SPEC is not None and SPEC.loader is not None
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


def test_no_unreviewed_case_id_literals_in_src():
    findings = AUDIT.scan(ROOT)
    assert not AUDIT.unreviewed_case_ids(findings)
    # A deleted exception must be removed, not silently left as a wildcard.
    used = Counter(AUDIT.literal_key(f['path'], f['usage'], f['value'])
                   for f in findings if f['kind'] == 'case-id')
    assert used == {key: review[1] for key, review in AUDIT.REVIEWED_CASE_LITERALS.items()}
    print('source audit counts:', dict(sorted(Counter(f['kind'] for f in findings).items())))
    print('reviewed case literals:', len(used))
    print('known violations:', [(f['path'], f['line'], f['value'])
                                for f in findings if f['classification'] == 'violation'])


@pytest.mark.parametrize('source', [
    'if request.case == "H09":\n    result = 1\n',
    'builders = {"A73_other": factory}\n',
    'route = "C" "28"\n',
    'if name in ("Z81a", "Q12"):\n    pass\n',
    'message = f"blocked H27: {reason}"\n',
    '"""New H99 documentation still requires review."""\n',
])
def test_new_case_literals_are_detected(source):
    assert AUDIT.unreviewed_case_ids(AUDIT.scan_source(source, 'src/new_family.py'))


def test_reviewed_literal_cannot_be_moved_to_dispatch():
    path = 'src/autoeif/formal/nmdp2_value_codegen.py'
    legitimate = ('class _Atoms:\n def F01(self):\n'
                  '  return self.atom(("F01",), f"(f01 {self.S0} {self.A0})")')
    assert not AUDIT.unreviewed_case_ids(AUDIT.scan_source(legitimate, path))
    assert AUDIT.unreviewed_case_ids(AUDIT.scan_source(legitimate + '\n' + legitimate, path))
    for replacement in ('return {"F01": shortcut}', 'return shortcut("F01")',
                        'return {("F01",): shortcut}', 'return shortcut(("F01",))'):
        mutant = 'class _Atoms:\n def F01(self):\n  ' + replacement
        assert AUDIT.unreviewed_case_ids(AUDIT.scan_source(mutant, path))
    assert AUDIT.unreviewed_case_ids(AUDIT.scan_source('if case == "F01":\n pass', path))
    assert AUDIT.unreviewed_case_ids(AUDIT.scan_source('key = "F02"', path))
    assert AUDIT.unreviewed_case_ids(AUDIT.scan_source('key = "F01"', 'src/other.py'))


@pytest.mark.parametrize('source', [
    'roles = {"Y": params["outcome"], "A": params["exposure"]}\n',
    'def evaluate(temperature, humidity):\n    return temperature + humidity\n',
    '# H91 is a comment, not a string literal.\nlabel = "alpha_H123_beta"\n',
])
def test_user_symbols_and_non_case_identifiers_do_not_trigger_guard(source):
    assert not AUDIT.unreviewed_case_ids(AUDIT.scan_source(source, 'src/other.py'))


def test_restriction_candidates_are_inventoried():
    findings = AUDIT.scan_source('if role == "Y" and len(shape) == 4:\n x = 0.75',
                                 'src/other.py')
    assert {'symbol-comparison', 'fixed-dimension', 'numeric-constant'} <= {
        f['kind'] for f in findings}
    assert all(f['classification'] == 'suspicious' for f in findings)
    for source in ('if shape != (2, 2):\n pass', 'if self.rank != 1:\n pass'):
        assert any(f['kind'] == 'fixed-dimension'
                   for f in AUDIT.scan_source(source, 'src/other.py'))


def test_empty_and_malformed_source_fail_closed(tmp_path):
    with pytest.raises(ValueError, match='missing source'):
        AUDIT.scan(tmp_path)
    (tmp_path / 'src').mkdir()
    with pytest.raises(ValueError, match='no Python source'):
        AUDIT.scan(tmp_path)
    with pytest.raises(SyntaxError):
        AUDIT.scan_source('if', 'src/broken.py')


def test_cli_is_reproducible_and_fails_on_injected_dispatch(tmp_path):
    (tmp_path / 'src').mkdir()
    path = tmp_path / 'src' / 'example.py'
    path.write_text('roles = {"Y": parameter}\n', encoding='utf-8')
    command = [sys.executable, str(ROOT / 'scripts/audit_hardcoding.py'),
               '--root', str(tmp_path), '--check-case-ids']
    first = subprocess.run(command, capture_output=True, text=True, check=False)
    second = subprocess.run(command, capture_output=True, text=True, check=False)
    assert first.returncode == second.returncode == 0
    assert first.stdout == second.stdout
    path.write_text('if tag == "B83":\n result = template\n', encoding='utf-8')
    mutant = subprocess.run(command, capture_output=True, text=True, check=False)
    assert mutant.returncode == 1
    assert json.loads(mutant.stdout)['findings'][0]['kind'] == 'case-id'
