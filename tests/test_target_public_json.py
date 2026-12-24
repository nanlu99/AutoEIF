"""Public JSON decoding must not erase ambiguous mathematical declarations."""
import pytest

from autoeif.cli import _load_spec
from autoeif.nl import TranslationError, parse_response
from autoeif.spec import SpecError

SPEC = ('{"estimand":{"kind":"expression","program":{"version":1,'
        '"definitions":{},"body":{"op":"const","value":1}}},'
        '"model":{"kind":"nonparametric","observation":["Y"]}}')


@pytest.mark.parametrize("bad", [
    SPEC.replace('"value":1', '"value":2,"value":1'),
    SPEC.replace('"version":1', '"version":2,"version":1'),
    SPEC.replace('"definitions":{}', '"definitions":{},"_comment":NaN'),
    SPEC.replace('"definitions":{}', '"definitions":{},"_comment":Infinity'),
], ids=["duplicate-value", "duplicate-version", "nan", "infinity"])
@pytest.mark.parametrize("entry", ["inline", "file", "translator"])
def test_public_entry_rejects_ambiguous_or_nonfinite_json(bad, entry, tmp_path):
    if entry == "translator":
        with pytest.raises(TranslationError):
            parse_response('{"status":"ok","spec":' + bad + '}')
    elif entry == "file":
        path = tmp_path / "input.json"
        path.write_text(bad)
        with pytest.raises(SpecError):
            _load_spec(str(path), None)
    else:
        with pytest.raises(SpecError):
            _load_spec(None, bad)


def test_public_json_valid_control():
    spec = _load_spec(None, SPEC)
    assert spec.estimand.kind == "expression"
    assert parse_response('{"status":"ok","spec":' + SPEC + '}').status == "ok"


@pytest.mark.parametrize("bad", ['[' * 2000 + '0' + ']' * 2000,
                                  ' ' * 1_048_577 + SPEC], ids=["depth", "length"])
def test_public_json_limits_have_structured_errors(bad):
    with pytest.raises(SpecError):
        _load_spec(None, bad)
