"""python -m experiments.spec_validation.test_parse_reply   (pure Python)"""
import json
from .parse_reply import parse_reply as P

ok = {"decision": "accept", "reason": "r", "normalized": {"a": "1/2"}}
J = json.dumps(ok)
cases = [
    (J, "ok"), ("Here you go:\n```json\n" + J + "\n```\nDone.", "ok"), ("{}", "parse_fail"), ("", "parse_fail"),
    (J + "\n" + J, "ok"), (J + json.dumps({**ok, "reason": "other"}), "parse_fail"),
    ('{"decision": "ACCEPT ", "normalized": {}}', "ok"), ('{"decision": "maybe"}', "parse_fail"),
    ('{"decision": "accept"}', "parse_fail"), ('{"decision": "reject", "reason": "x"}', "ok"),
    ('{"decision": "accept", "normalized": {"a": 1,}}', "parse_fail"), ('{"decision": "accept", "decision": "reject"}', "parse_fail"),
    ('{"decision": "accept", "normalized": {"a": NaN}}', "parse_fail"),
    ('{"decision": "reject", "reason": "has } brace and \\" quote {"}', "ok"),
    ('thinking {x} more {"decision":"reject","reason":"r"}', "ok"),
]
bad = [(t[:40], want, P(t)["status"]) for t, want in cases if P(t)["status"] != want]
assert P(J)["normalized"] == {"a": "1/2"} and P('{"decision":"reject","normalized":{"a":1}}')["normalized"] is None
print("FAIL" if bad else "PASS", bad)
raise SystemExit(1 if bad else 0)
