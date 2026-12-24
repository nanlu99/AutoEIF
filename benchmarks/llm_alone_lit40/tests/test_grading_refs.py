"""Reference audit tests for the lit40 reference solutions (stdlib unittest; slow: run on a compute node).

* all 40 references load; split 36 EIF_POSITIVE / 4 OBSTRUCTION;
* every control named in ``cases.v1.yaml`` exists in the reference module;
* every finite-law reference agrees with its independent numeric oracle;
* every in-model expression control is numerically refuted by the oracle
  (a control that silently equals the EIF would be a broken control);
* nothing in grading/ imports autoeif.
"""
import os
import re
import sys
import unittest

_STUDY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # study dir
if _STUDY not in sys.path:
    sys.path.insert(0, _STUDY)

import sympy as sp  # noqa: E402
import yaml  # noqa: E402
from grading.oracle import numeric_check  # noqa: E402
from grading.refs import CASE_IDS, OBSTRUCTION_IDS, load_case  # noqa: E402
from grading.symbolic import is_zero  # noqa: E402


class RefTests(unittest.TestCase):
    def test_all_load_and_split(self):
        self.assertEqual(len(CASE_IDS), 40)
        cats = [load_case(c).category for c in CASE_IDS]
        self.assertEqual(cats.count("EIF_POSITIVE"), 36)
        self.assertEqual(cats.count("OBSTRUCTION"), 4)
        for c in CASE_IDS:
            case = load_case(c)
            if case.category == "EIF_POSITIVE":
                self.assertIsNotNone(case.reference, c)
                self.assertEqual(case.symbolic_status, "AVAILABLE", c)
                self.assertTrue(case.centered, c)
            else:
                self.assertIn(c, OBSTRUCTION_IDS)
                self.assertIsNotNone(case.rubric, c)

    def test_named_controls_match_case_record(self):
        path = os.path.join(_STUDY, "cases.v1.yaml")
        if not os.path.exists(path):
            self.skipTest("cases.v1.yaml absent")
        recs = {c["original_id"]: c for c in yaml.safe_load(open(path))["cases"]}
        for cid in CASE_IDS:
            names = {c.name for c in load_case(cid).controls}
            for n in recs[cid].get("wrong_answer_controls") or []:
                self.assertIn(n, names, f"{cid}: control {n} named in the case record is not implemented")

    def test_oracle_audit(self):
        for cid in CASE_IDS:
            case = load_case(cid)
            if case.oracle is None or case.reference is None:
                continue
            with self.subTest(case=cid):
                res = numeric_check(case.reference, case)
                self.assertEqual(res["type"], "NUMERIC_AGREEMENT", f"{cid}: {res}")

    def test_in_model_controls_refuted(self):
        for cid in CASE_IDS:
            case = load_case(cid)
            if case.oracle is None or not case.oracle.in_model:
                continue
            for c in case.controls:
                if c.expr is None:
                    continue
                with self.subTest(case=cid, control=c.name):
                    res = numeric_check(c.expr, case)
                    if c.name == "strict_inequality":  # no atom at y0 on the oracle support (documented)
                        continue
                    self.assertEqual(res["type"], "NUMERIC_REFUTATION_IN_MODEL", f"{cid}/{c.name}: {res}")

    def test_d02_known_propensity_decomposition(self):
        import grading.refs.D02_ipsi_longitudinal as D
        for a1 in (0, 1):
            for a2 in (0, 1):
                d = (D.REF - (D.KNOWN_Q + D.PI_T1 + D.PI_T2)).xreplace({D.A1: a1, D.A2: a2})
                self.assertTrue(is_zero(sp.together(d))[0], (a1, a2))

    def test_no_autoeif_import(self):
        gdir = os.path.join(_STUDY, "grading")
        for root, _, files in os.walk(gdir):
            for f in files:
                if f.endswith(".py"):
                    src = open(os.path.join(root, f)).read()
                    self.assertIsNone(re.search(r"^\s*(import|from)\s+autoeif", src, re.M), f)


if __name__ == "__main__":
    unittest.main()
