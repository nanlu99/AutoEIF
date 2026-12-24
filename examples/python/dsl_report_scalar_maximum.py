"""Derive the scalar maximum target max(mu1, mu0) through the public report API.

Run: PYTHONPATH=src python examples/python/dsl_report_scalar_maximum.py --output /tmp/scalar-maximum-report
The output is an incomplete derivation report, not a proof certificate.
"""
import argparse
from pathlib import Path
import sys

import sympy as sp
from autoeif import (DSLModelDeclaration, DSLReproduction, DSLVariable, E,
                     Estimand, Nuisance, RV, derive_report)


def build():
    r, y = RV("R", continuous=False), RV("Y", continuous=True)
    mu1 = Nuisance("mu1", E(y | sp.Eq(r.symbol(), 1)))
    mu0 = Nuisance("mu0", E(y | sp.Eq(r.symbol(), 0)))
    return Estimand(sp.Max(mu1(), mu0()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    declaration = DSLModelDeclaration(
        observation=(DSLVariable("R", False), DSLVariable("Y", True)),
        description="Unrestricted joint law of binary R and real-valued continuous Y.",
        assumptions=("Both treatment probabilities are positive.",
                     "Conditional outcome means exist and are finite."),
    )
    report = derive_report(
        build, model=declaration,
        reproduction=DSLReproduction(
            command=(sys.executable, str(Path(__file__).resolve()), "--output", str(args.output)),
            working_directory=str(Path.cwd()), source_file=Path(__file__),
        ),
    )
    report.write_bundle(args.output)
    print(report.to_dict()["outcome"])
