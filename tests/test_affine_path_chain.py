"""The affine-path chain library (`lean/proofs/AffinePathChain.lean`).

Without a Lean toolchain this pins the structure of the library: it embeds the frozen
`AutoEIF.PsiDeriv` prelude verbatim, its block (between the two marker lines) is
namespace-agnostic and free of restricted constructs and of case ids, and the signature
list names exactly the declarations of the block. Under ``REQUIRE_LEAN=1`` on a machine
with the pinned Lean environment it compiles the file standalone (no `sorry`, only the
three standard axioms for every declaration, signature list regenerated and compared),
compiles it together with the three-pattern example file, and pastes the block inside a
namespace after the prelude the way a `lean-assist` statement carries it.
"""
import os
import re
import subprocess
import time
from pathlib import Path

import pytest

from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.prelude_pin import psideriv_block
from autoeif.formal.runner import STANDARD_AXIOMS, _scan_source, axiom_report

REPO = Path(__file__).resolve().parents[1]
PROOFS = REPO / "lean" / "proofs"
LIB = PROOFS / "AffinePathChain.lean"
EXAMPLES = PROOFS / "AffinePathChainExamples.lean"
SIGNATURES = PROOFS / "AffinePathChain.signatures.txt"

BEGIN = "-- BEGIN AFFINE PATH CHAIN LIBRARY"
END = "-- END AFFINE PATH CHAIN LIBRARY"

#: The import and `open` header of the frozen prelude text that `lean-assist` statements carry.
PRELUDE_HEADER = (
    "import StatLean.AsymptoticStatistics.Core.EIF\n"
    "import Mathlib\n"
    "\n"
    "open MeasureTheory\n"
    "open AsymptoticStatistics.Core\n"
    "open AsymptoticStatistics.Core.Hilbert\n"
    "open scoped ENNReal\n"
    "open scoped InnerProductSpace\n"
)

_DECL = re.compile(r"^(theorem|noncomputable def|def) ([\w']+)", re.M)


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _block(src: str) -> str:
    """The pasteable library text, from the BEGIN marker line to the END marker line."""
    start = src.index(BEGIN)
    end = src.index(END)
    return src[start:end] + END + "\n"


def _declarations(block: str):
    return [(("def" if kind.endswith("def") else "theorem"), name)
            for kind, name in _DECL.findall(block)]


def _code(src: str) -> str:
    """Source without comments (nested block comments and line comments)."""
    out, depth, i = [], 0, 0
    while i < len(src):
        if src.startswith("/-", i):
            depth += 1
            i += 2
        elif depth and src.startswith("-/", i):
            depth -= 1
            i += 2
        elif depth:
            i += 1
        elif src.startswith("--", i):
            while i < len(src) and src[i] != "\n":
                i += 1
        else:
            out.append(src[i])
            i += 1
    return "".join(out)


# ---------------------------------------------------------------------------
# Structure (no Lean needed)
# ---------------------------------------------------------------------------

def test_file_embeds_the_frozen_prelude_verbatim_then_the_block():
    src = _text(LIB)
    prelude = PRELUDE_HEADER + "\n" + psideriv_block(_text(PROOFS / "PsiDeriv.lean"), False)
    assert prelude in src, "the embedded prelude is not the frozen AutoEIF.PsiDeriv text"
    assert src.index(prelude) < src.index(BEGIN) < src.index(END)
    assert src.count(BEGIN) == 1 and src.count(END) == 1
    assert src.rstrip().endswith("-- ============================================================================")
    # nothing between the prelude and the library block but blank lines
    between = src[src.index(prelude) + len(prelude):src.index(BEGIN)]
    assert set(between) <= {"\n", "-", "=", " "}, between


def test_block_is_a_namespace_agnostic_pasteable_unit():
    block = _block(_text(LIB))
    code = _code(block)
    assert "namespace AffChain" in code and "end AffChain" in code
    for forbidden in (r"\bvariable\b", r"\bset_option\b", r"\battribute\b", r"\bsorry\b",
                      r"\badmit\b", r"\baxiom\b", r"#check", r"#eval", r"#print",
                      r"\bimport\b", r"^namespace AutoEIF", r"\bmacro\b", r"\bnotation\b",
                      r"\binclude\b", r"\bomit\b", r"@\["):
        assert not re.search(forbidden, code, re.M), forbidden
    # the only dependency on the prelude is by fully qualified name
    assert not re.search(r"(?<![.\w])affinePath\b", code)
    assert not re.search(r"(?<![.\w])affine_density_pos\b", code)
    assert "AutoEIF.PsiDeriv.affinePath" in code
    # the restricted certificate language the runner enforces accepts it
    assert _scan_source(PRELUDE_HEADER + "\n" + block) is None


def test_block_names_no_case_and_has_docstrings():
    block = _block(_text(LIB))
    assert not re.search(r"\b(?:[hms]0\d|[A-F]\d{2})\b", _code(block))
    for kind, name in _declarations(block):
        decl = re.search(rf"^(?:theorem|noncomputable def|def) {re.escape(name)}(?![\w'])", block, re.M)
        before = block[:decl.start()].rstrip()
        assert before.endswith("-/"), f"{name} has no docstring"


def test_signature_list_names_exactly_the_declarations_of_the_block():
    block = _block(_text(LIB))
    lines = _text(SIGNATURES).strip().split("\n")
    expected = [f"{kind} AffChain.{name}" for kind, name in _declarations(block)]
    got = [" ".join(line.split()[:2]) for line in lines]
    assert got == expected
    assert all(" : " in line and "sorry" not in line for line in lines)
    assert len(lines) >= 40


def test_examples_have_no_import_and_no_sorry_and_pass_the_certificate_scan():
    ex = _text(EXAMPLES)
    code = _code(ex)
    assert not re.search(r"^import\b", code, re.M)
    for forbidden in (r"\bsorry\b", r"\baxiom\b", r"\bset_option\b", r"\badmit\b"):
        assert not re.search(forbidden, code), forbidden
    for name in ("example_cellMean_sq", "example_sum_cellMeans",
                 "example_integral_mul_ratio", "example_chain_product", "example_condCov"):
        assert re.search(rf"^theorem {name}\b", code, re.M), name
    assert _scan_source(_text(LIB) + "\n" + ex) is None


# ---------------------------------------------------------------------------
# Kernel checks
# ---------------------------------------------------------------------------

_REQUIRE_LEAN = pytest.mark.skipif(
    os.environ.get("REQUIRE_LEAN") != "1",
    reason="opt-in: set REQUIRE_LEAN=1 on a host with the pinned Lean "
           "environment (kernel checks of the chain library)",
)


def _compile(tmp_path, name, text, timeout=3000):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    env = dict(os.environ, LEAN_PATH=DEFAULT_CONFIG.lean_path())
    start = time.time()
    done = subprocess.run([str(DEFAULT_CONFIG.lean_exe), str(path)], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=timeout)
    out = done.stdout + done.stderr
    assert done.returncode == 0 and "error" not in out, out[-4000:]
    assert "sorry" not in out and "sorryAx" not in out
    return out, time.time() - start


def _signature_lines(out):
    """`theorem NAME ... : type` lines from the `#check` output (universe suffix dropped)."""
    entries, cur = [], None
    for line in out.split("\n"):
        if line.startswith("AffChain."):
            if cur:
                entries.append(cur)
            cur = line
        elif line.startswith(" ") and cur is not None:
            cur += " " + line.strip()
        elif cur is not None:
            entries.append(cur)
            cur = None
    if cur:
        entries.append(cur)
    kinds = {name: kind for kind, name in _declarations(_block(_text(LIB)))}
    result = []
    for entry in entries:
        entry = re.sub(r"^(AffChain\.[\w']+)\.\{[^}]*\}", r"\1", entry)
        entry = re.sub(r"\s+", " ", entry)
        result.append(f"{kinds[entry.split()[0].split('.', 1)[1]]} {entry}")
    return result


def _standard_axioms(out, names):
    report = axiom_report(out)
    for name in names:
        entries = report.get(name)
        assert entries and len(entries) == 1, f"no single axiom audit for {name}"
        assert set(entries[0]) <= STANDARD_AXIOMS, (name, entries[0])


@_REQUIRE_LEAN
@pytest.mark.slow
def test_library_compiles_standalone_with_standard_axioms_and_the_signature_list(tmp_path):
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned environment"
    block = _block(_text(LIB))
    decls = _declarations(block)
    probe = "\n".join(f"#print axioms AffChain.{n}" for _, n in decls) + "\n" + \
        "\n".join(f"#check AffChain.{n}" for _, n in decls) + "\n"
    out, seconds = _compile(tmp_path, "AffinePathChain.lean", _text(LIB) + "\n" + probe)
    _standard_axioms(out, [f"AffChain.{n}" for _, n in decls])
    assert _signature_lines(out) == _text(SIGNATURES).strip().split("\n")
    assert seconds < 1800, f"standalone compile took {seconds:.0f}s"


@_REQUIRE_LEAN
@pytest.mark.slow
def test_three_pattern_examples_compile_with_the_library(tmp_path):
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned environment"
    names = re.findall(r"^theorem (\w+)", _code(_text(EXAMPLES)), re.M)
    probe = "\n".join(f"#print axioms AffChain.Examples.{n}" for n in names) + "\n"
    out, _ = _compile(tmp_path, "AffinePathChainExamples.lean",
                      _text(LIB) + "\n" + _text(EXAMPLES) + "\n" + probe)
    assert len(names) >= 5
    _standard_axioms(out, [f"AffChain.Examples.{n}" for n in names])


@_REQUIRE_LEAN
@pytest.mark.slow
def test_block_pastes_inside_a_statement_namespace_after_the_prelude(tmp_path):
    """The library is pasted where a `lean-assist` statement keeps prover lemmas: inside a
    namespace, after the frozen prelude, and is then used by its short qualified name."""
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned environment"
    prelude = PRELUDE_HEADER + "\n" + psideriv_block(_text(PROOFS / "PsiDeriv.lean"), False)
    use = (
        "\ntheorem pasted_use {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} "
        "{s : Ω → ℝ} {M : ℝ}\n"
        "    (hM : 0 < M) (hb : ∀ ω, |s ω| ≤ M) (hs : Measurable s) {f : Ω → ℝ}\n"
        "    (hf : Integrable f P) :\n"
        "    HasDerivAt (fun t => ∫ ω, f ω ∂(AutoEIF.PsiDeriv.affinePath P s t))\n"
        "      (∫ ω, f ω * s ω ∂P) 0 :=\n"
        "  AffChain.hasDerivAt_integral_affinePath hM hb hs hf\n"
        "\n#print axioms pasted_use\n"
    )
    text = prelude + "\nnamespace AutoEIF.Pasted\n\n" + _block(_text(LIB)) + use + \
        "\nend AutoEIF.Pasted\n"
    out, _ = _compile(tmp_path, "Pasted.lean", text)
    _standard_axioms(out, ["AutoEIF.Pasted.pasted_use"])
