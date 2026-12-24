"""The direct-answer baseline rebuilds from the SHIPPED data and gives the counts stated in experiments/direct_answers/README.md.

Fast and offline: no model call, no Lean, no network.  Reads experiments/direct_answers/data (the per-answer table, the stored grading records, the
E04 amendment) and the anecdote files; the archives of answers and transcripts are opened only when the `zstd` command exists.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DA = ROOT / "experiments" / "direct_answers"
DATA = DA / "data"
pytestmark = pytest.mark.skipif(not (ROOT / "experiments").is_dir(),
                                reason="experiments/ is not part of the source distribution")

EXPECTED = {"Claude Haiku 5.5": 154, "Claude Sonnet 5.5": 165, "GPT-6 Luna": 128, "DeepSeek Flash": 129, "Qwen3.8-27B": 146,
         "Llama 3.1 70B": 35, "Llama 3.1 8B": 1}
WITHOUT_AMENDMENT = {"Claude Haiku 5.5": 151, "Claude Sonnet 5.5": 160, "GPT-6 Luna": 127, "DeepSeek Flash": 129, "Qwen3.8-27B": 144,
                     "Llama 3.1 70B": 35, "Llama 3.1 8B": 1}
ANECDOTES = ["sonnet__B07_reference_population_mean_discrete__r2", "sonnet__F02_finite_h2_mdp__r5", "llama8b__A02_mean__r4"]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def rebuild():
    return _load("direct_answers_rebuild_tables", DA / "rebuild_tables.py")


def _rows(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_counts_per_model_rebuild_from_the_shipped_data(rebuild, capsys):
    result = rebuild.build()
    assert result["problems"] == []
    by = {r["model"]: r for r in result["rows"]}
    assert list(by) == list(EXPECTED)
    for model, expected in EXPECTED.items():
        r = by[model]
        assert r["attempts"] == 175 and r["reported"] == expected
        assert r["correct_table"] == expected, model
        assert r["correct_records_with_E04_amendment"] == expected, model
        assert r["correct_records_without_E04_amendment"] == WITHOUT_AMENDMENT[model], model
        assert r["correct_table"] + r["wrong"] + r["nothing"] == 175, model
    assert [by[m]["correct_table"] for m in EXPECTED] == [154, 165, 128, 129, 146, 35, 1]
    assert by["Claude Sonnet 5.5"]["wrong"] == 2
    assert rebuild.main(["--check"]) == 0
    ok = [line for line in capsys.readouterr().out.splitlines() if line.startswith("ok: ")]
    assert len(ok) == 1 and ok[0].endswith("154 / 165 / 128 / 129 / 146 / 35 / 1 of 175")


def test_the_table_has_35_problems_times_5_replies_per_model(rebuild):
    rows = _rows(DATA / "A_attempts.csv")
    assert len(rows) == 1400
    per_model = Counter(r["model"] for r in rows)
    assert set(per_model.values()) == {200} and len(per_model) == 7
    on35 = [r for r in rows if not r["case"].startswith(rebuild.EXCLUDED_PREFIXES)]
    assert len(on35) == 7 * 175
    assert len({r["case"] for r in on35}) == 35
    assert Counter((r["model"], r["case"]) for r in on35).most_common(1)[0][1] == 5


def test_the_e04_amendment_is_the_eleven_answers_and_explains_every_difference(rebuild):
    amend = _rows(DATA / "e04_relabelled_answers.csv")
    assert len(amend) == 11
    assert Counter(r["arm"] for r in amend) == {"claude-sonnet-cli": 5, "haiku": 3, "luna-codex-cli": 1, "unified-qwen27b-A": 2}
    assert {(r["arm_A_outcome_before"], r["arm_A_outcome_after"]) for r in amend} == {("nothing", "correct")}
    result = rebuild.build()
    assert result["n_amended"] == 11 and result["problems"] == []
    attempts, records = rebuild.read_attempts(), rebuild.read_records()
    differ = {k for k, r in attempts.items() if r["outcome"] != rebuild.outcome_and_detail(records[k])[0]}
    assert differ == set(result["amended"]) and len(differ) == 11


def test_the_shipped_counts_file_is_the_rebuilt_one(rebuild):
    assert (DATA / "counts_per_model.csv").read_text(encoding="utf-8") == rebuild.counts_csv(rebuild.build()["rows"])


def test_answer_index_and_transcription_statuses():
    idx = _rows(DATA / "answers_index.csv")
    assert len(idx) == 1400 and len({(r["model_tag"], r["case"], r["rep"]) for r in idx}) == 1400
    assert Counter(r["transcription"] for r in idx) == {"transcript": 1086, "unparseable_output": 207, "no_expression": 60, "not_sent": 47}
    assert sum(1 for r in idx if r["transcription"] == "transcript") == len({r["transcript_file"] for r in idx if r["transcription"] == "transcript"})


@pytest.mark.parametrize("name", ANECDOTES)
def test_anecdote_files_exist_and_agree_with_the_records(name):
    answer = DA / "anecdotes" / f"{name}.answer.txt"
    record = DA / "anecdotes" / f"{name}.record.json"
    assert answer.is_file() and record.is_file()
    rec = json.loads(record.read_text(encoding="utf-8"))["record"]
    assert hashlib.sha256(answer.read_bytes()).hexdigest() == rec["raw_response_sha256"]
    assert rec["verdict"] == "WRONG_MATHEMATICS"
    if not name.startswith("llama8b"):
        transcript = DA / "anecdotes" / f"{name}.transcript.yaml"
        assert transcript.is_file() and "claude-opus-5-5/transcription-tx1" in transcript.read_text(encoding="utf-8")
    tag, case, rep = name.split("__")
    rows = [r for r in _rows(DATA / "A_attempts.csv") if r["case"] == case and r["rep"] == rep[1:]]
    model = {"sonnet": "Claude Sonnet 5.5", "llama8b": "Llama 3.1 8B"}[tag]
    assert [r["outcome"] for r in rows if r["model"] == model] == ["wrong"]


def test_the_two_anecdotes_contain_the_quoted_statements():
    sonnet = (DA / "anecdotes" / "sonnet__B07_reference_population_mean_discrete__r2.answer.txt").read_text(encoding="utf-8")
    assert "g_0(X)}{\\pi(X)}" in sonnet and "p(x) = P(X=x) does not appear in the EIF" in sonnet
    llama = (DA / "anecdotes" / "llama8b__A02_mean__r4.answer.txt").read_text(encoding="utf-8")
    assert "E_P[Y^2] < \\infty" in llama and "does not exist in the regular sense" in llama


def test_shipped_grader_grades_the_anecdotes_like_the_stored_records():
    pytest.importorskip("yaml")
    pytest.importorskip("sympy")
    proc = subprocess.run([sys.executable, "-B", str(DA / "regrade.py"), "--anecdotes"], capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "DIFF" not in proc.stdout and proc.stdout.count("wrong") >= 3


@pytest.mark.skipif(shutil.which("zstd") is None, reason="the zstd command is not installed")
def test_archives_hold_the_answers_and_the_transcripts():
    def members(name):
        raw = subprocess.run(["zstd", "-dc", "--long=27", str(DATA / name)], check=True, capture_output=True).stdout
        with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
            return {m.name: tf.extractfile(m).read() for m in tf.getmembers() if m.isfile()}
    answers = members("answers.tar.zst")
    idx = _rows(DATA / "answers_index.csv")
    assert len(answers) == 1400
    for r in idx:
        assert hashlib.sha256(answers[f"{r['model_tag']}/{r['case']}__r{r['rep']}.txt"]).hexdigest() == r["raw_response_sha256"]
    transcripts = members("transcripts.tar.zst")
    assert sum(n.startswith("yaml/") for n in transcripts) == 1086 and sum(n.startswith("no_expression/") for n in transcripts) == 60
    for n, data in transcripts.items():
        if n.startswith("yaml/"):
            text = data.decode("utf-8")
            assert "transcriber: MODEL_ADVISORY" in text and "transcriber_id: claude-opus-5-5/transcription-tx1" in text


def test_readme_names_the_transcriber_and_the_caveats():
    text = (DA / "README.md").read_text(encoding="utf-8")
    assert "Claude Opus 5.5" in text and "no model call" in text
    assert "The E04 amendment" in text and "Grader environment" in text and "154 / 165 / 128 / 129 / 146 / 35 / 1" in text
    assert "python experiments/direct_answers/rebuild_tables.py --check" in text
    experiments = (ROOT / "experiments" / "README.md").read_text(encoding="utf-8")
    assert "experiments/direct_answers/rebuild_tables.py --check" in experiments and "direct_answers/README.md" in experiments


def test_shipped_text_has_no_cluster_or_personal_markers():
    forbidden = re.compile("|".join(["/n/", "/scratch/", "netscratch", "holy" + "labs", "jun" + "weil", "@" + "gmail", r"harvard\.edu",
                                     r"https://accounts\.", r"/home/", r"\.claude/"]), re.I)
    environment = re.compile("|".join(["HOME" + "=", "USER" + "=", "PATH" + "="]))  # case-sensitive: `path=` is ordinary code
    suffixes = {".py", ".md", ".txt", ".csv", ".json", ".jsonl", ".yaml"}
    checked = 0
    for path in sorted(DA.rglob("*")):
        if path.is_file() and path.suffix in suffixes and "__pycache__" not in path.parts:
            text = path.read_text(encoding="utf-8")
            assert not forbidden.search(text) and not environment.search(text), path
            checked += 1
    assert checked > 25
