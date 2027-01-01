"""Regression tests for non-positive character chunk sizes.

POST /create-chunks coerces chunk_size with int() and then calls the character
splitter. A size of 0 or a negative size never advances the window, so the
request thread does not return. Sentence and paragraph splitters still finish.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent
HANG_TIMEOUT_SECONDS = 1.0


def _run_snippet(code: str, timeout: float = HANG_TIMEOUT_SECONDS) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _assert_hangs(code: str) -> None:
    with pytest.raises(subprocess.TimeoutExpired):
        _run_snippet(code)


_CORE_IMPORT = """
import sys
from unittest.mock import MagicMock
sys.modules["sentence_transformers"] = MagicMock()
from core import (
    chunk_text,
    chunk_text_by_character,
    chunk_text_by_paragraph,
    chunk_text_by_sentence,
)
"""


def test_character_chunk_size_one_still_splits() -> None:
    result = _run_snippet(
        _CORE_IMPORT
        + "print(chunk_text_by_character('abc', 1, 0))\n"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "['a', 'b', 'c']"


def test_character_chunk_empty_text_returns_without_hanging() -> None:
    result = _run_snippet(
        _CORE_IMPORT
        + "print(chunk_text_by_character('', 0, 0))\n"
        + "print(chunk_text_by_character(None, -1, 200))\n"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["[]", "[]"]


def test_character_chunk_size_zero_does_not_return() -> None:
    _assert_hangs(_CORE_IMPORT + "chunk_text_by_character('abcdef', 0, 0)\n")
    _assert_hangs(_CORE_IMPORT + "chunk_text_by_character('abcdef', 0, 200)\n")
    _assert_hangs(_CORE_IMPORT + "chunk_text('abcdef', chunk_size=0, overlap=0)\n")


def test_character_chunk_negative_size_does_not_return() -> None:
    _assert_hangs(_CORE_IMPORT + "chunk_text_by_character('abcdef', -1, 0)\n")
    _assert_hangs(_CORE_IMPORT + "chunk_text_by_character('   ', 0, 0)\n")


def test_sentence_and_paragraph_size_zero_still_return() -> None:
    result = _run_snippet(
        _CORE_IMPORT
        + "print(chunk_text_by_sentence('Aaa. Bbb.', 0, 0))\n"
        + "print(chunk_text_by_paragraph('Aaa\\n\\nBbb', 0, 0))\n"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["['Aaa.', 'Bbb.']", "['Aaa', 'Bbb']"]


def test_create_chunks_size_zero_reads_source_then_does_not_return() -> None:
    _assert_hangs(
        """
import sys
from unittest.mock import MagicMock
sys.modules["sentence_transformers"] = MagicMock()
from flask import Flask
from core import core_bp, init_core
from conftest import _wire_mongo_core

mock_mongo = MagicMock()
init_core(mock_mongo, MagicMock(), MagicMock())
dbs = _wire_mongo_core(mock_mongo)
source_coll = dbs["source_db"].__getitem__.return_value
source_coll.find.return_value = [{"_id": "1", "text": "abcdef"}]
app = Flask(__name__)
app.register_blueprint(core_bp)
client = app.test_client()
response = client.post(
    "/create-chunks",
    json={
        "database": "db",
        "source_collection": "docs",
        "destination_collection": "chunks",
        "source_column": "text",
        "chunk_column": "chunk_text",
        "chunk_size": 0,
        "overlap": 0,
    },
)
print(response.status_code)
"""
    )


def test_create_chunks_string_zero_size_is_accepted_then_hangs() -> None:
    _assert_hangs(
        """
import sys
from unittest.mock import MagicMock
sys.modules["sentence_transformers"] = MagicMock()
from flask import Flask
from core import core_bp, init_core
from conftest import _wire_mongo_core

mock_mongo = MagicMock()
init_core(mock_mongo, MagicMock(), MagicMock())
dbs = _wire_mongo_core(mock_mongo)
source_coll = dbs["source_db"].__getitem__.return_value
source_coll.find.return_value = [{"_id": "1", "text": "abcdef"}]
app = Flask(__name__)
app.register_blueprint(core_bp)
client = app.test_client()
response = client.post(
    "/create-chunks",
    json={
        "database": "db",
        "source_collection": "docs",
        "destination_collection": "chunks",
        "source_column": "text",
        "chunk_column": "chunk_text",
        "chunk_size": "0",
        "overlap": 0,
    },
)
print(response.status_code)
"""
    )
