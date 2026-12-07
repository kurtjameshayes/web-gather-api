"""Character-window overlap below zero skips raw characters between chunks.

POST /create-chunks int()-truncates chunk_size and overlap, then uses this splitter.
Overlap greater than or equal to chunk_size on text longer than the chunk does not
advance the window, so those inputs are not exercised here.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from flask import Flask

import core
from conftest import _wire_mongo_core
from core import core_bp, init_core


@pytest.fixture
def mock_clients():
    """Mock MongoDB, Firecrawl, and Anthropic for core."""
    mock_mongo = MagicMock()
    mock_firecrawl = MagicMock()
    mock_anthropic = MagicMock()
    init_core(mock_mongo, mock_firecrawl, mock_anthropic)
    return {"mongo": mock_mongo, "firecrawl": mock_firecrawl, "anthropic": mock_anthropic}


@pytest.fixture
def client(mock_clients):
    """Test client with the core blueprint."""
    app = Flask(__name__)
    app.register_blueprint(core_bp)
    return app.test_client()


def test_negative_overlap_skips_the_raw_gap() -> None:
    """A negative overlap jumps past the characters between windows."""
    chunks = core.chunk_text_by_character("abcdefghij", chunk_size=4, overlap=-2)
    assert chunks == ["abcd", "ghij"]
    assert "ef" not in "".join(chunks)

    one_step = core.chunk_text_by_character("abcdefghij", chunk_size=4, overlap=-1)
    assert one_step == ["abcd", "fghi"]
    assert "e" not in "".join(one_step)
    assert "j" not in "".join(one_step)

    first_only = core.chunk_text_by_character("abcdefghij", chunk_size=4, overlap=-6)
    assert first_only == ["abcd"]


def test_negative_overlap_advances_from_the_raw_end_after_strip() -> None:
    """Stripping a chunk does not move the next window back onto skipped text."""
    chunks = core.chunk_text_by_character("  abcdEFGH", chunk_size=4, overlap=-1)
    assert chunks == ["ab", "dEFG"]
    assert "c" not in "".join(chunks)
    assert "H" not in "".join(chunks)


def test_whitespace_only_negative_overlap_emits_nothing() -> None:
    """Blank windows are dropped and the negative step still reaches the end."""
    assert core.chunk_text_by_character("     ", chunk_size=2, overlap=-1) == []


def test_default_character_strategy_uses_the_same_negative_step() -> None:
    """chunk_text defaults to the character window, including an explicit strategy."""
    expected = ["abcd", "ghij"]
    assert core.chunk_text("abcdefghij", chunk_size=4, overlap=-2) == expected
    assert (
        core.chunk_text(
            "abcdefghij", chunk_size=4, overlap=-2, strategy="character"
        )
        == expected
    )


@pytest.mark.parametrize("overlap", [4, 100])
def test_exact_length_text_stops_when_the_first_window_ends(overlap: int) -> None:
    """A window that already consumes the text returns before overlap is applied."""
    assert core.chunk_text_by_character("abcd", chunk_size=4, overlap=overlap) == ["abcd"]


def test_create_chunks_truncates_negative_overlap_and_stores_the_gap(
    client, mock_clients
) -> None:
    """JSON 4.9 and -2.9 become 4 and -2, and the stored chunks omit the gap."""
    dbs = _wire_mongo_core(mock_clients["mongo"])
    coll = dbs["source_db"].__getitem__.return_value
    coll.find.return_value = [
        {"_id": "doc-1", "text": "abcdefghij", "category": "policy"},
    ]

    response = client.post(
        "/create-chunks",
        json={
            "database": "db",
            "source_collection": "docs",
            "destination_collection": "chunks",
            "source_column": "text",
            "chunk_column": "chunk_text",
            "chunk_size": 4.9,
            "overlap": -2.9,
        },
    )

    assert response.status_code == 200
    data = response.get_json()
    assert data["chunk_size"] == 4
    assert data["overlap"] == -2
    assert data["records_inserted"] == 2
    assert data["source_rows_processed"] == 1
    assert data["source_rows_skipped"] == 0

    inserted = [call.args[0] for call in coll.insert_one.call_args_list]
    assert [row["chunk_text"] for row in inserted] == ["abcd", "ghij"]
    assert [row["chunk_index"] for row in inserted] == [0, 1]
    assert all(row["source_id"] == "doc-1" for row in inserted)
    assert all(row["category"] == "policy" for row in inserted)
    assert all("text" not in row for row in inserted)
    stored = "".join(row["chunk_text"] for row in inserted)
    assert "e" not in stored
    assert "f" not in stored
