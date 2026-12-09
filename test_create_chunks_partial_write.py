"""POST /create-chunks coercion and partial destination writes.

Empty strings are already skipped. These cases lock the other source values
and the insert loop: a failed write drops the rest of that row, keeps earlier
chunks, and still chunks the next row. The HTTP response stays 200.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from flask import Flask

from core import core_bp, init_core


@pytest.fixture
def mock_clients():
    mock_mongo = MagicMock()
    init_core(mock_mongo, MagicMock(), MagicMock())
    return {"mongo": mock_mongo}


@pytest.fixture
def client(mock_clients):
    app = Flask(__name__)
    app.register_blueprint(core_bp)
    return app.test_client()


def _collections(mock_clients):
    source_coll = MagicMock()
    dest_coll = MagicMock()
    db = MagicMock()

    def _get_collection(name: str):
        if name == "docs":
            return source_coll
        if name == "chunks":
            return dest_coll
        return MagicMock()

    db.__getitem__.side_effect = _get_collection
    mock_clients["mongo"].__getitem__.return_value = db
    return source_coll, dest_coll


def _post(client, **extra):
    body = {
        "database": "privacy-db",
        "source_collection": "docs",
        "destination_collection": "chunks",
        "source_column": "text",
        "chunk_column": "chunk_text",
        "chunk_size": 4,
        "overlap": 0,
    }
    body.update(extra)
    return client.post("/create-chunks", json=body)


def test_create_chunks_stringifies_falsy_values_and_skips_blank_text(client, mock_clients) -> None:
    source_coll, dest_coll = _collections(mock_clients)
    source_coll.find.return_value = [
        {"_id": "blank", "text": "   "},
        {"_id": "missing", "other": "no text field"},
        {"text": 0, "category": "num"},
        {"_id": 15, "text": False, "category": "policy"},
        {"_id": "t", "text": True},
    ]

    response = _post(client, chunk_size=50)

    assert response.status_code == 200
    body = response.get_json()
    assert body["source_rows_skipped"] == 2
    assert body["source_rows_processed"] == 3
    assert body["records_inserted"] == 3
    assert "error" not in body
    source_coll.find.assert_called_once_with({})

    inserted = [call.args[0] for call in dest_coll.insert_one.call_args_list]
    assert inserted[0]["chunk_text"] == "0"
    assert inserted[0]["chunk_index"] == 0
    assert inserted[0]["category"] == "num"
    assert "source_id" not in inserted[0]
    assert "text" not in inserted[0]
    assert "_id" not in inserted[0]

    assert inserted[1]["chunk_text"] == "False"
    assert inserted[1]["source_id"] == "15"
    assert inserted[1]["category"] == "policy"
    assert inserted[1]["chunk_index"] == 0

    assert inserted[2]["chunk_text"] == "True"
    assert inserted[2]["source_id"] == "t"


def test_create_chunks_insert_failure_keeps_earlier_chunks_and_continues(client, mock_clients) -> None:
    source_coll, dest_coll = _collections(mock_clients)
    source_coll.find.return_value = [
        {"_id": "doc-a", "text": "abcdefghij", "category": "statute"},
        {"_id": "doc-b", "text": "ZZZZ", "category": "policy"},
    ]
    dest_coll.insert_one.side_effect = [None, RuntimeError("disk full"), None]

    response = _post(client)

    assert response.status_code == 200
    body = response.get_json()
    assert body["records_inserted"] == 2
    assert body["source_rows_processed"] == 2
    assert body["source_rows_skipped"] == 0
    assert "error" not in body
    assert "disk full" not in response.get_data(as_text=True)

    attempted = [call.args[0] for call in dest_coll.insert_one.call_args_list]
    assert [row["chunk_text"] for row in attempted] == ["abcd", "efgh", "ZZZZ"]
    assert all(row["chunk_text"] != "ij" for row in attempted)
    assert attempted[0]["source_id"] == "doc-a"
    assert attempted[0]["chunk_index"] == 0
    assert attempted[0]["category"] == "statute"
    assert "text" not in attempted[0]
    assert attempted[1]["source_id"] == "doc-a"
    assert attempted[1]["chunk_index"] == 1
    assert attempted[2]["source_id"] == "doc-b"
    assert attempted[2]["chunk_index"] == 0
    assert attempted[2]["category"] == "policy"
