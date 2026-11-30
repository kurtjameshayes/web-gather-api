"""Create-vector-index definition assembly.

The stored embedding-model document is turned into an Atlas vectorSearch
definition. A wrong field list or a non-cosine similarity breaks every
later vector query, and the endpoint does not normalize names or reject
every malformed fields value.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

from flask import Flask

import security
from util import init_util, util_bp


def _client(record, command):
    security._app_api_key = None
    target = MagicMock()
    target.command.side_effect = command
    mongo = MagicMock()
    mongo.__getitem__.return_value = target
    init_util(mongo)
    app = Flask(__name__)
    app.register_blueprint(util_bp)
    client = app.test_client()
    return client, mongo, target


def test_request_filter_fields_override_record_and_force_cosine() -> None:
    """Request filters replace the stored list, and only type 'vector' becomes cosine."""
    record = {
        "fields": [
            {
                "type": "vector",
                "path": "embedding",
                "numDimensions": 384,
                "similarity": "euclidean",
                "extra": True,
            },
            {
                "type": "vector",
                "path": "embedding_2",
                "numDimensions": 3.5,
                "similarity": "COSINE",
            },
            {"type": " vector ", "path": "padded", "similarity": "euclidean"},
            {"type": "filter", "path": "kept-in-fields"},
            "raw-field",
        ],
        "filter_fields": ["from-record"],
    }
    calls = []

    def command(doc):
        calls.append(doc)
        if "dropSearchIndex" in doc:
            raise RuntimeError("missing index")
        return {"ok": 1}

    client, mongo, _target = _client(record, command)
    payload = {
        "database_name": "  statutes  ",
        "collection_name": " chunks ",
        "index_name": "  idx  ",
        "filter_fields": [
            " document_id ",
            "",
            "   ",
            "0",
            {"path": " jurisdiction ", "type": "string", "extra": 9},
            {"path": ""},
            {"path": "  "},
            {"path": 0},
            {"path": 12},
            {"path": False},
            {"no": "path"},
            None,
            7,
        ],
    }
    with patch("util.get_embedding_model_record", return_value=record) as lookup:
        response = client.post("/create-vector-index", json=payload)

    assert response.status_code == 200
    lookup.assert_called_once_with("  statutes  ")
    mongo.__getitem__.assert_called_with("  statutes  ")
    body = response.get_json()
    expected_fields = [
        {
            "type": "vector",
            "path": "embedding",
            "numDimensions": 384,
            "similarity": "cosine",
            "extra": True,
        },
        {
            "type": "vector",
            "path": "embedding_2",
            "numDimensions": 3.5,
            "similarity": "cosine",
        },
        {"type": " vector ", "path": "padded", "similarity": "euclidean"},
        {"type": "filter", "path": "kept-in-fields"},
        "raw-field",
        {"type": "filter", "path": "document_id"},
        {"type": "filter", "path": "0"},
        {"type": "filter", "path": "jurisdiction"},
        {"type": "filter", "path": "12"},
    ]
    assert body["database_name"] == "  statutes  "
    assert body["collection_name"] == " chunks "
    assert body["index_name"] == "  idx  "
    assert body["filter_fields_added"] == 4
    assert body["definition"] == {"fields": expected_fields}
    assert calls[0] == {"dropSearchIndex": " chunks ", "name": "  idx  "}
    assert calls[1] == {
        "createSearchIndexes": " chunks ",
        "indexes": [
            {
                "name": "  idx  ",
                "type": "vectorSearch",
                "definition": {"fields": expected_fields},
            }
        ],
    }
    assert record["fields"][0]["similarity"] == "euclidean"
    assert record["fields"][1]["similarity"] == "COSINE"
    assert record["fields"][2]["similarity"] == "euclidean"
    assert "from-record" not in str(body["definition"])

    calls.clear()
    with patch("util.get_embedding_model_record", return_value=record):
        empty = client.post(
            "/create-vector-index",
            json={
                "database_name": "  statutes  ",
                "collection_name": " chunks ",
                "index_name": "  idx  ",
                "filter_fields": [],
            },
        )
    assert empty.status_code == 200
    empty_body = empty.get_json()
    assert empty_body["filter_fields_added"] == 0
    assert empty_body["definition"]["fields"] == expected_fields[:5]
    assert calls[1]["indexes"][0]["definition"]["fields"] == expected_fields[:5]


def test_omitted_filter_fields_and_failed_create() -> None:
    """A missing filter_fields key uses the stored list. ok 0 is a 500 after drop."""
    record = {
        "fields": [
            {"type": "vector", "path": "embedding", "numDimensions": 8, "similarity": "dotProduct"},
        ],
        "filter_fields": [
            " doc ",
            "",
            {"path": " jur ", "type": "filter"},
            {"path": "  "},
            0,
            "0",
            {"path": 0},
        ],
    }
    calls = []

    def command(doc):
        calls.append(doc)
        if "dropSearchIndex" in doc:
            return {"ok": 1}
        return {"ok": 0, "errmsg": "atlas rejected"}

    client, _mongo, _target = _client(record, command)
    with patch("util.get_embedding_model_record", return_value=record):
        response = client.post(
            "/create-vector-index",
            json={"database_name": "db", "collection_name": "coll", "index_name": ""},
        )

    assert response.status_code == 500
    assert response.get_json()["error"] == (
        "createSearchIndexes failed: {'ok': 0, 'errmsg': 'atlas rejected'}"
    )
    expected_fields = [
        {"type": "vector", "path": "embedding", "numDimensions": 8, "similarity": "cosine"},
        {"type": "filter", "path": "doc"},
        {"type": "filter", "path": "jur"},
        {"type": "filter", "path": "0"},
    ]
    assert calls[0] == {"dropSearchIndex": "coll", "name": "vector_index"}
    assert calls[1]["createSearchIndexes"] == "coll"
    assert calls[1]["indexes"][0]["name"] == "vector_index"
    assert calls[1]["indexes"][0]["type"] == "vectorSearch"
    assert calls[1]["indexes"][0]["definition"] == {"fields": expected_fields}
    assert record["fields"][0]["similarity"] == "dotProduct"


def test_create_search_index_exception_is_500() -> None:
    """A createSearchIndexes exception is returned as 500 text and does not skip the drop."""
    record = {
        "fields": [
            {"type": "vector", "path": "embedding", "numDimensions": 4, "similarity": "cosine"},
        ],
    }
    calls = []

    def command(doc):
        calls.append(doc)
        if "dropSearchIndex" in doc:
            return {"ok": 1}
        raise RuntimeError("atlas down")

    client, _mongo, _target = _client(record, command)
    with patch("util.get_embedding_model_record", return_value=record):
        response = client.post(
            "/create-vector-index",
            json={"database_name": "db", "collection_name": "coll"},
        )

    assert response.status_code == 500
    assert response.get_json()["error"] == "Failed to create vector index: atlas down"
    assert [next(iter(call)) for call in calls] == ["dropSearchIndex", "createSearchIndexes"]
    assert calls[1]["indexes"][0]["name"] == "vector_index"


def test_rejects_invalid_index_request() -> None:
    """Names are rejected before lookup. A non-list filter_fields does not create an index."""
    record = {
        "fields": [
            {"type": "vector", "path": "embedding", "numDimensions": 4, "similarity": "euclidean"},
        ],
    }
    calls = []

    def command(doc):
        calls.append(doc)
        return {"ok": 1}

    client, _mongo, target = _client(record, command)

    def post(payload, stored=record):
        with patch("util.get_embedding_model_record", return_value=stored) as lookup:
            response = client.post("/create-vector-index", json=payload)
        return response, lookup

    response, lookup = post(
        {"database_name": "db", "collection_name": "coll", "index_name": "   "}
    )
    assert response.status_code == 400
    assert response.get_json()["error"] == "index_name must be a non-empty string when provided"
    lookup.assert_not_called()

    response, lookup = post(
        {"database_name": "db", "collection_name": "coll", "index_name": 1}
    )
    assert response.status_code == 400
    assert response.get_json()["error"] == "index_name must be a non-empty string when provided"
    lookup.assert_not_called()

    response, lookup = post({"database_name": "db", "collection_name": "  "})
    assert response.status_code == 400
    assert response.get_json()["error"] == "collection_name is required and must be a non-empty string"
    lookup.assert_not_called()

    response, lookup = post({"database_name": "   ", "collection_name": "coll"})
    assert response.status_code == 400
    assert response.get_json()["error"] == "database_name is required and must be a non-empty string"
    lookup.assert_not_called()

    response, lookup = post({"database_name": 0, "collection_name": "coll"})
    assert response.status_code == 400
    assert response.get_json()["error"] == "database_name is required and must be a non-empty string"
    lookup.assert_not_called()

    response, lookup = post(
        {"database_name": "db", "collection_name": "coll", "filter_fields": "document_id"}
    )
    assert response.status_code == 400
    assert response.get_json()["error"] == (
        "filter_fields must be an array of field paths (strings) or objects with 'path'"
    )
    lookup.assert_called_once_with("db")
    assert record["fields"][0]["similarity"] == "euclidean"
    assert calls == []

    response, lookup = post(
        {"database_name": "named", "collection_name": "coll"},
        stored={"fields": []},
    )
    assert response.status_code == 400
    assert response.get_json()["error"] == (
        "embedding_model for 'named' has no valid 'fields' array for vector index."
    )
    assert calls == []
    target.command.assert_not_called()


def test_non_list_fields_value() -> None:
    """An empty fields string is rejected. A non-empty string is indexed as characters."""
    calls = []

    def command(doc):
        calls.append(doc)
        if "dropSearchIndex" in doc:
            return {"ok": 1}
        return {"ok": 1}

    client, _mongo, _target = _client({"fields": ""}, command)
    with patch("util.get_embedding_model_record", return_value={"fields": ""}):
        empty = client.post(
            "/create-vector-index",
            json={"database_name": "db", "collection_name": "coll"},
        )
    assert empty.status_code == 400
    assert empty.get_json()["error"] == (
        "embedding_model for 'db' has no valid 'fields' array for vector index."
    )
    assert calls == []

    with patch("util.get_embedding_model_record", return_value={"fields": "vector"}):
        created = client.post(
            "/create-vector-index",
            json={"database_name": "db", "collection_name": "coll"},
        )
    assert created.status_code == 200
    assert created.get_json()["definition"] == {
        "fields": ["v", "e", "c", "t", "o", "r"]
    }
    assert created.get_json()["filter_fields_added"] == 0
    assert calls[1]["indexes"][0]["definition"]["fields"] == ["v", "e", "c", "t", "o", "r"]
