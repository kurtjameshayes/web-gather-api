"""Regression tests for POST /create-embeddings encode/zip write counts.

The endpoint pairs source rows with encode() output via zip(), then reports
chunks_indexed as the number of non-empty source rows. A short encode result
therefore writes fewer embeddings than the success payload claims. Extra encode
rows are ignored. This is the live indexing path used by search and gap
analysis; index_document_chunks is a separate helper.
"""

from __future__ import annotations

import sys
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from flask import Flask

sys.modules.setdefault("sentence_transformers", MagicMock())
sys.modules.setdefault("pyppeteer", MagicMock())

from core import core_bp, init_core


class ShortEncodeModel:
    """Return fewer vectors than input texts."""

    def __init__(self, rows: list[list[float]]) -> None:
        self._rows = rows
        self.calls: list[list[str]] = []

    def encode(self, inputs, **kwargs: object) -> np.ndarray:
        self.calls.append(list(inputs))
        return np.array(self._rows, dtype=float)


@pytest.fixture
def client() -> Any:
    mock_mongo = MagicMock()
    init_core(mock_mongo, MagicMock(), MagicMock())
    app = Flask(__name__)
    app.register_blueprint(core_bp)
    app.config["mongo"] = mock_mongo
    return app.test_client()


def _mongo(client) -> MagicMock:
    return client.application.config["mongo"]


def _wire_split(mock_mongo: MagicMock) -> dict[str, MagicMock]:
    source_db = MagicMock(name="source_db")
    index_db = MagicMock(name="index_db")
    source_coll = MagicMock(name="source_coll")
    index_coll = MagicMock(name="index_coll")
    source_db.__getitem__.return_value = source_coll
    index_db.__getitem__.return_value = index_coll

    def _get_db(name: str) -> MagicMock:
        if name == "index_db":
            return index_db
        return source_db

    mock_mongo.__getitem__.side_effect = _get_db
    index_coll.delete_many.return_value = MagicMock(deleted_count=0)
    return {"source_coll": source_coll, "index_coll": index_coll}


def _wire_same(mock_mongo: MagicMock) -> MagicMock:
    db = MagicMock(name="same_db")
    coll = MagicMock(name="same_coll")
    db.__getitem__.return_value = coll
    mock_mongo.__getitem__.return_value = db
    return coll


def _post(client, body: dict[str, Any], model: ShortEncodeModel):
    with (
        patch("core.get_embedding_model_name", return_value="model-a"),
        patch("core.get_model", return_value=model),
        patch("core.utc_now", return_value="2026-12-30T00:00:00+00:00"),
    ):
        return client.post("/create-embeddings", json=body)


def _split_body(**overrides: Any) -> dict[str, Any]:
    body = {
        "source_database_name": "src",
        "source_collection_name": "chunks",
        "index_database_name": "index_db",
        "index_collection_name": "embeddings",
        "text_column": "chunk_text",
    }
    body.update(overrides)
    return body


def test_short_encode_inserts_only_zipped_rows_but_reports_full_count(client) -> None:
    dbs = _wire_split(_mongo(client))
    dbs["source_coll"].find.return_value = [
        {"_id": "row-1", "chunk_text": "first statute", "document_id": "doc-1"},
        {"_id": "row-2", "chunk_text": "second statute", "document_id": "doc-1"},
    ]
    model = ShortEncodeModel([[0.25, 0.75]])

    response = _post(client, _split_body(), model)

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["chunks_indexed"] == 2
    assert payload["skipped_rows"] == 0
    assert model.calls == [["first statute", "second statute"]]
    dbs["index_coll"].delete_many.assert_called_once_with(
        {"source_database_name": "src", "source_collection_name": "chunks"}
    )
    inserted = dbs["index_coll"].insert_many.call_args.args[0]
    assert len(inserted) == 1
    assert inserted[0]["source_id"] == "row-1"
    assert inserted[0]["chunk_text"] == "first statute"
    assert inserted[0]["embedding"] == [0.25, 0.75]
    assert inserted[0]["document_id"] == "doc-1"
    assert all(doc["source_id"] != "row-2" for doc in inserted)


def test_short_encode_same_collection_updates_only_zipped_rows(client) -> None:
    coll = _wire_same(_mongo(client))
    coll.find.return_value = [
        {"_id": "row-1", "chunk_text": "keep-me"},
        {"_id": "row-2", "chunk_text": "drop-me"},
    ]
    model = ShortEncodeModel([[1.0, 0.0]])

    response = _post(
        client,
        {
            "source_database_name": "src",
            "source_collection_name": "chunks",
            "index_database_name": "src",
            "index_collection_name": "chunks",
            "text_column": "chunk_text",
        },
        model,
    )

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["chunks_indexed"] == 2
    assert payload["skipped_rows"] == 0
    coll.delete_many.assert_not_called()
    coll.insert_many.assert_not_called()
    assert coll.update_one.call_count == 1
    update_filter, update_doc = coll.update_one.call_args.args
    assert update_filter == {"_id": "row-1"}
    assert update_doc["$set"]["embedding"] == [1.0, 0.0]
    assert update_doc["$set"]["chunk_text"] == "keep-me"
    assert update_doc["$set"]["source_id"] == "row-1"


def test_extra_encode_rows_are_ignored(client) -> None:
    dbs = _wire_split(_mongo(client))
    dbs["source_coll"].find.return_value = [
        {"_id": "row-1", "chunk_text": "alpha"},
        {"_id": "row-2", "chunk_text": "beta"},
    ]
    model = ShortEncodeModel([[0.1, 0.0], [0.2, 0.0], [0.3, 0.0]])

    response = _post(client, _split_body(), model)

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["chunks_indexed"] == 2
    inserted = dbs["index_coll"].insert_many.call_args.args[0]
    assert [doc["source_id"] for doc in inserted] == ["row-1", "row-2"]
    assert [doc["embedding"] for doc in inserted] == [[0.1, 0.0], [0.2, 0.0]]


def test_blank_row_skipped_before_short_encode_zip(client) -> None:
    dbs = _wire_split(_mongo(client))
    dbs["source_coll"].find.return_value = [
        {"_id": "blank", "chunk_text": "   "},
        {"_id": "row-1", "chunk_text": "kept-one"},
        {"_id": "row-2", "chunk_text": "kept-two"},
    ]
    model = ShortEncodeModel([[0.5, 0.5]])

    response = _post(client, _split_body(), model)

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["skipped_rows"] == 1
    assert payload["chunks_indexed"] == 2
    assert model.calls == [["kept-one", "kept-two"]]
    inserted = dbs["index_coll"].insert_many.call_args.args[0]
    assert len(inserted) == 1
    assert inserted[0]["source_id"] == "row-1"
    assert inserted[0]["chunk_text"] == "kept-one"
