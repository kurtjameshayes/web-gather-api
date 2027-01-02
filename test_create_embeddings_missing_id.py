"""Regression tests for POST /create-embeddings rows that have no Mongo _id.

The live indexer stamps source_id from str(doc.get("_id")). A missing _id
therefore becomes the literal "None" on a split source/index write, after the
previous index rows for that source have already been deleted. The same-
collection path reads doc["_id"] and raises after encode, which is a generic
HTTP 500. Falsy ids such as 0 are present, so they are indexed as "0".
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


class RecordingModel:
    """Return one vector per input text and record the encode call."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def encode(self, inputs, **kwargs: object) -> np.ndarray:
        self.calls.append(list(inputs))
        return np.array([[0.25, 0.75] for _ in inputs], dtype=float)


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
    index_coll.delete_many.return_value = MagicMock(deleted_count=2)
    return {"source_coll": source_coll, "index_coll": index_coll}


def _wire_same(mock_mongo: MagicMock) -> MagicMock:
    db = MagicMock(name="same_db")
    coll = MagicMock(name="same_coll")
    db.__getitem__.return_value = coll
    mock_mongo.__getitem__.return_value = db
    return coll


def _post(client, body: dict[str, Any], model: RecordingModel):
    with (
        patch("core.get_embedding_model_name", return_value="model-a"),
        patch("core.get_model", return_value=model),
        patch("core.utc_now", return_value="2027-01-02T00:00:00+00:00"),
    ):
        return client.post("/create-embeddings", json=body)


def _split_body() -> dict[str, Any]:
    return {
        "source_database_name": "src",
        "source_collection_name": "chunks",
        "index_database_name": "index_db",
        "index_collection_name": "embeddings",
        "text_column": "chunk_text",
    }


def _same_body() -> dict[str, Any]:
    return {
        "source_database_name": "src",
        "source_collection_name": "chunks",
        "index_database_name": "src",
        "index_collection_name": "chunks",
        "text_column": "chunk_text",
    }


def test_split_write_missing_id_deletes_then_stores_source_id_none(client) -> None:
    """A source row with no _id is indexed as source_id 'None' after the wipe."""
    dbs = _wire_split(_mongo(client))
    dbs["source_coll"].find.return_value = [
        {"chunk_text": "statute without id", "document_id": "doc-1"},
    ]
    model = RecordingModel()

    response = _post(client, _split_body(), model)

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["chunks_indexed"] == 1
    assert payload["skipped_rows"] == 0
    assert model.calls == [["statute without id"]]
    dbs["index_coll"].delete_many.assert_called_once_with(
        {"source_database_name": "src", "source_collection_name": "chunks"}
    )
    inserted = dbs["index_coll"].insert_many.call_args.args[0]
    assert len(inserted) == 1
    assert inserted[0]["source_id"] == "None"
    assert inserted[0]["chunk_text"] == "statute without id"
    assert inserted[0]["document_id"] == "doc-1"
    assert "_id" not in inserted[0]


def test_same_collection_missing_id_encodes_then_generic_500(client) -> None:
    """Same-collection indexing reads doc['_id'] after encode and 500s."""
    coll = _wire_same(_mongo(client))
    coll.find.return_value = [{"chunk_text": "statute without id"}]
    model = RecordingModel()

    response = _post(client, _same_body(), model)

    assert response.status_code == 500
    assert response.get_json(silent=True) is None
    assert model.calls == [["statute without id"]]
    coll.update_one.assert_not_called()
    coll.delete_many.assert_not_called()
    coll.insert_many.assert_not_called()


def test_same_collection_missing_id_keeps_earlier_row_update(client) -> None:
    """A later row with no _id 500s after the earlier _id has already been updated."""
    coll = _wire_same(_mongo(client))
    coll.find.return_value = [
        {"_id": "keep-1", "chunk_text": "first statute"},
        {"chunk_text": "second statute"},
    ]
    model = RecordingModel()

    response = _post(client, _same_body(), model)

    assert response.status_code == 500
    assert model.calls == [["first statute", "second statute"]]
    coll.update_one.assert_called_once()
    filter_doc, update_doc = coll.update_one.call_args.args
    assert filter_doc == {"_id": "keep-1"}
    assert update_doc["$set"]["source_id"] == "keep-1"
    assert update_doc["$set"]["chunk_text"] == "first statute"


def test_split_write_zero_id_stores_source_id_zero(client) -> None:
    """Numeric _id 0 is present, so the split write stores source_id '0'."""
    dbs = _wire_split(_mongo(client))
    dbs["source_coll"].find.return_value = [
        {"_id": 0, "chunk_text": "zero id statute"},
    ]
    model = RecordingModel()

    response = _post(client, _split_body(), model)

    assert response.status_code == 200
    inserted = dbs["index_coll"].insert_many.call_args.args[0]
    assert inserted[0]["source_id"] == "0"
    assert inserted[0]["chunk_text"] == "zero id statute"


def test_same_collection_zero_id_updates_by_zero(client) -> None:
    """Same-collection indexing treats _id 0 as a real key and stores source_id '0'."""
    coll = _wire_same(_mongo(client))
    coll.find.return_value = [{"_id": 0, "chunk_text": "zero id statute"}]
    model = RecordingModel()

    response = _post(client, _same_body(), model)

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["chunks_indexed"] == 1
    coll.update_one.assert_called_once()
    filter_doc, update_doc = coll.update_one.call_args.args
    assert filter_doc == {"_id": 0}
    assert update_doc["$set"]["source_id"] == "0"
    assert update_doc["$set"]["embedding"] == [0.25, 0.75]
