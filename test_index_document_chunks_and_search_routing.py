"""Regression tests for leftover index_document_chunks and GET /search routing.

PR #197 covers skip-without-model, privacy-compliance application-model
preference, empty chunks, and the happy-path delete/insert/metadata write.
PR #328 covers encode kwargs. PR #214 covers search fallback when index
metadata is omitted. These tests pin the remaining write and lookup contracts:
index-target defaults, model lookup by the index database, catalog fields
search later reads, zip truncation, and search routing when the catalog names
a different index database than the source.
"""
from __future__ import annotations

import sys
from typing import Any, Dict
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from flask import Flask

sys.modules.setdefault("sentence_transformers", MagicMock())
sys.modules.setdefault("pyppeteer", MagicMock())

import core
from core import WEB_GATHER_DB, core_bp, init_core
from db import (
    PRIVACY_COMPLIANCE_DB,
    get_application_embedding_model,
    set_application_embedding_model,
)


class _EncodeModel:
    def __init__(self, rows: list[list[float]] | None = None) -> None:
        self.rows = rows
        self.encoded: list[Any] = []

    def encode(self, inputs, **kwargs: object) -> np.ndarray:
        self.encoded.append(list(inputs))
        if self.rows is not None:
            return np.array(self.rows, dtype=float)
        n = len(inputs) if hasattr(inputs, "__len__") else 1
        return np.array([[1.0, 0.0]] * n)


@pytest.fixture(autouse=True)
def _reset_application_embedding_model():
    previous = get_application_embedding_model()
    set_application_embedding_model(None)
    yield
    set_application_embedding_model(previous)


@pytest.fixture
def mock_mongo() -> MagicMock:
    mock_client = MagicMock()
    init_core(mock_client, MagicMock(), MagicMock())
    return mock_client


def _wire_index_mongo(
    mock_mongo: MagicMock,
    *,
    index_db_name: str,
) -> Dict[str, MagicMock]:
    source_db = MagicMock(name="source_db")
    index_db = MagicMock(name="index_db")
    privacy_db = MagicMock(name="privacy_db")
    wg_db = MagicMock(name="wg_db")
    source_coll = MagicMock(name="source_coll")
    index_coll = MagicMock(name="index_coll")
    privacy_coll = MagicMock(name="privacy_coll")
    docs_coll = MagicMock(name="docs_coll")

    source_db.__getitem__.return_value = source_coll
    index_db.__getitem__.return_value = index_coll
    privacy_db.__getitem__.return_value = privacy_coll
    wg_db.__getitem__.return_value = docs_coll
    index_coll.delete_many.return_value = MagicMock(deleted_count=0)
    source_coll.delete_many.return_value = MagicMock(deleted_count=0)
    privacy_coll.delete_many.return_value = MagicMock(deleted_count=0)

    def _get_db(name: str) -> MagicMock:
        if name == WEB_GATHER_DB:
            return wg_db
        if name == index_db_name:
            return index_db
        if name == PRIVACY_COMPLIANCE_DB:
            return privacy_db
        return source_db

    mock_mongo.__getitem__.side_effect = _get_db
    return {
        "source_db": source_db,
        "index_db": index_db,
        "privacy_db": privacy_db,
        "wg_db": wg_db,
        "source_coll": source_coll,
        "index_coll": index_coll,
        "privacy_coll": privacy_coll,
        "docs_coll": docs_coll,
    }


def test_index_document_chunks_defaults_index_target_to_source(mock_mongo) -> None:
    """Omitted index names write to the source database and collection."""
    dbs = _wire_index_mongo(mock_mongo, index_db_name="unused-index")
    model = _EncodeModel()

    with (
        patch("core.get_embedding_model_name", return_value="db-model") as model_lookup,
        patch("core.get_model", return_value=model),
        patch("core.chunk_text", return_value=["chunk-a"]),
    ):
        result = core.index_document_chunks(
            document_id="doc-1",
            text="Policy body",
            database_name="src-db",
            collection_name="policies",
        )

    model_lookup.assert_called_once_with("src-db")
    dbs["source_coll"].delete_many.assert_called_once_with({"document_id": "doc-1"})
    dbs["source_coll"].insert_many.assert_called_once()
    dbs["index_coll"].insert_many.assert_not_called()
    inserted = dbs["source_coll"].insert_many.call_args.args[0]
    assert inserted[0]["document_id"] == "doc-1"
    assert inserted[0]["text"] == "chunk-a"
    update_filter, update_doc = dbs["docs_coll"].update_one.call_args.args
    assert update_filter == {"document_id": "doc-1"}
    assert update_doc["$set"]["index_database_name"] == "src-db"
    assert update_doc["$set"]["index_collection_name"] == "policies"
    assert update_doc["$set"]["chunk_collection"] == "policies"
    assert update_doc["$set"]["chunk_size"] == 1200
    assert update_doc["$set"]["chunk_overlap"] == 200
    assert update_doc["$set"]["splitting_strategy"] == "character"
    assert "indexed_at" in update_doc["$set"]
    assert result["chunk_collection"] == "policies"
    assert result["chunks_indexed"] == 1


def test_index_document_chunks_looks_up_model_by_index_database(mock_mongo) -> None:
    """A separate index database is the model lookup key, not the source database."""
    dbs = _wire_index_mongo(mock_mongo, index_db_name="vectors")
    model = _EncodeModel(rows=[[0.2, 0.8]])

    with (
        patch("core.get_embedding_model_name", return_value="index-model") as model_lookup,
        patch("core.get_application_embedding_model") as app_model,
        patch("core.get_model", return_value=model) as get_model,
        patch("core.chunk_text", return_value=["only"]),
    ):
        result = core.index_document_chunks(
            document_id="doc-2",
            text="Body",
            database_name="src-db",
            collection_name="policies",
            index_database_name="vectors",
            index_collection_name="vec_chunks",
        )

    app_model.assert_not_called()
    model_lookup.assert_called_once_with("vectors")
    get_model.assert_called_once_with("index-model")
    dbs["index_db"].__getitem__.assert_called_with("vec_chunks")
    dbs["index_coll"].delete_many.assert_called_once_with({"document_id": "doc-2"})
    dbs["source_coll"].delete_many.assert_not_called()
    inserted = dbs["index_coll"].insert_many.call_args.args[0]
    assert inserted[0]["embedding"] == [0.2, 0.8]
    update_doc = dbs["docs_coll"].update_one.call_args.args[1]
    assert update_doc["$set"]["index_database_name"] == "vectors"
    assert update_doc["$set"]["index_collection_name"] == "vec_chunks"
    assert update_doc["$set"]["chunk_collection"] == "vec_chunks"
    assert update_doc["$set"]["embedding_model"] == "index-model"
    assert result["embedding_model"] == "index-model"


def test_index_document_chunks_privacy_compliance_falls_back_when_app_model_blank(
    mock_mongo,
) -> None:
    """Blank application model is falsy, so privacy-compliance uses the DB record."""
    dbs = _wire_index_mongo(mock_mongo, index_db_name="unused-index")
    set_application_embedding_model("")
    model = _EncodeModel()

    with (
        patch("core.get_embedding_model_name", return_value="db-model") as model_lookup,
        patch("core.get_model", return_value=model) as get_model,
        patch("core.chunk_text", return_value=["chunk"]),
    ):
        result = core.index_document_chunks(
            document_id="pol-1",
            text="Policy",
            database_name=PRIVACY_COMPLIANCE_DB,
            collection_name="policies",
            index_database_name=PRIVACY_COMPLIANCE_DB,
            index_collection_name="policy_chunks",
        )

    model_lookup.assert_called_once_with(PRIVACY_COMPLIANCE_DB)
    get_model.assert_called_once_with("db-model")
    dbs["privacy_coll"].insert_many.assert_called_once()
    assert result["embedding_model"] == "db-model"


def test_index_document_chunks_skips_blank_database_model(mock_mongo) -> None:
    """An empty model_name is treated as unconfigured and writes nothing."""
    dbs = _wire_index_mongo(mock_mongo, index_db_name="vectors")

    with patch("core.get_embedding_model_name", return_value=""):
        result = core.index_document_chunks(
            document_id="doc-3",
            text="Body",
            database_name="src-db",
            collection_name="docs",
            index_database_name="vectors",
            index_collection_name="chunks",
        )

    assert result is None
    dbs["index_coll"].delete_many.assert_not_called()
    dbs["index_coll"].insert_many.assert_not_called()
    dbs["docs_coll"].update_one.assert_not_called()


def test_index_document_chunks_whitespace_text_returns_none(mock_mongo) -> None:
    """Whitespace-only text produces no character chunks and does not write."""
    dbs = _wire_index_mongo(mock_mongo, index_db_name="vectors")

    with (
        patch("core.get_embedding_model_name", return_value="db-model"),
        patch("core.get_model", return_value=_EncodeModel()),
    ):
        result = core.index_document_chunks(
            document_id="doc-blank",
            text="   \n\t  ",
            database_name="src-db",
            collection_name="docs",
            index_database_name="vectors",
            index_collection_name="chunks",
        )

    assert result is None
    dbs["index_coll"].delete_many.assert_not_called()
    dbs["index_coll"].insert_many.assert_not_called()
    dbs["docs_coll"].update_one.assert_not_called()


def test_index_document_chunks_zip_drops_chunks_without_embeddings(mock_mongo) -> None:
    """zip stops at the shorter encode result, so a missing row is not stored."""
    dbs = _wire_index_mongo(mock_mongo, index_db_name="vectors")
    model = _EncodeModel(rows=[[0.5, 0.5]])

    with (
        patch("core.get_embedding_model_name", return_value="db-model"),
        patch("core.get_model", return_value=model),
        patch("core.chunk_text", return_value=["keep-me", "drop-me"]),
    ):
        result = core.index_document_chunks(
            document_id="doc-zip",
            text="Body",
            database_name="src-db",
            collection_name="docs",
            index_database_name="vectors",
            index_collection_name="chunks",
        )

    inserted = dbs["index_coll"].insert_many.call_args.args[0]
    assert len(inserted) == 1
    assert inserted[0]["text"] == "keep-me"
    assert inserted[0]["chunk_index"] == 0
    assert "drop-me" not in [row["text"] for row in inserted]
    update_doc = dbs["docs_coll"].update_one.call_args.args[1]
    assert update_doc["$set"]["chunk_count"] == 1
    assert result["chunks_indexed"] == 1


def test_index_document_chunks_empty_index_names_are_not_defaulted(mock_mongo) -> None:
    """Only None falls back; an empty index name is used as the Mongo key."""
    dbs = _wire_index_mongo(mock_mongo, index_db_name="")
    model = _EncodeModel()

    with (
        patch("core.get_embedding_model_name", return_value="db-model") as model_lookup,
        patch("core.get_model", return_value=model),
        patch("core.chunk_text", return_value=["chunk"]),
    ):
        result = core.index_document_chunks(
            document_id="doc-empty-name",
            text="Body",
            database_name="src-db",
            collection_name="docs",
            index_database_name="",
            index_collection_name="",
        )

    model_lookup.assert_called_once_with("")
    mock_mongo.__getitem__.assert_any_call("")
    dbs["index_coll"].insert_many.assert_called_once()
    update_doc = dbs["docs_coll"].update_one.call_args.args[1]
    assert update_doc["$set"]["index_database_name"] == ""
    assert update_doc["$set"]["index_collection_name"] == ""
    assert result["chunk_collection"] == ""


@pytest.fixture
def search_client(mock_mongo):
    app = Flask(__name__)
    app.register_blueprint(core_bp)
    return app.test_client()


def test_search_looks_up_model_by_catalog_index_database(search_client, mock_mongo) -> None:
    """When catalog index_database_name differs from the source, search uses the index DB."""
    source_db = MagicMock(name="source_db")
    index_db = MagicMock(name="index_db")
    wg_db = MagicMock(name="wg_db")
    docs_coll = MagicMock(name="docs_coll")
    index_coll = MagicMock(name="index_coll")
    source_coll = MagicMock(name="source_coll")
    wg_db.__getitem__.return_value = docs_coll
    index_db.__getitem__.return_value = index_coll
    source_db.__getitem__.return_value = source_coll

    def _get_db(name: str) -> MagicMock:
        if name == WEB_GATHER_DB:
            return wg_db
        if name == "vectors":
            return index_db
        return source_db

    mock_mongo.__getitem__.side_effect = _get_db
    docs_coll.find_one.return_value = {
        "document_id": "doc-1",
        "database_name": "src",
        "collection_name": "docs",
        "index_database_name": "vectors",
        "chunk_collection": "vec_chunks",
    }
    index_coll.find.return_value = [
        {"text": "indexed hit", "embedding": [1.0, 0.0]},
    ]

    with (
        patch("core.get_embedding_model_name", return_value="index-model") as model_lookup,
        patch("core.get_application_embedding_model") as app_model,
        patch("core.get_model", return_value=_EncodeModel()),
    ):
        response = search_client.get("/search?document_id=doc-1&query=retention")

    assert response.status_code == 200
    app_model.assert_not_called()
    model_lookup.assert_called_once_with("vectors")
    index_db.__getitem__.assert_called_with("vec_chunks")
    source_coll.find.assert_not_called()
    index_coll.find.assert_called_once_with({"document_id": "doc-1"}, {"_id": 0})
    assert response.get_json()["results"][0]["text"] == "indexed hit"


def test_search_null_index_database_does_not_fall_back(search_client, mock_mongo) -> None:
    """A present but null index_database_name is used as-is and does not fall back."""
    docs_coll = MagicMock()
    wg_db = MagicMock()
    wg_db.__getitem__.return_value = docs_coll
    mock_mongo.__getitem__.return_value = wg_db
    docs_coll.find_one.return_value = {
        "document_id": "doc-null",
        "database_name": "src",
        "collection_name": "docs",
        "index_database_name": None,
        "chunk_collection": "chunks",
    }

    with patch("core.get_embedding_model_name", return_value=None) as model_lookup:
        response = search_client.get("/search?document_id=doc-null&query=test")

    assert response.status_code == 400
    assert response.get_json()["error"] == "embedding model not configured"
    model_lookup.assert_called_once_with(None)


def test_search_missing_embedding_is_generic_500(search_client, mock_mongo) -> None:
    """A chunk without an embedding raises and becomes Flask's generic 500."""
    source_db = MagicMock()
    index_db = MagicMock()
    wg_db = MagicMock()
    docs_coll = MagicMock()
    index_coll = MagicMock()
    wg_db.__getitem__.return_value = docs_coll
    index_db.__getitem__.return_value = index_coll

    def _get_db(name: str) -> MagicMock:
        if name == WEB_GATHER_DB:
            return wg_db
        if name == "index_db":
            return index_db
        return source_db

    mock_mongo.__getitem__.side_effect = _get_db
    docs_coll.find_one.return_value = {
        "document_id": "doc-1",
        "database_name": "src",
        "collection_name": "docs",
        "index_database_name": "index_db",
        "chunk_collection": "chunks",
    }
    index_coll.find.return_value = [{"text": "no vector"}]

    with (
        patch("core.get_embedding_model_name", return_value="model"),
        patch("core.get_model", return_value=_EncodeModel()),
    ):
        response = search_client.get("/search?document_id=doc-1&query=test")

    assert response.status_code == 500
    assert response.get_json() is None


def test_search_whitespace_document_id_is_queried_as_is(search_client, mock_mongo) -> None:
    """Whitespace document_id is truthy and is not stripped before the catalog lookup."""
    docs_coll = MagicMock()
    wg_db = MagicMock()
    wg_db.__getitem__.return_value = docs_coll
    mock_mongo.__getitem__.return_value = wg_db
    docs_coll.find_one.return_value = None

    response = search_client.get("/search?document_id=%20%20%20&query=test")

    assert response.status_code == 404
    assert response.get_json()["error"] == "document_id not found"
    docs_coll.find_one.assert_called_once_with({"document_id": "   "})
