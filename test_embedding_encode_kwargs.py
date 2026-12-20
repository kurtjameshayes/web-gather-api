"""Regression tests for embedding encode kwargs on core indexing and search."""
from __future__ import annotations

from typing import Any, List
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from flask import Flask

from conftest import _wire_mongo_core
from core import core_bp, init_core
import core


ENCODE_KWARGS = {
    "convert_to_numpy": True,
    "normalize_embeddings": True,
}


@pytest.fixture
def mock_clients() -> dict[str, Any]:
    mock_mongo = MagicMock()
    mock_firecrawl = MagicMock()
    mock_anthropic = MagicMock()
    init_core(mock_mongo, mock_firecrawl, mock_anthropic)
    return {"mongo": mock_mongo, "firecrawl": mock_firecrawl, "anthropic": mock_anthropic}


@pytest.fixture
def client(mock_clients):
    app = Flask(__name__)
    app.register_blueprint(core_bp)
    return app.test_client()


def _recording_model(vectors: List[List[float]]) -> MagicMock:
    model = MagicMock()

    def _encode(inputs, **kwargs):
        n = len(inputs) if hasattr(inputs, "__len__") and not isinstance(inputs, str) else 1
        rows = [vectors[i % len(vectors)] for i in range(n)]
        return np.array(rows, dtype=float)

    model.encode.side_effect = _encode
    return model


def _assert_normalized_numpy_encode(model: MagicMock, expected_inputs: List[str]) -> None:
    model.encode.assert_called_once()
    args, kwargs = model.encode.call_args
    assert list(args[0]) == expected_inputs
    assert kwargs.get("convert_to_numpy") is True
    assert kwargs.get("normalize_embeddings") is True
    assert kwargs == ENCODE_KWARGS


def test_semantic_chunking_encodes_sentences_as_normalized_numpy() -> None:
    model = _recording_model([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    text = "First sentence. Second sentence. Third sentence."

    chunks = core.chunk_text_by_semantic(text, chunk_size=80, overlap=0, model=model)

    assert chunks
    _assert_normalized_numpy_encode(
        model, ["First sentence.", "Second sentence.", "Third sentence."]
    )


def test_index_document_chunks_encodes_chunks_as_normalized_numpy(mock_clients) -> None:
    dbs = _wire_mongo_core(mock_clients["mongo"])
    chunk_coll = dbs["index_db"].__getitem__.return_value
    docs_coll = dbs["wg_db"].__getitem__.return_value
    chunk_coll.delete_many.return_value = MagicMock(deleted_count=0)
    model = _recording_model([[3.0, 4.0], [0.0, 5.0]])

    with (
        patch("core.get_embedding_model_name", return_value="model"),
        patch("core.get_model", return_value=model),
        patch("core.chunk_text", return_value=["chunk-a", "chunk-b"]),
    ):
        result = core.index_document_chunks(
            document_id="doc-1",
            text="Policy body",
            database_name="src",
            collection_name="docs",
            index_database_name="index_db",
            index_collection_name="chunks",
        )

    assert result is not None
    assert result["chunks_indexed"] == 2
    _assert_normalized_numpy_encode(model, ["chunk-a", "chunk-b"])
    inserted = chunk_coll.insert_many.call_args.args[0]
    assert inserted[0]["embedding"] == [3.0, 4.0]
    assert inserted[1]["embedding"] == [0.0, 5.0]
    docs_coll.update_one.assert_called_once()


def test_create_embeddings_encodes_rows_as_normalized_numpy(client, mock_clients) -> None:
    dbs = _wire_mongo_core(mock_clients["mongo"])
    dbs["source_db"].__getitem__.return_value.find.return_value = [
        {"_id": "row-1", "chunk_text": "Sample text"},
        {"_id": "row-2", "chunk_text": "More text"},
    ]
    index_coll = dbs["index_db"].__getitem__.return_value
    index_coll.delete_many.return_value = MagicMock(deleted_count=0)
    model = _recording_model([[3.0, 4.0], [0.0, 5.0]])

    with patch("core.get_embedding_model_name", return_value="model"), patch(
        "core.get_model", return_value=model
    ):
        response = client.post(
            "/create-embeddings",
            json={
                "source_database_name": "src",
                "source_collection_name": "docs",
                "index_database_name": "index_db",
                "index_collection_name": "chunks",
            },
        )

    assert response.status_code == 200
    _assert_normalized_numpy_encode(model, ["Sample text", "More text"])
    inserted = index_coll.insert_many.call_args.args[0]
    assert inserted[0]["embedding"] == [3.0, 4.0]
    assert inserted[1]["embedding"] == [0.0, 5.0]


def test_search_encodes_query_as_normalized_numpy(client, mock_clients) -> None:
    dbs = _wire_mongo_core(mock_clients["mongo"])
    dbs["wg_db"].__getitem__.return_value.find_one.return_value = {
        "document_id": "doc-1",
        "database_name": "index_db",
        "collection_name": "docs",
        "chunk_collection": "chunks",
        "index_database_name": "index_db",
    }
    dbs["index_db"].__getitem__.return_value.find.return_value = [
        {"text": "match", "embedding": [1.0, 0.0]},
        {"text": "other", "embedding": [0.0, 1.0]},
    ]
    model = _recording_model([[1.0, 0.0]])

    with patch("core.get_embedding_model_name", return_value="model"), patch(
        "core.get_model", return_value=model
    ):
        response = client.get("/search?document_id=doc-1&query=retention policy")

    assert response.status_code == 200
    _assert_normalized_numpy_encode(model, ["retention policy"])
    payload = response.get_json()
    assert payload["results"][0]["text"] == "match"


def test_vector_search_encodes_query_as_normalized_numpy(client, mock_clients) -> None:
    dbs = _wire_mongo_core(mock_clients["mongo"])
    mock_coll = dbs["source_db"].__getitem__.return_value
    mock_coll.aggregate.return_value = [
        {"_id": "1", "text": "result", "embedding": [0.1, 0.2]},
    ]
    model = _recording_model([[0.6, 0.8]])

    with patch("core.get_embedding_model_name", return_value="model"), patch(
        "core.get_embedding_model_record",
        return_value={"fields": [{"path": "embedding", "numDimensions": 2}]},
    ), patch("core.get_model", return_value=model):
        response = client.post(
            "/vector-search",
            json={
                "database": "db",
                "collection": "coll",
                "index": "idx",
                "query": "search text",
                "path": "embedding",
            },
        )

    assert response.status_code == 200
    _assert_normalized_numpy_encode(model, ["search text"])
    pipeline = mock_coll.aggregate.call_args.args[0]
    vector_stage = pipeline[0]["$vectorSearch"]
    assert vector_stage["queryVector"] == [0.6, 0.8]
