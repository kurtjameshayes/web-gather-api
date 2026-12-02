"""POST/GET /vector-search forwards Mongo operators that /documents rejects."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from flask import Flask

from core import core_bp, init_core
from conftest import _wire_mongo_core


@pytest.fixture
def mock_clients():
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


def _stage(mock_clients):
    dbs = _wire_mongo_core(mock_clients["mongo"])
    coll = dbs["source_db"].__getitem__.return_value
    coll.aggregate.return_value = []
    return coll


def test_post_forwards_where_and_nested_regex(client, mock_clients) -> None:
    """$where and nested $regex stay in the Atlas filter. They are not rejected."""
    coll = _stage(mock_clients)
    filt = {
        "$where": "this.jurisdiction == 'CA'",
        "jurisdiction": {"$regex": "^CA", "$options": "i"},
    }
    response = client.post(
        "/vector-search",
        json={
            "database": "statutes",
            "collection": "chunks",
            "index": "vector_idx",
            "query_vector": [0.1, 0.2],
            "path": "embedding",
            "filter": filt,
        },
    )
    assert response.status_code == 200
    pipeline = coll.aggregate.call_args.args[0]
    stage = pipeline[0]["$vectorSearch"]
    assert stage["filter"] == filt
    assert stage["filter"]["jurisdiction"]["$regex"] == "^CA"
    assert stage["path"] == "embedding"
    assert stage["limit"] == 10
    assert stage["numCandidates"] == 100


def test_get_keeps_extended_json_oid_as_a_dict(client, mock_clients) -> None:
    """A JSON-string filter is parsed and $oid is not converted to ObjectId."""
    coll = _stage(mock_clients)
    response = client.get(
        "/vector-search",
        query_string={
            "database": "statutes",
            "collection": "chunks",
            "index": "vector_idx",
            "query_vector": "[1, 0]",
            "path": "embedding",
            "filter": '{"_id": {"$oid": "656f1f1f1f1f1f1f1f1f1f1f"}, "$gt": 0}',
        },
    )
    assert response.status_code == 200
    stage = coll.aggregate.call_args.args[0][0]["$vectorSearch"]
    oid = stage["filter"]["_id"]
    assert oid == {"$oid": "656f1f1f1f1f1f1f1f1f1f1f"}
    assert not hasattr(oid, "binary")
    assert stage["filter"]["$gt"] == 0
    assert stage["queryVector"] == [1.0, 0.0]
