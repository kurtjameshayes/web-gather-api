"""POST /ingest currently writes without the reserved-name and character guards."""
from __future__ import annotations

from typing import Any, Dict
from unittest.mock import MagicMock, patch

import pytest
from flask import Flask

from core import DOCUMENTS_COLLECTION, WEB_GATHER_DB, core_bp, init_core


@pytest.fixture
def mock_clients() -> Dict[str, Any]:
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


def _wire(mock_mongo: MagicMock) -> Dict[str, MagicMock]:
    target_db = MagicMock()
    wg_db = MagicMock()
    target_coll = MagicMock()
    docs_coll = MagicMock()
    target_db.__getitem__.return_value = target_coll
    wg_db.__getitem__.side_effect = lambda name: docs_coll if name == DOCUMENTS_COLLECTION else MagicMock()

    def _get_db(name: str) -> MagicMock:
        return wg_db if name == WEB_GATHER_DB else target_db

    mock_mongo.__getitem__.side_effect = _get_db
    return {"target_db": target_db, "target_coll": target_coll, "docs_coll": docs_coll}


def _ingest(client, mock_clients, database: str, collection: str):
    wired = _wire(mock_clients["mongo"])
    mock_clients["firecrawl"].crawl.return_value = [
        {"url": "https://example.com", "title": "Title", "markdown": "Hello world"}
    ]
    with patch("core.detect_content_type", return_value="text/html"):
        response = client.post(
            "/ingest",
            json={
                "url": "https://example.com/privacy",
                "database": database,
                "collection": collection,
            },
        )
    return response, wired


def test_ingest_writes_reserved_admin_database(client, mock_clients) -> None:
    response, wired = _ingest(client, mock_clients, "admin", "docs")
    assert response.status_code == 200
    mock_clients["mongo"].__getitem__.assert_any_call("admin")
    wired["target_coll"].insert_one.assert_called_once()
    stored = wired["target_coll"].insert_one.call_args[0][0]
    assert stored["source_url"] == "https://example.com/privacy"
    assert stored["document_type"] == "web"
    wired["docs_coll"].insert_one.assert_called_once()
    metadata = wired["docs_coll"].insert_one.call_args[0][0]
    assert metadata["database_name"] == "admin"
    assert metadata["collection_name"] == "docs"


def test_ingest_writes_reserved_name_regardless_of_case(client, mock_clients) -> None:
    response, wired = _ingest(client, mock_clients, "ADMIN", "docs")
    assert response.status_code == 200
    mock_clients["mongo"].__getitem__.assert_any_call("ADMIN")
    wired["target_coll"].insert_one.assert_called_once()
    metadata = wired["docs_coll"].insert_one.call_args[0][0]
    assert metadata["database_name"] == "ADMIN"


def test_ingest_writes_names_with_dots_and_spaces(client, mock_clients) -> None:
    response, wired = _ingest(client, mock_clients, "my.db", "bad name")
    assert response.status_code == 200
    mock_clients["mongo"].__getitem__.assert_any_call("my.db")
    wired["target_db"].__getitem__.assert_any_call("bad name")
    wired["target_coll"].insert_one.assert_called_once()
    metadata = wired["docs_coll"].insert_one.call_args[0][0]
    assert metadata["database_name"] == "my.db"
    assert metadata["collection_name"] == "bad name"


def test_ingest_overwrite_deletes_from_reserved_database(client, mock_clients) -> None:
    wired = _wire(mock_clients["mongo"])
    wired["target_coll"].count_documents.return_value = 2
    mock_clients["firecrawl"].crawl.return_value = [
        {"url": "https://example.com", "title": "Title", "markdown": "Hello world"}
    ]
    with patch("core.detect_content_type", return_value="text/html"):
        response = client.post(
            "/ingest",
            json={
                "url": "https://example.com/privacy",
                "database": "admin",
                "collection": "docs",
                "mode": "overwrite",
            },
        )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["overwritten"] is True
    assert payload["previous_document_count"] == 2
    wired["target_coll"].delete_many.assert_called_once_with(
        {"source_url": "https://example.com/privacy"}
    )
    wired["docs_coll"].delete_many.assert_called_once_with(
        {
            "database_name": "admin",
            "collection_name": "docs",
            "source_url": "https://example.com/privacy",
        }
    )
