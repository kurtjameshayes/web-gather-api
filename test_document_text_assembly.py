"""Document text assembly for gap-check and compliance policy loading.

These loaders decide which stored fields the model sees. Their fallbacks differ,
and POST /gap-check currently stubs the core loader in other tests.
"""
from __future__ import annotations

import asyncio
import sys
from typing import Any, Dict, List
from unittest.mock import MagicMock

import pytest
from bson import ObjectId
from flask import Flask

sys.modules["sentence_transformers"] = MagicMock()

import core
from compliance_config import load_config
from compliance_suite_service import ComplianceSuiteService
from core import core_bp, init_core


_OBJECT_ID = "507f1f77bcf86cd799439011"


@pytest.fixture
def app() -> Flask:
    flask_app = Flask(__name__)
    flask_app.register_blueprint(core_bp)
    return flask_app


@pytest.fixture
def client(app: Flask):
    return app.test_client()


@pytest.fixture
def mock_clients() -> Dict[str, Any]:
    mock_mongo = MagicMock()
    mock_firecrawl = MagicMock()
    mock_anthropic = MagicMock()
    init_core(mock_mongo, mock_firecrawl, mock_anthropic)
    return {
        "mongo": mock_mongo,
        "firecrawl": mock_firecrawl,
        "anthropic": mock_anthropic,
    }


def _db_router(collections: Dict[str, MagicMock]):
    def _get_db(name: str) -> MagicMock:
        db = MagicMock()

        def _get_coll(coll_name: str) -> MagicMock:
            key = f"{name}.{coll_name}"
            if key not in collections:
                unexpected = MagicMock()
                unexpected.find_one.side_effect = AssertionError(f"unexpected collection {key}")
                return unexpected
            return collections[key]

        db.__getitem__.side_effect = _get_coll
        return db

    return _get_db


def _suite(mongo: MagicMock) -> ComplianceSuiteService:
    config = load_config()
    config.policy_document_id_field = "document_id"
    config.policies_collection = "policies"
    config.compliance_database = "privacy-compliance"
    return ComplianceSuiteService(
        mongo_client=mongo,
        config=config,
        retriever=MagicMock(),
        llm_client=MagicMock(),
        storage=MagicMock(),
        rate_limiter=MagicMock(),
    )


def test_fetch_document_text_field_precedence(mock_clients) -> None:
    """Whitespace does not unlock the next field, and chunk text blocks section text."""
    calls: List[dict] = []

    def find_one(query: dict):
        calls.append(query)
        return {
            "text": "   ",
            "chunk_text": "   ",
            "section_text": "NOT_SECTION",
            "policy_chunks": [
                "skip-me",
                {"chunk_text": "", "chunk_header_text": "From header"},
                {"chunk_text": "   ", "chunk_header_text": "LOST"},
                {"chunk_header_text": "   "},
                {"chunk_text": "Second clause."},
            ],
        }

    coll = MagicMock()
    coll.find_one.side_effect = find_one
    mock_clients["mongo"].__getitem__.side_effect = _db_router({"statutes.chunks": coll})

    text, err = core._fetch_document_text("statutes", "chunks", "doc-1")

    assert err is None
    assert text == "From header\n\nSecond clause."
    assert "NOT_SECTION" not in text
    assert "LOST" not in text
    assert "skip-me" not in text
    assert calls == [{"document_id": "doc-1"}]


def test_fetch_document_text_plain_text_wins(mock_clients) -> None:
    coll = MagicMock()
    coll.find_one.return_value = {
        "text": "  Disclose categories.  ",
        "chunk_text": "SHOULD_NOT_USE",
        "section_text": "SHOULD_NOT_USE",
        "policy_chunks": [{"chunk_text": "SHOULD_NOT_USE"}],
    }
    mock_clients["mongo"].__getitem__.side_effect = _db_router({"statutes.chunks": coll})

    text, err = core._fetch_document_text("statutes", "chunks", "doc-1")

    assert err is None
    assert text == "Disclose categories."


def test_fetch_document_text_section_text_when_chunk_text_missing(mock_clients) -> None:
    coll = MagicMock()
    coll.find_one.return_value = {
        "text": "",
        "chunk_text": "",
        "section_text": "  Section 1798.100 applies.  ",
        "policy_chunks": [{"chunk_text": "SHOULD_NOT_USE"}],
    }
    mock_clients["mongo"].__getitem__.side_effect = _db_router({"statutes.chunks": coll})

    text, err = core._fetch_document_text("statutes", "chunks", "doc-1")

    assert err is None
    assert text == "Section 1798.100 applies."


def test_fetch_document_text_object_id_hit_skips_string_id(mock_clients) -> None:
    calls: List[dict] = []

    def find_one(query: dict):
        calls.append(query)
        if "_id" in query:
            return {"text": "From object id"}
        return None

    coll = MagicMock()
    coll.find_one.side_effect = find_one
    mock_clients["mongo"].__getitem__.side_effect = _db_router({"statutes.chunks": coll})

    text, err = core._fetch_document_text("statutes", "chunks", _OBJECT_ID)

    assert err is None
    assert text == "From object id"
    assert len(calls) == 2
    assert calls[0] == {"document_id": _OBJECT_ID}
    assert isinstance(calls[1]["_id"], ObjectId)
    assert str(calls[1]["_id"]) == _OBJECT_ID


def test_fetch_document_text_invalid_object_id_uses_string_id(mock_clients) -> None:
    calls: List[dict] = []

    def find_one(query: dict):
        calls.append(query)
        if query.get("_id") == "stat-1":
            return {"section_text": "String id body"}
        return None

    coll = MagicMock()
    coll.find_one.side_effect = find_one
    mock_clients["mongo"].__getitem__.side_effect = _db_router({"statutes.chunks": coll})

    text, err = core._fetch_document_text("statutes", "chunks", "stat-1")

    assert err is None
    assert text == "String id body"
    assert calls == [{"document_id": "stat-1"}, {"_id": "stat-1"}]


def test_fetch_document_text_valid_object_id_miss_does_not_query_string_id(app, mock_clients) -> None:
    calls: List[dict] = []

    def find_one(query: dict):
        calls.append(query)
        return None

    coll = MagicMock()
    coll.find_one.side_effect = find_one
    mock_clients["mongo"].__getitem__.side_effect = _db_router({"statutes.chunks": coll})

    with app.app_context():
        text, err = core._fetch_document_text("statutes", "chunks", _OBJECT_ID)
        assert text is None
        resp, code = err
        assert code == 404
        assert resp.get_json()["error"] == "Document not found"

    assert len(calls) == 2
    assert isinstance(calls[1]["_id"], ObjectId)


def test_fetch_document_text_empty_document(app, mock_clients) -> None:
    coll = MagicMock()
    coll.find_one.return_value = {
        "text": " ",
        "policy_chunks": "not-a-list",
    }
    mock_clients["mongo"].__getitem__.side_effect = _db_router({"statutes.chunks": coll})

    with app.app_context():
        text, err = core._fetch_document_text("statutes", "chunks", "doc-1")
        assert text is None
        resp, code = err
        assert code == 404
        assert resp.get_json()["error"] == "Document has no extractable text"


def _gap_collections() -> Dict[str, MagicMock]:
    statute = MagicMock()
    policy = MagicMock()
    return {"statutes-db.statutes": statute, "policies-db.policies": policy}


def test_gap_check_uses_assembled_text_and_stops_on_statute_404(client, mock_clients) -> None:
    collections = _gap_collections()
    statute_calls: List[dict] = []

    def statute_find(query: dict):
        statute_calls.append(query)
        return None

    collections["statutes-db.statutes"].find_one.side_effect = statute_find
    mock_clients["mongo"].__getitem__.side_effect = _db_router(collections)

    response = client.post(
        "/gap-check",
        json={
            "policy_database_name": "policies-db",
            "policy_collection_name": "policies",
            "policy_document_id": "pol-1",
            "statute_database_name": "statutes-db",
            "statute_collection_name": "statutes",
            "statute_document_id": "stat-1",
        },
    )

    assert response.status_code == 404
    assert response.get_json()["error"] == "Statute document not found"
    collections["policies-db.policies"].find_one.assert_not_called()
    mock_clients["anthropic"].messages.create.assert_not_called()
    assert statute_calls == [{"document_id": "stat-1"}, {"_id": "stat-1"}]


def test_gap_check_empty_statute_collapses_to_not_found(client, mock_clients) -> None:
    collections = _gap_collections()
    collections["statutes-db.statutes"].find_one.return_value = {"text": "   ", "policy_chunks": []}
    mock_clients["mongo"].__getitem__.side_effect = _db_router(collections)

    response = client.post(
        "/gap-check",
        json={
            "policy_database_name": "policies-db",
            "policy_collection_name": "policies",
            "policy_document_id": "pol-1",
            "statute_database_name": "statutes-db",
            "statute_collection_name": "statutes",
            "statute_document_id": "stat-1",
        },
    )

    assert response.status_code == 404
    assert response.get_json()["error"] == "Statute document not found"
    assert "extractable" not in response.get_json()["error"]
    collections["policies-db.policies"].find_one.assert_not_called()
    mock_clients["anthropic"].messages.create.assert_not_called()


def test_gap_check_missing_policy_after_statute_text(client, mock_clients) -> None:
    collections = _gap_collections()
    collections["statutes-db.statutes"].find_one.return_value = {"section_text": "Disclose categories."}
    collections["policies-db.policies"].find_one.return_value = None
    mock_clients["mongo"].__getitem__.side_effect = _db_router(collections)

    response = client.post(
        "/gap-check",
        json={
            "policy_database_name": "policies-db",
            "policy_collection_name": "policies",
            "policy_document_id": "pol-1",
            "statute_database_name": "statutes-db",
            "statute_collection_name": "statutes",
            "statute_document_id": "stat-1",
        },
    )

    assert response.status_code == 404
    assert response.get_json()["error"] == "Policy document not found"
    mock_clients["anthropic"].messages.create.assert_not_called()


def test_gap_check_prompt_uses_loader_fallbacks(client, mock_clients) -> None:
    collections = _gap_collections()
    collections["statutes-db.statutes"].find_one.return_value = {
        "text": "   ",
        "chunk_text": "",
        "section_text": "Disclose categories.",
        "policy_chunks": [{"chunk_text": "SHOULD_NOT_USE_STATUTE"}],
    }
    collections["policies-db.policies"].find_one.return_value = {
        "text": "",
        "chunk_text": "   ",
        "section_text": "NOT_SECTION",
        "policy_chunks": [
            {"chunk_text": "", "chunk_header_text": "We disclose categories."},
            "skip-me",
            {"chunk_text": "   ", "chunk_header_text": "LOST"},
            {"chunk_text": "Second clause."},
        ],
    }
    mock_clients["mongo"].__getitem__.side_effect = _db_router(collections)
    text_block = MagicMock()
    text_block.type = "text"
    text_block.text = (
        '{"addressed": true, "policy_quote": "We disclose categories.", '
        '"missing": false, "conflict": false, "conflict_description": null}'
    )
    mock_clients["anthropic"].messages.create.return_value = MagicMock(content=[text_block])

    response = client.post(
        "/gap-check",
        json={
            "policy_database_name": "policies-db",
            "policy_collection_name": "policies",
            "policy_document_id": "pol-1",
            "statute_database_name": "statutes-db",
            "statute_collection_name": "statutes",
            "statute_document_id": "stat-1",
        },
    )

    assert response.status_code == 200
    assert response.get_json()["gap_check"]["policy_quote"] == "We disclose categories."
    prompt = mock_clients["anthropic"].messages.create.call_args.kwargs["messages"][0]["content"]
    assert "Disclose categories." in prompt
    assert "We disclose categories.\n\nSecond clause." in prompt
    assert "SHOULD_NOT_USE_STATUTE" not in prompt
    assert "NOT_SECTION" not in prompt
    assert "LOST" not in prompt
    assert "skip-me" not in prompt
    assert mock_clients["anthropic"].messages.create.call_count == 1


def test_load_policy_text_ignores_chunk_headers_and_non_string_company(mock_clients) -> None:
    calls: List[dict] = []

    def find_one(query: dict):
        calls.append(query)
        return {
            "text": "   ",
            "company_name": 12,
            "policy_chunks": [
                {"chunk_text": "   ", "chunk_header_text": "HEADER_ONLY"},
                "skip-me",
                {"chunk_text": " Visible clause. "},
            ],
        }

    coll = MagicMock()
    coll.find_one.side_effect = find_one
    mock_clients["mongo"].__getitem__.side_effect = _db_router({"privacy-compliance.policies": coll})
    service = _suite(mock_clients["mongo"])

    text, company = asyncio.run(
        service._load_policy_text("pol-1", database="privacy-compliance", policy_collection="policies")
    )

    assert text == "Visible clause."
    assert "HEADER_ONLY" not in text
    assert company is None
    assert calls == [{"document_id": "pol-1"}]


def test_load_policy_text_string_id_and_company_name(mock_clients) -> None:
    calls: List[dict] = []

    def find_one(query: dict):
        calls.append(query)
        if query.get("_id") == "pol-1":
            return {"text": "Policy body", "company_name": "Acme"}
        return None

    coll = MagicMock()
    coll.find_one.side_effect = find_one
    mock_clients["mongo"].__getitem__.side_effect = _db_router({"privacy-compliance.policies": coll})
    service = _suite(mock_clients["mongo"])

    text, company = asyncio.run(service._load_policy_text("pol-1"))

    assert text == "Policy body"
    assert company == "Acme"
    assert calls == [{"document_id": "pol-1"}, {"_id": "pol-1"}]


def test_load_policy_text_object_id_miss_returns_empty(mock_clients) -> None:
    calls: List[dict] = []

    def find_one(query: dict):
        calls.append(query)
        return None

    coll = MagicMock()
    coll.find_one.side_effect = find_one
    mock_clients["mongo"].__getitem__.side_effect = _db_router({"privacy-compliance.policies": coll})
    service = _suite(mock_clients["mongo"])

    text, company = asyncio.run(service._load_policy_text(_OBJECT_ID))

    assert text == ""
    assert company is None
    assert len(calls) == 2
    assert isinstance(calls[1]["_id"], ObjectId)


def test_load_policy_from_chunks_sorts_and_drops_header_only(mock_clients) -> None:
    docs = [
        {"chunk_index": 2, "chunk_text": "Second", "company_name": "Later Co"},
        {
            "chunk_index": 0,
            "chunk_header_text": "H0",
            "chunk_text": "First",
            "company_name": 12,
        },
        {
            "chunk_index": 1,
            "chunk_header_text": "Only header",
            "chunk_text": "   ",
            "company_name": "Header Co",
        },
    ]
    coll = MagicMock()

    def find(query: dict, projection: dict):
        assert query == {"document_id": "pol-1"}
        assert projection == {
            "chunk_text": 1,
            "chunk_header_text": 1,
            "chunk_index": 1,
            "company_name": 1,
        }
        cursor = MagicMock()

        def sort(field: str, direction: int):
            assert field == "chunk_index"
            assert direction == 1
            return sorted(docs, key=lambda doc: doc["chunk_index"])

        cursor.sort.side_effect = sort
        return cursor

    coll.find.side_effect = find
    mock_clients["mongo"].__getitem__.side_effect = _db_router(
        {"privacy-compliance.policy_legal_embeddings": coll}
    )
    service = _suite(mock_clients["mongo"])

    text, company = asyncio.run(
        service._load_policy_from_chunks(
            "pol-1",
            database="privacy-compliance",
            collection="policy_legal_embeddings",
        )
    )

    assert text == "H0\nFirst\n\nSecond"
    assert "Only header" not in text
    assert company == "Header Co"


def test_load_policy_from_chunks_empty(mock_clients) -> None:
    coll = MagicMock()
    cursor = MagicMock()
    cursor.sort.return_value = []
    coll.find.return_value = cursor
    mock_clients["mongo"].__getitem__.side_effect = _db_router(
        {"privacy-compliance.policy_legal_embeddings": coll}
    )
    service = _suite(mock_clients["mongo"])

    text, company = asyncio.run(service._load_policy_from_chunks("missing"))

    assert text == ""
    assert company is None
    cursor.sort.assert_called_once_with("chunk_index", 1)


def test_v4_statute_text_prefers_subtopic_over_summary() -> None:
    assert ComplianceSuiteService._v4_statute_text(
        {"header_text": "Right to know", "subtopic_text": "Disclose categories.", "requirement_summary": "SHOULD_NOT"}
    ) == "Right to know\n\nDisclose categories."
    assert ComplianceSuiteService._v4_statute_text(
        {"header_text": "Right to know", "subtopic_text": "   ", "requirement_summary": "Summary line."}
    ) == "Right to know\n\nSummary line."
    assert ComplianceSuiteService._v4_statute_text(
        {"header_text": "  ", "subtopic_text": "Only subtopic", "requirement_summary": ""}
    ) == "Only subtopic"
    assert ComplianceSuiteService._v4_statute_text(
        {"header_text": " ", "subtopic_text": " ", "requirement_summary": " "}
    ) == ""
