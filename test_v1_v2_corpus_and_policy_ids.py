"""V1/v2 gap analysis corpus routing and policy-id selection.

V3 and v4 accept policy_document_ids and strip request database names. V1 and
v2 still require policy_document_id, load policy text from the request
database without stripping, retrieve embeddings from the statute database,
and persist through ComplianceStorage bound to compliance_database.
"""
from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from flask import Flask

import compliance_routes
from compliance_config import load_config
from compliance_routes import compliance_bp
from compliance_routes_v2 import compliance_v2_bp
from compliance_storage import ComplianceStorage
from compliance_suite_schemas import GapAnalysisRequest
from compliance_suite_service import ComplianceSuiteService, ComplianceSuiteServiceError
from vector_retriever import (
    ChunkPair,
    RetrievePolicyChunksResult,
    RetrievePolicySubchunksResult,
    SubchunkPair,
)


class _Coll:
    def __init__(self) -> None:
        self.find_one_impl = lambda _query: None
        self.count_impl = lambda _query: 0
        self.find_one_calls: list[dict[str, Any]] = []
        self.count_calls: list[dict[str, Any]] = []
        self.inserts: list[dict[str, Any]] = []

    def find_one(self, query: dict[str, Any]) -> Any:
        self.find_one_calls.append(query)
        return self.find_one_impl(query)

    def count_documents(self, query: dict[str, Any]) -> int:
        self.count_calls.append(query)
        return self.count_impl(query)

    def insert_one(self, doc: dict[str, Any]) -> None:
        self.inserts.append(doc)


class _DB:
    def __init__(self) -> None:
        self.colls: dict[str, _Coll] = {}

    def __getitem__(self, name: str) -> _Coll:
        return self.colls.setdefault(name, _Coll())


class _Mongo:
    def __init__(self) -> None:
        self.dbs: dict[str, _DB] = {}
        self.accessed: list[str] = []

    def __getitem__(self, name: str) -> _DB:
        self.accessed.append(name)
        return self.dbs.setdefault(name, _DB())


def _config() -> Any:
    config = load_config()
    config.auth_required = False
    config.compliance_database = "privacy-compliance"
    config.statute_database = "statute-db"
    config.policies_collection = "policies"
    config.policy_document_id_field = "document_id"
    config.policy_sub_embeddings_collection = "policy_sub_embeddings"
    config.policy_embeddings_collection = "policy_embeddings"
    config.compliance_results_collection = "compliance_results"
    config.compliance_run_log_collection = "compliance_run_log"
    config.default_jurisdictions = ["CA"]
    return config


def _policy_doc() -> dict[str, Any]:
    return {
        "document_id": "pol-1",
        "text": "We disclose categories of personal information.",
        "company_name": "Acme",
    }


def _v1_pair() -> SubchunkPair:
    return SubchunkPair(
        statute_doc={
            "document_id": "ccpa-100",
            "subchunk_id": "sc-1",
            "jurisdiction": "CA",
            "sub_chunk_text": "Consumers have the right to know.",
            "chunk_text": "Full statute chunk.",
        },
        policy_doc={
            "sub_chunk_text": "We disclose categories of personal information.",
            "chunk_text": "Full policy chunk.",
        },
        score=0.91,
    )


def _v2_pair() -> ChunkPair:
    return ChunkPair(
        statute_doc={
            "document_id": "ccpa-100",
            "chunk_index": "1",
            "jurisdiction": "CA",
            "chunk_text": "Consumers have the right to know.",
            "text": "Consumers have the right to know.",
        },
        policy_doc={"chunk_text": "We disclose categories of personal information."},
        score=0.88,
    )


def _service(mongo: _Mongo, config: Any | None = None) -> ComplianceSuiteService:
    cfg = config or _config()
    retriever = MagicMock()
    retriever.retrieve_policy_subchunks_for_statute_subchunks = AsyncMock(
        return_value=RetrievePolicySubchunksResult(pairs=[_v1_pair()], statute_subchunks_considered=1)
    )
    retriever.retrieve_policy_chunks_for_statute_chunks = AsyncMock(
        return_value=RetrievePolicyChunksResult(pairs=[_v2_pair()], statute_chunks_considered=1)
    )
    llm = MagicMock()
    llm.gap_check_subchunks = AsyncMock(
        return_value={
            "addressed": True,
            "missing": False,
            "conflict": False,
            "policy_quote": "We disclose categories of personal information.",
        }
    )
    llm.gap_check_chunks = AsyncMock(
        return_value={
            "addressed": True,
            "missing": False,
            "conflict": False,
            "policy_quote": "We disclose categories of personal information.",
        }
    )
    limiter = MagicMock()
    limiter.allow = AsyncMock(return_value=True)
    return ComplianceSuiteService(
        mongo_client=mongo,
        config=cfg,
        retriever=retriever,
        llm_client=llm,
        storage=ComplianceStorage(mongo, cfg),
        rate_limiter=limiter,
    )


def _seed_policy(mongo: _Mongo, database: str, collection: str) -> _Coll:
    coll = mongo[database][collection]
    coll.find_one_impl = lambda query: _policy_doc() if query.get("document_id") == "pol-1" else None
    return coll


def test_v1_loads_request_corpus_and_retrieves_from_statute_database() -> None:
    mongo = _Mongo()
    policy_coll = _seed_policy(mongo, "tenant-db", "other-policies")
    mongo["statute-db"]["policies"].find_one_impl = lambda _query: {
        "document_id": "pol-1",
        "text": "STATUTE DB COPY MUST NOT BE USED",
        "company_name": "WrongCo",
    }
    service = _service(mongo)

    result = asyncio.run(
        service.gap_analysis(
            GapAnalysisRequest(
                policy_document_id="pol-1",
                applicable_jurisdictions=["CA"],
                database="tenant-db",
                policy_collection="other-policies",
                save_results=True,
                run_async=False,
            )
        )
    )

    assert policy_coll.find_one_calls[0] == {"document_id": "pol-1"}
    assert mongo["statute-db"]["policies"].find_one_calls == []
    assert result.company_name == "Acme"
    assert result.gaps[0].status == "addressed"
    retrieve = service._retriever.retrieve_policy_subchunks_for_statute_subchunks
    retrieve.assert_awaited_once()
    assert retrieve.await_args.kwargs["database"] == "statute-db"
    assert retrieve.await_args.kwargs["policy_document_id"] == "pol-1"
    assert mongo["privacy-compliance"]["compliance_results"].inserts
    assert mongo["privacy-compliance"]["compliance_run_log"].inserts
    assert mongo["tenant-db"]["compliance_results"].inserts == []
    assert mongo["statute-db"]["compliance_results"].inserts == []
    stored = mongo["privacy-compliance"]["compliance_results"].inserts[0]
    assert stored["policy_document_id"] == "pol-1"
    assert stored["run_types"] == ["gap"]


def test_v1_whitespace_database_is_not_stripped() -> None:
    mongo = _Mongo()
    padded = _seed_policy(mongo, "   ", "policies")
    fallback = _seed_policy(mongo, "privacy-compliance", "policies")
    service = _service(mongo)

    result = asyncio.run(
        service.gap_analysis(
            GapAnalysisRequest(
                policy_document_id="pol-1",
                applicable_jurisdictions=["VA"],
                database="   ",
                save_results=False,
                run_async=False,
            )
        )
    )

    assert padded.find_one_calls[0] == {"document_id": "pol-1"}
    assert fallback.find_one_calls == []
    assert result.company_name == "Acme"
    retrieve = service._retriever.retrieve_policy_subchunks_for_statute_subchunks
    assert retrieve.await_args.kwargs["database"] == "statute-db"
    assert mongo["privacy-compliance"]["compliance_results"].inserts == []


def test_v1_unindexed_count_uses_statute_database() -> None:
    mongo = _Mongo()
    _seed_policy(mongo, "tenant-db", "policies")
    mongo["tenant-db"]["policy_sub_embeddings"].count_impl = lambda _query: 4
    mongo["statute-db"]["policy_sub_embeddings"].count_impl = lambda _query: 0
    service = _service(mongo)
    service._retriever.retrieve_policy_subchunks_for_statute_subchunks = AsyncMock(
        return_value=RetrievePolicySubchunksResult(pairs=[], statute_subchunks_considered=0)
    )

    with pytest.raises(ComplianceSuiteServiceError) as exc:
        asyncio.run(
            service.gap_analysis(
                GapAnalysisRequest(
                    policy_document_id="pol-1",
                    database="tenant-db",
                    save_results=False,
                    run_async=False,
                )
            )
        )

    assert exc.value.status_code == 400
    assert "Policy not indexed" in str(exc.value)
    assert mongo["statute-db"]["policy_sub_embeddings"].count_calls == [{"document_id": "pol-1"}]
    assert mongo["tenant-db"]["policy_sub_embeddings"].count_calls == []


def test_v1_requires_policy_document_id_and_ignores_id_list() -> None:
    mongo = _Mongo()
    _seed_policy(mongo, "privacy-compliance", "policies")
    config = _config()
    config.statute_database = ""
    service = _service(mongo, config)

    with pytest.raises(ComplianceSuiteServiceError) as missing:
        asyncio.run(
            service.gap_analysis(
                GapAnalysisRequest(
                    policy_document_ids=["pol-1"],
                    save_results=False,
                    run_async=False,
                )
            )
        )
    assert missing.value.status_code == 400
    assert "policy_document_id is required" in str(missing.value)
    service._retriever.retrieve_policy_subchunks_for_statute_subchunks.assert_not_awaited()

    result = asyncio.run(
        service.gap_analysis(
            GapAnalysisRequest(
                policy_document_id="pol-1",
                policy_document_ids=["pol-other"],
                applicable_jurisdictions=["CA"],
                save_results=False,
                run_async=False,
            )
        )
    )
    retrieve = service._retriever.retrieve_policy_subchunks_for_statute_subchunks
    assert retrieve.await_args.kwargs["policy_document_id"] == "pol-1"
    assert result.policy_document_id == "pol-1"
    assert result.policy_document_ids is None
    assert mongo["privacy-compliance"]["policies"].find_one_calls[0] == {"document_id": "pol-1"}


def test_v2_loads_request_corpus_and_retrieves_from_statute_database() -> None:
    mongo = _Mongo()
    policy_coll = _seed_policy(mongo, "tenant-db", "other-policies")
    mongo["tenant-db"]["policy_embeddings"].count_impl = lambda _query: 3
    mongo["statute-db"]["policy_embeddings"].count_impl = lambda _query: 0
    service = _service(mongo)

    result = asyncio.run(
        service.gap_analysis_v2(
            GapAnalysisRequest(
                policy_document_id="pol-1",
                applicable_jurisdictions=["CO"],
                database="tenant-db",
                policy_collection="other-policies",
                save_results=True,
                run_async=False,
            )
        )
    )

    assert policy_coll.find_one_calls[0] == {"document_id": "pol-1"}
    retrieve = service._retriever.retrieve_policy_chunks_for_statute_chunks
    retrieve.assert_awaited_once()
    assert retrieve.await_args.kwargs["database"] == "statute-db"
    assert retrieve.await_args.kwargs["policy_document_id"] == "pol-1"
    assert result.run_types == ["gap_v2"]
    assert mongo["privacy-compliance"]["compliance_results"].inserts[0]["run_types"] == ["gap_v2"]
    assert mongo["tenant-db"]["compliance_results"].inserts == []

    service._retriever.retrieve_policy_chunks_for_statute_chunks = AsyncMock(
        return_value=RetrievePolicyChunksResult(pairs=[], statute_chunks_considered=0)
    )
    with pytest.raises(ComplianceSuiteServiceError) as exc:
        asyncio.run(
            service.gap_analysis_v2(
                GapAnalysisRequest(
                    policy_document_id="pol-1",
                    database="tenant-db",
                    save_results=False,
                    run_async=False,
                )
            )
        )
    assert exc.value.status_code == 400
    assert "policy_embeddings" in str(exc.value)
    assert mongo["statute-db"]["policy_embeddings"].count_calls == [{"document_id": "pol-1"}]
    assert mongo["tenant-db"]["policy_embeddings"].count_calls == []


def test_v2_requires_policy_document_id_and_ignores_id_list() -> None:
    mongo = _Mongo()
    _seed_policy(mongo, "privacy-compliance", "policies")
    config = _config()
    config.statute_database = ""
    service = _service(mongo, config)

    with pytest.raises(ComplianceSuiteServiceError) as missing:
        asyncio.run(
            service.gap_analysis_v2(
                GapAnalysisRequest(
                    policy_document_ids=["pol-1", "pol-2"],
                    save_results=False,
                    run_async=False,
                )
            )
        )
    assert missing.value.status_code == 400
    service._retriever.retrieve_policy_chunks_for_statute_chunks.assert_not_awaited()

    result = asyncio.run(
        service.gap_analysis_v2(
            GapAnalysisRequest(
                policy_document_id="pol-1",
                policy_document_ids=["pol-other"],
                applicable_jurisdictions=["CA"],
                save_results=False,
                run_async=False,
            )
        )
    )
    retrieve = service._retriever.retrieve_policy_chunks_for_statute_chunks
    assert retrieve.await_args.kwargs["policy_document_id"] == "pol-1"
    assert result.policy_document_id == "pol-1"
    assert result.policy_document_ids is None


def _route_client(service: ComplianceSuiteService, config: Any) -> Any:
    app = Flask(__name__)
    app.register_blueprint(compliance_bp, url_prefix="/api/compliance")
    app.register_blueprint(compliance_v2_bp, url_prefix="/api/v2/compliance")
    return app.test_client(), service, config


def test_v1_and_v2_routes_reject_policy_document_ids_without_single_id() -> None:
    mongo = _Mongo()
    config = _config()
    service = _service(mongo, config)
    client, _, _ = _route_client(service, config)

    with patch.object(compliance_routes, "_config", config), patch.object(
        compliance_routes, "_suite_service", service
    ):
        v1 = client.post(
            "/api/compliance/gap-analysis",
            json={"policy_document_ids": ["pol-1"], "run_async": False},
        )
        v2 = client.post(
            "/api/v2/compliance/gap-analysis",
            json={"policy_document_ids": ["pol-1"], "run_async": False},
        )

    assert v1.status_code == 400
    assert v1.get_json() == {"error": "policy_document_id is required."}
    assert v2.status_code == 400
    assert v2.get_json() == {"error": "policy_document_id is required."}
    service._retriever.retrieve_policy_subchunks_for_statute_subchunks.assert_not_awaited()
    service._retriever.retrieve_policy_chunks_for_statute_chunks.assert_not_awaited()
