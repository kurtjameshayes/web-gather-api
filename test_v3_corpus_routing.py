"""Regression tests for GapAnalysisServiceV3 database routing.

V3 loads the policy document from the request database and reads statute and
policy embeddings from statute_database. Results are written back to the
request database. A mix-up analyzes the wrong corpus or stores the run where
callers will not find it.
"""
from __future__ import annotations

import asyncio
import sys
from unittest.mock import MagicMock

import pytest

sys.modules.setdefault("sentence_transformers", MagicMock())
sys.modules.setdefault("anthropic", MagicMock())

from compliance_config import load_config
from compliance_suite_schemas import GapAnalysisRequest
from gap_analysis_service_v3 import GapAnalysisServiceV3, GapAnalysisServiceV3Error


class _Limiter:
    async def allow(self) -> bool:
        return True


def _mongo():
    collections: dict[tuple[str, str], MagicMock] = {}
    databases: dict[str, MagicMock] = {}

    def get_coll(db_name: str, coll_name: str) -> MagicMock:
        key = (db_name, coll_name)
        if key not in collections:
            collections[key] = MagicMock()
        return collections[key]

    def get_db(name: str) -> MagicMock:
        if name not in databases:
            db = MagicMock()
            db.__getitem__.side_effect = lambda coll, db_name=name: get_coll(db_name, coll)
            databases[name] = db
        return databases[name]

    mongo = MagicMock()
    mongo.__getitem__.side_effect = get_db
    return mongo, get_coll


def _service(*, statute_database: str, compliance_database: str = "privacy-compliance"):
    mongo, get_coll = _mongo()
    config = load_config()
    config.compliance_database = compliance_database
    config.statute_database = statute_database
    llm = MagicMock()

    async def gap_check_v3(**_kwargs):
        return {
            "status": "missing",
            "requirement_summary": "Disclose categories",
            "confidence": "low",
        }

    llm.gap_check_v3 = gap_check_v3
    service = GapAnalysisServiceV3(
        mongo,
        config,
        MagicMock(),
        llm,
        MagicMock(),
        _Limiter(),
    )
    return service, get_coll, config, mongo


def _policy_found(policies, document):
    def find_one(query):
        if query.get("document_id") == document.get("document_id"):
            return document
        return None

    policies.find_one.side_effect = find_one


def _seed_indexed_policy(get_coll, config, *, policy_db: str, embed_db: str, document_id: str = "pol-1"):
    policies = get_coll(policy_db, config.policies_collection)
    _policy_found(
        policies,
        {"document_id": document_id, "text": "We disclose categories.", "company_name": "Acme"},
    )
    get_coll(embed_db, config.policy_sub_embeddings_collection).count_documents.return_value = 1
    get_coll(embed_db, config.statute_sub_embeddings_collection).find.return_value = [
        {
            "_id": "s1",
            config.embedding_vector_field: [1.0, 0.0],
            "statute_reference": "Civ. 1",
            "jurisdiction": "ZZ",
            "sub_chunk_text": "Duty to disclose categories.",
        }
    ]
    get_coll(embed_db, config.policy_sub_embeddings_collection).aggregate.return_value = [
        {"score": 0.9, "sub_chunk_text": "We disclose categories."}
    ]
    get_coll(embed_db, config.policy_embeddings_collection).find.return_value = []
    return policies


def _request(**overrides) -> GapAnalysisRequest:
    payload = {
        "policy_document_id": "pol-1",
        "applicable_jurisdictions": ["ZZ"],
        "save_results": True,
    }
    payload.update(overrides)
    return GapAnalysisRequest(**payload)


def test_v3_reads_policy_from_request_database_and_embeddings_from_statute_database() -> None:
    service, get_coll, config, mongo = _service(statute_database="statute-db")
    _seed_indexed_policy(get_coll, config, policy_db="tenant-db", embed_db="statute-db")
    # A same-id policy on the statute database must not be the one analyzed.
    _policy_found(
        get_coll("statute-db", config.policies_collection),
        {"document_id": "pol-1", "text": "WRONG POLICY", "company_name": "Wrong"},
    )
    get_coll("tenant-db", config.policy_sub_embeddings_collection).count_documents.return_value = 0

    response = asyncio.run(service.run(_request(database="tenant-db", policy_collection="other-policies")))

    assert response.company_name == "Acme"
    assert response.gaps[0].statute_chunk_id == "s1"
    get_coll("tenant-db", config.policies_collection).find_one.assert_called()
    get_coll("statute-db", config.policies_collection).find_one.assert_not_called()
    get_coll("tenant-db", "other-policies").find_one.assert_not_called()
    get_coll("statute-db", config.policy_sub_embeddings_collection).count_documents.assert_called_once()
    get_coll("tenant-db", config.policy_sub_embeddings_collection).count_documents.assert_not_called()
    get_coll("statute-db", config.statute_sub_embeddings_collection).find.assert_called_once()
    stored = get_coll("tenant-db", config.compliance_results_collection).insert_one.call_args[0][0]
    assert stored["policy_document_id"] == "pol-1"
    assert stored["company_name"] == "Acme"
    get_coll("tenant-db", config.compliance_run_log_collection).insert_one.assert_called_once()
    get_coll("statute-db", config.compliance_results_collection).insert_one.assert_not_called()
    get_coll("privacy-compliance", config.compliance_results_collection).insert_one.assert_not_called()
    assert "tenant-db" in [call.args[0] for call in mongo.__getitem__.call_args_list]
    assert "statute-db" in [call.args[0] for call in mongo.__getitem__.call_args_list]


def test_v3_whitespace_request_database_falls_back_to_compliance_database() -> None:
    service, get_coll, config, _mongo = _service(
        statute_database="statute-db",
        compliance_database="privacy-compliance",
    )
    _seed_indexed_policy(
        get_coll, config, policy_db="privacy-compliance", embed_db="statute-db"
    )

    response = asyncio.run(service.run(_request(database="   ")))

    assert response.company_name == "Acme"
    get_coll("privacy-compliance", config.policies_collection).find_one.assert_called()
    get_coll("privacy-compliance", config.compliance_results_collection).insert_one.assert_called_once()
    get_coll("statute-db", config.compliance_results_collection).insert_one.assert_not_called()


def test_v3_whitespace_statute_database_falls_back_to_compliance_database() -> None:
    service, get_coll, config, _mongo = _service(
        statute_database="   ",
        compliance_database="privacy-compliance",
    )
    _seed_indexed_policy(
        get_coll, config, policy_db="tenant-db", embed_db="privacy-compliance"
    )

    response = asyncio.run(service.run(_request(database="tenant-db")))

    assert response.gaps[0].statute_reference == "Civ. 1"
    get_coll("privacy-compliance", config.policy_sub_embeddings_collection).count_documents.assert_called_once()
    get_coll("tenant-db", config.policy_sub_embeddings_collection).count_documents.assert_not_called()
    get_coll("tenant-db", config.compliance_results_collection).insert_one.assert_called_once()


def test_v3_missing_policy_on_request_database_is_404_even_if_statute_database_has_it() -> None:
    service, get_coll, config, _mongo = _service(statute_database="statute-db")
    get_coll("tenant-db", config.policies_collection).find_one.return_value = None
    _policy_found(
        get_coll("statute-db", config.policies_collection),
        {"document_id": "pol-1", "text": "Statute-db policy.", "company_name": "Wrong"},
    )

    with pytest.raises(GapAnalysisServiceV3Error) as missing:
        asyncio.run(service.run(_request(database="tenant-db", save_results=False)))

    assert missing.value.status_code == 404
    assert "pol-1" in str(missing.value)
    get_coll("statute-db", config.policy_sub_embeddings_collection).count_documents.assert_not_called()
    get_coll("statute-db", config.statute_sub_embeddings_collection).find.assert_not_called()


def test_v3_unindexed_when_embeddings_exist_only_on_the_policy_database() -> None:
    service, get_coll, config, _mongo = _service(statute_database="statute-db")
    _policy_found(
        get_coll("tenant-db", config.policies_collection),
        {"document_id": "pol-1", "text": "We disclose categories.", "company_name": "Acme"},
    )
    get_coll("tenant-db", config.policy_sub_embeddings_collection).count_documents.return_value = 4
    get_coll("statute-db", config.policy_sub_embeddings_collection).count_documents.return_value = 0

    with pytest.raises(GapAnalysisServiceV3Error) as unindexed:
        asyncio.run(service.run(_request(database="tenant-db", save_results=False)))

    assert unindexed.value.status_code == 400
    assert "Policy not indexed" in str(unindexed.value)
    get_coll("statute-db", config.statute_sub_embeddings_collection).find.assert_not_called()
