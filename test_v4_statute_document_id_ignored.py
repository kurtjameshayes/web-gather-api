"""v4 gap analysis currently ignores the request statute_document_id filter."""
from __future__ import annotations

import asyncio
from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock

from compliance_config import load_config
from compliance_suite_schemas import GapAnalysisRequest
from gap_analysis_service_v4 import GapAnalysisServiceV4


KEEP_STATUTE = {
    "_id": "keep-1",
    "document_id": "stat-keep",
    "category": "consumer_rights",
    "jurisdiction": "CA",
    "header_text": "Keep header",
    "subtopic_text": "Keep requirement text.",
    "requirement_summary": "Keep summary",
}
OTHER_STATUTE = {
    "_id": "other-1",
    "document_id": "stat-other",
    "category": "consumer_rights",
    "jurisdiction": "CA",
    "header_text": "Other header",
    "subtopic_text": "Other requirement text.",
    "requirement_summary": "Other summary",
}


def _service(statute_finds: List[Dict[str, Any]]) -> tuple[GapAnalysisServiceV4, MagicMock]:
    config = load_config()
    config.adaptive_feedback_enabled = False
    config.statute_database = "statute-db"
    config.compliance_database = "privacy-compliance"
    config.category_mapping_collection = "category_mapping"

    policies = MagicMock()
    policies.find_one.return_value = {
        "document_id": "pol-1",
        "text": "We delete personal information on request.",
        "company_name": "Acme",
    }

    legal = MagicMock()
    legal.count_documents.return_value = 1
    legal.find.return_value = [{"chunk_text": "We delete personal information on request."}]

    mappings = MagicMock()
    mappings.find.return_value = [
        {
            "statute_category": "consumer_rights",
            "policy_categories": ["privacy"],
            "sub_topic": None,
        }
    ]

    statutes = MagicMock()

    def _statute_find(query: Dict[str, Any], projection: Any = None) -> List[Dict[str, Any]]:
        statute_finds.append(dict(query))
        if query.get("category") == "consumer_rights":
            return [KEEP_STATUTE, OTHER_STATUTE]
        return []

    statutes.find.side_effect = _statute_find

    results = MagicMock()
    run_log = MagicMock()

    collections = {
        "policies": policies,
        "policy_legal_embeddings": legal,
        "category_mapping": mappings,
        "statute_sub_topic_embeddings": statutes,
        "compliance_results": results,
        "compliance_run_log": run_log,
    }

    mongo = MagicMock()

    def _db(name: str) -> MagicMock:
        db = MagicMock()
        db.__getitem__.side_effect = lambda coll: collections[coll]
        return db

    mongo.__getitem__.side_effect = _db

    llm = MagicMock()
    llm.gap_check_v4 = AsyncMock(
        return_value={
            "status": "missing",
            "policy_quote": None,
            "statute_quote": None,
            "requirement_summary": "Requirement",
            "conflict_description": None,
            "confidence": "low",
            "_analysis_failed": False,
        }
    )
    limiter = MagicMock()
    limiter.allow = AsyncMock(return_value=True)
    service = GapAnalysisServiceV4(mongo, config, llm, limiter, critic=None)
    return service, llm


def test_v4_analyzes_every_mapped_statute_when_statute_document_id_is_set() -> None:
    finds: List[Dict[str, Any]] = []
    service, llm = _service(finds)
    request = GapAnalysisRequest(
        policy_document_id="pol-1",
        statute_document_id="stat-keep",
        applicable_jurisdictions=["CA"],
        save_results=False,
        run_async=False,
    )

    response = asyncio.run(service.run(request))

    requirement_queries = [q for q in finds if q.get("category") == "consumer_rights"]
    assert requirement_queries == [{"category": "consumer_rights"}]
    assert all("document_id" not in query for query in requirement_queries)
    assert llm.gap_check_v4.await_count == 2
    analyzed = [call.kwargs["statutory_requirement"] for call in llm.gap_check_v4.await_args_list]
    assert analyzed == [
        "Keep header\n\nKeep requirement text.",
        "Other header\n\nOther requirement text.",
    ]
    assert [gap.statute_chunk_id for gap in response.gaps] == ["keep-1", "other-1"]
    assert response.retrieval_metadata is not None
    assert response.retrieval_metadata.statute_items_considered == 2


def test_v4_whitespace_statute_document_id_still_does_not_filter() -> None:
    finds: List[Dict[str, Any]] = []
    service, llm = _service(finds)
    request = GapAnalysisRequest(
        policy_document_id="pol-1",
        statute_document_id="  stat-keep  ",
        applicable_jurisdictions=["CA"],
        save_results=False,
        run_async=False,
    )

    asyncio.run(service.run(request))

    requirement_queries = [q for q in finds if q.get("category") == "consumer_rights"]
    assert requirement_queries == [{"category": "consumer_rights"}]
    assert llm.gap_check_v4.await_count == 2
