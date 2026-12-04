"""Regression tests for v4 mapping sub_topic values that are falsy but not blank.

Numeric 0 and boolean False are stored on category mappings. The statute query
stringifies them ("0", "False"), but the dedupe key uses ``sub_topic or ''``,
so those rows share a bucket with a mapping that has no sub_topic. A later
blank mapping then skips a statute id the numeric mapping already analyzed.
The string "0" is a real sub_topic and does not share that bucket.
"""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from compliance_config import load_config
from compliance_suite_schemas import GapAnalysisRequest
from gap_analysis_service_v4 import GapAnalysisServiceV4


class _Allow:
    async def allow(self) -> bool:
        return True


def _config():
    cfg = load_config()
    cfg.compliance_database = "privacy-compliance"
    cfg.statute_database = ""
    cfg.policies_collection = "policies"
    cfg.policy_document_id_field = "document_id"
    cfg.statute_sub_topic_embeddings_collection = "statute_sub_topic_embeddings"
    cfg.policy_legal_embeddings_collection = "policy_legal_embeddings"
    cfg.category_mapping_collection = "category_mapping"
    cfg.adaptive_feedback_enabled = False
    return cfg


def _mongo(mappings, statute_pages):
    collections = {
        name: MagicMock(name=name)
        for name in (
            "policies",
            "policy_legal_embeddings",
            "statute_sub_topic_embeddings",
            "category_mapping",
            "compliance_results",
            "compliance_run_log",
        )
    }

    def get_collection(name: str) -> MagicMock:
        collections.setdefault(name, MagicMock(name=name))
        return collections[name]

    database = MagicMock()
    database.__getitem__.side_effect = get_collection
    mongo = MagicMock()
    mongo.__getitem__.return_value = database

    collections["policies"].find_one.return_value = {
        "document_id": "pol-1",
        "text": "We describe the categories of personal information we collect.",
        "company_name": "Acme",
    }
    collections["policy_legal_embeddings"].count_documents.return_value = 1
    collections["policy_legal_embeddings"].find.return_value = [
        {"chunk_text": "Categories collected: name and email."}
    ]
    collections["category_mapping"].find.return_value = mappings
    collections["statute_sub_topic_embeddings"].find.side_effect = statute_pages
    return mongo, collections


def _service(mongo):
    llm = MagicMock()
    llm.gap_check_v4 = AsyncMock(
        return_value={
            "status": "missing",
            "policy_quote": None,
            "statute_quote": None,
            "requirement_summary": "Notice",
            "conflict_description": "gap",
            "confidence": "low",
            "_analysis_failed": False,
        }
    )
    service = GapAnalysisServiceV4(
        mongo_client=mongo,
        config=_config(),
        llm_client=llm,
        rate_limiter=_Allow(),
        critic=None,
    )
    return service, llm


def _request() -> GapAnalysisRequest:
    return GapAnalysisRequest(
        policy_document_id="pol-1",
        applicable_jurisdictions=["CA"],
        save_results=False,
        run_async=False,
    )


def _statute(stat_id: str, body: str) -> dict:
    return {
        "_id": stat_id,
        "subtopic_text": body,
        "jurisdiction": "CA",
    }


@pytest.mark.parametrize(
    ("sub_topic", "filter_value", "shares_blank_key"),
    [
        (0, "0", True),
        (False, "False", True),
        ("0", "0", False),
    ],
)
def test_falsy_subtopic_filter_and_dedupe_key(sub_topic, filter_value, shares_blank_key) -> None:
    focused = _statute("s1", "FOCUSED TOPIC")
    blank_dup = _statute("s1", "BLANK DUP")
    blank_new = _statute("s2", "BLANK NEW")
    mappings = [
        {
            "statute_category": "consumer_rights",
            "policy_categories": ["notice"],
            "sub_topic": sub_topic,
        },
        {
            "statute_category": "consumer_rights",
            "policy_categories": ["notice"],
            "sub_topic": None,
        },
    ]
    mongo, collections = _mongo(mappings, [[focused], [blank_dup, blank_new]])
    service, llm = _service(mongo)

    response = asyncio.run(service.run(_request()))

    mapping_query = collections["category_mapping"].find.call_args[0][0]
    assert mapping_query == {"statute_category": {"$in": ["consumer_rights", "controller_duties"]}}

    statute_filters = [
        call.args[0] for call in collections["statute_sub_topic_embeddings"].find.call_args_list
    ]
    assert statute_filters == [
        {"category": "consumer_rights", "sub_topic": filter_value},
        {"category": "consumer_rights"},
    ]

    requirements = [
        call.kwargs["statutory_requirement"] for call in llm.gap_check_v4.await_args_list
    ]
    if shares_blank_key:
        assert requirements == ["FOCUSED TOPIC", "BLANK NEW"]
        assert response.statute_chunk_ids_used == ["s1", "s2"]
    else:
        assert requirements == ["FOCUSED TOPIC", "BLANK DUP", "BLANK NEW"]
        assert response.statute_chunk_ids_used == ["s1", "s1", "s2"]

    assert response.retrieval_metadata is not None
    assert response.retrieval_metadata.statute_items_considered == 3
    assert response.retrieval_metadata.statute_pairs_matched == len(requirements)
    assert collections["policy_legal_embeddings"].find.call_count == len(requirements)
    collections["compliance_results"].insert_one.assert_not_called()
    collections["compliance_run_log"].insert_one.assert_not_called()
