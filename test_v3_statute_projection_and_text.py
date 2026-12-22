"""V3 statute projection and text fallbacks that decide the gap-analysis prompt.

The live v3 service loads statute sub-embeddings with an explicit projection.
document_id and source_id are omitted, so the statute_reference fallback cannot
see those stored fields. Text prefers sub_chunk_text, then chunk_text, then text.
"""
from __future__ import annotations

import asyncio
import sys
from unittest.mock import MagicMock

sys.modules.setdefault("sentence_transformers", MagicMock())
sys.modules.setdefault("anthropic", MagicMock())

from compliance_config import load_config
from compliance_suite_schemas import GapAnalysisRequest
from gap_analysis_service_v3 import GapAnalysisServiceV3


class _Limiter:
    async def allow(self) -> bool:
        return True


def _service():
    collections: dict[str, MagicMock] = {}
    db = MagicMock()

    def get_coll(name: str) -> MagicMock:
        collections.setdefault(name, MagicMock())
        return collections[name]

    db.__getitem__.side_effect = get_coll
    mongo = MagicMock()
    mongo.__getitem__.return_value = db
    config = load_config()
    llm = MagicMock()
    service = GapAnalysisServiceV3(mongo, config, MagicMock(), llm, MagicMock(), _Limiter())
    return service, get_coll, config, llm


def _policy_found(policies, document) -> None:
    def find_one(query):
        if query.get("document_id") == document.get("document_id"):
            return document
        return None

    policies.find_one.side_effect = find_one


def _request() -> GapAnalysisRequest:
    return GapAnalysisRequest(
        policy_document_id="pol-1",
        applicable_jurisdictions=["ZZ"],
        save_results=False,
    )


def test_v3_projection_omits_document_id_and_source_id() -> None:
    service, collection, config, llm = _service()
    _policy_found(
        collection(config.policies_collection),
        {"document_id": "pol-1", "text": "Policy body."},
    )
    collection(config.policy_sub_embeddings_collection).count_documents.return_value = 1
    statute_coll = collection(config.statute_sub_embeddings_collection)
    statute_coll.find.return_value = [
        {
            "_id": "s-empty",
            config.embedding_vector_field: [0.0, 1.0],
            "sub_chunk_text": "Projected row with no reference fields.",
            "jurisdiction": "ZZ",
        }
    ]
    collection(config.policy_sub_embeddings_collection).aggregate.return_value = []

    async def gap_check_v3(**_kwargs):
        return {"status": "missing", "requirement_summary": "Empty ref", "confidence": "low"}

    llm.gap_check_v3 = gap_check_v3

    response = asyncio.run(service.run(_request()))

    projection = statute_coll.find.call_args[0][1]
    assert projection == {
        config.embedding_vector_field: 1,
        config.embedding_text_field: 1,
        config.statute_subchunk_text_field: 1,
        "text": 1,
        "statute_reference": 1,
        config.statute_jurisdiction_field: 1,
        "_id": 1,
        "parent_chunk_id": 1,
    }
    assert "document_id" not in projection
    assert "source_id" not in projection
    assert response.gaps[0].statute_reference == ""
    assert response.gaps[0].statute_chunk_id == "s-empty"


def test_v3_whitespace_statute_reference_is_kept() -> None:
    service, collection, config, llm = _service()
    _policy_found(
        collection(config.policies_collection),
        {"document_id": "pol-1", "text": "Policy body."},
    )
    collection(config.policy_sub_embeddings_collection).count_documents.return_value = 1
    collection(config.statute_sub_embeddings_collection).find.return_value = [
        {
            "_id": "s-space",
            config.embedding_vector_field: [0.0, 1.0],
            "sub_chunk_text": "Whitespace reference stays.",
            "statute_reference": "  ",
            "jurisdiction": "ZZ",
        }
    ]
    collection(config.policy_sub_embeddings_collection).aggregate.return_value = []

    async def gap_check_v3(**_kwargs):
        return {"status": "missing", "requirement_summary": "Space ref", "confidence": "low"}

    llm.gap_check_v3 = gap_check_v3

    response = asyncio.run(service.run(_request()))

    assert response.gaps[0].statute_reference == "  "
    assert response.gaps[0].statute_chunk_id == "s-space"


def test_v3_statute_and_policy_text_fallbacks() -> None:
    service, collection, config, llm = _service()
    _policy_found(
        collection(config.policies_collection),
        {"document_id": "pol-1", "text": "Policy body."},
    )
    collection(config.policy_sub_embeddings_collection).count_documents.return_value = 1
    collection(config.statute_sub_embeddings_collection).find.return_value = [
        {
            "_id": "chunk-fallback",
            config.embedding_vector_field: [1.0, 0.0],
            "sub_chunk_text": "",
            "chunk_text": "Statute chunk_text fallback.",
            "text": "Statute text should lose.",
            "statute_reference": "Civ. chunk",
            "jurisdiction": "ZZ",
        },
        {
            "_id": "text-fallback",
            config.embedding_vector_field: [0.0, 1.0],
            "chunk_text": "",
            "text": "Statute text fallback.",
            "statute_reference": "Civ. text",
            "jurisdiction": "ZZ",
        },
        {
            "_id": "whitespace-blocks",
            config.embedding_vector_field: [0.5, 0.5],
            "sub_chunk_text": "   ",
            "chunk_text": "Blocked chunk_text.",
            "text": "Blocked text.",
            "statute_reference": "Civ. blank",
            "jurisdiction": "ZZ",
        },
    ]

    def aggregate(pipe):
        vector = tuple(pipe[0]["$vectorSearch"]["queryVector"])
        if vector == (1.0, 0.0):
            return [{"score": 0.8, "sub_chunk_text": "", "text": "Policy text fallback."}]
        if vector == (0.0, 1.0):
            return [{"score": 0.7, "text": "Policy text only."}]
        return [{"score": 0.6, "sub_chunk_text": "   ", "text": "Policy blocked text."}]

    collection(config.policy_sub_embeddings_collection).aggregate.side_effect = aggregate
    prompts: list[tuple[str, str]] = []

    async def gap_check_v3(**kwargs):
        prompts.append((kwargs["statute_chunk_text"], kwargs["policy_chunk_text"]))
        return {
            "status": "missing",
            "requirement_summary": kwargs["statute_chunk_text"] or "Requirement",
            "confidence": "low",
        }

    llm.gap_check_v3 = gap_check_v3

    response = asyncio.run(service.run(_request()))

    assert prompts == [
        ("Statute chunk_text fallback.", "Policy text fallback."),
        ("Statute text fallback.", "Policy text only."),
        ("", ""),
    ]
    assert [gap.statute_subchunk_text for gap in response.gaps] == [
        "Statute chunk_text fallback.",
        "Statute text fallback.",
        None,
    ]
    assert response.gaps[2].statute_chunk_text is None
    assert response.gaps[2].policy_subchunk_text == ""
    assert response.gaps[2].policy_combined_sections is None
