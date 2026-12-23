"""Regression tests for v1/v2 gap-analysis identity and text fallbacks."""
from __future__ import annotations

import asyncio
import sys
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

sys.modules.setdefault("sentence_transformers", MagicMock())

from compliance_config import load_config
from compliance_suite_schemas import GapAnalysisRequest
from compliance_suite_service import ComplianceSuiteService
from vector_retriever import (
    ChunkPair,
    RetrievePolicyChunksResult,
    RetrievePolicySubchunksResult,
    SubchunkPair,
)


def _service(**overrides: object) -> ComplianceSuiteService:
    config = load_config()
    config.default_jurisdictions = ["CA"]
    config.max_statute_quote_chars = 300
    rate_limiter = MagicMock()
    rate_limiter.allow = AsyncMock(return_value=True)
    storage = MagicMock()
    storage.write_compliance_result = AsyncMock(return_value=None)
    storage.write_compliance_run_log = AsyncMock(return_value=None)
    kwargs: dict[str, Any] = {
        "mongo_client": MagicMock(),
        "config": config,
        "retriever": MagicMock(),
        "llm_client": MagicMock(),
        "storage": storage,
        "rate_limiter": rate_limiter,
        "gap_analysis_v4_service": None,
    }
    kwargs.update(overrides)
    return ComplianceSuiteService(**kwargs)


def _missing_llm() -> MagicMock:
    llm = MagicMock()
    llm.gap_check_chunks = AsyncMock(
        return_value={"addressed": False, "missing": True, "conflict": False}
    )
    llm.gap_check_subchunks = AsyncMock(
        return_value={"addressed": False, "missing": True, "conflict": False}
    )
    return llm


def _run(coro):
    return asyncio.run(coro)


def test_v2_chunk_index_zero_falls_through_to_id() -> None:
    """chunk_index 0 is falsy, so the stored chunk id is the Mongo _id."""
    pairs = [
        ChunkPair(
            statute_doc={
                "document_id": "doc-a",
                "chunk_index": 0,
                "_id": "id-zero",
                "jurisdiction": "CA",
                "chunk_text": "First chunk of doc-a.",
            },
            policy_doc={"chunk_text": "Policy first."},
            score=0.9,
        ),
        ChunkPair(
            statute_doc={
                "document_id": "doc-a",
                "chunk_index": 0,
                "_id": "id-zero-b",
                "jurisdiction": "CA",
                "chunk_text": "Second first-chunk of doc-a.",
            },
            policy_doc={"chunk_text": "Policy second."},
            score=0.8,
        ),
        ChunkPair(
            statute_doc={
                "document_id": "doc-a",
                "chunk_index": 1,
                "_id": "id-one",
                "jurisdiction": "CA",
                "chunk_text": "Second chunk of doc-a.",
            },
            policy_doc={"chunk_text": "Policy third."},
            score=0.7,
        ),
        ChunkPair(
            statute_doc={
                "document_id": "doc-a",
                "chunk_index": 0,
                "_id": "id-zero",
                "jurisdiction": "CA",
                "chunk_text": "Duplicate first chunk.",
            },
            policy_doc={"chunk_text": "Policy dup."},
            score=0.6,
        ),
    ]
    retriever = MagicMock()
    retriever.retrieve_policy_chunks_for_statute_chunks = AsyncMock(
        return_value=RetrievePolicyChunksResult(pairs=pairs, statute_chunks_considered=4)
    )
    llm = _missing_llm()
    service = _service(retriever=retriever, llm_client=llm)
    service._load_policy_text = AsyncMock(return_value=("policy body", "Acme"))

    result = _run(
        service.gap_analysis_v2(
            GapAnalysisRequest(
                policy_document_id="policy-1",
                applicable_jurisdictions=["CA"],
                save_results=False,
            )
        )
    )

    assert [g.statute_chunk_id for g in result.gaps] == ["id-zero", "id-zero-b", "1"]
    assert result.statute_chunk_ids_used == ["doc-a:id-zero", "doc-a:id-zero-b", "doc-a:1"]
    assert llm.gap_check_chunks.await_count == 3
    assert result.retrieval_metadata is not None
    assert result.retrieval_metadata.statute_chunks_considered == 4


def test_v2_falsy_identity_and_text_fallbacks() -> None:
    """False chunk_index uses _id; document_id 0 uses source_id; whitespace text does not fall through."""
    pairs = [
        ChunkPair(
            statute_doc={
                "document_id": 0,
                "source_id": "src-1",
                "chunk_index": False,
                "_id": "id-false",
                "jurisdiction": 0,
                "text": "   ",
                "chunk_text": "SHOULD NOT APPEAR",
            },
            policy_doc={"chunk_text": "   "},
            score=0.5,
        ),
        ChunkPair(
            statute_doc={
                "document_id": "  padded  ",
                "chunk_index": None,
                "_id": "id-missing",
                "jurisdiction": "  ny  ",
                "text": "",
                "chunk_text": "Fallback statute text.",
            },
            policy_doc={"chunk_text": ""},
            score=0.4,
        ),
        ChunkPair(
            statute_doc={
                "document_id": False,
                "source_id": "src-false",
                "jurisdiction": "CA",
                "text": "Primary statute text.",
                "chunk_text": "Ignored chunk text.",
            },
            policy_doc={"chunk_text": "Policy body."},
            score=0.3,
        ),
    ]
    retriever = MagicMock()
    retriever.retrieve_policy_chunks_for_statute_chunks = AsyncMock(
        return_value=RetrievePolicyChunksResult(pairs=pairs, statute_chunks_considered=3)
    )
    llm = _missing_llm()
    service = _service(retriever=retriever, llm_client=llm)
    service._config.embedding_text_field = "text"
    service._load_policy_text = AsyncMock(return_value=("policy body", None))

    result = _run(
        service.gap_analysis_v2(
            GapAnalysisRequest(
                policy_document_id="policy-1",
                applicable_jurisdictions=["CA"],
                save_results=False,
            )
        )
    )

    by_id = {g.statute_chunk_id: g for g in result.gaps}
    assert set(by_id) == {"id-false", "id-missing", None}

    first = by_id["id-false"]
    assert first.statute_reference == "src-1"
    assert first.jurisdiction == ""
    assert first.statute_chunk_text is None
    assert first.policy_combined_sections is None
    assert first.requirement_summary == "Requirement"
    assert llm.gap_check_chunks.await_args_list[0].kwargs == {
        "statute_chunk_text": "",
        "policy_chunk_text": "",
    }

    second = by_id["id-missing"]
    assert second.statute_reference == "  padded  "
    assert second.jurisdiction == "  ny  "
    assert second.statute_chunk_text == "Fallback statute text."
    assert second.policy_combined_sections is None

    third = by_id[None]
    assert third.statute_reference == "src-false"
    assert third.statute_chunk_text == "Primary statute text."
    assert third.policy_combined_sections == "Policy body."
    assert result.statute_chunk_ids_used == ["src-1:id-false", "  padded  :id-missing", "src-false:"]


def test_v1_subchunk_identity_and_whitespace_binding() -> None:
    """subchunk_id 0 stores None; whitespace subchunk text binds against the enclosing chunk."""
    pairs = [
        SubchunkPair(
            statute_doc={
                "document_id": 0,
                "source_id": "src-v1",
                "subchunk_id": 0,
                "jurisdiction": 0,
                "sub_chunk_text": "   ",
                "chunk_text": "Statute chunk sentence.",
            },
            policy_doc={
                "sub_chunk_text": "   ",
                "chunk_text": "The policy keeps chunk quote in the enclosing chunk.",
            },
            score=0.9,
        ),
        SubchunkPair(
            statute_doc={
                "document_id": "doc-v1",
                "subchunk_id": 0,
                "jurisdiction": "CA",
                "sub_chunk_text": "Later statute.",
                "chunk_text": "Later chunk.",
            },
            policy_doc={"sub_chunk_text": "Later policy.", "chunk_text": "Later policy chunk."},
            score=0.8,
        ),
    ]
    retriever = MagicMock()
    retriever.retrieve_policy_subchunks_for_statute_subchunks = AsyncMock(
        return_value=RetrievePolicySubchunksResult(pairs=pairs, statute_subchunks_considered=2)
    )
    llm = MagicMock()
    llm.gap_check_subchunks = AsyncMock(
        side_effect=[
            {
                "addressed": True,
                "missing": False,
                "conflict": False,
                "policy_quote": "chunk quote",
            },
            {
                "addressed": False,
                "missing": True,
                "conflict": False,
            },
        ]
    )
    service = _service(retriever=retriever, llm_client=llm)
    service._load_policy_text = AsyncMock(return_value=("policy body", "Beta"))

    result = _run(
        service.gap_analysis(
            GapAnalysisRequest(
                policy_document_id="policy-1",
                applicable_jurisdictions=["CA"],
                save_results=False,
            )
        )
    )

    assert len(result.gaps) == 2
    first, second = result.gaps
    assert first.statute_reference == "src-v1"
    assert first.statute_chunk_id is None
    assert first.jurisdiction == ""
    assert first.status == "addressed"
    assert first.policy_quote == "chunk quote"
    assert first.statute_subchunk_text is None
    assert first.policy_subchunk_text is None
    assert first.policy_combined_sections == "The policy keeps chunk quote in the enclosing chunk."
    assert first.requirement_summary == "Requirement"
    assert second.statute_reference == "doc-v1"
    assert second.statute_chunk_id is None
    assert second.status == "missing"
    assert llm.gap_check_subchunks.await_count == 2
    assert llm.gap_check_subchunks.await_args_list[0].kwargs["policy_subchunk_text"] == ""
    assert llm.gap_check_subchunks.await_args_list[0].kwargs["statute_subchunk_text"] == ""
    assert result.statute_chunk_ids_used == ["src-v1:", "doc-v1:"]


def test_v1_integer_subchunk_id_is_not_stringified() -> None:
    """An integer subchunk_id is stored as-is and fails GapItem validation."""
    pairs = [
        SubchunkPair(
            statute_doc={
                "document_id": "doc-v1",
                "subchunk_id": 1,
                "jurisdiction": "CA",
                "sub_chunk_text": "Statute subchunk.",
                "chunk_text": "Statute chunk.",
            },
            policy_doc={"sub_chunk_text": "Policy subchunk.", "chunk_text": "Policy chunk."},
            score=0.9,
        )
    ]
    retriever = MagicMock()
    retriever.retrieve_policy_subchunks_for_statute_subchunks = AsyncMock(
        return_value=RetrievePolicySubchunksResult(pairs=pairs, statute_subchunks_considered=1)
    )
    llm = _missing_llm()
    service = _service(retriever=retriever, llm_client=llm)
    service._load_policy_text = AsyncMock(return_value=("policy body", None))

    with pytest.raises(ValidationError) as exc:
        _run(
            service.gap_analysis(
                GapAnalysisRequest(
                    policy_document_id="policy-1",
                    applicable_jurisdictions=["CA"],
                    save_results=False,
                )
            )
        )
    assert "statute_chunk_id" in str(exc.value)
    llm.gap_check_subchunks.assert_awaited_once()
