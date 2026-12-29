"""v1/v2 gap analysis forwards statute_document_id into the statute find filter."""
from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from compliance_config import load_config
from compliance_suite_schemas import GapAnalysisRequest
from compliance_suite_service import ComplianceSuiteService
from vector_retriever import (
    RetrievePolicyChunksResult,
    RetrievePolicySubchunksResult,
    VectorRetriever,
)


def _config():
    config = load_config()
    config.statute_database = "statute-db"
    config.compliance_database = "privacy-compliance"
    return config


def _mongo_with_statute_find(statute_collection: str) -> tuple[MagicMock, MagicMock]:
    statute_coll = MagicMock()
    statute_coll.find.return_value = []
    other_coll = MagicMock()

    db = MagicMock()

    def _collection(name: str) -> MagicMock:
        if name == statute_collection:
            return statute_coll
        return other_coll

    db.__getitem__.side_effect = _collection
    mongo = MagicMock()
    mongo.__getitem__.return_value = db
    return mongo, statute_coll


def _retriever(statute_collection: str) -> tuple[VectorRetriever, MagicMock]:
    mongo, statute_coll = _mongo_with_statute_find(statute_collection)
    retriever = VectorRetriever(mongo, MagicMock(), _config(), MagicMock())
    return retriever, statute_coll


def _find_filter(statute_coll: MagicMock) -> dict[str, Any]:
    statute_coll.find.assert_called_once()
    return statute_coll.find.call_args[0][0]


def test_v1_retriever_omitted_statute_document_id_keeps_jurisdiction_only() -> None:
    retriever, statute_coll = _retriever("statute_sub_embeddings")

    result = asyncio.run(
        retriever.retrieve_policy_subchunks_for_statute_subchunks(
            database="statute-db",
            policy_document_id="pol-1",
            applicable_jurisdictions=["CA"],
        )
    )

    filt = _find_filter(statute_coll)
    assert "document_id" not in filt
    assert "jurisdiction" in filt
    assert result.pairs == []
    assert result.statute_subchunks_considered == 0


def test_v1_retriever_statute_document_id_is_added_unstripped() -> None:
    retriever, statute_coll = _retriever("statute_sub_embeddings")

    asyncio.run(
        retriever.retrieve_policy_subchunks_for_statute_subchunks(
            database="statute-db",
            policy_document_id="pol-1",
            applicable_jurisdictions=["CA"],
            statute_document_id="  stat-keep  ",
        )
    )

    filt = _find_filter(statute_coll)
    assert filt["document_id"] == "  stat-keep  "
    assert "jurisdiction" in filt


def test_v1_retriever_empty_statute_document_id_does_not_filter() -> None:
    retriever, statute_coll = _retriever("statute_sub_embeddings")

    asyncio.run(
        retriever.retrieve_policy_subchunks_for_statute_subchunks(
            database="statute-db",
            policy_document_id="pol-1",
            applicable_jurisdictions=["CA"],
            statute_document_id="",
        )
    )

    filt = _find_filter(statute_coll)
    assert "document_id" not in filt
    assert "jurisdiction" in filt


def test_v2_retriever_omitted_statute_document_id_keeps_jurisdiction_only() -> None:
    retriever, statute_coll = _retriever("statute_embeddings")

    result = asyncio.run(
        retriever.retrieve_policy_chunks_for_statute_chunks(
            database="statute-db",
            policy_document_id="pol-1",
            applicable_jurisdictions=["CA"],
        )
    )

    filt = _find_filter(statute_coll)
    assert "document_id" not in filt
    assert "jurisdiction" in filt
    assert result.pairs == []
    assert result.statute_chunks_considered == 0


def test_v2_retriever_statute_document_id_is_added_unstripped() -> None:
    retriever, statute_coll = _retriever("statute_embeddings")

    asyncio.run(
        retriever.retrieve_policy_chunks_for_statute_chunks(
            database="statute-db",
            policy_document_id="pol-1",
            applicable_jurisdictions=["CA"],
            statute_document_id="  stat-keep  ",
        )
    )

    filt = _find_filter(statute_coll)
    assert filt["document_id"] == "  stat-keep  "
    assert "jurisdiction" in filt


def test_v2_retriever_empty_statute_document_id_does_not_filter() -> None:
    retriever, statute_coll = _retriever("statute_embeddings")

    asyncio.run(
        retriever.retrieve_policy_chunks_for_statute_chunks(
            database="statute-db",
            policy_document_id="pol-1",
            applicable_jurisdictions=["CA"],
            statute_document_id="",
        )
    )

    filt = _find_filter(statute_coll)
    assert "document_id" not in filt
    assert "jurisdiction" in filt


def _suite_service(retriever: MagicMock) -> ComplianceSuiteService:
    config = _config()
    mongo = MagicMock()
    count_coll = MagicMock()
    count_coll.count_documents.return_value = 1
    db = MagicMock()
    db.__getitem__.return_value = count_coll
    mongo.__getitem__.return_value = db

    rate_limiter = MagicMock()
    rate_limiter.allow = AsyncMock(return_value=True)
    service = ComplianceSuiteService(
        mongo_client=mongo,
        config=config,
        retriever=retriever,
        llm_client=MagicMock(),
        storage=MagicMock(),
        rate_limiter=rate_limiter,
    )
    service._load_policy_text = AsyncMock(return_value=("Policy text.", "Acme"))
    return service


def test_v1_gap_analysis_forwards_statute_document_id() -> None:
    retriever = MagicMock()
    retriever.retrieve_policy_subchunks_for_statute_subchunks = AsyncMock(
        return_value=RetrievePolicySubchunksResult(pairs=[], statute_subchunks_considered=0)
    )
    service = _suite_service(retriever)

    asyncio.run(
        service.gap_analysis(
            GapAnalysisRequest(
                policy_document_id="pol-1",
                applicable_jurisdictions=["VA"],
                statute_document_id="stat-keep",
                save_results=False,
            )
        )
    )

    retriever.retrieve_policy_subchunks_for_statute_subchunks.assert_awaited_once()
    kwargs = retriever.retrieve_policy_subchunks_for_statute_subchunks.await_args.kwargs
    assert kwargs["statute_document_id"] == "stat-keep"
    assert kwargs["policy_document_id"] == "pol-1"
    assert kwargs["applicable_jurisdictions"] == ["VA"]
    assert kwargs["database"] == "statute-db"
    retriever.retrieve_policy_chunks_for_statute_chunks.assert_not_called()


def test_v1_gap_analysis_omitted_statute_document_id_stays_none() -> None:
    retriever = MagicMock()
    retriever.retrieve_policy_subchunks_for_statute_subchunks = AsyncMock(
        return_value=RetrievePolicySubchunksResult(pairs=[], statute_subchunks_considered=0)
    )
    service = _suite_service(retriever)

    asyncio.run(
        service.gap_analysis(
            GapAnalysisRequest(
                policy_document_id="pol-1",
                applicable_jurisdictions=["VA"],
                save_results=False,
            )
        )
    )

    kwargs = retriever.retrieve_policy_subchunks_for_statute_subchunks.await_args.kwargs
    assert kwargs["statute_document_id"] is None


def test_v2_gap_analysis_forwards_statute_document_id() -> None:
    retriever = MagicMock()
    retriever.retrieve_policy_chunks_for_statute_chunks = AsyncMock(
        return_value=RetrievePolicyChunksResult(pairs=[], statute_chunks_considered=0)
    )
    service = _suite_service(retriever)

    asyncio.run(
        service.gap_analysis_v2(
            GapAnalysisRequest(
                policy_document_id="pol-1",
                applicable_jurisdictions=["VA"],
                statute_document_id="stat-keep",
                save_results=False,
            )
        )
    )

    retriever.retrieve_policy_chunks_for_statute_chunks.assert_awaited_once()
    kwargs = retriever.retrieve_policy_chunks_for_statute_chunks.await_args.kwargs
    assert kwargs["statute_document_id"] == "stat-keep"
    assert kwargs["policy_document_id"] == "pol-1"
    assert kwargs["applicable_jurisdictions"] == ["VA"]
    assert kwargs["database"] == "statute-db"
    retriever.retrieve_policy_subchunks_for_statute_subchunks.assert_not_called()


def test_v2_gap_analysis_whitespace_statute_document_id_is_forwarded() -> None:
    retriever = MagicMock()
    retriever.retrieve_policy_chunks_for_statute_chunks = AsyncMock(
        return_value=RetrievePolicyChunksResult(pairs=[], statute_chunks_considered=0)
    )
    service = _suite_service(retriever)

    asyncio.run(
        service.gap_analysis_v2(
            GapAnalysisRequest(
                policy_document_id="pol-1",
                applicable_jurisdictions=["VA"],
                statute_document_id="  stat-keep  ",
                save_results=False,
            )
        )
    )

    kwargs = retriever.retrieve_policy_chunks_for_statute_chunks.await_args.kwargs
    assert kwargs["statute_document_id"] == "  stat-keep  "
