"""Citation statute-reference fallback, empty-policy guard, and response shaping.

PR #186 already covers default jurisdictions, document_id/_id references,
duplicate and empty statute rows, excerpt bounds, alignment totals, and the
rate-limit short circuit. These tests pin the remaining identity and payload
contracts that decide which citation a caller sees.
"""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from compliance_config import load_config
from compliance_suite_schemas import CitationsRequest
from compliance_suite_service import ComplianceSuiteService, ComplianceSuiteServiceError


def _service() -> tuple[ComplianceSuiteService, MagicMock]:
    config = load_config()
    config.default_jurisdictions = ["CA"]
    llm = MagicMock()
    limiter = MagicMock()
    limiter.allow = AsyncMock(return_value=True)
    service = ComplianceSuiteService(
        mongo_client=MagicMock(),
        config=config,
        retriever=MagicMock(),
        llm_client=llm,
        storage=MagicMock(),
        rate_limiter=limiter,
    )
    return service, llm


def test_citations_empty_policy_is_404_before_statute_fetch() -> None:
    service, llm = _service()
    service._load_policy_text = AsyncMock(return_value=("", None))
    service._fetch_v4_statute_docs = AsyncMock()
    llm.citation_check = AsyncMock()

    with pytest.raises(ComplianceSuiteServiceError) as exc_info:
        asyncio.run(service.citations(CitationsRequest(policy_document_id="missing-pol")))

    assert exc_info.value.status_code == 404
    assert str(exc_info.value) == "Policy not found or empty."
    service._fetch_v4_statute_docs.assert_not_awaited()
    llm.citation_check.assert_not_awaited()


def test_citations_reference_fallback_and_response_fields() -> None:
    service, llm = _service()
    policy_text = "We delete personal information on request."
    service._load_policy_text = AsyncMock(return_value=(policy_text, "Acme"))
    service._fetch_v4_statute_docs = AsyncMock(
        return_value={
            "CA": [
                {
                    "document_id": 0,
                    "header_text": "§ 1798.105",
                    "subtopic_text": "Zero id falls through to the header.",
                    "_id": "zero-row",
                },
                {
                    "document_id": "",
                    "header_text": "§ 1798.100",
                    "subtopic_text": "Blank id falls through to the header.",
                    "_id": "blank-row",
                },
                {
                    "document_id": False,
                    "header_text": "",
                    "_id": "false-row",
                    "requirement_summary": "False id and blank header use the Mongo id.",
                },
                {
                    "header_text": "§ 1798.110",
                    "subtopic_text": "Missing document_id uses the header, not the Mongo id.",
                    "_id": "header-row",
                },
                {
                    "document_id": "  padded  ",
                    "header_text": "§ ignored",
                    "subtopic_text": "Padded document_id is kept unstripped.",
                    "_id": "padded-row",
                },
            ]
        }
    )
    llm.citation_check = AsyncMock(
        side_effect=[
            {"alignment": True, "statute_excerpt": "zero excerpt"},
            {"statute_excerpt": ""},
            {"alignment": None, "statute_excerpt": None},
            {"alignment": True, "statute_excerpt": "header excerpt"},
            {"alignment": 1, "statute_excerpt": "padded excerpt"},
        ]
    )

    result = asyncio.run(
        service.citations(
            CitationsRequest(policy_document_id="pol-1", applicable_jurisdictions=["CA"])
        )
    )

    refs = [call.kwargs["statute_reference"] for call in llm.citation_check.await_args_list]
    assert refs == ["§ 1798.105", "§ 1798.100", "false-row", "§ 1798.110", "  padded  "]
    assert [item.statute_reference for item in result.citations] == refs
    assert [item.alignment for item in result.citations] == [True, False, False, True, True]
    assert result.summary.aligned == 3
    assert result.summary.not_aligned == 2
    assert [item.statute_excerpt for item in result.citations] == [
        "zero excerpt",
        "",
        None,
        "header excerpt",
        "padded excerpt",
    ]
    assert all(item.policy_chunk_id is None for item in result.citations)
    assert all(item.policy_excerpt == policy_text[:200] for item in result.citations)
    assert result.summary.total_citations == 5
    assert result.company_name == "Acme"
    assert result.applicable_jurisdictions == ["CA"]
