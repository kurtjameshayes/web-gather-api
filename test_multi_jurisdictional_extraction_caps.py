"""Caps and match rules for multi-jurisdictional requirement extraction.

`multi_jurisdictional` decides which statute text is eligible for the
strictest-denominator comparison before any LLM strictness call:

- each jurisdiction keeps only its first 10 statute documents, and a blank
  document still consumes one of those slots
- each document contributes only its first 3 requirements
- only the first 5 canonical ids are compared
- a canonical id matches the concatenation of label and description with no
  separator, and the first match wins
- the description forwarded to strictness is the description field, including
  when that field is empty and the label was what matched
"""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

from compliance_config import load_config
from compliance_suite_schemas import MultiJurisdictionalRequest
from compliance_suite_service import ComplianceSuiteService


def _service() -> ComplianceSuiteService:
    config = load_config()
    config.canonical_requirement_ids = [
        "right_to_know",
        "right_to_delete",
        "opt_out_of_sale",
        "data_minimization",
        "security_duties",
        "access_request",
    ]
    rate_limiter = MagicMock()
    rate_limiter.allow = AsyncMock(return_value=True)
    llm_client = MagicMock()
    llm_client.requirement_extraction = AsyncMock(return_value={"requirements": []})
    llm_client.strictness_comparison = AsyncMock(
        return_value={
            "strictest_jurisdiction": "CA",
            "strictest_description": "Disclose the split phrase.",
        }
    )
    return ComplianceSuiteService(
        mongo_client=MagicMock(),
        config=config,
        retriever=MagicMock(),
        llm_client=llm_client,
        storage=MagicMock(),
        rate_limiter=rate_limiter,
    )


def test_extraction_window_drops_later_docs_requirements_and_canonical_ids() -> None:
    """Blank docs consume the 10-doc window, and later rows never reach strictness."""
    service = _service()
    blank = {"header_text": "   ", "subtopic_text": "  "}
    service._fetch_v4_statute_docs = AsyncMock(
        return_value={
            "CA": [blank] * 9
            + [{"header_text": "KEEP_DOC"}]
            + [{"header_text": "ELEVENTH_DOC_TEXT"}],
            "VA": [{"requirement_summary": "VA_DOC"}],
        }
    )
    service._llm_client.requirement_extraction = AsyncMock(
        side_effect=[
            {
                "requirements": [
                    {"label": "right to kn", "description": "ow categories"},
                    {"label": "noise", "description": "nothing"},
                    {"label": "access request", "description": "sixth canonical text"},
                    {"label": "right to delete", "description": "DROPPED_FOURTH_REQUIREMENT"},
                ]
            },
            {
                "requirements": [
                    {"label": "unrelated", "description": "weather"},
                ]
            },
        ]
    )

    result = asyncio.run(
        service.multi_jurisdictional(
            MultiJurisdictionalRequest(applicable_jurisdictions=["CA", "VA"])
        )
    )

    assert service._llm_client.requirement_extraction.await_count == 2
    extracted = [
        call.args[0] for call in service._llm_client.requirement_extraction.await_args_list
    ]
    assert extracted == ["KEEP_DOC", "VA_DOC"]
    assert "ELEVENTH_DOC_TEXT" not in extracted

    assert service._llm_client.strictness_comparison.await_count == 1
    compared_id, compared_rows = service._llm_client.strictness_comparison.await_args.args
    assert compared_id == "right_to_know"
    assert compared_rows == [
        {"jurisdiction": "CA", "description": "ow categories"},
    ]

    assert len(result.strictest_common_denominator) == 1
    item = result.strictest_common_denominator[0]
    assert item.canonical_requirement_id == "right_to_know"
    assert item.label == "Right To Know"
    assert item.strictest_jurisdiction == "CA"
    assert item.strictest_description == "Disclose the split phrase."
    assert item.all_jurisdictions == ["CA", "VA"]
    assert item.policy_alignment == "not_provided"
    assert result.conflicts_between_jurisdictions == []


def test_empty_description_matches_on_the_label_but_is_forwarded_blank() -> None:
    """The label can satisfy the canonical phrase while strictness still sees ''."""
    service = _service()
    service._config.canonical_requirement_ids = ["right_to_delete"]
    service._fetch_v4_statute_docs = AsyncMock(
        return_value={
            "CA": [
                {
                    "header_text": "Cal. Civ. Code § 1798.105",
                    "subtopic_text": "A consumer may request deletion.",
                }
            ]
        }
    )
    service._llm_client.requirement_extraction = AsyncMock(
        return_value={
            "requirements": [
                {"label": "right to delete", "description": ""},
                {"label": "right to delete", "description": "LATER_DESCRIPTION"},
            ]
        }
    )

    result = asyncio.run(
        service.multi_jurisdictional(
            MultiJurisdictionalRequest(applicable_jurisdictions=["CA"])
        )
    )

    service._llm_client.requirement_extraction.assert_awaited_once_with(
        "Cal. Civ. Code § 1798.105\n\nA consumer may request deletion."
    )
    compared_id, compared_rows = service._llm_client.strictness_comparison.await_args.args
    assert compared_id == "right_to_delete"
    assert compared_rows == [{"jurisdiction": "CA", "description": ""}]
    assert result.strictest_common_denominator[0].label == "Right To Delete"
    assert result.conflicts_between_jurisdictions == []
