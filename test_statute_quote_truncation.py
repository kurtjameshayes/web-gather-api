"""Statute-quote truncation shared by gap analysis v3, v4, and the compliance suite.

`truncate_at_sentence` treats every `.`, `!`, and `?` inside the window as a
sentence boundary. A period inside a citation such as `1798.100` therefore ends
the stored quote when the real sentence ends past the cap. Chunk splitting uses
a different rule (period followed by whitespace) and is not this contract.
"""
from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from compliance_config import load_config
from compliance_suite_schemas import GapAnalysisRequest
from compliance_utils import truncate_at_sentence
from gap_analysis_service_v4 import GapAnalysisServiceV4


def test_cuts_at_the_last_sentence_mark_inside_the_window() -> None:
    text = "Keep this sentence. Drop the rest of the policy language."
    assert truncate_at_sentence(text, 24) == "Keep this sentence."
    # A window that ends on the period still includes it.
    assert truncate_at_sentence("Hello. World is longer", 6) == "Hello."
    # The rightmost of `.`, `!`, and `?` wins.
    assert truncate_at_sentence("Stop! Go? Done later than the window allows here.", 12) == "Stop! Go?"


def test_citation_period_ends_the_quote_when_the_sentence_is_past_the_cap() -> None:
    text = "See § 1798.100 for the right to know about collection."
    assert truncate_at_sentence(text, 16) == "See § 1798."
    assert "100" not in truncate_at_sentence(text, 30)


def test_no_sentence_mark_is_a_hard_cut_without_an_ellipsis() -> None:
    assert truncate_at_sentence("abcdefghijklmnopqrstuvwxyz", 10) == "abcdefghij"
    assert truncate_at_sentence("abcdef    ghij", 8) == "abcdef"
    # A later period is not visible to the window.
    assert truncate_at_sentence("No punct here but later. Done.", 12) == "No punct her"
    # Newlines are not boundaries.
    assert truncate_at_sentence("Stop\nGo now and keep going past the limit", 16) == "Stop\nGo now and"


def test_ellipsis_and_a_leading_period_count_as_boundaries() -> None:
    assert truncate_at_sentence("Wait... Next sentence is long enough to pass the cap easily.", 10) == "Wait..."
    assert truncate_at_sentence(".Hidden later text that is long", 4) == "."
    assert truncate_at_sentence("  Hello. World continues well past the cap.", 12) == "Hello."


def test_short_text_and_non_positive_caps_stay_intact() -> None:
    assert truncate_at_sentence("  Hi.  ", 100) == "  Hi.  "
    assert truncate_at_sentence("Hello.", 0) == "Hello."
    assert truncate_at_sentence("Hello.", -3) == "Hello."
    assert truncate_at_sentence("", 10) == ""


def _v4_service(
    statute_docs: list[dict[str, Any]],
    llm_result: dict[str, Any],
    *,
    max_statute_quote_chars: int = 300,
) -> tuple[GapAnalysisServiceV4, MagicMock]:
    config = load_config()
    config.adaptive_feedback_enabled = False
    config.max_statute_quote_chars = max_statute_quote_chars

    collections: dict[str, MagicMock] = {}

    def get_coll(name: str) -> MagicMock:
        collections.setdefault(name, MagicMock())
        return collections[name]

    database = MagicMock()
    database.__getitem__.side_effect = get_coll
    mongo = MagicMock()
    mongo.__getitem__.return_value = database

    get_coll(config.policies_collection).find_one.return_value = {
        "document_id": "pol-1",
        "text": "We collect personal information.",
        "company_name": "Acme",
    }
    legal = get_coll(config.policy_legal_embeddings_collection)
    legal.count_documents.return_value = 1
    legal.find.return_value = [{"chunk_text": "We collect personal information."}]
    get_coll(config.category_mapping_collection).find.return_value = [
        {
            "statute_category": "consumer_rights",
            "policy_categories": ["privacy_notice"],
            "sub_topic": None,
        }
    ]

    def statute_find(query: dict[str, Any], projection: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        if isinstance(query.get("category"), dict):
            return []
        return statute_docs

    get_coll(config.statute_sub_topic_embeddings_collection).find.side_effect = statute_find

    llm = MagicMock()
    llm.gap_check_v4 = AsyncMock(return_value=llm_result)
    limiter = MagicMock()
    limiter.allow = AsyncMock(return_value=True)
    service = GapAnalysisServiceV4(mongo, config, llm, limiter, critic=None)
    return service, llm


def _run(service: GapAnalysisServiceV4):
    request = GapAnalysisRequest(
        policy_document_id="pol-1",
        applicable_jurisdictions=["CA"],
        save_results=False,
    )
    return asyncio.run(service.run(request))


def test_v4_keeps_a_long_model_summary_and_cuts_the_model_quote_at_the_configured_cap() -> None:
    model_summary = "  Keep the model summary. " + ("Y" * 400)
    statute = "Short statutory text without relying on the fallback cut."
    service, llm = _v4_service(
        [
            {
                "_id": "s1",
                "category": "consumer_rights",
                "document_id": "doc-1",
                "header_text": "",
                "subtopic_text": statute,
                "requirement_summary": "Doc summary that must not replace the model text.",
                "jurisdiction": "CA",
            }
        ],
        {
            "status": "missing",
            "requirement_summary": model_summary,
            "statute_quote": "Keep this sentence. Drop the rest of the policy language.",
            "confidence": "low",
        },
        max_statute_quote_chars=24,
    )

    gap = _run(service).gaps[0]

    assert gap.requirement_summary == model_summary.strip()
    assert len(gap.requirement_summary) > 350
    assert gap.statute_quote == "Keep this sentence."
    assert gap.statute_chunk_text == statute
    assert llm.gap_check_v4.await_args.kwargs["statutory_requirement"] == statute


def test_v4_fallback_quote_stops_at_the_citation_period_and_the_summary_uses_350() -> None:
    # Period in `1798.100` is index 32. The next sentence ends at index 320,
    # inside the 350-character summary window and past the 300-character quote cap.
    prefix = "Disclose categories under § 1798.100 "
    statute = prefix + ("x" * (320 - len(prefix))) + ". Consumers may request this disclosure later."
    service, llm = _v4_service(
        [
            {
                "_id": "s1",
                "category": "consumer_rights",
                "document_id": "doc-1",
                "header_text": "",
                "subtopic_text": statute,
                "jurisdiction": "CA",
            }
        ],
        {"status": "missing", "confidence": "low"},
    )

    gap = _run(service).gaps[0]

    assert llm.gap_check_v4.await_args.kwargs["statutory_requirement"] == statute
    assert gap.statute_chunk_text == statute
    assert gap.statute_quote == "Disclose categories under § 1798."
    assert gap.requirement_summary == statute[:321]
    assert gap.requirement_summary.endswith(".")
    assert "Consumers may request" not in gap.requirement_summary
    assert "xxx" not in gap.statute_quote


def test_v4_whitespace_model_fields_do_not_fall_through_the_same_way() -> None:
    """A whitespace quote strips to None. A whitespace summary is truthy, so it blocks the document summary and is stored blank."""
    statute_doc = {
        "_id": "s1",
        "category": "consumer_rights",
        "document_id": "doc-1",
        "header_text": "§ 1798.100",
        "subtopic_text": "Body of the requirement.",
        "requirement_summary": "Doc summary.",
        "jurisdiction": "CA",
    }
    blank_service, _llm = _v4_service(
        [statute_doc],
        {
            "status": "missing",
            "requirement_summary": "   ",
            "statute_quote": "  \n  ",
            "confidence": "high",
        },
    )
    blank_gap = _run(blank_service).gaps[0]
    assert blank_gap.statute_quote is None
    assert blank_gap.requirement_summary == ""
    assert blank_gap.statute_reference == "§ 1798.100"

    omitted_service, _llm = _v4_service(
        [statute_doc],
        {"status": "missing", "confidence": "high"},
    )
    omitted_gap = _run(omitted_service).gaps[0]
    assert omitted_gap.requirement_summary == "Doc summary."
    assert omitted_gap.statute_quote == "§ 1798.100\n\nBody of the requirement."
