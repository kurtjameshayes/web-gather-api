"""Evaluator coercion for LLM confidence, applied statutes, and remediation.

Open coverage PRs already pin consent overrides, evidence thresholds, JSON
recovery, and the 1.5 confidence clamp. These cases lock the neighboring
type-coercion contracts that still decide the stored compliance label.
"""
from __future__ import annotations

import json
import sys
from typing import Any
from unittest.mock import MagicMock

import pytest

sys.modules.setdefault("sentence_transformers", MagicMock())

from compliance_config import ConfidenceThresholds
from compliance_evaluator import ComplianceEvaluator
from vector_retriever import StatuteCandidate


THRESHOLDS = ConfidenceThresholds(compliant=0.75, non_compliant=0.75)
DEFAULT_REMEDIATION = ["Clarify policy language and align with statutory requirements."]


def _candidate(
    *,
    statute_id: str = "stat-1",
    jurisdiction: str = "CA",
    title: str = "Retention Limits",
    section_id: str = "R-1",
    score: float = 0.9,
) -> StatuteCandidate:
    return StatuteCandidate(
        statute_id=statute_id,
        jurisdiction=jurisdiction,
        title=title,
        section_id=section_id,
        chunk_text="Retention must not exceed three years.",
        score=score,
        chunk_id="chunk-1",
    )


def _payload(**overrides: Any) -> dict[str, Any]:
    payload = {
        "applied_statutes": [{"statute_id": "stat-1", "evidence_score": 0.9}],
        "compliance": "compliant",
        "confidence": 0.9,
        "rationale": "The policy matches the statute.",
        "remediation_suggestions": ["Keep the retention limit."],
    }
    payload.update(overrides)
    return payload


def _evaluate(
    payload: dict[str, Any],
    *,
    candidates: list[StatuteCandidate] | None = None,
    section_text: str = "We retain records for one year.",
):
    evaluator = ComplianceEvaluator(evidence_score_threshold=0.2)
    return evaluator.evaluate(
        section_id="section_1",
        section_text=section_text,
        candidates=candidates if candidates is not None else [_candidate()],
        llm_response_text=json.dumps(payload),
        thresholds=THRESHOLDS,
        explainability=True,
    )


def test_confidence_coerces_numeric_strings_and_booleans() -> None:
    numeric = _evaluate(_payload(confidence="0.9"))
    assert numeric.confidence == 0.9
    assert numeric.compliance == "compliant"

    truthy = _evaluate(_payload(confidence=True))
    assert truthy.confidence == 1.0
    assert truthy.compliance == "compliant"

    falsy = _evaluate(_payload(confidence=False))
    assert falsy.confidence == 0.0
    assert falsy.compliance == "neither"


def test_missing_and_negative_confidence_map_to_neither() -> None:
    missing_payload = _payload()
    del missing_payload["confidence"]
    missing = _evaluate(missing_payload)
    assert missing.confidence == 0.0
    assert missing.compliance == "neither"

    negative = _evaluate(_payload(confidence=-0.4))
    assert negative.confidence == 0.0
    assert negative.compliance == "neither"


def test_confidence_threshold_is_inclusive() -> None:
    at_gate = _evaluate(_payload(confidence=0.75))
    assert at_gate.confidence == 0.75
    assert at_gate.compliance == "compliant"

    below = _evaluate(_payload(confidence=0.749))
    assert below.compliance == "neither"

    non_compliant = _evaluate(_payload(compliance="non_compliant", confidence=0.75))
    assert non_compliant.compliance == "non_compliant"


def test_null_and_non_numeric_confidence_raise() -> None:
    with pytest.raises(TypeError):
        _evaluate(_payload(confidence=None))
    with pytest.raises(ValueError):
        _evaluate(_payload(confidence="high"))


def test_null_compliance_defaults_to_neither_without_invalid_warning() -> None:
    result = _evaluate(_payload(compliance=None))
    assert result.compliance == "neither"
    assert result.warnings == []


def test_unknown_applied_statute_keeps_payload_fields() -> None:
    result = _evaluate(
        _payload(
            applied_statutes=[
                {
                    "statute_id": "missing",
                    "jurisdiction": "VA",
                    "title": "Keep Title",
                    "section_id": "S-9",
                    "matched_span": "span",
                    "evidence_score": 0.8,
                }
            ]
        )
    )
    assert result.applied_statutes == [
        {
            "statute_id": "missing",
            "jurisdiction": "VA",
            "title": "Keep Title",
            "section_id": "S-9",
            "matched_span": "span",
            "evidence_score": 0.8,
        }
    ]
    assert result.compliance == "compliant"


def test_blank_applied_fields_fall_back_except_whitespace_section_id() -> None:
    result = _evaluate(
        _payload(
            applied_statutes=[
                {
                    "statute_id": "stat-1",
                    "jurisdiction": "",
                    "title": None,
                    "section_id": "  ",
                    "matched_span": "",
                    "evidence_score": "",
                }
            ]
        )
    )
    applied = result.applied_statutes[0]
    assert applied["jurisdiction"] == "CA"
    assert applied["title"] == "Retention Limits"
    assert applied["section_id"] == "  "
    assert applied["matched_span"] == ""
    assert applied["evidence_score"] == 0.9


def test_numeric_string_evidence_score_is_coerced() -> None:
    result = _evaluate(
        _payload(applied_statutes=[{"statute_id": "stat-1", "evidence_score": "0.55"}])
    )
    assert result.applied_statutes[0]["evidence_score"] == 0.55
    assert result.compliance == "compliant"


def test_duplicate_candidate_ids_use_the_last_candidate() -> None:
    first = _candidate(statute_id="dup", jurisdiction="CA", title="First", score=0.3)
    second = _candidate(statute_id="dup", jurisdiction="VA", title="Second", score=0.8)
    result = _evaluate(
        _payload(applied_statutes=[{"statute_id": "dup"}]),
        candidates=[first, second],
    )
    applied = result.applied_statutes[0]
    assert applied["jurisdiction"] == "VA"
    assert applied["title"] == "Second"
    assert applied["evidence_score"] == 0.8


def test_blank_statute_id_does_not_match_a_candidate() -> None:
    result = _evaluate(_payload(applied_statutes=[{"statute_id": "  "}]))
    applied = result.applied_statutes[0]
    assert applied["statute_id"] == ""
    assert applied["jurisdiction"] == ""
    assert applied["title"] == ""
    assert applied["evidence_score"] == 0.0
    assert result.compliance == "neither"
    assert "Low retrieval evidence score; marked as neither." in result.warnings


def test_string_applied_statute_item_raises() -> None:
    with pytest.raises(AttributeError):
        _evaluate(_payload(applied_statutes=["stat-1"]))


def test_remediation_filters_blanks_and_iterates_a_bare_string() -> None:
    blank = _evaluate(_payload(remediation_suggestions=["  ", ""]))
    assert blank.remediation_suggestions == DEFAULT_REMEDIATION

    bare = _evaluate(_payload(remediation_suggestions="fix it"))
    assert bare.remediation_suggestions == ["f", "i", "x", "i", "t"]
