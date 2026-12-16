"""Regression tests for ComplianceSuiteService.drift_check alert selection."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from compliance_config import load_config
from compliance_suite_schemas import (
    DriftCheckRequest,
    GapAnalysisResponse,
    GapItem,
    GapSummary,
    HealthScoreResponse,
)
from compliance_suite_service import ComplianceSuiteService, ComplianceSuiteServiceError


STORED_CHECKPOINT = datetime(2024, 5, 1, 12, 0, tzinfo=timezone.utc)
STORED_CHECKPOINT_ISO = "2024-05-01T12:00:00+00:00"


def _config():
    config = load_config()
    config.compliance_database = "privacy-compliance"
    config.statute_database = "statute-db"
    config.default_jurisdictions = ["CA", "VA"]
    config.statute_index_version_field = "indexed_at"
    config.statute_jurisdiction_field = "jurisdiction"
    config.statute_sub_topic_embeddings_collection = "statute_sub_topic_embeddings"
    return config


def _gap(policy_id: str, items: list[GapItem], company: str = "Acme") -> GapAnalysisResponse:
    return GapAnalysisResponse(
        policy_document_id=policy_id,
        company_name=company,
        applicable_jurisdictions=["CA"],
        analyzed_at="2026-03-01T00:00:00+00:00",
        gaps=items,
        summary=GapSummary(),
    )


def _item(summary: str, status: str, statute: str, jurisdiction: str = "CA") -> GapItem:
    return GapItem(
        jurisdiction=jurisdiction,
        statute_reference=statute,
        requirement_summary=summary,
        status=status,
    )


def _prior(score: int, gaps: list[dict]) -> dict:
    return {"privacy_health_score": score, "gaps": gaps}


def _prior_gap(summary: str, statute: str, status: str = "missing") -> dict:
    return {
        "jurisdiction": "CA",
        "requirement_summary": summary,
        "statute_reference": statute,
        "status": status,
    }


class _Harness:
    def __init__(self, chunks: list[dict] | None = None) -> None:
        self.chunks = chunks if chunks is not None else []
        self.find_calls: list[tuple] = []
        self.gap_requests = []
        self.health_ids: list[str] = []
        self.statute_coll = MagicMock()
        self.statute_coll.find.side_effect = self._find
        mongo = MagicMock()
        mongo.__getitem__.side_effect = self._db
        self.storage = MagicMock()
        self.storage.get_last_drift_check_at = AsyncMock(return_value=STORED_CHECKPOINT)
        self.storage.list_policy_document_ids = AsyncMock(return_value=[])
        self.storage.get_last_compliance_result = AsyncMock(return_value=None)
        self.storage.write_compliance_alert = AsyncMock()
        self.storage.set_last_drift_check_at = AsyncMock()
        self.v4 = MagicMock()
        self.v4.run = AsyncMock(side_effect=self._run_gap)
        self.limiter = MagicMock()
        self.limiter.allow = AsyncMock(return_value=True)
        self.responses: dict[str, GapAnalysisResponse] = {}
        self.scores: dict[str, int] = {}
        self.prior_results: dict[str, dict | None] = {}
        self.gap_error_ids: set[str] = set()
        self.service = ComplianceSuiteService(
            mongo_client=mongo,
            config=_config(),
            retriever=MagicMock(),
            llm_client=MagicMock(),
            storage=self.storage,
            rate_limiter=self.limiter,
            gap_analysis_v4_service=self.v4,
        )
        self.service.health_score = AsyncMock(side_effect=self._health)

    def _db(self, name: str):
        assert name == "statute-db"
        db = MagicMock()

        def _coll(coll_name: str):
            assert coll_name == "statute_sub_topic_embeddings"
            return self.statute_coll

        db.__getitem__.side_effect = _coll
        return db

    def _find(self, query, projection=None):
        self.find_calls.append((query, projection))
        return list(self.chunks)

    async def _run_gap(self, req):
        self.gap_requests.append(req)
        if req.policy_document_id in self.gap_error_ids:
            raise RuntimeError("gap failed")
        return self.responses[req.policy_document_id]

    async def _health(self, req):
        self.health_ids.append(req.policy_document_id)
        return HealthScoreResponse(
            policy_document_id=req.policy_document_id,
            privacy_health_score=self.scores[req.policy_document_id],
            analyzed_at="2026-03-01T00:00:00+00:00",
        )

    def prior_for(self, policy_id: str):
        if policy_id not in self.prior_results:
            return None
        return self.prior_results[policy_id]

    def wire_priors(self) -> None:
        self.storage.get_last_compliance_result = AsyncMock(side_effect=self.prior_for)


def _run(coro):
    return asyncio.run(coro)


def test_drift_alerts_on_missing_conflict_or_score_drop() -> None:
    """Only missing/conflict additions and a falling score write an alert."""
    harness = _Harness(
        chunks=[
            {"jurisdiction": "CA"},
            {"jurisdiction": ""},
            {"jurisdiction": None},
            {"jurisdiction": "CA"},
            {"jurisdiction": 0},
            {"jurisdiction": "NY"},
        ]
    )
    harness.responses = {
        "p-new": _gap(
            "p-new",
            [
                _item("Kept", "addressed", "S-kept"),
                _item("Dup", "missing", "FIRST"),
                _item("Dup", "missing", "SECOND"),
                _item("Fresh missing", "missing", "S-miss"),
                _item("Fresh conflict", "conflict", "S-conf"),
                _item("Fresh partial", "partial", "S-part"),
                _item("Fresh ambiguous", "ambiguous", "S-amb"),
            ],
        ),
        "p-drop": _gap("p-drop", [_item("Stable", "missing", "S-stable")]),
        "p-resolved": _gap("p-resolved", []),
        "p-partial": _gap("p-partial", [_item("Only partial", "partial", "S-part")]),
        "p-addressed": _gap("p-addressed", [_item("Only addressed", "addressed", "S-addr")]),
        "p-none": _gap("p-none", [_item("Unseen", "missing", "S-unseen")]),
    }
    harness.scores = {
        "p-new": 90,
        "p-drop": 70,
        "p-resolved": 90,
        "p-partial": 80,
        "p-addressed": 80,
    }
    harness.prior_results = {
        "p-new": _prior(
            80,
            [_prior_gap("Kept", "S-kept"), _prior_gap("Gone", "S-gone", "conflict")],
        ),
        "p-drop": _prior(80, [_prior_gap("Stable", "S-stable")]),
        "p-resolved": _prior(70, [_prior_gap("Gone", "S-gone")]),
        "p-partial": _prior(80, []),
        "p-addressed": _prior(80, []),
        "p-error": _prior(80, []),
        "p-none": None,
    }
    harness.gap_error_ids.add("p-error")
    harness.wire_priors()
    policy_ids = [
        "p-new",
        "p-drop",
        "p-resolved",
        "p-partial",
        "p-addressed",
        "p-error",
        "p-none",
    ]

    result = _run(
        harness.service.drift_check(DriftCheckRequest(policy_document_ids=policy_ids))
    )

    assert result.policies_checked == 7
    assert result.alerts_written == 2
    assert [alert.policy_document_id for alert in result.alerts] == ["p-new", "p-drop"]
    assert harness.health_ids == ["p-new", "p-drop", "p-resolved", "p-partial", "p-addressed"]
    assert [req.policy_document_id for req in harness.gap_requests] == policy_ids
    assert all(req.applicable_jurisdictions == ["CA", "NY"] for req in harness.gap_requests)
    harness.storage.list_policy_document_ids.assert_not_called()
    harness.storage.set_last_drift_check_at.assert_awaited_once()

    assert harness.find_calls == [
        (
            {"indexed_at": {"$gt": STORED_CHECKPOINT_ISO}},
            {"jurisdiction": 1, "_id": 1},
        )
    ]

    new_alert = result.alerts[0]
    assert new_alert.trigger == "new_statute_indexed"
    assert new_alert.company_name == "Acme"
    assert new_alert.affected_jurisdictions == ["CA", "NY"]
    assert new_alert.previous_score == 80
    assert new_alert.current_score == 90
    assert new_alert.score_delta == 10
    assert {(item.requirement_summary, item.statute_reference) for item in new_alert.new_gaps} == {
        ("Dup", "SECOND"),
        ("Fresh missing", "S-miss"),
        ("Fresh conflict", "S-conf"),
    }
    assert [(item.requirement_summary, item.statute_reference) for item in new_alert.resolved_gaps] == [
        ("Gone", "S-gone")
    ]

    drop_alert = result.alerts[1]
    assert drop_alert.new_gaps == []
    assert drop_alert.resolved_gaps == []
    assert drop_alert.previous_score == 80
    assert drop_alert.current_score == 70
    assert drop_alert.score_delta == -10

    stored = [call.args[0] for call in harness.storage.write_compliance_alert.await_args_list]
    assert [doc["policy_document_id"] for doc in stored] == ["p-new", "p-drop"]
    assert stored[0]["affected_jurisdictions"] == ["CA", "NY"]
    assert stored[0]["trigger"] == "new_statute_indexed"
    assert stored[0]["type"] == "regulatory_drift"
    assert {item["requirement_summary"] for item in stored[0]["new_gaps"]} == {
        "Dup",
        "Fresh missing",
        "Fresh conflict",
    }
    assert stored[1]["score_delta"] == -10
    assert stored[1]["new_gaps"] == []


def test_full_rebaseline_ignores_since_and_splits_jurisdiction_lists() -> None:
    """A rebaseline does not scan new statute chunks and does not apply since."""
    harness = _Harness(chunks=[{"jurisdiction": "NY"}])
    harness.responses = {"p-1": _gap("p-1", [_item("Brand new", "missing", "S-new")])}
    harness.scores = {"p-1": 80}
    harness.prior_results = {"p-1": _prior(80, [])}
    harness.wire_priors()

    result = _run(
        harness.service.drift_check(
            DriftCheckRequest(
                policy_document_ids=["p-1"],
                since="2026-06-01T00:00:00Z",
                full_rebaseline=True,
            )
        )
    )

    assert harness.find_calls == []
    assert harness.gap_requests[0].applicable_jurisdictions == ["CA", "VA"]
    assert result.alerts_written == 1
    assert result.alerts[0].affected_jurisdictions == ["CA"]
    stored = harness.storage.write_compliance_alert.await_args.args[0]
    assert stored["affected_jurisdictions"] == []
    assert stored["new_gaps"][0]["requirement_summary"] == "Brand new"
    harness.storage.set_last_drift_check_at.assert_awaited_once()


def test_invalid_since_keeps_stored_checkpoint() -> None:
    harness = _Harness()
    harness.responses = {"p-1": _gap("p-1", [])}
    harness.prior_results = {"p-1": None}
    harness.wire_priors()

    result = _run(
        harness.service.drift_check(
            DriftCheckRequest(policy_document_ids=["p-1"], since="not-a-date")
        )
    )

    assert result.policies_checked == 1
    assert result.alerts_written == 0
    assert harness.health_ids == []
    assert harness.find_calls == [
        (
            {"indexed_at": {"$gt": STORED_CHECKPOINT_ISO}},
            {"jurisdiction": 1, "_id": 1},
        )
    ]
    harness.storage.set_last_drift_check_at.assert_awaited_once()


def test_valid_since_replaces_stored_checkpoint() -> None:
    harness = _Harness()
    harness.responses = {"p-1": _gap("p-1", [])}
    harness.prior_results = {"p-1": None}
    harness.wire_priors()

    _run(
        harness.service.drift_check(
            DriftCheckRequest(policy_document_ids=["p-1"], since="2026-06-01T00:00:00Z")
        )
    )

    assert harness.find_calls == [
        (
            {"indexed_at": {"$gt": "2026-06-01T00:00:00+00:00"}},
            {"jurisdiction": 1, "_id": 1},
        )
    ]


def test_empty_policy_id_list_uses_compliance_db_and_caps_at_50() -> None:
    harness = _Harness()
    harness.storage.get_last_drift_check_at = AsyncMock(return_value=None)
    ids = [f"p-{index}" for index in range(51)]
    harness.storage.list_policy_document_ids = AsyncMock(return_value=ids)
    for policy_id in ids:
        harness.responses[policy_id] = _gap(policy_id, [])
        harness.prior_results[policy_id] = None
    harness.wire_priors()

    result = _run(harness.service.drift_check(DriftCheckRequest(policy_document_ids=[])))

    assert result.policies_checked == 50
    assert result.alerts_written == 0
    assert [req.policy_document_id for req in harness.gap_requests] == ids[:50]
    assert harness.gap_requests[0].applicable_jurisdictions == ["CA", "VA"]
    harness.storage.list_policy_document_ids.assert_awaited_once_with("privacy-compliance")
    assert harness.find_calls == []
    harness.storage.set_last_drift_check_at.assert_awaited_once()


def test_alert_write_failure_stops_before_checkpoint() -> None:
    harness = _Harness()
    harness.storage.get_last_drift_check_at = AsyncMock(return_value=None)
    harness.responses = {
        "p-1": _gap("p-1", [_item("Brand new", "missing", "S-new")]),
        "p-2": _gap("p-2", [_item("Also new", "missing", "S-2")]),
    }
    harness.scores = {"p-1": 80, "p-2": 80}
    harness.prior_results = {"p-1": _prior(80, []), "p-2": _prior(80, [])}
    harness.wire_priors()
    harness.storage.write_compliance_alert = AsyncMock(side_effect=RuntimeError("disk full"))

    with pytest.raises(RuntimeError, match="disk full"):
        _run(
            harness.service.drift_check(
                DriftCheckRequest(policy_document_ids=["p-1", "p-2"])
            )
        )

    assert [req.policy_document_id for req in harness.gap_requests] == ["p-1"]
    harness.storage.set_last_drift_check_at.assert_not_called()


def test_rate_limit_stops_before_checkpoint_lookup() -> None:
    harness = _Harness(chunks=[{"jurisdiction": "NY"}])
    harness.limiter.allow = AsyncMock(return_value=False)

    with pytest.raises(ComplianceSuiteServiceError) as exc_info:
        _run(harness.service.drift_check(DriftCheckRequest(policy_document_ids=["p-1"])))

    assert exc_info.value.status_code == 429
    assert str(exc_info.value) == "Rate limit exceeded"
    harness.storage.get_last_drift_check_at.assert_not_called()
    harness.statute_coll.find.assert_not_called()
    harness.v4.run.assert_not_called()
