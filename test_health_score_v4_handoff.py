"""Health-score handoff into v4 gap analysis.

Prior health-score tests stubbed the v4 service, so they did not pin which
request fields are forwarded, that v4 errors stay unwrapped, or that the
health-score route turns those errors into HTTP 500.
"""
from __future__ import annotations

import asyncio
from typing import Any, List, Optional
from unittest.mock import AsyncMock, MagicMock, patch

from flask import Flask

import compliance_routes
from compliance_config import load_config
from compliance_routes import compliance_bp
from compliance_suite_schemas import (
    GapAnalysisResponse,
    GapItem,
    GapSummary,
    HealthScoreRequest,
    ReportRequest,
)
from compliance_suite_service import ComplianceSuiteService, ComplianceSuiteServiceError
from gap_analysis_service_v4 import GapAnalysisServiceV4, GapAnalysisServiceV4Error
from rate_limiter import RateLimiter


def _gap_response(
    gaps: Optional[List[GapItem]] = None,
    *,
    jurisdictions: Optional[List[str]] = None,
) -> GapAnalysisResponse:
    items = gaps if gaps is not None else [
        GapItem(
            jurisdiction="CA",
            statute_reference="ref",
            requirement_summary="Must disclose sale",
            status="addressed",
        )
    ]
    return GapAnalysisResponse(
        policy_document_id="pol-1",
        company_name="Acme",
        applicable_jurisdictions=jurisdictions or ["CA"],
        analyzed_at="2026-03-21T00:00:00+00:00",
        gaps=items,
        summary=GapSummary(total_requirements=len(items), addressed=len(items)),
    )


class _Limiter:
    def __init__(self, outcomes: List[bool]) -> None:
        self.outcomes = list(outcomes)
        self.calls = 0

    async def allow(self) -> bool:
        self.calls += 1
        if not self.outcomes:
            return True
        return self.outcomes.pop(0)


class _V4:
    def __init__(self, response: Optional[GapAnalysisResponse] = None, error: Optional[Exception] = None) -> None:
        self.response = response
        self.error = error
        self.requests: List[Any] = []

    async def run(self, req: Any) -> GapAnalysisResponse:
        self.requests.append(req)
        if self.error is not None:
            raise self.error
        assert self.response is not None
        return self.response


def _suite(
    *,
    v4: Any,
    limiter: Any,
    storage: Optional[MagicMock] = None,
) -> ComplianceSuiteService:
    store = storage or MagicMock()
    store.write_compliance_result = AsyncMock(return_value="stored")
    return ComplianceSuiteService(
        mongo_client=object(),
        config=load_config(),
        retriever=object(),
        llm_client=object(),
        storage=store,
        rate_limiter=limiter,
        gap_analysis_v4_service=v4,
    )


def test_health_score_forwards_corpus_fields_and_omits_gap_filters() -> None:
    """database, collection, jurisdictions, and save_results reach v4.

    num_rows and statute_document_id stay unset, so a health score always
    asks v4 for the full mapped statute set. run_async stays at the schema
    default because health_score calls v4.run directly.
    """
    v4 = _V4(_gap_response())
    limiter = _Limiter([True])
    service = _suite(v4=v4, limiter=limiter)

    response = asyncio.run(
        service.health_score(
            HealthScoreRequest(
                policy_document_id="pol-1",
                applicable_jurisdictions=["VA", "CO"],
                database="tenant-db",
                policy_collection="other-policies",
                save_results=True,
            )
        )
    )

    assert response.privacy_health_score == 100
    assert len(v4.requests) == 1
    forwarded = v4.requests[0]
    assert forwarded.policy_document_id == "pol-1"
    assert forwarded.applicable_jurisdictions == ["VA", "CO"]
    assert forwarded.database == "tenant-db"
    assert forwarded.policy_collection == "other-policies"
    assert forwarded.save_results is True
    assert forwarded.num_rows is None
    assert forwarded.statute_document_id is None
    assert forwarded.policy_document_ids is None
    assert forwarded.run_async is True
    assert limiter.calls == 1


def test_health_score_forwards_empty_jurisdiction_list() -> None:
    """An empty list is forwarded as-is. v4 later treats it as missing."""
    v4 = _V4(_gap_response())
    service = _suite(v4=v4, limiter=_Limiter([True]))

    asyncio.run(
        service.health_score(
            HealthScoreRequest(
                policy_document_id="pol-1",
                applicable_jurisdictions=[],
                save_results=False,
            )
        )
    )

    assert v4.requests[0].applicable_jurisdictions == []
    assert v4.requests[0].database is None
    assert v4.requests[0].policy_collection is None
    assert v4.requests[0].save_results is False


def test_health_score_propagates_v4_not_found_unwrapped() -> None:
    """A missing policy stays GapAnalysisServiceV4Error, not a suite error."""
    v4 = _V4(error=GapAnalysisServiceV4Error("Policy not found: pol-1", status_code=404))
    service = _suite(v4=v4, limiter=_Limiter([True]))

    try:
        asyncio.run(service.health_score(HealthScoreRequest(policy_document_id="pol-1")))
    except GapAnalysisServiceV4Error as exc:
        assert exc.status_code == 404
        assert str(exc) == "Policy not found: pol-1"
    except ComplianceSuiteServiceError as exc:
        raise AssertionError(f"v4 error was wrapped: {exc}") from exc
    else:
        raise AssertionError("expected GapAnalysisServiceV4Error")


def test_shared_limiter_lets_health_score_start_then_v4_rejects() -> None:
    """Health score and v4 each consume a token from the same limiter.

    One remaining token lets health_score pass its own check. The nested v4
    run then raises Rate limit exceeded.
    """
    limiter = _Limiter([True, False])
    config = load_config()
    v4 = GapAnalysisServiceV4(
        mongo_client=MagicMock(),
        config=config,
        llm_client=MagicMock(),
        rate_limiter=limiter,
    )
    service = _suite(v4=v4, limiter=limiter)

    try:
        asyncio.run(service.health_score(HealthScoreRequest(policy_document_id="pol-1")))
    except GapAnalysisServiceV4Error as exc:
        assert exc.status_code == 429
        assert str(exc) == "Rate limit exceeded"
    else:
        raise AssertionError("expected GapAnalysisServiceV4Error")

    assert limiter.calls == 2


def test_health_score_route_maps_v4_not_found_to_500() -> None:
    """POST /health-score does not copy a v4 status_code onto the response."""
    config = load_config()
    config.auth_required = False
    suite = MagicMock()
    suite.health_score = AsyncMock(
        side_effect=GapAnalysisServiceV4Error("Policy not found: pol-1", status_code=404)
    )

    with patch.object(compliance_routes, "_config", config), patch(
        "compliance_routes._get_suite_service", return_value=suite
    ):
        app = Flask(__name__)
        app.register_blueprint(compliance_bp, url_prefix="/api/compliance")
        client = app.test_client()
        response = client.post(
            "/api/compliance/health-score",
            json={"policy_document_id": "pol-1", "run_async": False},
        )

    assert response.status_code == 500
    body = response.get_json()
    assert body == {"error": "Internal server error"}
    assert "Policy not found" not in response.get_data(as_text=True)
    suite.health_score.assert_awaited_once()


def test_health_score_route_maps_v4_rate_limit_to_500() -> None:
    """A nested v4 429 is also an opaque 500 on the health-score route."""
    config = load_config()
    config.auth_required = False
    suite = MagicMock()
    suite.health_score = AsyncMock(
        side_effect=GapAnalysisServiceV4Error("Rate limit exceeded", status_code=429)
    )

    with patch.object(compliance_routes, "_config", config), patch(
        "compliance_routes._get_suite_service", return_value=suite
    ):
        app = Flask(__name__)
        app.register_blueprint(compliance_bp, url_prefix="/api/compliance")
        client = app.test_client()
        response = client.post(
            "/api/compliance/health-score",
            json={"policy_document_id": "pol-1", "run_async": False},
        )

    assert response.status_code == 500
    assert response.get_json() == {"error": "Internal server error"}


def test_report_run_now_runs_v4_again_inside_health_score() -> None:
    """run_now scores gaps once, then health_score runs v4 a second time."""
    v4 = _V4(_gap_response())
    limiter = _Limiter([True])
    storage = MagicMock()
    storage.write_compliance_result = AsyncMock(return_value="stored")
    storage.get_last_compliance_result = AsyncMock()
    service = _suite(v4=v4, limiter=limiter, storage=storage)

    payload = asyncio.run(
        service.report(
            ReportRequest(
                policy_document_id="pol-1",
                format="markdown",
                source="run_now",
                applicable_jurisdictions=["CA"],
                include_multi_jurisdictional=False,
            )
        )
    )

    assert payload["format"] == "markdown"
    assert "Must disclose sale" in payload["content"]
    assert len(v4.requests) == 2
    assert v4.requests[0].save_results is False
    assert v4.requests[1].save_results is False
    assert v4.requests[0].policy_document_id == "pol-1"
    assert v4.requests[1].policy_document_id == "pol-1"
    assert v4.requests[0].applicable_jurisdictions == ["CA"]
    assert v4.requests[1].applicable_jurisdictions == ["CA"]
    storage.get_last_compliance_result.assert_not_called()
    storage.write_compliance_result.assert_not_called()


def test_real_rate_limiter_allows_two_health_score_tokens() -> None:
    """A fresh limiter still has a second token for the nested v4 check."""
    limiter = RateLimiter(2)
    config = load_config()
    mongo = MagicMock()
    policies = MagicMock()
    mongo.__getitem__.return_value.__getitem__.return_value = policies
    policies.find_one.return_value = None
    v4 = GapAnalysisServiceV4(
        mongo_client=mongo,
        config=config,
        llm_client=MagicMock(),
        rate_limiter=limiter,
    )
    service = _suite(v4=v4, limiter=limiter)

    try:
        asyncio.run(service.health_score(HealthScoreRequest(policy_document_id="missing")))
    except GapAnalysisServiceV4Error as exc:
        assert exc.status_code == 404
        assert str(exc) == "Policy not found: missing"
    else:
        raise AssertionError("expected GapAnalysisServiceV4Error")
