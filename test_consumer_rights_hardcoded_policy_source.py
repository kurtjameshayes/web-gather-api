"""Regression tests for the consumer-rights policy source.

The router loads a stored policy from privacy-compliance.policy_legal_embeddings
by literal name. Configured compliance_database, statute_database, and
policy_legal_embeddings_collection do not change that lookup. Inline text skips
Mongo. A miss is 400 before statute fetch.
"""
from __future__ import annotations

import asyncio
import sys
from unittest.mock import AsyncMock, MagicMock

sys.modules.setdefault("sentence_transformers", MagicMock())
sys.modules.setdefault("anthropic", MagicMock())

from compliance_config import load_config
from compliance_suite_schemas import ConsumerRightsRouterRequest
from compliance_suite_service import ComplianceSuiteService, ComplianceSuiteServiceError


class _Limiter:
    async def allow(self) -> bool:
        return True


def _mongo():
    collections: dict[tuple[str, str], MagicMock] = {}
    databases: dict[str, MagicMock] = {}

    def get_coll(db_name: str, coll_name: str) -> MagicMock:
        key = (db_name, coll_name)
        if key not in collections:
            collections[key] = MagicMock()
        return collections[key]

    def get_db(name: str) -> MagicMock:
        if name not in databases:
            db = MagicMock()
            db.__getitem__.side_effect = lambda coll, db_name=name: get_coll(db_name, coll)
            databases[name] = db
        return databases[name]

    mongo = MagicMock()
    mongo.__getitem__.side_effect = get_db
    return mongo, get_coll


def _chunk_cursor(rows):
    cursor = MagicMock()
    cursor.sort.side_effect = lambda *_args, **_kwargs: sorted(
        rows, key=lambda row: row.get("chunk_index", 0)
    )
    return cursor


def _service():
    mongo, get_coll = _mongo()
    config = load_config()
    config.compliance_database = "tenant-compliance"
    config.statute_database = "statute-db"
    config.policy_legal_embeddings_collection = "custom_legal_embeddings"
    config.policy_document_id_field = "document_id"
    llm = MagicMock()
    llm.consumer_rights_router = AsyncMock(
        return_value={"trees": {"california": {"id": "root"}}, "policy_gaps": {}}
    )
    storage = MagicMock()
    storage.write_compliance_result = AsyncMock(return_value="run-1")
    service = ComplianceSuiteService(
        mongo,
        config,
        MagicMock(),
        llm,
        storage,
        _Limiter(),
    )
    # Statute fetch uses the retrieval database; keep it empty so the policy
    # source is the only Mongo read that can supply policy text.
    statute_coll = get_coll("statute-db", config.statute_sub_topic_embeddings_collection)
    statute_coll.find.return_value.limit.return_value = []
    return service, get_coll, config, llm, storage, mongo


def _seed_chunks(collection, rows):
    collection.find.return_value = _chunk_cursor(rows)


def test_router_loads_hardcoded_privacy_compliance_collection() -> None:
    service, get_coll, config, llm, storage, mongo = _service()
    hardcoded = get_coll("privacy-compliance", "policy_legal_embeddings")
    _seed_chunks(
        hardcoded,
        [
            {
                "chunk_index": 0,
                "chunk_header_text": "Rights",
                "chunk_text": "You may delete your data.",
                "company_name": "Acme",
            }
        ],
    )
    configured = get_coll("tenant-compliance", "custom_legal_embeddings")
    _seed_chunks(
        configured,
        [{"chunk_index": 0, "chunk_text": "CONFIGURED COLLECTION MUST NOT BE USED"}],
    )
    statute_db_copy = get_coll("statute-db", "policy_legal_embeddings")
    _seed_chunks(
        statute_db_copy,
        [{"chunk_index": 0, "chunk_text": "STATUTE DB COPY MUST NOT BE USED"}],
    )

    response = asyncio.run(
        service.consumer_rights_router(
            ConsumerRightsRouterRequest(
                policy_document_id="pol-1",
                applicable_jurisdictions=["CA"],
                request_types=["deletion"],
                save_results=False,
            )
        )
    )

    assert response.company_name == "Acme"
    assert response.policy_document_id == "pol-1"
    hardcoded.find.assert_called_once()
    query, projection = hardcoded.find.call_args[0]
    assert query == {"document_id": "pol-1"}
    assert projection == {
        "chunk_text": 1,
        "chunk_header_text": 1,
        "chunk_index": 1,
        "company_name": 1,
    }
    hardcoded.find.return_value.sort.assert_called_once_with("chunk_index", 1)
    configured.find.assert_not_called()
    statute_db_copy.find.assert_not_called()
    llm_kwargs = llm.consumer_rights_router.await_args.kwargs
    assert llm_kwargs["policy_text"] == "Rights\nYou may delete your data."
    assert "CONFIGURED COLLECTION MUST NOT BE USED" not in llm_kwargs["policy_text"]
    assert "STATUTE DB COPY MUST NOT BE USED" not in llm_kwargs["policy_text"]
    storage.write_compliance_result.assert_not_called()
    assert "privacy-compliance" in [call.args[0] for call in mongo.__getitem__.call_args_list]
    assert "tenant-compliance" not in [call.args[0] for call in mongo.__getitem__.call_args_list]


def test_router_missing_hardcoded_chunks_is_400_even_if_configured_collection_has_them() -> None:
    service, get_coll, config, llm, _storage, _mongo = _service()
    get_coll("privacy-compliance", "policy_legal_embeddings").find.return_value = _chunk_cursor([])
    _seed_chunks(
        get_coll("tenant-compliance", config.policy_legal_embeddings_collection),
        [{"chunk_index": 0, "chunk_text": "Configured policy text."}],
    )

    try:
        asyncio.run(
            service.consumer_rights_router(
                ConsumerRightsRouterRequest(
                    policy_document_id="pol-1",
                    applicable_jurisdictions=["CA"],
                    request_types=["deletion"],
                    save_results=False,
                )
            )
        )
        raise AssertionError("expected empty hardcoded policy to fail")
    except ComplianceSuiteServiceError as exc:
        assert exc.status_code == 400
        assert str(exc) == "Policy text not found or empty."

    llm.consumer_rights_router.assert_not_called()
    get_coll("statute-db", config.statute_sub_topic_embeddings_collection).find.assert_not_called()


def test_router_inline_text_skips_hardcoded_and_configured_collections() -> None:
    service, get_coll, config, llm, _storage, mongo = _service()

    response = asyncio.run(
        service.consumer_rights_router(
            ConsumerRightsRouterRequest(
                text="  We delete data on request.  ",
                applicable_jurisdictions=["CA"],
                request_types=["deletion"],
                save_results=True,
            )
        )
    )

    assert response.policy_document_id is None
    assert response.company_name is None
    get_coll("privacy-compliance", "policy_legal_embeddings").find.assert_not_called()
    get_coll("tenant-compliance", config.policy_legal_embeddings_collection).find.assert_not_called()
    assert llm.consumer_rights_router.await_args.kwargs["policy_text"] == "We delete data on request."
    # save_results with no policy id does not persist.
    service._storage.write_compliance_result.assert_not_called()
    assert "privacy-compliance" not in [call.args[0] for call in mongo.__getitem__.call_args_list]


def test_load_policy_from_chunks_defaults_match_the_router_literals() -> None:
    service, get_coll, _config, _llm, _storage, _mongo = _service()
    hardcoded = get_coll("privacy-compliance", "policy_legal_embeddings")
    _seed_chunks(
        hardcoded,
        [{"chunk_index": 1, "chunk_text": "Second."}, {"chunk_index": 0, "chunk_header_text": "H", "chunk_text": "First."}],
    )

    text, company = asyncio.run(service._load_policy_from_chunks("pol-9"))

    assert text == "H\nFirst.\n\nSecond."
    assert company is None
    hardcoded.find.assert_called_once()
