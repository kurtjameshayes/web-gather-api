"""Regression tests for non-string parse_prompt values on statute and policy splitters.

POST /parse-llm accepts a list prompt and interpolates it. The statute subsection,
statute subtopic, and policy subsection endpoints call parse_prompt.strip() instead.
Truthy lists, dicts, and booleans raise AttributeError. Statute jobs wipe the
destination before that call. Empty lists and dicts are falsy, so they become the
default prompt.
"""
from __future__ import annotations

import sys
from typing import Any
from unittest.mock import MagicMock

import pytest
from flask import Flask

# Avoid loading sentence_transformers in unit tests.
sys.modules["sentence_transformers"] = MagicMock()

from conftest import _wire_mongo_core
from core import core_bp, init_core

STATUTE_PAYLOAD = {
    "database": "db",
    "source_collection": "statute_chunks",
    "destination_collection": "statute_subchunks",
    "column": "chunk_text",
    "subsection_column": "subchunk_text",
}

POLICY_PAYLOAD = {
    "database": "db",
    "collection": "policy_chunks",
    "column": "chunk_text",
}

CRASH_PROMPTS = (["keep sections"], {"a": 1}, True)
BLANK_PROMPTS = ([], {}, False)


@pytest.fixture
def mock_clients() -> dict[str, Any]:
    mock_mongo = MagicMock()
    mock_firecrawl = MagicMock()
    mock_anthropic = MagicMock()
    init_core(mock_mongo, mock_firecrawl, mock_anthropic)
    return {"mongo": mock_mongo, "anthropic": mock_anthropic}


@pytest.fixture
def client(mock_clients: dict[str, Any]):
    app = Flask(__name__)
    app.register_blueprint(core_bp)
    return app.test_client()


def _source_coll(mock_clients: dict[str, Any], docs: list[dict[str, Any]]) -> MagicMock:
    dbs = _wire_mongo_core(mock_clients["mongo"])
    source_coll = dbs["source_db"].__getitem__.return_value
    source_coll.find.return_value = docs
    source_coll.delete_many.return_value.deleted_count = 2
    return source_coll


@pytest.mark.parametrize("path", ["/create-statute-subsections", "/create-statute-subtopics"])
@pytest.mark.parametrize("parse_prompt", CRASH_PROMPTS)
def test_statute_splitter_truthy_container_prompt_wipes_then_500(
    client, mock_clients, path: str, parse_prompt: Any
) -> None:
    source_coll = _source_coll(
        mock_clients, [{"_id": "1", "chunk_text": "Disclose categories."}]
    )
    payload = {**STATUTE_PAYLOAD, "parse_prompt": parse_prompt}

    response = client.post(path, json=payload)

    assert response.status_code == 500
    assert response.is_json is False
    source_coll.find.assert_called_once_with({})
    source_coll.delete_many.assert_called_once_with({})
    mock_clients["anthropic"].messages.create.assert_not_called()
    source_coll.insert_one.assert_not_called()


@pytest.mark.parametrize("path", ["/create-statute-subsections", "/create-statute-subtopics"])
def test_statute_splitter_list_prompt_wipes_empty_source_then_500(
    client, mock_clients, path: str
) -> None:
    source_coll = _source_coll(mock_clients, [])
    payload = {**STATUTE_PAYLOAD, "parse_prompt": ["keep sections"]}

    response = client.post(path, json=payload)

    assert response.status_code == 500
    assert response.is_json is False
    source_coll.find.assert_called_once_with({})
    source_coll.delete_many.assert_called_once_with({})
    mock_clients["anthropic"].messages.create.assert_not_called()


@pytest.mark.parametrize("path", ["/create-statute-subsections", "/create-statute-subtopics"])
@pytest.mark.parametrize("parse_prompt", BLANK_PROMPTS)
def test_statute_splitter_falsy_container_prompt_uses_default(
    client, mock_clients, path: str, parse_prompt: Any
) -> None:
    source_coll = _source_coll(
        mock_clients, [{"_id": "1", "chunk_text": "Disclose categories."}]
    )
    payload = {**STATUTE_PAYLOAD, "parse_prompt": parse_prompt}

    response = client.post(path, json=payload)

    assert response.status_code == 200
    source_coll.delete_many.assert_called_once_with({})
    mock_clients["anthropic"].messages.create.assert_called_once()
    user_message = mock_clients["anthropic"].messages.create.call_args.kwargs[
        "messages"
    ][0]["content"]
    assert "Additional parsing instructions:" not in user_message
    assert "Disclose categories." in user_message


@pytest.mark.parametrize("parse_prompt", CRASH_PROMPTS)
def test_policy_splitter_truthy_container_prompt_500_after_read(
    client, mock_clients, parse_prompt: Any
) -> None:
    source_coll = _source_coll(
        mock_clients, [{"_id": "1", "chunk_text": "We collect account data."}]
    )
    payload = {**POLICY_PAYLOAD, "parse_prompt": parse_prompt}

    response = client.post("/parse-policy-subsections", json=payload)

    assert response.status_code == 500
    assert response.is_json is False
    source_coll.find.assert_called_once_with({})
    source_coll.delete_many.assert_not_called()
    mock_clients["anthropic"].messages.create.assert_not_called()


def test_policy_splitter_list_prompt_empty_source_returns_200(client, mock_clients) -> None:
    source_coll = _source_coll(mock_clients, [])
    payload = {**POLICY_PAYLOAD, "parse_prompt": ["keep sections"]}

    response = client.post("/parse-policy-subsections", json=payload)

    assert response.status_code == 200
    data = response.get_json()
    assert data["subsections"] == []
    assert data["source_rows_processed"] == 0
    source_coll.find.assert_called_once_with({})
    mock_clients["anthropic"].messages.create.assert_not_called()


@pytest.mark.parametrize("parse_prompt", BLANK_PROMPTS)
def test_policy_splitter_falsy_container_prompt_uses_default(
    client, mock_clients, parse_prompt: Any
) -> None:
    source_coll = _source_coll(
        mock_clients, [{"_id": "1", "chunk_text": "We collect account data."}]
    )
    payload = {**POLICY_PAYLOAD, "parse_prompt": parse_prompt}

    response = client.post("/parse-policy-subsections", json=payload)

    assert response.status_code == 200
    source_coll.find.assert_called_once_with({})
    mock_clients["anthropic"].messages.create.assert_called_once()
    user_message = mock_clients["anthropic"].messages.create.call_args.kwargs[
        "messages"
    ][0]["content"]
    assert "Additional parsing instructions:" not in user_message
    assert "We collect account data." in user_message


def test_statute_splitter_string_prompt_is_appended(client, mock_clients) -> None:
    source_coll = _source_coll(
        mock_clients, [{"_id": "1", "chunk_text": "Disclose categories."}]
    )
    payload = {**STATUTE_PAYLOAD, "parse_prompt": "Keep lettered sections together."}

    response = client.post("/create-statute-subsections", json=payload)

    assert response.status_code == 200
    source_coll.delete_many.assert_called_once_with({})
    user_message = mock_clients["anthropic"].messages.create.call_args.kwargs[
        "messages"
    ][0]["content"]
    assert "Additional parsing instructions:" in user_message
    assert "Keep lettered sections together." in user_message
