"""POST /gap-check treats JSON booleans as ints when slicing the policy window."""
from __future__ import annotations

import sys
from typing import Any, Dict
from unittest.mock import MagicMock, patch

import pytest
from flask import Flask

sys.modules["sentence_transformers"] = MagicMock()

from core import core_bp, init_core


POLICY = "HEAD-zzzQ"
STATUTE = "Keep the statute."


@pytest.fixture
def client():
    app = Flask(__name__)
    app.register_blueprint(core_bp)
    return app.test_client()


@pytest.fixture
def mock_clients() -> Dict[str, Any]:
    mock_anthropic = MagicMock()
    init_core(MagicMock(), MagicMock(), mock_anthropic)
    return {"anthropic": mock_anthropic}


def _llm_ok() -> MagicMock:
    text_block = MagicMock()
    text_block.type = "text"
    text_block.text = (
        '{"addressed": true, "policy_quote": "Q", "missing": false, '
        '"conflict": false, "conflict_description": null}'
    )
    response = MagicMock()
    response.content = [text_block]
    return response


def _post(client, mock_clients, max_policy_chars: bool):
    mock_clients["anthropic"].messages.create.return_value = _llm_ok()
    with patch("core._fetch_document_text") as mock_fetch:
        mock_fetch.side_effect = [(STATUTE, None), (POLICY, None)]
        response = client.post(
            "/gap-check",
            json={
                "policy_database_name": "pdb",
                "policy_collection_name": "policies",
                "policy_document_id": "pol-1",
                "statute_database_name": "sdb",
                "statute_collection_name": "statutes",
                "statute_document_id": "stat-1",
                "max_policy_chars": max_policy_chars,
            },
        )
    assert response.status_code == 200
    assert response.get_json()["gap_check"]["addressed"] is True
    create = mock_clients["anthropic"].messages.create
    assert create.call_count == 1
    prompt = create.call_args.kwargs["messages"][0]["content"]
    assert STATUTE in prompt
    return prompt


def test_gap_check_true_max_policy_chars_keeps_last_character(client, mock_clients) -> None:
    """JSON true is int(True) == 1, so the model sees only the last policy character."""
    prompt = _post(client, mock_clients, True)
    assert "PRIVACY POLICY:\nQ\n" in prompt
    assert "HEAD" not in prompt
    assert "zzz" not in prompt


def test_gap_check_false_max_policy_chars_keeps_full_policy(client, mock_clients) -> None:
    """JSON false is int(False) == 0, and policy[-0:] is the whole policy, not a 500."""
    prompt = _post(client, mock_clients, False)
    assert f"PRIVACY POLICY:\n{POLICY}\n" in prompt
