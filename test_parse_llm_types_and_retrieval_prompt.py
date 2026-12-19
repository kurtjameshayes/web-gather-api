"""Regression tests for parse-llm type edges and retrieval prompt formatting.

Line slicing, whitespace collapsing, omitted/null start_line, empty section
lists, and the empty-candidate prompt placeholder are covered elsewhere.
These cases pin the remaining contracts that change stored statute slices or
the statute-policy comparison prompt.
"""
from __future__ import annotations

import sys
from unittest.mock import MagicMock

import pytest
from flask import Flask

sys.modules.setdefault("sentence_transformers", MagicMock())

from core import core_bp, init_core
from llm_client import build_prompt
from vector_retriever import StatuteCandidate


@pytest.fixture
def client():
    app = Flask(__name__)
    app.register_blueprint(core_bp)
    mock_mongo = MagicMock()
    mock_anthropic = MagicMock()
    init_core(mock_mongo, MagicMock(), mock_anthropic)
    test_client = app.test_client()
    test_client.mock_mongo = mock_mongo
    test_client.mock_anthropic = mock_anthropic
    return test_client


def _section(**overrides):
    section = {
        "section": "§ 1",
        "code_name": "Civil Code",
        "jurisdiction": "California",
        "parsed_header_text": "Header",
        "start_line": 1,
    }
    section.update(overrides)
    return section


def _tool_block(name, payload):
    block = MagicMock()
    block.type = "tool_use"
    block.name = name
    block.input = payload
    return block


def _parse(client, documents, content):
    collection = MagicMock()
    collection.find.return_value = documents
    client.mock_mongo.__getitem__.return_value.__getitem__.return_value = collection

    message = MagicMock()
    message.content = content
    stream = MagicMock()
    stream.get_final_message.return_value = message
    client.mock_anthropic.messages.stream.return_value.__enter__.return_value = stream

    response = client.post(
        "/parse-llm",
        json={
            "database": "statutes",
            "collection": "sections",
            "parse_prompt": "Extract sections",
        },
    )
    return response


def test_build_prompt_numbers_candidates_and_formats_scores_to_four_decimals() -> None:
    candidates = [
        StatuteCandidate(
            statute_id="stat-1",
            jurisdiction="US",
            title="Retention Limits",
            section_id="R-1",
            chunk_text="Data retention must not exceed 3 years.",
            score=0.87,
            chunk_id="chunk-1",
        ),
        StatuteCandidate(
            statute_id="stat-2",
            jurisdiction="CA",
            title="Access",
            section_id="R-2",
            chunk_text="Consumers may request access.",
            score=1.0,
            chunk_id="chunk-2",
        ),
        StatuteCandidate(
            statute_id="stat-3",
            jurisdiction="VA",
            title="Zero",
            section_id="R-3",
            chunk_text="Zero score chunk.",
            score=0.0,
            chunk_id="chunk-3",
        ),
        StatuteCandidate(
            statute_id="stat-4",
            jurisdiction="CO",
            title="Rounded",
            section_id="R-4",
            chunk_text="Rounded score chunk.",
            score=0.87654,
            chunk_id="chunk-4",
        ),
    ]

    prompt = build_prompt("We retain user data for 10 years.", candidates)

    assert "We retain user data for 10 years." in prompt
    assert "<<<SECTION_TEXT>>>" not in prompt
    assert "... (repeat)" not in prompt
    assert "[STATUTE_ID]" not in prompt
    assert (
        "1) [stat-1] US Retention Limits\n"
        "Data retention must not exceed 3 years.\n"
        "score: 0.8700"
    ) in prompt
    assert "2) [stat-2] CA Access\nConsumers may request access.\nscore: 1.0000" in prompt
    assert "3) [stat-3] VA Zero\nZero score chunk.\nscore: 0.0000" in prompt
    assert "4) [stat-4] CO Rounded\nRounded score chunk.\nscore: 0.8765" in prompt
    assert prompt.index("1) [stat-1]") < prompt.index("2) [stat-2]")
    assert prompt.index("2) [stat-2]") < prompt.index("3) [stat-3]")
    assert prompt.index("3) [stat-3]") < prompt.index("4) [stat-4]")


def test_parse_llm_boolean_start_line_slices_like_an_integer(client) -> None:
    """True is line 1. False sorts before line 2 and still extracts from line 1."""
    response = _parse(
        client,
        [{"text": "Alpha\nBeta\nGamma"}],
        [
            _tool_block(
                "identify_sections",
                {
                    "sections": [
                        _section(section="§ true", start_line=True),
                        _section(section="§ later", start_line=3),
                    ]
                },
            )
        ],
    )
    assert response.status_code == 200
    parsed = response.get_json()["parsed_doc"]
    assert [row["section"] for row in parsed] == ["§ true", "§ later"]
    assert parsed[0]["parsed_text"] == "Alpha Beta"
    assert parsed[1]["parsed_text"] == "Gamma"

    call = client.mock_anthropic.messages.stream.call_args
    assert call.kwargs["tool_choice"] == {"type": "tool", "name": "identify_sections"}
    assert call.kwargs["model"] == "claude-sonnet-4-6"
    assert call.kwargs["max_tokens"] == 4096
    user_message = call.kwargs["messages"][0]["content"]
    assert "1: Alpha" in user_message
    assert "2: Beta" in user_message
    assert "3: Gamma" in user_message

    false_response = _parse(
        client,
        [{"text": "Alpha\nBeta"}],
        [
            _tool_block(
                "identify_sections",
                {
                    "sections": [
                        _section(section="§ second", start_line=2),
                        _section(section="§ false", start_line=False),
                    ]
                },
            )
        ],
    )
    assert false_response.status_code == 200
    false_parsed = false_response.get_json()["parsed_doc"]
    assert [row["section"] for row in false_parsed] == ["§ false", "§ second"]
    assert false_parsed[0]["parsed_text"] == "Alpha"
    assert false_parsed[1]["parsed_text"] == "Beta"


@pytest.mark.parametrize("start_line", [2.0, "2"])
def test_parse_llm_non_integer_start_line_is_500(client, start_line) -> None:
    """Unlike the policy and statute subsection parsers, parse-llm does not coerce line numbers."""
    response = _parse(
        client,
        [{"text": "Alpha\nBeta"}],
        [_tool_block("identify_sections", {"sections": [_section(start_line=start_line)]})],
    )
    assert response.status_code == 500
    error = response.get_json()["error"]
    assert error.startswith("LLM parsing failed:")


def test_parse_llm_null_sections_and_non_dict_items_are_500(client) -> None:
    null_response = _parse(
        client,
        [{"text": "Alpha"}],
        [_tool_block("identify_sections", {"sections": None})],
    )
    assert null_response.status_code == 500
    assert null_response.get_json()["error"].startswith("LLM parsing failed:")

    item_response = _parse(
        client,
        [{"text": "Alpha"}],
        [_tool_block("identify_sections", {"sections": ["not-a-section"]})],
    )
    assert item_response.status_code == 500
    assert item_response.get_json()["error"].startswith("LLM parsing failed:")


def test_parse_llm_uses_the_identify_sections_tool_and_keeps_missing_keys(client) -> None:
    text_block = MagicMock()
    text_block.type = "text"
    response = _parse(
        client,
        [{"text": "Alpha"}],
        [
            text_block,
            _tool_block("other_tool", {"sections": [_section(section="§ ignored")]}),
            _tool_block("identify_sections", {"sections": [{"start_line": 1}]}),
        ],
    )
    assert response.status_code == 200
    parsed = response.get_json()["parsed_doc"]
    assert parsed == [
        {
            "section": None,
            "code_name": None,
            "jurisdiction": None,
            "parsed_header_text": "",
            "parsed_text": "Alpha",
        }
    ]


def test_parse_llm_numeric_document_text_fails_before_the_llm_call(client) -> None:
    collection = MagicMock()
    collection.find.return_value = [{"text": 12}]
    client.mock_mongo.__getitem__.return_value.__getitem__.return_value = collection

    response = client.post(
        "/parse-llm",
        json={
            "database": "statutes",
            "collection": "sections",
            "parse_prompt": "Extract sections",
        },
    )
    assert response.status_code == 500
    assert response.get_json() is None
    client.mock_anthropic.messages.stream.assert_not_called()
