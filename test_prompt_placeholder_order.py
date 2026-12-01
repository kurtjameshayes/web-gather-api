"""Sequential <<<PLACEHOLDER>>> substitution in live gap prompts.

v1 subchunk checks, v2 chunk checks, and policy rewrites fill templates with
str.replace in a fixed order. A later token inside an earlier field is
replaced by that later field. An earlier token inside a later field stays
literal. Service tests stub the client, so this swap would not fail there.
"""
from __future__ import annotations

import asyncio
import json
from typing import Any, List
from unittest.mock import MagicMock, patch

from compliance_config import load_config
from llm_client import AnthropicLLMClient


def _client(responses: List[str]) -> tuple[AnthropicLLMClient, List[str]]:
    prompts: List[str] = []
    cursor = {"n": 0}

    def create(**kwargs: Any) -> MagicMock:
        prompts.append(kwargs["messages"][0]["content"])
        text = responses[cursor["n"]]
        cursor["n"] += 1
        return MagicMock(content=[MagicMock(type="text", text=text)])

    sdk = MagicMock()
    sdk.messages.create.side_effect = create
    with patch("llm_client.anthropic.Anthropic", return_value=sdk):
        client = AnthropicLLMClient("test-key", load_config())
    return client, prompts


def _gap_json() -> str:
    return json.dumps(
        {
            "addressed": False,
            "policy_quote": None,
            "missing": True,
            "conflict": False,
            "conflict_description": None,
        }
    )


def test_subchunk_later_token_in_focus_is_replaced_and_earlier_token_in_enclosing_stays() -> None:
    client, prompts = _client([_gap_json()])
    result = asyncio.run(
        client.gap_check_subchunks(
            statute_subchunk_text="FOCUS <<<POLICY_CHUNK>>> TAIL",
            statute_chunk_text="CONTEXT",
            policy_subchunk_text="POLICY-FOCUS",
            policy_chunk_text="ENCLOSING <<<STATUTE_SUBCHUNK>>> KEEP",
        )
    )
    assert result["addressed"] is False
    assert len(prompts) == 1
    prompt = prompts[0]
    assert "<<<POLICY_CHUNK>>>" not in prompt
    assert prompt.count("<<<STATUTE_SUBCHUNK>>>") == 2
    assert (
        "Statute subchunk (focus here):\n"
        "FOCUS ENCLOSING <<<STATUTE_SUBCHUNK>>> KEEP TAIL\n\n"
        "Statute enclosing chunk (context):\n"
        "CONTEXT\n\n"
        "Policy subchunk (focus here):\n"
        "POLICY-FOCUS\n\n"
        "Policy enclosing chunk (context):\n"
        "ENCLOSING <<<STATUTE_SUBCHUNK>>> KEEP\n"
    ) in prompt


def test_subchunk_policy_focus_keeps_statute_chunk_token_and_context_absorbs_policy_focus() -> None:
    client, prompts = _client([_gap_json()])
    asyncio.run(
        client.gap_check_subchunks(
            statute_subchunk_text="FOCUS",
            statute_chunk_text="CONTEXT <<<POLICY_SUBCHUNK>>> TAIL",
            policy_subchunk_text="POLICY-FOCUS <<<STATUTE_CHUNK>>> KEEP",
            policy_chunk_text="ENCLOSING",
        )
    )
    prompt = prompts[0]
    assert "<<<POLICY_SUBCHUNK>>>" not in prompt
    assert prompt.count("<<<STATUTE_CHUNK>>>") == 2
    assert (
        "Statute subchunk (focus here):\n"
        "FOCUS\n\n"
        "Statute enclosing chunk (context):\n"
        "CONTEXT POLICY-FOCUS <<<STATUTE_CHUNK>>> KEEP TAIL\n\n"
        "Policy subchunk (focus here):\n"
        "POLICY-FOCUS <<<STATUTE_CHUNK>>> KEEP\n\n"
        "Policy enclosing chunk (context):\n"
        "ENCLOSING\n"
    ) in prompt


def test_subchunk_missing_fields_leave_blank_slots() -> None:
    client, prompts = _client([_gap_json()])
    asyncio.run(
        client.gap_check_subchunks(
            statute_subchunk_text=None,
            statute_chunk_text=None,
            policy_subchunk_text=None,
            policy_chunk_text=None,
        )
    )
    prompt = prompts[0]
    assert "<<<" not in prompt
    assert "None" not in prompt
    assert (
        "Statute subchunk (focus here):\n\n\n"
        "Statute enclosing chunk (context):\n\n\n"
        "Policy subchunk (focus here):\n\n\n"
        "Policy enclosing chunk (context):\n\n\n"
    ) in prompt


def test_chunk_prompt_replaces_policy_token_inside_statute_and_keeps_statute_token_inside_policy() -> None:
    client, prompts = _client([_gap_json()])
    result = asyncio.run(
        client.gap_check_chunks(
            statute_chunk_text="STATUTE <<<POLICY_CHUNK>>> TAIL",
            policy_chunk_text="POLICY <<<STATUTE_CHUNK>>> KEEP",
        )
    )
    assert result["missing"] is True
    assert len(prompts) == 1
    prompt = prompts[0]
    assert "<<<POLICY_CHUNK>>>" not in prompt
    assert prompt.count("<<<STATUTE_CHUNK>>>") == 2
    assert (
        "Statute chunk (requirement):\n"
        "STATUTE POLICY <<<STATUTE_CHUNK>>> KEEP TAIL\n\n"
        "Policy chunk:\n"
        "POLICY <<<STATUTE_CHUNK>>> KEEP\n"
    ) in prompt


def test_suggest_policy_later_tokens_overwrite_earlier_fields() -> None:
    client, prompts = _client(
        [
            json.dumps(
                {
                    "suggested_policy_text": "rewritten",
                    "modifications_description": "added a disclosure",
                }
            )
        ]
    )
    result = asyncio.run(
        client.suggest_policy(
            policy_text="POLICY<<<STATUTE_TEXT>>>END",
            gap_analysis_text="GAP<<<GAP_ANALYSIS_MATCH>>>END",
            gap_analysis_match="MATCH<<<STATUTE_TEXT>>>END",
            statute_text="STATUTE<<<POLICY_TEXT>>>END",
        )
    )
    assert result == {
        "suggested_policy_text": "rewritten",
        "modifications_description": "added a disclosure",
    }
    assert len(prompts) == 1
    prompt = prompts[0]
    assert "<<<STATUTE_TEXT>>>" not in prompt
    assert "<<<GAP_ANALYSIS_TEXT>>>" not in prompt
    assert "<<<GAP_ANALYSIS_MATCH>>>" not in prompt
    assert prompt.count("<<<POLICY_TEXT>>>") == 4
    assert (
        "Current policy text:\n"
        "POLICYSTATUTE<<<POLICY_TEXT>>>ENDEND\n\n"
        "Gap analysis finding:\n"
        "GAPMATCHSTATUTE<<<POLICY_TEXT>>>ENDENDEND\n\n"
        "Gap analysis match status:\n"
        "MATCHSTATUTE<<<POLICY_TEXT>>>ENDEND\n\n"
        "Statute text (authoritative requirement):\n"
        "STATUTE<<<POLICY_TEXT>>>END\n"
    ) in prompt


def test_suggest_policy_missing_fields_leave_blank_slots() -> None:
    client, prompts = _client(
        [
            json.dumps(
                {
                    "suggested_policy_text": "rewritten",
                    "modifications_description": "",
                }
            )
        ]
    )
    result = asyncio.run(
        client.suggest_policy(
            policy_text=None,
            gap_analysis_text=None,
            gap_analysis_match=None,
            statute_text=None,
        )
    )
    assert result["suggested_policy_text"] == "rewritten"
    assert result["modifications_description"] == ""
    prompt = prompts[0]
    assert "<<<" not in prompt
    assert "None" not in prompt
    assert (
        "Current policy text:\n\n\n"
        "Gap analysis finding:\n\n\n"
        "Gap analysis match status:\n\n\n"
        "Statute text (authoritative requirement):\n\n"
    ) in prompt
