"""Regression tests for LLM parsers that crash or rewrite nested list items.

These paths feed multi-jurisdictional comparison and citation alignment.
Service tests stub the client, so a change here can fail a whole run or
send the model a different statute than the caller named.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any, List
from unittest.mock import patch

from compliance_config import load_config
from llm_client import AnthropicLLMClient


class _ScriptedMessages:
    def __init__(self, responses: List[str]) -> None:
        self._responses = list(responses)
        self.calls: List[dict] = []

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        text = self._responses.pop(0)
        block = SimpleNamespace(type="text", text=text)
        return SimpleNamespace(content=[block])


def _client(responses: List[str]) -> tuple[AnthropicLLMClient, _ScriptedMessages]:
    messages = _ScriptedMessages(responses)

    class _FakeAnthropic:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.messages = messages

    with patch("llm_client.anthropic.Anthropic", _FakeAnthropic):
        client = AnthropicLLMClient("test-key", load_config())
    return client, messages


def _prompt(call: dict) -> str:
    return call["messages"][0]["content"]


def test_requirement_extraction_non_dict_item_raises_after_truncation() -> None:
    statute = "STATUTE_HEAD " + ("X" * 3000) + "STATUTE_TAIL_MARKER"
    client, messages = _client(
        ['{"requirements": ["not-a-dict", {"label": "keep", "description": "ok"}]}']
    )

    try:
        asyncio.run(client.requirement_extraction(statute))
    except AttributeError as exc:
        assert "get" in str(exc)
    else:
        raise AssertionError("string requirement items must raise")

    assert len(messages.calls) == 1
    prompt = _prompt(messages.calls[0])
    assert "STATUTE_HEAD" in prompt
    assert "STATUTE_TAIL_MARKER" not in prompt
    assert "not-a-dict" not in prompt


def test_requirement_extraction_none_item_raises() -> None:
    client, messages = _client(['{"requirements": [null]}'])
    try:
        asyncio.run(client.requirement_extraction("short statute"))
    except AttributeError:
        pass
    else:
        raise AssertionError("null requirement items must raise")
    assert len(messages.calls) == 1


def test_strictness_input_non_dict_raises_before_model() -> None:
    client, messages = _client(['{"strictest_jurisdiction": "CA"}'])
    try:
        asyncio.run(client.strictness_comparison("right_to_delete", ["CA"]))
    except AttributeError as exc:
        assert "get" in str(exc)
    else:
        raise AssertionError("string jurisdiction rows must raise")
    assert messages.calls == []


def test_strictness_prompt_keeps_full_text_and_empty_block_is_the_word_none() -> None:
    description = "DESC_HEAD " + ("D" * 4000) + "DESC_TAIL"
    canonical = "CID_HEAD " + ("C" * 500) + "CID_TAIL"
    client, messages = _client(
        [
            '{"strictest_jurisdiction": "CA", "strictest_description": "strict", "other_jurisdictions": []}',
            '{"strictest_jurisdiction": "", "strictest_description": "", "other_jurisdictions": []}',
        ]
    )

    filled = asyncio.run(
        client.strictness_comparison(
            canonical,
            [{"jurisdiction": "CA", "description": description}],
        )
    )
    assert filled["strictest_jurisdiction"] == "CA"
    prompt = _prompt(messages.calls[0])
    assert "CID_HEAD" in prompt and "CID_TAIL" in prompt
    assert "DESC_HEAD" in prompt and "DESC_TAIL" in prompt

    empty = asyncio.run(client.strictness_comparison("right_to_know", []))
    assert empty["other_jurisdictions"] == []
    empty_prompt = _prompt(messages.calls[1])
    assert "Jurisdiction formulations:\nNone" in empty_prompt


def test_strictness_output_shapes() -> None:
    client, messages = _client(
        [
            '{"strictest_jurisdiction": null, "strictest_description": 0, "other_jurisdictions": [{"jurisdiction": null, "description": null}, {}]}',
            '{"strictest_jurisdiction": "CA", "other_jurisdictions": {"jurisdiction": "VA"}}',
            '{"strictest_jurisdiction": "CA", "other_jurisdictions": ["VA"]}',
        ]
    )

    coerced = asyncio.run(client.strictness_comparison("opt_out", [{"jurisdiction": "CA", "description": "sale"}]))
    assert coerced["strictest_jurisdiction"] == "None"
    assert coerced["strictest_description"] == "0"
    assert coerced["other_jurisdictions"] == [
        {"jurisdiction": "None", "description": "None"},
        {"jurisdiction": "", "description": ""},
    ]

    non_list = asyncio.run(client.strictness_comparison("opt_out", [{"jurisdiction": "CA", "description": "sale"}]))
    assert non_list["other_jurisdictions"] == []

    try:
        asyncio.run(client.strictness_comparison("opt_out", [{"jurisdiction": "CA", "description": "sale"}]))
    except AttributeError as exc:
        assert "get" in str(exc)
    else:
        raise AssertionError("string other_jurisdictions items must raise")
    assert len(messages.calls) == 3


def test_citation_check_rewrites_placeholders_and_drops_statute_reference() -> None:
    policy = "see <<<STATUTE_CHUNK>>> " + ("P" * 1980) + "POLICY_TAIL_MARKER"
    statute = "STATUTE_BODY <<<JURISDICTION>>> <<<POLICY_EXCERPT>>> " + ("S" * 3000) + "STATUTE_TAIL"
    client, messages = _client(
        ['{"alignment": false, "policy_quote": null, "statute_excerpt": null}']
    )

    result = asyncio.run(
        client.citation_check(
            policy_excerpt=policy,
            statute_chunk_text=statute,
            statute_reference="REF-SHOULD-BE-ABSENT",
            jurisdiction="CA-JURIS-MARKER",
        )
    )
    assert result == {"alignment": False, "policy_quote": None, "statute_excerpt": None}

    prompt = _prompt(messages.calls[0])
    assert "see " in prompt
    assert "STATUTE_BODY" in prompt
    assert "CA-JURIS-MARKER" in prompt
    assert "<<<POLICY_EXCERPT>>>" in prompt
    assert "<<<STATUTE_CHUNK>>>" not in prompt
    assert "POLICY_TAIL_MARKER" not in prompt
    assert "STATUTE_TAIL" not in prompt
    assert "REF-SHOULD-BE-ABSENT" not in prompt
    assert len(messages.calls) == 1


def test_policy_alignment_does_not_strip_enum_or_note() -> None:
    client, _messages = _client(
        ['{"policy_alignment": " satisfies_all", "policy_note": "  note  "}']
    )
    result = asyncio.run(client.policy_alignment("req-a", "req-b", "policy"))
    assert result == {"policy_alignment": "unclear", "policy_note": "  note  "}
