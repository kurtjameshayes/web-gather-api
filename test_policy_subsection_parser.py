"""Line-span reconstruction for policy subsection parsing.

The route test stubs `_parse_policy_section_to_subsections`, so these cases
exercise the parser that decides which policy text is returned.
"""
from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest
from flask import Flask

from conftest import _wire_mongo_core
from core import _parse_policy_section_to_subsections, core_bp, init_core


POLICY = "Disclose categories.\n\n  We sell data.  \nContact us."


def _text_block(payload: dict | str) -> MagicMock:
    block = MagicMock()
    block.type = "text"
    block.text = payload if isinstance(payload, str) else json.dumps(payload)
    return block


def _response(*blocks: MagicMock) -> MagicMock:
    response = MagicMock()
    response.content = list(blocks)
    return response


@pytest.fixture
def anthropic():
    client = MagicMock()
    init_core(MagicMock(), MagicMock(), client)
    return client


def _parse(anthropic, text: str, payload, parse_prompt: str = "", doc: dict | None = None):
    anthropic.messages.create.return_value = _response(_text_block(payload))
    return _parse_policy_section_to_subsections(text, parse_prompt, doc)


def test_blank_policy_does_not_call_the_model(anthropic) -> None:
    assert _parse_policy_section_to_subsections("", "", None) == ([], None)
    assert _parse_policy_section_to_subsections("   \n\t", "", None) == ([], None)
    anthropic.messages.create.assert_not_called()


def test_line_span_replaces_model_text(anthropic) -> None:
    """1-indexed inclusive spans are read from the original lines, not the model."""
    rows, err = _parse(
        anthropic,
        POLICY,
        {
            "sections": [
                {
                    "heading": "Sale",
                    "text": "PARAPHRASE SHOULD NOT APPEAR",
                    "start_line": 1,
                    "end_line": 3,
                },
                {
                    "heading": "First",
                    "text": "PARAPHRASE",
                    "start_line": 0,
                    "end_line": True,
                },
                {
                    "heading": "Both",
                    "text": "PARAPHRASE",
                    "start_line": 1,
                    "end_line": 2.9,
                },
                {
                    "heading": "Kept",
                    "text": "KEEP   THE\nMODEL TEXT",
                    "start_line": 4,
                    "end_line": 2,
                },
                {
                    "heading": "Bad range",
                    "text": "KEEP BAD RANGE",
                    "start_line": "nope",
                    "end_line": 2,
                },
                {
                    "text": "   ",
                },
                {
                    "text": "",
                },
            ]
        },
    )

    assert err is None
    assert [row["subsection_text"] for row in rows] == [
        "Disclose categories. We sell data.",
        "Disclose categories.",
        "Disclose categories.",
        "KEEP THE MODEL TEXT",
        "KEEP BAD RANGE",
        "",
    ]
    assert rows[0]["start_line"] == 1
    assert rows[0]["end_line"] == 3
    # end_line 2.9 is stored as given and int()-truncated to 2 before slicing.
    assert rows[2]["start_line"] == 1
    assert rows[2]["end_line"] == 2.9
    assert rows[3]["start_line"] == 4
    assert rows[3]["end_line"] == 2
    assert rows[5]["subsection_identifier"] == ""
    assert len(rows) == 6


def test_identifier_category_and_empty_sections_fallback(anthropic) -> None:
    rows, err = _parse(
        anthropic,
        "Body",
        {
            "sections": [],
            "subsections": [
                {"section_index": 0, "heading": "  Data Use  ", "text": "We use data."},
                {
                    "section_index": 1,
                    "heading": "Sale",
                    "identifier": "  (a)  ",
                    "text": "We sell.",
                },
                {
                    "section_index": 4,
                    "heading": "Sale",
                    "identifier": "  ",
                    "text": "Blank id.",
                },
                {
                    "section_index": 0,
                    "identifier": 0,
                    "heading": "  From heading  ",
                    "text": "Zero index.",
                },
                {
                    "heading": "Rights",
                    "category": "  consumer_rights  ",
                    "text": "Access.",
                },
                {"heading": "Fallback", "category": "", "text": "Uses parent."},
                {"heading": "Zero cat", "category": 0, "text": "Numeric zero."},
                {"heading": "False cat", "category": False, "text": "Boolean false."},
                {"heading": "No parent", "text": "Missing category."},
            ],
        },
        doc={"category": 0},
    )

    assert err is None
    assert rows[0]["subsection_identifier"] == "Data Use"
    assert rows[0]["heading"] == "Data Use"
    assert rows[1]["subsection_identifier"] == "(a)"
    assert rows[2]["subsection_identifier"] == ""
    assert rows[3]["subsection_identifier"] == "From heading"
    assert rows[3]["heading"] == "From heading"
    assert rows[4]["category"] == "consumer_rights"
    assert rows[5]["category"] == "0"
    assert rows[6]["category"] == "0"
    assert rows[7]["category"] == "0"
    assert rows[8]["category"] == "0"

    rows, err = _parse(
        anthropic,
        "Body",
        {"sections": [{"heading": "Alone", "text": "No parent."}]},
        doc={"category": None},
    )
    assert err is None
    assert rows[0]["category"] is None
    assert rows[0]["heading"] == "Alone"

    rows, err = _parse(anthropic, "Body", {})
    assert (rows, err) == ([], None)

    rows, err = _parse(anthropic, "Body", {"sections": [], "subsections": []})
    assert (rows, err) == ([], None)


def test_prompt_bounds_and_model_failures(anthropic) -> None:
    text = "HEAD" + ("x" * 49996) + "TAILMARKER"
    rows, err = _parse(
        anthropic,
        text,
        {"sections": [{"heading": "Head", "text": "unused", "start_line": 1, "end_line": 1}]},
        parse_prompt="  Focus on sale.  ",
    )
    assert err is None
    assert rows[0]["subsection_text"].startswith("HEADxxx")
    assert "TAILMARKER" not in rows[0]["subsection_text"]

    kwargs = anthropic.messages.create.call_args.kwargs
    assert kwargs["model"] == "claude-sonnet-4-6"
    assert kwargs["max_tokens"] == 8192
    message = kwargs["messages"][0]["content"]
    assert "HEAD" in message
    assert "TAILMARKER" not in message
    assert "Additional parsing instructions:" in message
    assert "Focus on sale." in message
    assert message.index("privacy policy parser") < message.index("Additional parsing instructions:")

    anthropic.messages.create.reset_mock()
    _parse(anthropic, "Body", {"sections": []}, parse_prompt="   \n")
    blank_prompt = anthropic.messages.create.call_args.kwargs["messages"][0]["content"]
    assert "Additional parsing instructions:" not in blank_prompt

    tool = MagicMock()
    tool.type = "tool_use"
    tool.text = "SHOULD_NOT_USE_TOOL_TEXT"
    anthropic.messages.create.return_value = _response(
        tool,
        _text_block({"sections": [{"heading": "Only text", "text": "From text block."}]}),
    )
    rows, err = _parse_policy_section_to_subsections("Body", "", None)
    assert err is None
    assert rows[0]["subsection_text"] == "From text block."

    anthropic.messages.create.side_effect = RuntimeError("connection reset")
    assert _parse_policy_section_to_subsections("Body", "", None) == ([], "connection reset")

    anthropic.messages.create.side_effect = None
    rows, err = _parse(anthropic, "Body", "no json here")
    assert rows == []
    assert err == "No JSON block in LLM response"

    rows, err = _parse(anthropic, "Body", "prefix {not-json} suffix")
    assert rows == []
    assert err is not None
    assert err.startswith("Invalid JSON from LLM:")

    with pytest.raises(AttributeError):
        _parse(anthropic, "Body", {"sections": ["bad", {"heading": "Later", "text": "nope"}]})


def test_parse_policy_subsections_uses_reconstructed_text(anthropic) -> None:
    mongo = MagicMock()
    init_core(mongo, MagicMock(), anthropic)
    dbs = _wire_mongo_core(mongo)
    source_coll = dbs["source_db"].__getitem__.return_value
    source_coll.find.return_value = [
        {
            "_id": "doc-1",
            "chunk_text": "Disclose categories.\nWe sell data.",
            "category": "parent-cat",
        },
        {"_id": "blank", "chunk_text": "   "},
        {"_id": 15, "chunk_text": 0, "category": False},
        {"_id": "err", "chunk_text": "boom source"},
        {"chunk_text": "Orphan line."},
    ]

    success = _response(
        _text_block(
            {
                "sections": [
                    {
                        "section_index": 0,
                        "heading": "  Rights  ",
                        "text": "PARAPHRASE",
                        "start_line": 1,
                        "end_line": 1,
                    }
                ]
            }
        )
    )
    zero_row = _response(
        _text_block({"sections": [{"heading": "Zero", "text": "Zero body."}]})
    )
    orphan = _response(
        _text_block({"sections": [{"heading": "Only", "text": "Orphan body."}]})
    )
    anthropic.messages.create.side_effect = [
        success,
        zero_row,
        RuntimeError("connection reset"),
        orphan,
    ]

    app = Flask(__name__)
    app.register_blueprint(core_bp)
    client = app.test_client()
    response = client.post(
        "/parse-policy-subsections",
        json={
            "database": "db",
            "collection": "policy_chunks",
            "column": "chunk_text",
            "parse_prompt": "  Focus on sale.  ",
            "source_query": {"document_id": "doc-1"},
        },
    )

    assert response.status_code == 200
    body = response.get_json()
    assert body["source_rows_processed"] == 3
    assert body["source_rows_skipped"] == 2
    assert body["llm_errors"] == 1
    assert body["subsections"][0] == {
        "subsection_identifier": "Rights",
        "subsection_text": "Disclose categories.",
        "heading": "Rights",
        "category": "parent-cat",
        "start_line": 1,
        "end_line": 1,
        "source_id": "doc-1",
    }
    assert body["subsections"][1]["source_id"] == "15"
    assert body["subsections"][1]["subsection_text"] == "Zero body."
    assert body["subsections"][1]["category"] == "False"
    assert body["subsections"][2]["subsection_text"] == "Orphan body."
    assert body["subsections"][2]["heading"] == "Only"
    assert "source_id" not in body["subsections"][2]
    source_coll.find.assert_called_once_with({"document_id": "doc-1"})
    first_message = anthropic.messages.create.call_args_list[0].kwargs["messages"][0]["content"]
    assert "1: Disclose categories." in first_message
    assert "Focus on sale." in first_message
    second_message = anthropic.messages.create.call_args_list[1].kwargs["messages"][0]["content"]
    assert "1: 0" in second_message
