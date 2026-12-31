"""Regression tests for parse-llm prompt/id types and statute parse_prompt crashes."""
from __future__ import annotations

import sys
from unittest.mock import MagicMock

import pytest
from flask import Flask

# Mock sentence_transformers before importing core
sys.modules["sentence_transformers"] = MagicMock()

from core import core_bp, init_core


@pytest.fixture
def app():
    app = Flask(__name__)
    app.register_blueprint(core_bp)
    return app


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def mock_clients():
    mock_mongo = MagicMock()
    mock_firecrawl = MagicMock()
    mock_anthropic = MagicMock()
    init_core(mock_mongo, mock_firecrawl, mock_anthropic)
    return {
        "mongo": mock_mongo,
        "firecrawl": mock_firecrawl,
        "anthropic": mock_anthropic,
    }


def _tool_stream(mock_anthropic):
    tool_use_block = MagicMock()
    tool_use_block.type = "tool_use"
    tool_use_block.name = "identify_sections"
    tool_use_block.input = {
        "sections": [
            {
                "section": "s",
                "code_name": "c",
                "jurisdiction": "j",
                "parsed_header_text": "h",
                "start_line": 1,
            }
        ]
    }
    mock_response = MagicMock()
    mock_response.content = [tool_use_block]
    mock_stream = MagicMock()
    mock_stream.get_final_message.return_value = mock_response
    mock_anthropic.messages.stream.return_value.__enter__.return_value = mock_stream


def _parse_llm_collection(mock_clients, docs, find_one_doc=None):
    mock_collection = MagicMock()
    mock_collection.find.return_value = docs
    mock_collection.find_one.return_value = find_one_doc
    mock_clients["mongo"].__getitem__.return_value.__getitem__.return_value = mock_collection
    _tool_stream(mock_clients["anthropic"])
    return mock_collection


def _llm_user_message(mock_anthropic):
    return mock_anthropic.messages.stream.call_args[1]["messages"][0]["content"]


def _text_block(payload: str):
    block = MagicMock()
    block.type = "text"
    block.text = payload
    response = MagicMock()
    response.content = [block]
    return response


def _wire_source_and_dest(mock_mongo, source_name, dest_name):
    source = MagicMock()
    dest = MagicMock()
    db = MagicMock()

    def _get_coll(name):
        if name == dest_name:
            return dest
        return source

    db.__getitem__.side_effect = _get_coll
    mock_mongo.__getitem__.return_value = db
    deleted = MagicMock()
    deleted.deleted_count = 2
    dest.delete_many.return_value = deleted
    return source, dest


PARSE_LLM_BASE = {
    "database": "test_db",
    "collection": "test_collection",
    "parse_prompt": "Summarize",
}

STATUTE_BASE = {
    "database": "db",
    "source_collection": "src",
    "destination_collection": "dest",
    "column": "chunk_text",
    "subsection_column": "subchunk_text",
}


class TestParseLlmPromptTypes:
    @pytest.mark.parametrize("parse_prompt", [0, False, "", None])
    def test_falsy_parse_prompt_is_missing(self, client, mock_clients, parse_prompt):
        mock_collection = _parse_llm_collection(
            mock_clients,
            [{"_id": "1", "text": "First document text."}],
        )
        payload = {**PARSE_LLM_BASE, "parse_prompt": parse_prompt}
        response = client.post("/parse-llm", json=payload)

        assert response.status_code == 400
        assert response.get_json()["error"] == "Missing required parameters: parse_prompt"
        mock_collection.find.assert_not_called()
        mock_clients["anthropic"].messages.stream.assert_not_called()

    @pytest.mark.parametrize("parse_prompt", [1, True, {"a": 1}])
    def test_truthy_non_sliceable_parse_prompt_is_500_before_mongo(
        self, client, mock_clients, parse_prompt
    ):
        mock_collection = _parse_llm_collection(
            mock_clients,
            [{"_id": "1", "text": "First document text."}],
        )
        payload = {**PARSE_LLM_BASE, "parse_prompt": parse_prompt}
        response = client.post("/parse-llm", json=payload)

        assert response.status_code == 500
        assert response.get_json() is None
        mock_collection.find.assert_not_called()
        mock_collection.find_one.assert_not_called()
        mock_clients["anthropic"].messages.stream.assert_not_called()

    def test_list_parse_prompt_is_interpolated(self, client, mock_clients):
        _parse_llm_collection(
            mock_clients,
            [
                {"_id": "1", "text": "First document text."},
                {"_id": "2", "text": "Second document text."},
            ],
        )
        response = client.post(
            "/parse-llm",
            json={**PARSE_LLM_BASE, "parse_prompt": ["keep sections"]},
        )

        assert response.status_code == 200
        message = _llm_user_message(mock_clients["anthropic"])
        assert "<parse_prompt>\n['keep sections']\n</parse_prompt>" in message
        assert "First document text." in message
        assert "Second document text." in message

    def test_whitespace_parse_prompt_is_accepted(self, client, mock_clients):
        _parse_llm_collection(
            mock_clients,
            [{"_id": "1", "text": "First document text."}],
        )
        response = client.post(
            "/parse-llm",
            json={**PARSE_LLM_BASE, "parse_prompt": "   "},
        )

        assert response.status_code == 200
        message = _llm_user_message(mock_clients["anthropic"])
        assert "<parse_prompt>\n   \n</parse_prompt>" in message


class TestParseLlmDocumentIdTruthiness:
    @pytest.mark.parametrize("document_id", [0, False, ""])
    def test_falsy_document_id_reads_every_document(self, client, mock_clients, document_id):
        mock_collection = _parse_llm_collection(
            mock_clients,
            [
                {"_id": "1", "text": "First document text."},
                {"_id": "2", "text": "Second document text."},
            ],
            find_one_doc={"document_id": "0", "text": "Only zero doc."},
        )
        response = client.post(
            "/parse-llm",
            json={**PARSE_LLM_BASE, "document_id": document_id},
        )

        assert response.status_code == 200
        mock_collection.find.assert_called_once_with()
        mock_collection.find_one.assert_not_called()
        message = _llm_user_message(mock_clients["anthropic"])
        assert "First document text." in message
        assert "Second document text." in message
        assert "Only zero doc." not in message

    @pytest.mark.parametrize("document_id", ["0", 1, "   "])
    def test_truthy_document_id_reads_one_document(self, client, mock_clients, document_id):
        mock_collection = _parse_llm_collection(
            mock_clients,
            [
                {"_id": "1", "text": "First document text."},
                {"_id": "2", "text": "Second document text."},
            ],
            find_one_doc={"document_id": document_id, "text": "Only matched doc."},
        )
        response = client.post(
            "/parse-llm",
            json={**PARSE_LLM_BASE, "document_id": document_id},
        )

        assert response.status_code == 200
        mock_collection.find.assert_not_called()
        mock_collection.find_one.assert_called_once_with({"document_id": document_id})
        message = _llm_user_message(mock_clients["anthropic"])
        assert "Only matched doc." in message
        assert "First document text." not in message
        assert "Second document text." not in message


class TestStatuteAndPolicyParsePromptTypes:
    def test_statute_subsections_integer_parse_prompt_wipes_then_500(
        self, client, mock_clients
    ):
        source, dest = _wire_source_and_dest(mock_clients["mongo"], "src", "dest")
        source.find.return_value = [{"_id": "1", "chunk_text": "(a) First section."}]
        mock_clients["anthropic"].messages.create.return_value = _text_block(
            '{"subsections":[{"identifier":"(a)","start_line":1,"end_line":1}]}'
        )

        response = client.post(
            "/create-statute-subsections",
            json={**STATUTE_BASE, "parse_prompt": 1},
        )

        assert response.status_code == 500
        source.find.assert_called_once_with({})
        dest.delete_many.assert_called_once_with({})
        dest.insert_one.assert_not_called()
        mock_clients["anthropic"].messages.create.assert_not_called()

    def test_statute_subsections_zero_parse_prompt_uses_default(
        self, client, mock_clients
    ):
        source, dest = _wire_source_and_dest(mock_clients["mongo"], "src", "dest")
        source.find.return_value = [{"_id": "1", "chunk_text": "(a) First section."}]
        mock_clients["anthropic"].messages.create.return_value = _text_block(
            '{"subsections":[{"identifier":"(a)","start_line":1,"end_line":1}]}'
        )

        response = client.post(
            "/create-statute-subsections",
            json={**STATUTE_BASE, "parse_prompt": 0},
        )

        assert response.status_code == 200
        assert response.get_json()["records_inserted"] == 1
        dest.delete_many.assert_called_once_with({})
        dest.insert_one.assert_called_once()
        message = mock_clients["anthropic"].messages.create.call_args[1]["messages"][0]["content"]
        assert "Additional parsing instructions:" not in message

    def test_statute_subtopics_integer_parse_prompt_wipes_then_500(
        self, client, mock_clients
    ):
        source, dest = _wire_source_and_dest(mock_clients["mongo"], "src", "dest")
        source.find.return_value = [{"_id": "1", "chunk_text": "Notice is required."}]
        mock_clients["anthropic"].messages.create.return_value = _text_block(
            '{"sub_topics":[{"sub_topic":"notice","requirement_summary":"must notify"}]}'
        )

        response = client.post(
            "/create-statute-subtopics",
            json={**STATUTE_BASE, "parse_prompt": 1},
        )

        assert response.status_code == 500
        source.find.assert_called_once_with({})
        dest.delete_many.assert_called_once_with({})
        dest.insert_one.assert_not_called()
        mock_clients["anthropic"].messages.create.assert_not_called()

    def test_policy_subsections_integer_parse_prompt_is_500_after_read(
        self, client, mock_clients
    ):
        source = MagicMock()
        source.find.return_value = [{"_id": "1", "text": "Policy body."}]
        mock_clients["mongo"].__getitem__.return_value.__getitem__.return_value = source
        mock_clients["anthropic"].messages.create.return_value = _text_block(
            '{"sections":[{"identifier":"1","heading":"H","start_line":1,"end_line":1}]}'
        )

        response = client.post(
            "/parse-policy-subsections",
            json={
                "database": "db",
                "collection": "src",
                "column": "text",
                "parse_prompt": 1,
            },
        )

        assert response.status_code == 500
        source.find.assert_called_once_with({})
        mock_clients["anthropic"].messages.create.assert_not_called()

    def test_policy_subsections_zero_parse_prompt_uses_default(
        self, client, mock_clients
    ):
        source = MagicMock()
        source.find.return_value = [{"_id": "1", "text": "Policy body."}]
        mock_clients["mongo"].__getitem__.return_value.__getitem__.return_value = source
        mock_clients["anthropic"].messages.create.return_value = _text_block(
            '{"sections":[{"identifier":"1","heading":"H","start_line":1,"end_line":1}]}'
        )

        response = client.post(
            "/parse-policy-subsections",
            json={
                "database": "db",
                "collection": "src",
                "column": "text",
                "parse_prompt": 0,
            },
        )

        assert response.status_code == 200
        data = response.get_json()
        assert data["source_rows_processed"] == 1
        assert data["subsections"][0]["subsection_text"] == "Policy body."
        message = mock_clients["anthropic"].messages.create.call_args[1]["messages"][0]["content"]
        assert "Additional parsing instructions:" not in message
