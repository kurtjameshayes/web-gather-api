"""Score coercion for statute-policy vector pairing.

A missing Atlas score is stored as 0. A null score is not, and it aborts the
batch. These paths feed v1/v2 pair results and v3 gap analysis.
"""
from __future__ import annotations

import asyncio

import pytest
from unittest.mock import MagicMock

from cache import SimpleLRUCache
from compliance_config import load_config
from vector_retriever import VectorRetriever


def _retriever() -> tuple[VectorRetriever, MagicMock]:
    config = load_config()
    collections: dict[str, MagicMock] = {}

    def get_collection(name: str) -> MagicMock:
        if name not in collections:
            collections[name] = MagicMock()
        return collections[name]

    database = MagicMock()
    database.__getitem__.side_effect = get_collection
    client = MagicMock()
    client.__getitem__.return_value = database
    for name in (
        config.statute_sub_embeddings_collection,
        config.policy_sub_embeddings_collection,
        config.statute_embeddings_collection,
        config.policy_embeddings_collection,
    ):
        get_collection(name)
    retriever = VectorRetriever(
        client,
        MagicMock(),
        config,
        SimpleLRUCache(4, 60),
    )
    return retriever, collections


def _statute(config, doc_id: str, vector) -> dict:
    return {
        "_id": doc_id,
        config.embedding_vector_field: vector,
        config.statute_jurisdiction_field: "CA",
    }


def test_subchunk_pairing_coerces_missing_bool_and_string_scores() -> None:
    """Missing, boolean, and numeric-string scores become floats and stay paired."""
    retriever, collections = _retriever()
    config = retriever._config
    vector_field = config.embedding_vector_field
    statute_coll = collections[config.statute_sub_embeddings_collection]
    policy_coll = collections[config.policy_sub_embeddings_collection]
    statute_coll.find.return_value = [
        _statute(config, "s-missing", [1.0, 0.0]),
        _statute(config, "s-bool", [1.0, 0.0]),
        _statute(config, "s-string", [1.0, 0.0]),
    ]
    policy_coll.aggregate.side_effect = [
        [{"_id": "p-missing", vector_field: [9.0], "chunk_text": "missing score"}],
        [{"_id": "p-bool", "score": True, vector_field: [9.0], "chunk_text": "bool score"}],
        [{"_id": "p-string", "score": " 0.25 ", vector_field: [9.0], "chunk_text": "string score"}],
    ]

    result = asyncio.run(
        retriever.retrieve_policy_subchunks_for_statute_subchunks(
            database="privacy-compliance",
            policy_document_id="policy-1",
            applicable_jurisdictions=["CA"],
        )
    )

    assert result.statute_subchunks_considered == 3
    assert [pair.score for pair in result.pairs] == [0.0, 1.0, 0.25]
    assert all(vector_field not in pair.policy_doc for pair in result.pairs)
    assert [pair.policy_doc["_id"] for pair in result.pairs] == [
        "p-missing",
        "p-bool",
        "p-string",
    ]


def test_subchunk_pairing_null_score_aborts_the_batch() -> None:
    """A null score raises after an earlier hit and does not return that hit."""
    retriever, collections = _retriever()
    config = retriever._config
    vector_field = config.embedding_vector_field
    statute_coll = collections[config.statute_sub_embeddings_collection]
    policy_coll = collections[config.policy_sub_embeddings_collection]
    statute_coll.find.return_value = [
        _statute(config, "s-ok", [1.0]),
        _statute(config, "s-null", [1.0]),
    ]
    policy_coll.aggregate.side_effect = [
        [{"_id": "p-ok", "score": 0.4, vector_field: [1.0], "chunk_text": "kept"}],
        [{"_id": "p-null", "score": None, vector_field: [1.0], "chunk_text": "null"}],
    ]

    with pytest.raises(TypeError):
        asyncio.run(
            retriever.retrieve_policy_subchunks_for_statute_subchunks(
                database="privacy-compliance",
                policy_document_id="policy-1",
                applicable_jurisdictions=["CA"],
            )
        )

    assert policy_coll.aggregate.call_count == 2


def test_empty_embedding_is_skipped_and_zero_vector_is_searched() -> None:
    """[] is falsy and is not searched. [0.0] is a real vector and is searched."""
    retriever, collections = _retriever()
    config = retriever._config
    vector_field = config.embedding_vector_field
    statute_coll = collections[config.statute_sub_embeddings_collection]
    policy_coll = collections[config.policy_sub_embeddings_collection]
    statute_coll.find.return_value = [
        _statute(config, "s-empty", []),
        _statute(config, "s-zero", [0.0]),
    ]
    policy_coll.aggregate.return_value = [
        {"_id": "p-zero", "score": 0.1, vector_field: [0.0], "chunk_text": "zero"}
    ]

    result = asyncio.run(
        retriever.retrieve_policy_subchunks_for_statute_subchunks(
            database="privacy-compliance",
            policy_document_id="policy-1",
            applicable_jurisdictions=["CA"],
        )
    )

    assert result.statute_subchunks_considered == 2
    assert policy_coll.aggregate.call_count == 1
    assert len(result.pairs) == 1
    assert result.pairs[0].statute_doc["_id"] == "s-zero"
    assert result.pairs[0].score == 0.1
    query_vector = policy_coll.aggregate.call_args.args[0][0]["$vectorSearch"]["queryVector"]
    assert query_vector == [0.0]


def test_v3_missing_score_stays_below_threshold() -> None:
    """A missing v3 score is 0 and is kept without counting as above threshold."""
    retriever, collections = _retriever()
    config = retriever._config
    statute_coll = collections[config.statute_sub_embeddings_collection]
    policy_coll = collections[config.policy_sub_embeddings_collection]
    statute_coll.find.return_value = [_statute(config, "s1", [1.0, 0.0])]
    policy_coll.aggregate.return_value = [
        {
            "_id": "p1",
            config.policy_subchunk_text_field: "Disclose categories.",
        }
    ]

    pairs = asyncio.run(
        retriever.retrieve_statute_policy_pairs_v3(
            database="privacy-compliance",
            policy_document_id="policy-1",
            applicable_jurisdictions=["CA"],
            top_k=1,
            score_threshold=0.7,
        )
    )

    assert len(pairs) == 1
    assert pairs[0].above_threshold_count == 0
    assert pairs[0].policy_matches[0].score == 0.0
    assert pairs[0].policy_matches[0].text == "Disclose categories."
    collections[config.policy_embeddings_collection].find.assert_not_called()


def test_v3_null_score_raises_before_parent_lookup() -> None:
    """A null v3 score raises and does not load parent chunks."""
    retriever, collections = _retriever()
    config = retriever._config
    statute_coll = collections[config.statute_sub_embeddings_collection]
    policy_coll = collections[config.policy_sub_embeddings_collection]
    statute_coll.find.return_value = [
        {
            **_statute(config, "s1", [1.0]),
            "parent_chunk_id": "parent-1",
        }
    ]
    policy_coll.aggregate.return_value = [
        {
            "_id": "p1",
            "score": None,
            "parent_chunk_id": "parent-2",
            config.policy_subchunk_text_field: "Body",
        }
    ]

    with pytest.raises(TypeError):
        asyncio.run(
            retriever.retrieve_statute_policy_pairs_v3(
                database="privacy-compliance",
                policy_document_id="policy-1",
                applicable_jurisdictions=["CA"],
            )
        )

    collections[config.policy_embeddings_collection].find.assert_not_called()
    collections[config.statute_embeddings_collection].find_one.assert_not_called()
