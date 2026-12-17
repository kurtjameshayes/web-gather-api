"""Overlap handoff length budget for sentence, paragraph, and semantic splitters.

After a chunk is saved, the overlap recount stores the joined length of the
carried units and does not keep the extra separator the forward scan charges.
The next unit can therefore be accepted when the joined chunk is longer than
chunk_size by that separator: one space for sentences, two characters for a
paragraph break.

This is the handoff that follows a normal size break. It is not the
overlap >= chunk_size loop, not a sentence or paragraph that is itself longer
than chunk_size, and not a negative character window.
"""
from __future__ import annotations

import sys
from typing import List
from unittest.mock import MagicMock

import numpy as np

sys.modules["sentence_transformers"] = MagicMock()

import core


SENTENCE_TEXT = "AAAA. RR. SS. TT."
PARAGRAPH_TEXT = "AAAA\n\nRR\n\nSS\n\nTT"


class _IdenticalVectors:
    def __init__(self) -> None:
        self.calls: List[List[str]] = []

    def encode(self, sentences: List[str], **kwargs: object) -> np.ndarray:
        self.calls.append(list(sentences))
        return np.ones((len(sentences), 2))


def test_sentence_overlap_handoff_exceeds_chunk_size_by_the_space() -> None:
    chunks = core.chunk_text_by_sentence(SENTENCE_TEXT, chunk_size=10, overlap=3)

    assert chunks == ["AAAA. RR.", "RR. SS. TT."]
    assert len(chunks[0]) == 9
    assert len(chunks[1]) == 11
    assert core.chunk_text(SENTENCE_TEXT, chunk_size=10, overlap=3, strategy="sentence") == chunks


def test_sentence_overlap_zero_does_not_carry_and_stays_within_chunk_size() -> None:
    chunks = core.chunk_text_by_sentence(SENTENCE_TEXT, chunk_size=10, overlap=0)

    assert chunks == ["AAAA. RR.", "SS. TT."]
    assert all(len(chunk) <= 10 for chunk in chunks)
    assert "RR." not in chunks[1]


def test_paragraph_overlap_handoff_exceeds_chunk_size_by_the_blank_line() -> None:
    chunks = core.chunk_text_by_paragraph(PARAGRAPH_TEXT, chunk_size=8, overlap=2)

    assert chunks == ["AAAA\n\nRR", "RR\n\nSS\n\nTT"]
    assert len(chunks[0]) == 8
    assert len(chunks[1]) == 10
    assert core.chunk_text(PARAGRAPH_TEXT, chunk_size=8, overlap=2, strategy="paragraph") == chunks


def test_paragraph_overlap_zero_does_not_carry_and_stays_within_chunk_size() -> None:
    chunks = core.chunk_text_by_paragraph(PARAGRAPH_TEXT, chunk_size=8, overlap=0)

    assert chunks == ["AAAA\n\nRR", "SS\n\nTT"]
    assert all(len(chunk) <= 8 for chunk in chunks)
    assert chunks[1].startswith("SS")


def test_character_window_stays_within_chunk_size() -> None:
    chunks = core.chunk_text_by_character(SENTENCE_TEXT, chunk_size=10, overlap=3)

    assert chunks == ["AAAA. RR.", "R. SS. TT."]
    assert [len(chunk) for chunk in chunks] == [9, 10]
    assert core.chunk_text(SENTENCE_TEXT, chunk_size=10, overlap=3, strategy="character") == chunks


def test_semantic_identical_vectors_use_the_sentence_handoff() -> None:
    model = _IdenticalVectors()
    chunks = core.chunk_text_by_semantic(
        SENTENCE_TEXT, chunk_size=10, overlap=3, model=model
    )

    assert chunks == ["AAAA. RR.", "RR. SS. TT."]
    assert len(chunks[1]) == 11
    assert core.chunk_text(
        SENTENCE_TEXT,
        chunk_size=10,
        overlap=3,
        strategy="semantic",
        model=model,
    ) == chunks
    assert model.calls == [
        ["AAAA.", "RR.", "SS.", "TT."],
        ["AAAA.", "RR.", "SS.", "TT."],
    ]
