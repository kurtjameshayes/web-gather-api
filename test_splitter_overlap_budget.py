"""Regression tests for non-character splitters when overlap is at least the chunk size.

Character splitting walks a window and does not advance when overlap >= chunk_size.
Sentence, paragraph, and semantic splitting walk units instead, so the same
overlap still finishes. These tests lock that termination and the separator
budget that decides which previous unit is carried forward.
"""
from __future__ import annotations

import sys
from typing import List
from unittest.mock import MagicMock

import numpy as np

sys.modules.setdefault("sentence_transformers", MagicMock())

import core


def test_sentence_boundaries_keep_citations_and_split_on_closing_marks() -> None:
    """Periods inside a citation stay in the sentence. !, ?, and a newline split."""
    citation = core.chunk_text_by_sentence(
        "See § 1798.100 now. Next right.",
        chunk_size=16,
        overlap=0,
    )
    assert citation == ["See § 1798.100 now.", "Next right."]

    closing = core.chunk_text_by_sentence("Stop! Go? Done.", chunk_size=4, overlap=0)
    assert closing == ["Stop!", "Go?", "Done."]

    newline = core.chunk_text_by_sentence("Stop.\nGo now.", chunk_size=6, overlap=0)
    assert newline == ["Stop.", "Go now."]

    # No whitespace after the period, so this is one sentence and is not cut mid-token.
    glued = core.chunk_text_by_sentence("End.Start next.", chunk_size=4, overlap=0)
    assert glued == ["End.Start next."]

    ellipsis = core.chunk_text_by_sentence("Wait... Next item.", chunk_size=8, overlap=0)
    assert ellipsis == ["Wait...", "Next item."]


def test_sentence_overlap_at_least_chunk_size_slides_then_stops() -> None:
    """Overlap >= chunk_size still returns. The joining space is charged after the fit check."""
    text = "AAAAA. BBBBB. CCCCC."
    growing = core.chunk_text(text, chunk_size=6, overlap=100, strategy="sentence")
    assert growing == [
        "AAAAA.",
        "AAAAA. BBBBB.",
        "AAAAA. BBBBB. CCCCC.",
    ]

    # Each sentence is 6 characters, equal to the overlap. The +1 space blocks the
    # sentence before the last one, so the window slides instead of repeating the prefix.
    sliding = core.chunk_text_by_sentence(text, chunk_size=6, overlap=6)
    assert sliding == [
        "AAAAA.",
        "AAAAA. BBBBB.",
        "BBBBB. CCCCC.",
    ]


def test_paragraph_overlap_at_least_chunk_size_charges_blank_line() -> None:
    """Paragraph overlap counts the blank line as two characters after a paragraph fits."""
    text = "AAAA\n\nBBBB\n\nCCCC"
    growing = core.chunk_text(text, chunk_size=4, overlap=100, strategy="paragraph")
    assert growing == [
        "AAAA",
        "AAAA\n\nBBBB",
        "AAAA\n\nBBBB\n\nCCCC",
    ]

    sliding = core.chunk_text_by_paragraph(text, chunk_size=4, overlap=4)
    assert sliding == [
        "AAAA",
        "AAAA\n\nBBBB",
        "BBBB\n\nCCCC",
    ]


def test_semantic_overlap_at_least_chunk_size_stops_when_vectors_match() -> None:
    """Identical vectors do not open a similarity break, and a huge overlap still finishes."""

    class SameVectors:
        def __init__(self) -> None:
            self.calls = 0

        def encode(self, sentences: List[str], **kwargs: object) -> np.ndarray:
            self.calls += 1
            return np.ones((len(sentences), 2))

    model = SameVectors()
    growing = core.chunk_text(
        "Aaa. Bbb. Ccc.",
        chunk_size=5,
        overlap=100,
        strategy="semantic",
        model=model,
    )
    assert growing == ["Aaa.", "Aaa. Bbb.", "Aaa. Bbb. Ccc."]
    assert model.calls == 1

    sliding = core.chunk_text_by_semantic(
        "Aaa. Bbb. Ccc.",
        chunk_size=5,
        overlap=4,
        model=SameVectors(),
    )
    assert sliding == ["Aaa.", "Aaa. Bbb.", "Bbb. Ccc."]
