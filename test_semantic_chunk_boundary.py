"""Semantic chunk breaks must clear 20% of the chunk size.

coverage-c39b locks a split once the padded length is already past 20%
(size 40) and a join when the chunk is far larger (size 1000). Those cases
still pass if the comparison changes from `>` to `>=`. The lengths below sit
on that boundary: two 4-character sentences pad to 10, and 10 == 50 * 0.2.
"""
from __future__ import annotations

from typing import List

import numpy as np

from core import chunk_text_by_semantic


_TEXT = "Aaa. Bbb. Ccc."


class _Vectors:
    def __init__(self, rows: List[List[float]]) -> None:
        self._rows = rows
        self.sentences: List[List[str]] = []

    def encode(self, sentences: List[str], **kwargs: object) -> np.ndarray:
        self.sentences.append(list(sentences))
        assert kwargs.get("convert_to_numpy") is True
        assert kwargs.get("normalize_embeddings") is True
        return np.array(self._rows, dtype=float)


def test_semantic_break_uses_strict_twenty_percent_length() -> None:
    """A similarity drop splits only when padded length is above 20% of chunk_size."""
    low = [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    high = [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]

    at_boundary = _Vectors(low)
    assert chunk_text_by_semantic(_TEXT, chunk_size=50, overlap=0, model=at_boundary) == [
        "Aaa. Bbb. Ccc."
    ]

    just_over = _Vectors(low)
    assert chunk_text_by_semantic(_TEXT, chunk_size=49, overlap=0, model=just_over) == [
        "Aaa. Bbb.",
        "Ccc.",
    ]

    # Same length is over the size gate only when the adjacent vectors disagree.
    same_topic = _Vectors(high)
    assert chunk_text_by_semantic(_TEXT, chunk_size=49, overlap=0, model=same_topic) == [
        "Aaa. Bbb. Ccc."
    ]

    for model in (at_boundary, just_over, same_topic):
        assert model.sentences == [["Aaa.", "Bbb.", "Ccc."]]
