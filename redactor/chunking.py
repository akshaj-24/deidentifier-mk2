"""Chunking of unstructured text for Auto De-ID (paper Section 3.2 / A.4).

The text ``T`` is split into ``m = ceil(|T| / omega)`` chunks of at most
``omega`` words each. Smaller chunks reduce the chance that the model fails to
attend to part of a long input and miss an entity ("Choice of Chunk Size",
A.4). We optionally overlap adjacent chunks by a few words so an entity sitting
on a boundary is still seen whole in at least one chunk (cf. the overlapping
chunks in the worked example A.4.1).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

_WORD_RE = re.compile(r"\S+")


@dataclass
class Chunk:
    """A contiguous slice of the source text.

    Attributes:
        text: The chunk's text, preserving the original spacing/punctuation
            between its first and last word.
        start_word: Index of the first word (0-based) in the source.
        end_word: Index one past the last word in the source.
    """

    text: str
    start_word: int
    end_word: int


def chunk_text(text: str, max_words: int, overlap: int = 0) -> List[Chunk]:
    """Split ``text`` into word-bounded chunks of at most ``max_words`` words.

    Args:
        text: The source text.
        max_words: Chunk size ``omega`` (max words per chunk).
        overlap: Number of words shared between consecutive chunks.

    Returns:
        A list of :class:`Chunk`. Empty input yields an empty list.
    """
    if max_words < 1:
        raise ValueError("max_words must be >= 1")
    if overlap < 0 or overlap >= max_words:
        raise ValueError("overlap must satisfy 0 <= overlap < max_words")

    words = list(_WORD_RE.finditer(text))
    n = len(words)
    if n == 0:
        return []
    if n <= max_words:
        return [Chunk(text, 0, n)]

    step = max_words - overlap
    chunks: List[Chunk] = []
    i = 0
    while i < n:
        j = min(i + max_words, n)
        start_char = words[i].start()
        end_char = words[j - 1].end()
        chunks.append(Chunk(text[start_char:end_char], i, j))
        if j >= n:
            break
        i += step
    return chunks
