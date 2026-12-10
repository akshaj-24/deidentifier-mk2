"""Configuration for the RedactOR Auto De-ID pipeline.

The defaults mirror the configuration reported in the paper (Appendix A.3):

    max_passes = 2, max_words (omega) = 256, temperature = 0

See RedactOR: An LLM-Powered Framework for Automatic Clinical Data
De-Identification (arXiv:2505.18380), Section 4 and Appendix A.3/A.4.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RedactORConfig:
    """Hyperparameters for Auto De-ID.

    Attributes:
        max_words: Chunk size ``omega`` -- the maximum number of (whitespace)
            words sent to the model in a single chunk. The paper uses 256.
        max_passes: Number of extraction passes ``p`` per chunk. The paper
            uses 2. In each pass after the first, previously-detected entities
            are masked in the text so the model focuses on missed PHI/PII.
        temperature: Sampling temperature for the LLM. The paper uses 0 for
            deterministic, reproducible extraction.
        chunk_overlap_words: Number of words of overlap between adjacent
            chunks. The paper's Algorithm 1 implies ceil(|T|/omega)
            non-overlapping chunks, but the worked example in A.4.1 shows
            overlapping chunks (so an entity on a boundary is not split).
            We default to a small overlap and expose it as a knob.
        entity_profile: Which PHI/PII taxonomy to use: ``"clinical"`` (default,
            covers the i2b2 2014 HIPAA categories, recommended for clinical /
            psychiatry notes) or ``"production"`` (the 33 types from Appendix
            C of the paper).
        model: Model name used by LLM backends (paper uses ``gpt-4o``).
        filter_spans: Drop extractions that are never identifiers (DATE spans
            with no calendar anchor, phone numbers of 4 digits or fewer). See
            :mod:`redactor.postfilter`. Not in the paper; set False to match it.
        mask_value_only: Mask only the value inside a context span
            (``NHS number [ID]`` rather than ``[ID]``). Not in the paper; set
            False to mask the exact extracted span as the paper does.
        parallel_chunks: Send a note's chunks to the model concurrently
            instead of one after another (passes within a chunk stay in
            order). The paper processes chunks in parallel (Section 3.2).
        chunk_workers: Maximum concurrent chunks when ``parallel_chunks``.
    """

    max_words: int = 256
    max_passes: int = 2
    temperature: float = 0.0
    chunk_overlap_words: int = 32
    entity_profile: str = "clinical"
    model: str = "gpt-4o"
    filter_spans: bool = True
    mask_value_only: bool = True
    parallel_chunks: bool = False
    chunk_workers: int = 8

    def __post_init__(self) -> None:
        if self.max_words < 1:
            raise ValueError("max_words (omega) must be >= 1")
        if self.max_passes < 1:
            raise ValueError("max_passes (p) must be >= 1")
        if self.chunk_overlap_words < 0:
            raise ValueError("chunk_overlap_words must be >= 0")
        if self.chunk_overlap_words >= self.max_words:
            raise ValueError("chunk_overlap_words must be < max_words")
        if self.chunk_workers < 1:
            raise ValueError("chunk_workers must be >= 1")
