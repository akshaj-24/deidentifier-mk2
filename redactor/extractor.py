"""Auto De-ID entity extraction -- paper Algorithm 1 (Appendix A.4).

    Require: Text T, chunk size omega, model M, entity types E, passes p
    Ensure:  Redacted text T_hat
    1: Split T into m = ceil(|T|/omega) chunks.
    2: for each chunk c_i do
    3:   for j = 0 to p-1 do
    4:     Extract entities R_i <- M(c_i, E)
    5:     Update fact dictionary D <- D union R_i
    6:   end for
    7: end for
    8: Replace detected entities in T with placeholders. return T_hat

This module performs lines 1-7 (building the fact dictionary ``D``). The
replacement on line 8 is done by :func:`redactor.replacer.apply_redaction`.

Multi-pass strategy (A.4): pass 0 extracts the easy entities; in later passes
the already-found entities are masked *in the chunk text* with their type
placeholder, so the model's attention is redirected to previously-missed
PHI/PII. Extracted sets from all passes/chunks are unioned.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Tuple

from .chunking import chunk_text
from .config import RedactORConfig
from .entities import EntityRegistry
from .llm.base import LLMClient
from .prompts import build_auto_deid_prompt, parse_entity_json
from .replacer import apply_redaction


class FactDictionary:
    """Ordered, de-duplicated mapping ``entity_type -> [spans]`` (the set ``D``)."""

    def __init__(self) -> None:
        self._d: Dict[str, List[str]] = {}

    def add(self, etype: str, spans: List[str]) -> None:
        bucket = self._d.setdefault(etype, [])
        for span in spans:
            if span and span not in bucket:
                bucket.append(span)

    def update(self, other: Dict[str, List[str]]) -> None:
        for etype, spans in other.items():
            self.add(etype, spans)

    def items(self) -> Iterator[Tuple[str, List[str]]]:
        return iter(self._d.items())

    def as_dict(self) -> Dict[str, List[str]]:
        return {k: list(v) for k, v in self._d.items()}

    def total_spans(self) -> int:
        return sum(len(v) for v in self._d.values())

    def __bool__(self) -> bool:
        return bool(self._d)

    def __len__(self) -> int:
        return len(self._d)


@dataclass
class PassTrace:
    """State of a single extraction pass over one chunk."""

    pass_index: int
    input_text: str  # the (progressively masked) text the model saw this pass
    found: Dict[str, List[str]] = field(default_factory=dict)  # new this pass


@dataclass
class ChunkTrace:
    """State of one chunk across all its passes."""

    index: int
    start_word: int
    end_word: int
    text: str
    passes: List[PassTrace] = field(default_factory=list)


class AutoDeID:
    """LLM-based PHI/PII extractor (the Auto De-ID component)."""

    def __init__(
        self,
        client: LLMClient,
        registry: EntityRegistry,
        config: RedactORConfig,
    ):
        self.client = client
        self.registry = registry
        self.config = config

    def run(
        self, text: str, collect_trace: bool = False
    ) -> Tuple[FactDictionary, List[ChunkTrace]]:
        """Core multi-chunk, multi-pass extraction (Algorithm 1, lines 1-7).

        Returns the fact dictionary ``D`` and, if ``collect_trace`` is set, a
        per-chunk / per-pass trace of the intermediate states.
        """
        fact_dict = FactDictionary()
        traces: List[ChunkTrace] = []
        if not text or not text.strip():
            return fact_dict, traces

        chunks = chunk_text(
            text, self.config.max_words, self.config.chunk_overlap_words
        )
        for ci, chunk in enumerate(chunks):
            working = chunk.text
            pass_traces: List[PassTrace] = []
            for pass_index in range(self.config.max_passes):
                prompt = build_auto_deid_prompt(
                    working, self.registry, pass_index=pass_index
                )
                raw = self.client.complete(
                    prompt, temperature=self.config.temperature
                )
                parsed = parse_entity_json(raw)

                # Keep only recognised entity types.
                found: Dict[str, List[str]] = {}
                for etype, spans in parsed.items():
                    if self.registry.has(etype) and spans:
                        found[etype] = spans
                        fact_dict.add(etype, spans)

                if collect_trace:
                    pass_traces.append(
                        PassTrace(pass_index, working, {k: list(v) for k, v in found.items()})
                    )

                if not found:
                    # Nothing new this pass; further passes see the same text
                    # and would not help.
                    break

                # Mask what we found so the next pass focuses on the remainder.
                if pass_index + 1 < self.config.max_passes:
                    working = apply_redaction(working, found, self.registry)

            if collect_trace:
                traces.append(
                    ChunkTrace(ci, chunk.start_word, chunk.end_word, chunk.text, pass_traces)
                )

        return fact_dict, traces

    def extract(self, text: str) -> FactDictionary:
        """Run multi-chunk, multi-pass extraction and return the fact dict ``D``."""
        fact_dict, _ = self.run(text, collect_trace=False)
        return fact_dict

    def redact(self, text: str) -> Tuple[str, FactDictionary]:
        """Extract entities from ``text`` and return ``(redacted_text, D)``."""
        fact_dict = self.extract(text)
        redacted = apply_redaction(text, fact_dict, self.registry)
        return redacted, fact_dict

    def redact_traced(
        self, text: str
    ) -> Tuple[str, FactDictionary, List[ChunkTrace]]:
        """Like :meth:`redact` but also return the per-chunk/pass trace."""
        fact_dict, traces = self.run(text, collect_trace=True)
        redacted = apply_redaction(text, fact_dict, self.registry)
        return redacted, fact_dict, traces
