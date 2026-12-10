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

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Tuple

from .chunking import chunk_text
from .config import RedactORConfig
from .entities import EntityRegistry
from .llm.base import LLMClient
from .postfilter import filter_entities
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
    seconds: float = 0.0  # wall time of this pass's model call


@dataclass
class ChunkTrace:
    """State of one chunk across all its passes."""

    index: int
    start_word: int
    end_word: int
    text: str
    passes: List[PassTrace] = field(default_factory=list)
    seconds: float = 0.0  # wall time of all passes on this chunk


@dataclass
class RunStats:
    """Timing and call counts for one :meth:`AutoDeID.run`."""

    seconds: float = 0.0  # wall time of the whole extraction
    llm_calls: int = 0
    llm_seconds: float = 0.0  # summed time inside model calls
    chunk_seconds: List[float] = field(default_factory=list)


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

    def _process_chunk(self, chunk) -> Tuple[List[Dict[str, List[str]]], List[PassTrace], float]:
        """Run every pass over one chunk. Returns per-pass finds, traces, seconds."""
        t0 = time.perf_counter()
        working = chunk.text
        finds: List[Dict[str, List[str]]] = []
        pass_traces: List[PassTrace] = []
        for pass_index in range(self.config.max_passes):
            prompt = build_auto_deid_prompt(
                working, self.registry, pass_index=pass_index
            )
            tc = time.perf_counter()
            raw = self.client.complete(prompt, temperature=self.config.temperature)
            call_seconds = time.perf_counter() - tc
            parsed = parse_entity_json(raw)

            # Keep only recognised entity types.
            found: Dict[str, List[str]] = {
                etype: spans for etype, spans in parsed.items()
                if self.registry.has(etype) and spans
            }
            if self.config.filter_spans:
                found = filter_entities(found)
            finds.append(found)
            pass_traces.append(PassTrace(
                pass_index, working, {k: list(v) for k, v in found.items()},
                round(call_seconds, 3),
            ))

            if not found:
                # Nothing new this pass; further passes see the same text
                # and would not help.
                break

            # Mask what we found so the next pass focuses on the remainder.
            if pass_index + 1 < self.config.max_passes:
                working = apply_redaction(
                    working, found, self.registry,
                    value_only=self.config.mask_value_only,
                )
        return finds, pass_traces, time.perf_counter() - t0

    def run(
        self, text: str, collect_trace: bool = False
    ) -> Tuple[FactDictionary, List[ChunkTrace]]:
        """Core multi-chunk, multi-pass extraction (Algorithm 1, lines 1-7).

        Returns the fact dictionary ``D`` and, if ``collect_trace`` is set, a
        per-chunk / per-pass trace of the intermediate states.
        """
        fact_dict, traces, _stats = self.run_with_stats(text, collect_trace)
        return fact_dict, traces

    def run_with_stats(
        self, text: str, collect_trace: bool = False
    ) -> Tuple[FactDictionary, List[ChunkTrace], RunStats]:
        """Like :meth:`run`, plus timing and model-call counts."""
        t0 = time.perf_counter()
        fact_dict = FactDictionary()
        traces: List[ChunkTrace] = []
        stats = RunStats()
        if not text or not text.strip():
            return fact_dict, traces, stats

        chunks = chunk_text(
            text, self.config.max_words, self.config.chunk_overlap_words
        )
        if self.config.parallel_chunks and len(chunks) > 1:
            workers = min(self.config.chunk_workers, len(chunks))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(self._process_chunk, chunks))
        else:
            results = [self._process_chunk(c) for c in chunks]

        # Merge in chunk order so D is the same whether or not chunks ran in
        # parallel.
        for ci, (chunk, (finds, pass_traces, seconds)) in enumerate(zip(chunks, results)):
            for found in finds:
                for etype, spans in found.items():
                    fact_dict.add(etype, spans)
            stats.llm_calls += len(pass_traces)
            stats.llm_seconds += sum(pt.seconds for pt in pass_traces)
            stats.chunk_seconds.append(round(seconds, 3))
            if collect_trace:
                traces.append(ChunkTrace(
                    ci, chunk.start_word, chunk.end_word, chunk.text,
                    pass_traces, round(seconds, 3),
                ))
        stats.seconds = time.perf_counter() - t0
        stats.llm_seconds = round(stats.llm_seconds, 3)
        return fact_dict, traces, stats

    def extract(self, text: str) -> FactDictionary:
        """Run multi-chunk, multi-pass extraction and return the fact dict ``D``."""
        fact_dict, _ = self.run(text, collect_trace=False)
        return fact_dict

    def _apply(self, text: str, fact_dict: FactDictionary) -> str:
        return apply_redaction(
            text, fact_dict, self.registry, value_only=self.config.mask_value_only
        )

    def redact(self, text: str) -> Tuple[str, FactDictionary]:
        """Extract entities from ``text`` and return ``(redacted_text, D)``."""
        fact_dict = self.extract(text)
        return self._apply(text, fact_dict), fact_dict

    def redact_traced(
        self, text: str
    ) -> Tuple[str, FactDictionary, List[ChunkTrace]]:
        """Like :meth:`redact` but also return the per-chunk/pass trace."""
        fact_dict, traces = self.run(text, collect_trace=True)
        return self._apply(text, fact_dict), fact_dict, traces

    def redact_with_stats(
        self, text: str, collect_trace: bool = False
    ) -> Tuple[str, FactDictionary, List[ChunkTrace], RunStats]:
        """Redact and also return the trace (if asked) and :class:`RunStats`."""
        fact_dict, traces, stats = self.run_with_stats(text, collect_trace)
        return self._apply(text, fact_dict), fact_dict, traces, stats
