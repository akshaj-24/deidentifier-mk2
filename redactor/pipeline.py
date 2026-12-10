"""End-to-end RedactOR text De-ID pipeline (paper Part 1: Auto De-ID).

Ties the components together:

    Schema Identifier -> Data Processor -> Auto De-ID (chunk x pass) -> regex replacer

Audio De-ID and the Auto Relexicalizer are intentionally out of scope here.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from .config import RedactORConfig
from .entities import EntityRegistry, get_profile
from .extractor import AutoDeID
from .llm.base import LLMClient
from .llm.deterministic import DeterministicDeIDEngine
from .processor import DataProcessor, RecordResult
from .schema import Schema, SchemaIdentifier, SchemaRegistry


@dataclass
class DeidResult:
    """Result of de-identifying a single free-text input.

    The ``entity_categories``, ``spans`` and ``trace`` fields expose the
    intermediate pipeline *states* for inspection / the web UI.
    """

    original_text: str
    redacted_text: str
    entities: Dict[str, list] = field(default_factory=dict)
    num_chunks: int = 0
    num_passes: int = 0
    # type -> i2b2 eval category (or None)
    entity_categories: Dict[str, Optional[str]] = field(default_factory=dict)
    # located spans in the original text: {start,end,type,placeholder,text}
    spans: list = field(default_factory=list)
    # config echo used for this run
    config: Dict[str, Any] = field(default_factory=dict)
    # per-chunk / per-pass trace (only when trace=True)
    trace: Optional[list] = None
    # how long De-ID took: {seconds, llm_calls, llm_seconds, chunk_seconds}
    timing: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_text": self.original_text,
            "redacted_text": self.redacted_text,
            "entities": self.entities,
            "entity_categories": self.entity_categories,
            "num_chunks": self.num_chunks,
            "num_passes": self.num_passes,
            "spans": self.spans,
            "config": self.config,
            "trace": self.trace,
            "timing": self.timing,
        }


class RedactOR:
    """Top-level façade for text de-identification.

    Args:
        client: An :class:`LLMClient` backend. Defaults to the offline
            :class:`DeterministicDeIDEngine` so the pipeline runs with no API
            key. Pass an :class:`OpenAIClient` for paper-faithful GPT-4o runs.
        config: Hyperparameters (defaults match the paper).
        registry: PHI/PII taxonomy. Defaults to the profile named in ``config``.
        schema_registry: Registry of record schemas for structured inputs.
        hash_salt: Salt for ``shouldHash`` pseudo-anonymization.
    """

    def __init__(
        self,
        client: Optional[LLMClient] = None,
        config: Optional[RedactORConfig] = None,
        registry: Optional[EntityRegistry] = None,
        schema_registry: Optional[SchemaRegistry] = None,
        hash_salt: str = "redactor",
    ):
        self.config = config or RedactORConfig()
        self.registry = registry or get_profile(self.config.entity_profile)
        self.client = client or DeterministicDeIDEngine(self.registry)
        self.auto_deid = AutoDeID(self.client, self.registry, self.config)
        self.schema_registry = schema_registry or SchemaRegistry()
        self.schema_identifier = SchemaIdentifier(self.schema_registry)
        self.processor = DataProcessor(self.auto_deid, self.registry, hash_salt)

    # -- free text -----------------------------------------------------------
    def deidentify_text(self, text: str, trace: bool = False) -> DeidResult:
        """De-identify a single unstructured text (e.g. a clinical note).

        When ``trace`` is set, the result includes the per-chunk / per-pass
        intermediate states (useful for the web UI).
        """
        from .replacer import locate_spans

        t0 = time.perf_counter()
        redacted, fact_dict, chunk_traces, stats = self.auto_deid.redact_with_stats(
            text, collect_trace=trace
        )
        serial_trace = None
        if trace:
            serial_trace = [
                {
                    "index": ct.index,
                    "start_word": ct.start_word,
                    "end_word": ct.end_word,
                    "text": ct.text,
                    "seconds": ct.seconds,
                    "passes": [
                        {
                            "pass_index": pt.pass_index,
                            "input_text": pt.input_text,
                            "found": pt.found,
                            "seconds": pt.seconds,
                        }
                        for pt in ct.passes
                    ],
                }
                for ct in chunk_traces
            ]

        entities = fact_dict.as_dict()
        num_chunks = len(stats.chunk_seconds)
        spans = locate_spans(
            text, fact_dict, self.registry, value_only=self.config.mask_value_only
        )
        timing = {
            "seconds": round(time.perf_counter() - t0, 3),
            "llm_calls": stats.llm_calls,
            "llm_seconds": stats.llm_seconds,
            "chunk_seconds": stats.chunk_seconds,
            "parallel_chunks": self.config.parallel_chunks,
        }
        return DeidResult(
            original_text=text,
            redacted_text=redacted,
            entities=entities,
            num_chunks=num_chunks,
            num_passes=self.config.max_passes,
            entity_categories={t: self.registry.eval_category(t) for t in entities},
            spans=spans,
            config={
                "backend": type(self.client).__name__,
                "model": self.config.model,
                "profile": self.registry.profile_name,
                "max_passes": self.config.max_passes,
                "max_words": self.config.max_words,
                "chunk_overlap_words": self.config.chunk_overlap_words,
                "temperature": self.config.temperature,
                "filter_spans": self.config.filter_spans,
                "mask_value_only": self.config.mask_value_only,
                "parallel_chunks": self.config.parallel_chunks,
            },
            trace=serial_trace,
            timing=timing,
        )

    # -- structured records --------------------------------------------------
    def register_schema(self, definition: Dict[str, Any]) -> Schema:
        """Register an A.9.1-style schema definition and return it."""
        return self.schema_registry.register_definition(definition)

    def deidentify_record(
        self,
        record: Dict[str, Any],
        data_type: Optional[str] = None,
        schema: Optional[Schema] = None,
    ) -> RecordResult:
        """De-identify a structured record using its schema.

        The schema is taken from ``schema`` if given, else resolved from the
        Schema Registry via ``data_type`` or ``record['dataType']``.
        """
        if schema is None:
            schema = self.schema_identifier.identify(record, data_type)
        return self.processor.process(record, schema)
