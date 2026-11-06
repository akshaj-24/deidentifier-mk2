"""End-to-end RedactOR text De-ID pipeline (paper Part 1: Auto De-ID).

Ties the components together:

    Schema Identifier -> Data Processor -> Auto De-ID (chunk x pass) -> regex replacer

Audio De-ID and the Auto Relexicalizer are intentionally out of scope here.
"""

from __future__ import annotations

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
    """Result of de-identifying a single free-text input."""

    original_text: str
    redacted_text: str
    entities: Dict[str, list] = field(default_factory=dict)
    num_chunks: int = 0
    num_passes: int = 0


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
    def deidentify_text(self, text: str) -> DeidResult:
        """De-identify a single unstructured text (e.g. a clinical note)."""
        from .chunking import chunk_text

        redacted, fact_dict = self.auto_deid.redact(text)
        num_chunks = len(
            chunk_text(text, self.config.max_words, self.config.chunk_overlap_words)
        )
        return DeidResult(
            original_text=text,
            redacted_text=redacted,
            entities=fact_dict.as_dict(),
            num_chunks=num_chunks,
            num_passes=self.config.max_passes,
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
