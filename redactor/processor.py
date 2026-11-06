"""Data Processor: schema-agnostic, field-by-field record de-identification.

Paper Section 3.2 and worked example A.9. Each field is handled by its rule
flag:

  * ``passThrough`` -> value kept as-is.
  * ``shouldMask``  -> value replaced by a generic placeholder (field's
    ``entity_type`` if given, else ``[MASKED]``).
  * ``shouldHash``  -> value pseudo-anonymized with a salted hash so the same
    identifier maps to the same token across documents in a domain.
  * ``autoDeID``    -> free text redacted by the LLM Auto De-ID component.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from .entities import EntityRegistry
from .extractor import AutoDeID
from .schema import Schema


def pseudonymize(value: Any, salt: str) -> str:
    """Return a stable, salted hash token for ``value`` (HIPAA "shouldHash")."""
    digest = hashlib.sha256(f"{salt}|{value}".encode("utf-8")).hexdigest()
    return f"HASH({digest[:16]})"


@dataclass
class RecordResult:
    """Result of de-identifying a structured record."""

    record: Dict[str, Any]
    field_modes: Dict[str, str] = field(default_factory=dict)
    # entity_type -> spans found, aggregated across autoDeID fields.
    entities: Dict[str, list] = field(default_factory=dict)


class DataProcessor:
    """Applies a :class:`Schema` to a structured record."""

    def __init__(
        self,
        auto_deid: AutoDeID,
        registry: EntityRegistry,
        hash_salt: str = "redactor",
    ):
        self.auto_deid = auto_deid
        self.registry = registry
        self.hash_salt = hash_salt

    def process(self, record: Dict[str, Any], schema: Schema) -> RecordResult:
        out: Dict[str, Any] = {}
        modes: Dict[str, str] = {}
        agg_entities: Dict[str, list] = {}

        for key, value in record.items():
            # Control/meta fields with no rule are passed through untouched.
            rule = schema.rule_for(key)
            if rule is None:
                out[key] = value
                modes[key] = "passThrough"
                continue

            if rule.auto_deid:
                redacted, fact_dict = self.auto_deid.redact(
                    value if isinstance(value, str) else str(value)
                )
                out[key] = redacted
                modes[key] = "autoDeID"
                for etype, spans in fact_dict.items():
                    bucket = agg_entities.setdefault(etype, [])
                    for span in spans:
                        if span not in bucket:
                            bucket.append(span)
            elif rule.should_hash:
                out[key] = pseudonymize(value, self.hash_salt)
                modes[key] = "shouldHash"
            elif rule.should_mask:
                out[key] = rule.entity_type or "[MASKED]"
                modes[key] = "shouldMask"
            else:
                out[key] = value
                modes[key] = "passThrough"

        return RecordResult(record=out, field_modes=modes, entities=agg_entities)
