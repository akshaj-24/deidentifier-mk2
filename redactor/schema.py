"""Schema layer: Schema Identifier, Schema Registry, and per-field rule flags.

Paper Section 3.2 / Appendix A.9.1. Structured records are processed field by
field according to a schema whose fields carry one of four mutually-exclusive
rule flags:

  * ``passThrough``  -> keep the field unchanged (non-PHI/PII data).
  * ``shouldMask``   -> replace with a generic placeholder (e.g. ``[AGE]``).
  * ``shouldHash``   -> pseudo-anonymize by hashing (stable cross-document link).
  * ``autoDeID``     -> run LLM-based Auto De-ID on this free-text field.

The Schema Identifier picks the schema for a record from the Schema Registry
based on the record's ``dataType`` (Section 3.2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


@dataclass
class FieldRule:
    """Rule flags for one schema field (flags are mutually exclusive).

    Precedence if several are set: ``auto_deid`` > ``should_hash`` >
    ``should_mask`` > pass-through.
    """

    name: str
    auto_deid: bool = False
    should_mask: bool = False
    should_hash: bool = False
    entity_type: Optional[str] = None  # placeholder for shouldMask, e.g. "[AGE]"

    @property
    def mode(self) -> str:
        if self.auto_deid:
            return "autoDeID"
        if self.should_hash:
            return "shouldHash"
        if self.should_mask:
            return "shouldMask"
        return "passThrough"

    @classmethod
    def from_properties(cls, name: str, props: Dict[str, Any]) -> "FieldRule":
        """Build from an A.9.1-style property dict (case-insensitive keys)."""
        lower = {str(k).lower(): v for k, v in props.items()}
        return cls(
            name=name,
            auto_deid=_as_bool(lower.get("autodeid", False)),
            should_mask=_as_bool(lower.get("shouldmask", False)),
            should_hash=_as_bool(lower.get("shouldhash", False)),
            entity_type=(lower.get("entity_type")
                         if isinstance(lower.get("entity_type"), str) else None),
        )


@dataclass
class Schema:
    """A record schema: a ``dataType`` plus per-field rules."""

    data_type: str
    fields: Dict[str, FieldRule]
    description: str = ""

    def rule_for(self, field_name: str) -> Optional[FieldRule]:
        return self.fields.get(field_name)

    @classmethod
    def from_definition(cls, definition: Dict[str, Any]) -> "Schema":
        """Build from an A.9.1-style ``schema_definition`` dict.

        Expects ``dataType`` and a ``properties`` map of field -> flag dict.
        """
        data_type = definition.get("dataType") or definition.get("datatype")
        if not data_type:
            raise ValueError("Schema definition must include a 'dataType'.")
        props = definition.get("properties", {})
        fields = {
            name: FieldRule.from_properties(name, spec)
            for name, spec in props.items()
        }
        return cls(
            data_type=data_type,
            fields=fields,
            description=definition.get("description", ""),
        )


class SchemaRegistry:
    """Stores schemas keyed by ``dataType`` (the Schema Registry)."""

    def __init__(self) -> None:
        self._schemas: Dict[str, Schema] = {}

    def register(self, schema: Schema) -> None:
        self._schemas[schema.data_type] = schema

    def register_definition(self, definition: Dict[str, Any]) -> Schema:
        schema = Schema.from_definition(definition)
        self.register(schema)
        return schema

    def get(self, data_type: str) -> Optional[Schema]:
        return self._schemas.get(data_type)

    def __contains__(self, data_type: object) -> bool:
        return isinstance(data_type, str) and data_type in self._schemas


class SchemaIdentifier:
    """Resolves which :class:`Schema` applies to a record (Section 3.2)."""

    def __init__(self, registry: SchemaRegistry):
        self.registry = registry

    def identify(
        self,
        record: Optional[Dict[str, Any]] = None,
        data_type: Optional[str] = None,
    ) -> Schema:
        """Return the schema for ``data_type`` (or ``record['dataType']``)."""
        dt = data_type
        if dt is None and record is not None:
            dt = record.get("dataType") or record.get("datatype")
        if dt is None:
            raise ValueError(
                "Cannot identify schema: no dataType provided and none found "
                "on the record."
            )
        schema = self.registry.get(dt)
        if schema is None:
            raise KeyError(f"No schema registered for dataType {dt!r}.")
        return schema
