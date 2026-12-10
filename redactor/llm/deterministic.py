"""Deterministic, offline PHI/PII extraction engine.

This is a *rule-based stand-in* for the LLM so the full RedactOR pipeline
(schema processing -> chunking -> multi-pass extraction -> regex replacement)
runs end-to-end with no API key, for development, testing and demos. It is
intentionally conservative pattern-matching and is **not** a substitute for the
LLM backend's recall/precision -- swap in :class:`OpenAIClient` for real use.

It implements the same :class:`LLMClient` interface: it reads the input text
back out of the prompt (via the prompt's delimiters) and returns a JSON object
in exactly the format the LLM is asked to produce.
"""

from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Tuple

from ..entities import EntityRegistry
from ..prompts import extract_input_text
from .base import LLMClient

# Ordered (entity_type, compiled_regex). Earlier patterns win span conflicts,
# so specific/compound patterns (ADDRESS, ORGANIZATION) precede generic ones
# (LOCATION, PERSON).
_MONTHS = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)"
)

# Each entry is (entity_type, compiled_regex, group) where ``group`` selects
# which capture group becomes the redacted span (0 = whole match).
_PATTERNS: List[Tuple[str, "re.Pattern", int]] = [
    ("EMAIL", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), 0),
    ("URL", re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE), 0),
    ("MAC_ADDRESS", re.compile(r"\b(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}\b"), 0),
    ("SSN_OR_TAXPAYER", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), 0),
    ("IP_ADDRESS", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), 0),
    ("TELEPHONE_NUMBER", re.compile(
        r"\(?\d{3}\)?[\s.\-]?\d{3}[\s.\-]\d{4}\b"), 0),
    # Labelled medical record / health-plan numbers: redact just the id token.
    ("MEDICAL_RECORD_NUMBER", re.compile(r"\bMRN\s*#?:?\s*(\d{4,})", re.IGNORECASE), 1),
    ("HEALTH_PLAN_ID", re.compile(r"\b[A-Z]{4,6}-\d{3,}\b"), 0),
    # Insurance / financial identifiers like INS-789456123.
    ("FIN", re.compile(r"\b[A-Z]{2,6}-\d{4,}\b"), 0),
    # Street address incl. optional city/state/ZIP tail.
    ("ADDRESS", re.compile(
        r"\b\d{1,6}\s+[A-Z][A-Za-z.]*(?:\s+[A-Z][A-Za-z.]*)*\s+"
        r"(?:St|Street|Ave|Avenue|Rd|Road|Blvd|Dr|Drive|Lane|Ln|Ct|Court|"
        r"Way|Pl|Place)\.?"
        r"(?:,\s*[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)*)?"
        r"(?:,\s*[A-Z]{2})?(?:\s+\d{5}(?:-\d{4})?)?"), 0),
    # Named organizations ending in an org keyword.
    ("ORGANIZATION", re.compile(
        r"\b(?:[A-Z][A-Za-z&.]+\s+)+"
        r"(?:Hospital|Clinic|Center|Centre|Corp(?:oration)?|Inc|LLC|Ltd|"
        r"Laboratories|Labs|Institute|University|College|School|Practice|"
        r"Associates|Group|Partners|Pharmacy|Medical Center|"
        r"Health(?:\s+System|\s+Center)?)\b"), 0),
    # Dates: numeric and month-name forms.
    ("DATE", re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"), 0),
    ("DATE", re.compile(r"\b\d{4}-\d{2}-\d{2}\b"), 0),
    ("DATE", re.compile(rf"\b{_MONTHS}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s*\d{{0,4}}",
                        re.IGNORECASE), 0),
    ("DATE", re.compile(rf"\b\d{{1,2}}\s+{_MONTHS}\.?\s*\d{{0,4}}", re.IGNORECASE), 0),
    # Ages, with context.
    ("AGE", re.compile(r"\b\d{1,3}[\s-]?year[\s-]?old\b", re.IGNORECASE), 0),
    ("AGE", re.compile(r"\b\d{1,3}\s*(?:years?|yrs?|yo|y/o)\s*(?:old)?\b",
                       re.IGNORECASE), 0),
    ("AGE", re.compile(r"\baged?\s+\d{1,3}\b", re.IGNORECASE), 0),
    # Person names with an honorific title.
    ("PERSON", re.compile(
        r"\b(?:Dr|Mr|Mrs|Ms|Miss|Prof|Rev)\.?\s+"
        r"[A-Z][a-z]+(?:\s+(?:[A-Z]\.|[A-Z][a-z]+)){0,2}"), 0),
    # Generic capitalized name bigram/trigram (filtered below).
    ("PERSON", re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z]\.?)?\s+[A-Z][a-z]+\b"), 0),
]

# Org-like keywords: a generic PERSON candidate containing one of these is an
# organization fragment, not a person name.
_ORG_TAIL = re.compile(
    r"(?:Hospital|Clinic|Center|Centre|Corp|Corporation|Inc|LLC|Ltd|"
    r"Laboratories|Labs|Institute|University|College|School|Health|Medical|"
    r"General|Practice|Associates|Pharmacy|Behavioral)",
    re.IGNORECASE,
)

# Common capitalized non-name words (section headers, HIPAA phrases). A generic
# PERSON candidate containing any of these is rejected to curb false positives.
_PERSON_STOP = {
    "social", "security", "number", "past", "history", "chief", "complaint",
    "plan", "contact", "insurance", "follow", "patient", "medications",
    "intake", "note", "psychiatry", "present", "illness", "assessment",
    "review", "systems", "family", "medical", "date", "name", "id", "mrn",
}


class DeterministicDeIDEngine(LLMClient):
    """Regex/heuristic entity extractor exposed as an :class:`LLMClient`."""

    def __init__(self, registry: Optional[EntityRegistry] = None):
        self.registry = registry

    def _allowed(self, etype: str) -> bool:
        return self.registry is None or self.registry.has(etype)

    def complete(self, prompt: str, *, temperature: float = 0.0, json_schema=None) -> str:
        text = extract_input_text(prompt)
        found = self.extract(text)
        # Emit every allowed key (empty lists included), matching the format
        # the LLM is instructed to produce.
        out: Dict[str, List[str]] = {}
        if self.registry is not None:
            for name in self.registry.names():
                out[name] = found.get(name, [])
        else:
            out = found
        return json.dumps(out)

    def extract(self, text: str) -> Dict[str, List[str]]:
        """Return ``{entity_type: [spans]}`` detected in ``text``."""
        claimed: List[Tuple[int, int]] = []
        result: Dict[str, List[str]] = {}

        def overlaps(start: int, end: int) -> bool:
            return any(not (end <= s or start >= e) for s, e in claimed)

        for etype, pattern, group in _PATTERNS:
            if not self._allowed(etype):
                continue
            for m in pattern.finditer(text):
                if group and m.group(group) is not None:
                    start, end = m.start(group), m.end(group)
                    span = m.group(group).strip()
                else:
                    start, end = m.start(), m.end()
                    span = m.group().strip()
                if not span:
                    continue
                if overlaps(start, end):
                    continue
                # Filter the generic PERSON heuristic: skip organization
                # fragments and capitalized non-name phrases.
                if etype == "PERSON":
                    if _ORG_TAIL.search(span):
                        continue
                    if any(tok.lower() in _PERSON_STOP for tok in span.split()):
                        continue
                claimed.append((start, end))
                bucket = result.setdefault(etype, [])
                if span not in bucket:
                    bucket.append(span)
        return result
