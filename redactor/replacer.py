"""Regex-based replacer (paper Section 3.2).

Once Auto De-ID has produced the fact dictionary ``D`` (entity type -> list of
extracted text spans), a "regex-based replacer replaces extracted entities with
entity-type masks (e.g. [PERSON])". We replace the *exact extracted span*,
which is why the model is asked to extract the span together with enough
surrounding context to disambiguate the correct occurrence (A.4, "Handling
Context in Redaction"): e.g. it extracts ``76 years old`` (an AGE) rather than
the bare ``76`` that also appears in ``76 mg``.

Replacement rules:
  * Longer spans are replaced first, so ``Dr. Mary Smith`` becomes ``[PERSON]``
    before a nested ``Smith`` could.
  * Matches are constrained to token boundaries so we do not redact a span that
    only appears inside a larger word.
  * All occurrences of a span are replaced (consistent with a regex replacer).
"""

from __future__ import annotations

import re
from typing import Iterable, List, Tuple

from .entities import EntityRegistry


def _boundary_pattern(phrase: str) -> re.Pattern:
    """Compile a regex that matches ``phrase`` at token boundaries."""
    escaped = re.escape(phrase)
    # Only guard a side with a boundary if that side is a word character;
    # spans beginning/ending with punctuation (e.g. "(650) 555-1234") should
    # not require a word boundary there.
    pre = r"(?<![A-Za-z0-9_])" if (phrase[:1].isalnum() or phrase[:1] == "_") else ""
    post = r"(?![A-Za-z0-9_])" if (phrase[-1:].isalnum() or phrase[-1:] == "_") else ""
    return re.compile(pre + escaped + post)


def replace_spans(text: str, items: Iterable[Tuple[str, str]]) -> str:
    """Replace each ``(span, replacement)`` in ``text`` (longest span first).

    Args:
        text: The text to transform.
        items: Iterable of ``(span, replacement)`` pairs.

    Returns:
        The transformed text.
    """
    pairs: List[Tuple[str, str]] = [
        (span, repl) for span, repl in items if span and span.strip()
    ]
    # Deduplicate while keeping the longest spans first so nested spans are
    # masked by their larger parent before being considered on their own.
    seen = set()
    unique: List[Tuple[str, str]] = []
    for span, repl in sorted(pairs, key=lambda pr: len(pr[0]), reverse=True):
        key = (span, repl)
        if key in seen:
            continue
        seen.add(key)
        unique.append((span, repl))

    for span, repl in unique:
        pattern = _boundary_pattern(span)
        # Use a function replacement so backslashes / group refs in ``repl``
        # are treated literally.
        text = pattern.sub(lambda _m, r=repl: r, text)
    return text


def locate_spans(text: str, fact_dict, registry: EntityRegistry) -> List[dict]:
    """Find non-overlapping character spans of every extracted entity in ``text``.

    Used for highlighting the original text in the UI. Longer spans win
    conflicts (same longest-first rule as redaction). Returns a list of dicts
    ``{start, end, type, placeholder, text}`` sorted by position.
    """
    items = fact_dict.items() if hasattr(fact_dict, "items") else fact_dict
    candidates: List[Tuple[int, str, str]] = []  # (length, type, span)
    for etype, spans in items:
        if registry.placeholder(etype) is None:
            continue
        for span in spans:
            if span and span.strip():
                candidates.append((len(span), etype, span))

    claimed: List[Tuple[int, int]] = []
    results: List[dict] = []

    def overlaps(s: int, e: int) -> bool:
        return any(not (e <= cs or s >= ce) for cs, ce in claimed)

    for _length, etype, span in sorted(candidates, key=lambda c: c[0], reverse=True):
        pattern = _boundary_pattern(span)
        for m in pattern.finditer(text):
            s, e = m.start(), m.end()
            if overlaps(s, e):
                continue
            claimed.append((s, e))
            results.append({
                "start": s,
                "end": e,
                "type": etype,
                "placeholder": registry.placeholder(etype),
                "text": m.group(),
            })
    results.sort(key=lambda r: r["start"])
    return results


def apply_redaction(text: str, fact_dict, registry: EntityRegistry) -> str:
    """Redact ``text`` by masking every extracted span with its placeholder.

    Args:
        text: The original text.
        fact_dict: A mapping (or :class:`FactDictionary`) of entity type ->
            iterable of extracted spans.
        registry: The entity registry providing placeholders.

    Returns:
        The redacted text.
    """
    items = fact_dict.items() if hasattr(fact_dict, "items") else fact_dict
    pairs: List[Tuple[str, str]] = []
    for etype, spans in items:
        placeholder = registry.placeholder(etype)
        if placeholder is None:
            continue
        for span in spans:
            pairs.append((span, placeholder))
    return replace_spans(text, pairs)
