"""Deterministic clean-up of extracted spans (not part of the paper).

Two fixes for over-redaction that were measured on the MedDeID English
synthetic corpus (see ``MedDeID_data/v1_full/ANALYSIS.md``):

1. **Span filters** (:func:`filter_entities`) drop extractions that are never
   identifiers, whatever the model says:

   * ``DATE`` spans with no calendar anchor (no numeric date, month name,
     4-digit year or named holiday): durations (``3 days``), relative times
     (``today``, ``yesterday``), clock times (``08:15``), lone weekdays.
   * ``TELEPHONE_NUMBER`` spans with 4 digits or fewer: emergency and helpline
     short codes (``911``, ``999``, ``111``, ``988``).

2. **Value-only masking** (:func:`value_bounds`). The model extracts each
   identifier with context (``NHS number 123 456 7890``, ``DOB: 12/09/2017``,
   ``aged 76``) so the replacer can find the right occurrence (paper A.4). The
   leading label words are not identifying, so only the value part is masked:
   ``NHS number [MEDICAL_RECORD_NUMBER]`` instead of ``[MEDICAL_RECORD_NUMBER]``.
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

_MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|"
          r"july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|"
          r"dec(?:ember)?)\.?")
_HOLIDAY = (r"(?:christmas|xmas|new year|easter|thanksgiving|boxing day|"
            r"hanukkah|chanukah|diwali|eid|ramadan|halloween|"
            r"independence day|memorial day|labou?r day|bank holiday|"
            r"valentine|passover|yom kippur|lunar new year)")
DATE_ANCHOR = re.compile(
    # 12/03/2021, 23/09, 2021-03-12, 12.03.2021 (not '2-3 days' or '1.5 weeks')
    rf"\d{{1,4}}/\d{{1,2}}(?:/\d{{2,4}})?"
    rf"|\d{{1,4}}-\d{{1,2}}-\d{{1,4}}"
    rf"|\d{{1,2}}\.\d{{1,2}}\.\d{{2,4}}"
    rf"|\b{_MONTH}(?![a-z])"                        # March, Mar., 16 Mar
    rf"|\b(?:1[89]|20)\d{{2}}\b"                     # 1975, 2024
    rf"|\b{_HOLIDAY}",
    re.IGNORECASE,
)

DATE_TYPES = {"DATE", "BIRTH_DATE_TIME", "DEATH_DATE_TIME"}
ID_TYPES = {
    "SSN_OR_TAXPAYER", "MEDICAL_RECORD_NUMBER", "HEALTH_PLAN_ID", "FIN", "GUID",
    "CERTIFICATE_NUMBER", "DRIVER_ID_US", "PASSPORT_NUMBER_US",
    "BANK_ACCOUNT_NUMBER", "BANK_SWIFT", "BANK_ROUTING", "CREDIT_DEBIT_NUMBER",
    "VEHICLE_LICENSE_PLATE_US", "VEHICLE_IDENTIFIER_US",
}

# Words that label a date or age rather than being part of it.
_DATE_LABELS = {"dob", "d.o.b", "d.o.b.", "date", "of", "birth", "born", "died",
                "death", "dod", "on"}
_AGE_LABELS = {"age", "aged", "ages"}
# Short words that label an ID (longer alphabetic words are treated as labels).
_ID_LABELS = {"no", "nr", "id", "#"}


def has_date_anchor(span: str) -> bool:
    return bool(DATE_ANCHOR.search(span))


def keep_span(etype: str, span: str) -> bool:
    """False for spans of ``etype`` that are never identifiers."""
    if etype == "DATE":
        return has_date_anchor(span)
    if etype == "TELEPHONE_NUMBER":
        return len(re.sub(r"\D", "", span)) > 4
    return True


def filter_entities(found: Dict[str, List[str]]) -> Dict[str, List[str]]:
    """Apply :func:`keep_span` to an ``{entity_type: [spans]}`` mapping."""
    out: Dict[str, List[str]] = {}
    for etype, spans in found.items():
        kept = [s for s in spans if keep_span(etype, s)]
        if kept:
            out[etype] = kept
    return out


def _tokens(span: str) -> List[Tuple[int, int]]:
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", span)]


def _norm(tok: str) -> str:
    return tok.lower().rstrip(":#.,").strip("()")


def value_bounds(etype: str, span: str) -> Tuple[int, int]:
    """Character range ``[start, end)`` inside ``span`` that holds the value.

    Only leading label words are trimmed. If trimming would leave nothing
    that looks like a value, the whole span is kept.
    """
    toks = _tokens(span)
    if len(toks) < 2:
        return 0, len(span)
    if etype in ID_TYPES:
        # Trim label words ("NHS number", "MRN:", "Patient ID") but keep short
        # letter groups that belong to the ID itself ("NK 92 58 79 A").
        i = 0
        while i < len(toks) - 1:
            tok = span[toks[i][0]:toks[i][1]]
            word = _norm(tok)
            is_label = (
                not any(c.isdigit() for c in tok)
                and (tok.endswith(":") or word in _ID_LABELS
                     or (word.isalpha() and len(word) >= 3))
            )
            if not is_label:
                break
            i += 1
        start = toks[i][0]
        if not any(c.isdigit() for c in span[start:]):
            return 0, len(span)
        return start, len(span)
    if etype in DATE_TYPES:
        labels = _DATE_LABELS
    elif etype == "AGE":
        labels = _AGE_LABELS
    else:
        return 0, len(span)
    i = 0
    while i < len(toks) - 1:
        s, e = toks[i]
        tok = span[s:e]
        if _norm(tok) in labels or (tok.endswith(":") and not any(c.isdigit() for c in tok)):
            i += 1
            continue
        break
    start = toks[i][0]
    if etype in DATE_TYPES and not has_date_anchor(span[start:]):
        return 0, len(span)
    if etype == "AGE" and not any(c.isdigit() for c in span[start:]):
        return 0, len(span)
    return start, len(span)
