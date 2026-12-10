"""Prompts and output schemas for v2's two LLM calls.

Both calls are kept narrow so a ~30B local model handles them reliably:

1. **Roster** (once per document): "Who are the people in this text?"
   Output: a flat list of ``{label, role, relation, names}``.
2. **Mentions** (per chunk x pass): "Here is the roster. Copy out every
   identifying span verbatim, give its type, and say who it is about."
   Output: a flat list of ``{text, type, about}``.

The model never produces IDs it has to invent, character offsets, or nested
profiles. Code assigns IDs, locates spans and builds profiles.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from .types import IDENTIFIER_TYPES, ROLES, TYPE_NAMES

INPUT_BEGIN = "===BEGIN INPUT TEXT==="
INPUT_END = "===END INPUT TEXT==="
ROSTER_TASK = "TASK: ROSTER"
MENTION_TASK = "TASK: MENTIONS"

# ---------------------------------------------------------------------------
# JSON schemas (used for vLLM / OpenAI structured outputs)
# ---------------------------------------------------------------------------

ROSTER_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "people": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "role": {"type": "string", "enum": ROLES},
                    "relation": {"type": "string"},
                    "names": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["label", "role", "relation", "names"],
            },
        }
    },
    "required": ["people"],
}

MENTION_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "mentions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "type": {"type": "string", "enum": TYPE_NAMES},
                    "about": {"type": "string"},
                },
                "required": ["text", "type", "about"],
            },
        }
    },
    "required": ["mentions"],
}

# ---------------------------------------------------------------------------
# Roster prompt
# ---------------------------------------------------------------------------

_ROSTER_INSTRUCTIONS = """\
You are helping de-identify a clinical document. Your only job right now is to
list the PEOPLE in it.

Who counts as a person:
- The SUBJECT: the patient / interviewee the document is about. In a
  conversation, the subject is the person answering (e.g. the "User" or
  "Patient" speaker), and "I/me/my" in their turns refers to them.
  There is exactly one subject.
- Every other real individual mentioned: clinicians, family members, partners,
  friends, coworkers, anyone else. Include people who are never named
  (e.g. "my mother", "her ex-husband", "my therapist").
- Do NOT include AI assistants, chatbots, or generic groups ("my coworkers",
  "the nurses").
- If two references clearly mean the same individual ("my mom" and "Linda"
  when the text says Linda is the mother), list them once.
- If you are not sure whether two references are the same individual, list
  them separately.

For each person give:
- "label": a short description, e.g. "the subject", "subject's sister",
  "family doctor".
- "role": one of subject, clinician, family, other.
- "relation": their relation to the subject in one or two words
  ("self" for the subject, "sister", "doctor", "coworker"; "" if unknown).
- "names": every name, nickname, initials or surname-with-title used for
  them, copied exactly as written (e.g. "Dr. Kowal", "Mr. Tanaka"). Use []
  if they are never named.

Respond with ONLY a JSON object: {"people": [ ... ]}. List the subject first."""


def build_roster_prompt(text: str) -> str:
    return "\n".join([
        ROSTER_TASK,
        _ROSTER_INSTRUCTIONS,
        "",
        "Here is the document:",
        INPUT_BEGIN,
        text,
        INPUT_END,
    ])


# ---------------------------------------------------------------------------
# Mention prompt
# ---------------------------------------------------------------------------

_MENTION_INSTRUCTIONS = """\
You are a careful clinical de-identification specialist. Find EVERY piece of
identifying information in the text below and say which person it is about.

Rules:
- Copy each span EXACTLY as it appears in the text (same spelling, casing and
  punctuation). Include just enough words to make its meaning clear
  ("53 years old", not "53"; "Dr. Mary Smith", not "Mary").
- Do NOT extract medications, diagnoses, symptoms, procedures, or clinical
  numbers (doses, vitals, lab values). Do NOT extract pronouns or bare role
  words ("my sister", "the doctor") -- those are not identifiers by themselves.
- Recall matters most: if in doubt whether something is identifying, extract it.
- If the same identifier appears several times, list it once per distinct
  wording."""

_ABOUT_RULES = """\
For "about", use:
- a person's id (e.g. "P1") when the span is that person's name or describes
  that person: their age, birth date, job, marital status, children,
  ethnicity, where they live, their employer, their phone number, etc.
- "NEW: <short description>" for a person who is not in the list above,
  e.g. "NEW: subject's cousin" (use the same description each time for the
  same new person).
- "NONE" when it does not belong to a single person (a clinic the subject
  visited, a general date, a place mentioned in passing).
In a conversation, "I/me/my" in the subject's turns refers to the subject."""


def _types_block() -> str:
    lines = ["Identifier types (use exactly these names for \"type\"):"]
    for t in IDENTIFIER_TYPES:
        lines.append(f"- {t.name}: {t.description}")
    return "\n".join(lines)


def format_roster(people: List[Dict[str, Any]]) -> str:
    """Render the roster as one line per person, e.g.

    ``- P2 (clinician): family doctor. Known names: "Dr. Kowal"``
    """
    lines = []
    for p in people:
        line = f"- {p['id']} ({p['role']}): {p['label']}"
        if p.get("aliases"):
            line += ". Known names: " + ", ".join(json.dumps(a, ensure_ascii=False) for a in p["aliases"])
        lines.append(line)
    return "\n".join(lines) if lines else "- (no people listed yet)"


def build_mention_prompt(text: str, roster: List[Dict[str, Any]], pass_index: int = 0) -> str:
    parts = [
        MENTION_TASK,
        _MENTION_INSTRUCTIONS,
        "",
        _types_block(),
        "",
        "People in this document:",
        format_roster(roster),
        "",
        _ABOUT_RULES,
        "",
    ]
    if pass_index > 0:
        parts += [
            "Note: identifiers already found have been replaced in the text with "
            "masks like [NAME] or [DATE]. Ignore the masks and find anything that "
            "was MISSED.",
            "",
        ]
    parts += [
        'Respond with ONLY a JSON object: {"mentions": [{"text": ..., "type": ..., '
        '"about": ...}, ...]}. Use {"mentions": []} if there is nothing.',
        "",
        "Here is the text:",
        INPUT_BEGIN,
        text,
        INPUT_END,
    ]
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Parsing helpers (tolerant: structured output is not guaranteed everywhere)
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_json_object(raw: str) -> Optional[Dict[str, Any]]:
    """Return the first JSON object in ``raw`` (tolerates fences / prose)."""
    if not raw:
        return None
    text = _FENCE_RE.sub("", raw.strip()).strip()
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else None
    except (json.JSONDecodeError, ValueError):
        pass
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        data = json.loads(text[start:i + 1])
                        if isinstance(data, dict):
                            return data
                    except (json.JSONDecodeError, ValueError):
                        pass
                    break
        start = text.find("{", start + 1)
    return None


def extract_section(prompt: str, begin: str, end: str) -> str:
    s, e = prompt.find(begin), prompt.find(end)
    if s == -1 or e == -1 or e < s:
        return ""
    return prompt[s + len(begin):e].strip("\n")


_ABOUT_ID_RE = re.compile(r"^\s*(P\d+)\s*$", re.IGNORECASE)
_ABOUT_NEW_RE = re.compile(r"^\s*NEW\s*[:\-]?\s*(.*)$", re.IGNORECASE)


def parse_about(raw: Any):
    """Parse an ``about`` value into ``("id", "P2")``, ``("new", label)`` or ``("none", None)``."""
    s = str(raw or "").strip()
    m = _ABOUT_ID_RE.match(s)
    if m:
        return "id", m.group(1).upper()
    m = _ABOUT_NEW_RE.match(s)
    if m:
        return "new", (m.group(1).strip().strip('"') or "unnamed person")
    return "none", None
