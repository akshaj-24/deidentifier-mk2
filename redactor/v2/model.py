"""v2 data model: people, mentions, and the document's entity graph.

The graph is the core of v2:

* A :class:`Mention` is one located occurrence of an identifier in the text
  (exact character offsets), with its type and, if known, the person it is
  about. **Every** mention is redacted, whether or not it has a person.
* A :class:`Person` is one real individual in the document: the subject
  (the patient / interviewee), clinicians, family, others. Named or not.
  Its profile (names + attributes) is built purely from the mentions linked to
  it, so every fact in a profile points back to text evidence.

The model never writes a profile directly. It only lists people (roster pass)
and tags spans with who they are about (mention pass); code builds the rest.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .types import ATTRIBUTE_TYPES


@dataclass
class Mention:
    id: str  # "M1", "M2", ... in document order
    type: str  # a v2 identifier type
    text: str  # exact text at [start, end)
    start: int
    end: int
    person_id: Optional[str] = None  # None => unattached (still redacted)
    source: str = "model"  # "model" (tagged in its chunk) | "sweep" | "roster"
    chunk: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "person_id": self.person_id,
            "source": self.source,
            "chunk": self.chunk,
        }


@dataclass
class Person:
    id: str  # "P1" is always the subject
    label: str  # short description, e.g. "subject's sister"
    role: str  # subject | clinician | family | other
    relation: Optional[str] = None  # relation to the subject, e.g. "sister"
    aliases: List[str] = field(default_factory=list)  # names from the roster pass
    origin: str = "roster"  # "roster" | "discovered" (added from a NEW tag)
    mention_ids: List[str] = field(default_factory=list)
    names: List[str] = field(default_factory=list)  # distinct NAME mention texts
    attributes: Dict[str, List[str]] = field(default_factory=dict)  # type -> distinct texts
    context: Dict[str, List[str]] = field(default_factory=dict)  # dates/places/contacts tied to them

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "role": self.role,
            "relation": self.relation,
            "origin": self.origin,
            "names": list(self.names),
            "attributes": {k: list(v) for k, v in self.attributes.items()},
            "context": {k: list(v) for k, v in self.context.items()},
            "mention_ids": list(self.mention_ids),
            "mention_count": len(self.mention_ids),
        }

    def add_evidence(self, m: Mention) -> None:
        self.mention_ids.append(m.id)
        if m.type == "NAME":
            bucket = self.names
        elif m.type in ATTRIBUTE_TYPES:
            bucket = self.attributes.setdefault(m.type, [])
        else:
            bucket = self.context.setdefault(m.type, [])
        if m.text not in bucket:
            bucket.append(m.text)


@dataclass
class V2Result:
    original_text: str
    redacted_text: str
    people: List[Person]
    mentions: List[Mention]
    config: Dict[str, Any]
    stats: Dict[str, Any]
    trace: Optional[Dict[str, Any]] = None

    @property
    def unattached(self) -> List[Mention]:
        return [m for m in self.mentions if m.person_id is None]

    def person(self, pid: str) -> Optional[Person]:
        return next((p for p in self.people if p.id == pid), None)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": "v2",
            "original_text": self.original_text,
            "redacted_text": self.redacted_text,
            "people": [p.to_dict() for p in self.people],
            "mentions": [m.to_dict() for m in self.mentions],
            "unattached_mention_ids": [m.id for m in self.unattached],
            "config": self.config,
            "stats": self.stats,
            "trace": self.trace,
        }
