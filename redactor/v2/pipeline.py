"""v2 person-centric De-ID pipeline.

    1. Roster pass    (LLM, whole document)   who are the people?
    2. Mention pass   (LLM, chunk x pass)     every identifying span, verbatim,
                                              tagged P# | NEW: ... | NONE
    3. Locate         (code)                  exact offsets, chunk-local first,
                                              then a global sweep for recall
    4. Profiles       (code)                  person <- their tagged mentions
    5. Redact         (code)                  every mention, attached or not

Invariant: redaction is driven by mentions, never by people. A span the model
could not attribute to anyone is still redacted.
"""

from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

from ..llm.base import LLMClient
from ..replacer import replace_spans
from .model import Mention, Person, V2Result
from .prompts import (
    MENTION_SCHEMA,
    ROSTER_SCHEMA,
    build_mention_prompt,
    build_roster_prompt,
    parse_about,
    parse_json_object,
)
from .types import ROLES, normalize_type

_WORD_RE = re.compile(r"\S+")
_MASK_RE = re.compile(r"\[[A-Z_]+(?::P\d+)?\]")
_POSSESSIVE_RE = re.compile(r"(?<=\w)['’]s$")
_DETERMINER_RE = re.compile(r"^(the|my|your|his|her|their|our|a|an|this|that)\b", re.I)
_CAPITALIZED_RE = re.compile(r"\b[A-Z]")
_ROLE_WORDS = {
    "patient", "the patient", "client", "subject", "user", "assistant", "interviewer",
    "doctor", "the doctor", "nurse", "therapist", "psychiatrist", "counsellor", "counselor",
    "mom", "mum", "mommy", "dad", "daddy", "mother", "father", "parents", "parent",
    "sister", "brother", "sibling", "siblings", "son", "daughter", "child", "children", "kids",
    "wife", "husband", "partner", "spouse", "boyfriend", "girlfriend", "friend", "family",
    "grandma", "grandpa", "grandmother", "grandfather", "aunt", "uncle", "cousin",
    "i", "me", "you", "he", "she", "they", "him", "her", "them", "we", "us",
}


def clean_name(raw: str, require_capital: bool = False) -> Optional[str]:
    """Return the name part of ``raw``, or ``None`` if it is not a name.

    Drops pronouns and bare role words ("the patient", "mom"). A leading
    determiner/possessive is trimmed up to the first capitalized word, so
    "my friend Sam" -> "Sam" and "the patient" -> None. ``require_capital``
    (used for roster names, which are swept across the whole document) also
    rejects all-lowercase names.
    """
    s = _POSSESSIVE_RE.sub("", (raw or "").strip())  # "Dr. Kowal’s" -> "Dr. Kowal"
    if not s or s.lower() in _ROLE_WORDS:
        return None
    if _DETERMINER_RE.match(s):
        m = _CAPITALIZED_RE.search(s, _DETERMINER_RE.match(s).end())
        if m is None:
            return None
        s = s[m.start():]
    if require_capital and not _CAPITALIZED_RE.search(s):
        return None
    return s


@dataclass
class V2Config:
    """Settings for :class:`PersonDeID`.

    Attributes:
        max_words: Words per chunk for the mention pass.
        chunk_overlap_words: Words shared by neighbouring chunks.
        max_passes: Mention passes per chunk (later passes see found spans masked).
        temperature: LLM temperature.
        roster_window_words: The roster pass reads the document in windows of
            this many words (one window for typical transcripts).
        placeholder_style: ``"person"`` -> ``[NAME:P2]`` (keeps who-is-who
            in the redacted text); ``"plain"`` -> ``[NAME]`` (v1-comparable).
        max_retries: Extra attempts per LLM call on errors / unparseable output.
    """

    max_words: int = 256
    chunk_overlap_words: int = 32
    max_passes: int = 2
    temperature: float = 0.0
    roster_window_words: int = 12000
    placeholder_style: str = "person"
    max_retries: int = 2

    def __post_init__(self) -> None:
        if self.max_words < 1:
            raise ValueError("max_words must be >= 1")
        if not 0 <= self.chunk_overlap_words < self.max_words:
            raise ValueError("chunk_overlap_words must satisfy 0 <= overlap < max_words")
        if self.max_passes < 1:
            raise ValueError("max_passes must be >= 1")
        if self.placeholder_style not in ("person", "plain"):
            raise ValueError("placeholder_style must be 'person' or 'plain'")


def word_windows(text: str, max_words: int, overlap: int = 0) -> List[Tuple[int, int]]:
    """Character ``(start, end)`` ranges of word-bounded windows over ``text``."""
    words = list(_WORD_RE.finditer(text))
    if not words:
        return []
    ranges = []
    step = max_words - overlap
    i = 0
    while i < len(words):
        j = min(i + max_words, len(words))
        ranges.append((words[i].start(), words[j - 1].end()))
        if j >= len(words):
            break
        i += step
    return ranges


def _boundary_re(phrase: str, ignore_case: bool = False) -> "re.Pattern":
    pre = r"(?<![A-Za-z0-9_])" if (phrase[:1].isalnum() or phrase[:1] == "_") else ""
    post = r"(?![A-Za-z0-9_])" if (phrase[-1:].isalnum() or phrase[-1:] == "_") else ""
    return re.compile(pre + re.escape(phrase) + post, re.IGNORECASE if ignore_case else 0)


def _find(text: str, phrase: str, lo: int = 0, hi: Optional[int] = None) -> List[Tuple[int, int]]:
    """Occurrences of ``phrase`` in ``text[lo:hi]`` (case-sensitive, else case-insensitive)."""
    hi = len(text) if hi is None else hi
    for ic in (False, True):
        hits = [(m.start(), m.end()) for m in _boundary_re(phrase, ic).finditer(text, lo, hi)]
        if hits:
            return hits
    return []


_FAMILY = re.compile(r"\b(mother|mom|mum|father|dad|sister|brother|son|daughter|wife|husband|"
                     r"partner|spouse|aunt|uncle|cousin|grand\w*|niece|nephew|child|kid|"
                     r"parent|sibling|fianc\w*|girlfriend|boyfriend|ex)\b", re.I)
_CLINICIAN = re.compile(r"\b(doctor|dr|nurse|therapist|psychiatrist|psychologist|clinician|"
                        r"counsel+or|physician|gp|specialist|surgeon|social worker)\b", re.I)


def _guess_role(label: str) -> str:
    if _CLINICIAN.search(label):
        return "clinician"
    if _FAMILY.search(label):
        return "family"
    return "other"


def _clean_relation(label: str) -> str:
    return re.sub(r"^(the\s+)?(subject|patient)'?s\s+", "", label.strip(), flags=re.I)


class PersonDeID:
    """v2 De-ID: builds a person graph and redacts every identifying mention."""

    def __init__(self, client: LLMClient, config: Optional[V2Config] = None):
        self.client = client
        self.config = config or V2Config()

    # ------------------------------------------------------------------ LLM
    def _call(self, prompt: str, schema: Dict[str, Any], key: str, stats: Dict[str, Any]):
        """Call the model and return the list under ``key`` (or ``None`` on failure)."""
        last_exc: Optional[Exception] = None
        for attempt in range(self.config.max_retries + 1):
            stats["llm_calls"] += 1
            try:
                raw = self.client.complete(prompt, temperature=self.config.temperature,
                                           json_schema=schema)
            except Exception as exc:  # network / server errors
                last_exc = exc
                time.sleep(min(8, 2 ** attempt) if attempt else 0)
                continue
            data = parse_json_object(raw)
            if data is not None and isinstance(data.get(key), list):
                return data[key]
            stats["unparseable_responses"] += 1
        if last_exc is not None:
            raise last_exc
        stats["failed_calls"] += 1
        return None

    # -------------------------------------------------------------- roster
    def _build_roster(self, text: str, stats, trace) -> Dict[str, Person]:
        raw_people: List[Dict[str, Any]] = []
        for lo, hi in word_windows(text, self.config.roster_window_words):
            items = self._call(build_roster_prompt(text[lo:hi]), ROSTER_SCHEMA, "people", stats)
            raw_people.extend(p for p in (items or []) if isinstance(p, dict))
        if trace is not None:
            trace["roster_raw"] = raw_people

        subject = Person(id="P1", label="the subject", role="subject", relation="self")
        others: List[Person] = []

        def names_of(p: Dict[str, Any]) -> List[str]:
            names = []
            for n in p.get("names") or []:
                name = clean_name(str(n), require_capital=True)
                if name:
                    names.append(name)
                else:
                    stats["dropped_role_words"] += 1
            return names

        def add_aliases(person: Person, names: List[str]) -> None:
            for n in names:
                if n.lower() not in (a.lower() for a in person.aliases):
                    person.aliases.append(n)

        seen_subject = False
        for p in raw_people:
            role = str(p.get("role", "")).strip().lower()
            label = str(p.get("label", "")).strip() or "unnamed person"
            names = names_of(p)
            if role == "subject":
                if not seen_subject:
                    subject.label = label
                    seen_subject = True
                add_aliases(subject, names)
                continue
            role = role if role in ROLES else _guess_role(label)
            # Merge windows' duplicates only on a shared name or identical label.
            lowered = {n.lower() for n in names}
            match = next((o for o in others
                          if (lowered & {a.lower() for a in o.aliases})
                          or o.label.lower() == label.lower()), None)
            if match:
                add_aliases(match, names)
                continue
            rel = str(p.get("relation", "")).strip() or None
            others.append(Person(id="", label=label, role=role, relation=rel))
            add_aliases(others[-1], names)

        roster = {"P1": subject}
        for i, o in enumerate(others, start=2):
            o.id = f"P{i}"
            roster[o.id] = o
        return roster

    # ------------------------------------------------------------ mentions
    def _resolve_new(self, label: str, text: str, mtype: str,
                     roster: Dict[str, Person], new_labels: Dict[str, str]) -> str:
        # NEW people merge only on an identical description. A shared name is
        # not enough: the model saw the roster and still said NEW, and wrongly
        # merging two people is worse than keeping one person split in two.
        key = label.lower()
        if key in new_labels:
            return new_labels[key]
        pid = f"P{len(roster) + 1}"
        person = Person(id=pid, label=label, role=_guess_role(label),
                        relation=_clean_relation(label) or None, origin="discovered")
        if mtype == "NAME":
            person.aliases.append(text)
        roster[pid] = person
        new_labels[key] = pid
        return pid

    def _tag_chunks(self, text: str, roster: Dict[str, Person], stats, trace):
        """Run the mention pass. Returns ``[(lo, hi, chunk_idx, text, type, person_id)]``."""
        tagged = []
        new_labels: Dict[str, str] = {}
        chunks = word_windows(text, self.config.max_words, self.config.chunk_overlap_words)
        stats["chunks"] = len(chunks)
        for ci, (lo, hi) in enumerate(chunks):
            original = text[lo:hi]
            working = original
            ctrace = {"index": ci, "start": lo, "end": hi, "passes": []}
            for pass_index in range(self.config.max_passes):
                roster_view = [{"id": p.id, "role": p.role, "label": p.label, "aliases": p.aliases}
                               for p in roster.values()]
                prompt = build_mention_prompt(working, roster_view, pass_index)
                items = self._call(prompt, MENTION_SCHEMA, "mentions", stats) or []
                found, dropped = [], []
                for it in items:
                    if not isinstance(it, dict):
                        continue
                    span = str(it.get("text", "")).strip()
                    mtype = normalize_type(str(it.get("type", "")))
                    if mtype == "NAME":
                        name = clean_name(span)
                        if name is None:
                            stats["dropped_role_words"] += 1
                            dropped.append(it)
                            continue
                        span = name
                    if not span or mtype is None or _MASK_RE.search(span) or not _find(original, span):
                        stats["dropped_not_in_text"] += 1
                        dropped.append(it)
                        continue
                    kind, val = parse_about(it.get("about"))
                    if kind == "id":
                        pid = val if val in roster else None
                        if pid is None:
                            stats["unknown_person_ids"] += 1
                    elif kind == "new":
                        pid = self._resolve_new(val, span, mtype, roster, new_labels)
                    else:
                        pid = None
                    found.append((span, mtype, pid))
                    tagged.append((lo, hi, ci, span, mtype, pid))
                if trace is not None:
                    ctrace["passes"].append({
                        "pass": pass_index,
                        "input_text": working,
                        "found": [{"text": s, "type": t, "person_id": p} for s, t, p in found],
                        "dropped": dropped,
                    })
                if not found:
                    break
                if pass_index + 1 < self.config.max_passes:
                    working = replace_spans(working, [(s, f"[{t}]") for s, t, _ in found])
            if trace is not None:
                trace["chunks"].append(ctrace)
        return tagged

    # -------------------------------------------------------------- locate
    @staticmethod
    def _locate(text: str, tagged, roster: Dict[str, Person]) -> List[Mention]:
        claims: List[Mention] = []

        def claim(s: int, e: int, mtype: str, pid: Optional[str], source: str, chunk) -> None:
            overlapping = [m for m in claims if not (e <= m.start or s >= m.end)]
            for m in overlapping:
                if (m.start, m.end) == (s, e):
                    if m.person_id is None and pid is not None:
                        m.person_id = pid  # e.g. a chunk overlap where only one tagged a person
                    return
                if not (s <= m.start and m.end <= e):
                    return  # partial overlap: keep the existing claim
            # New span strictly contains every overlapping claim: absorb them.
            inherited = {m.person_id for m in overlapping if m.person_id}
            if pid is None and len(inherited) == 1:
                pid = inherited.pop()
            for m in overlapping:
                claims.remove(m)
            claims.append(Mention("", mtype, text[s:e], s, e, pid, source, chunk))

        # 1) Chunk-local: each tagged span is placed inside the chunk it came from,
        #    so two different "John"s in different chunks keep different people.
        for lo, hi, ci, span, mtype, pid in sorted(tagged, key=lambda t: len(t[3]), reverse=True):
            for s, e in _find(text, span, lo, hi):
                claim(s, e, mtype, pid, "model", ci)

        # 2) Global sweep for recall: every extracted string and roster name,
        #    everywhere in the document. Person only if unambiguous.
        owners: Dict[str, set] = {}
        types: Dict[str, Counter] = {}
        for *_r, span, mtype, pid in tagged:
            owners.setdefault(span, set())
            if pid:
                owners[span].add(pid)
            types.setdefault(span, Counter())[mtype] += 1
        roster_only = set()
        for p in roster.values():
            for alias in p.aliases:
                if len(alias) < 2:
                    continue
                if alias not in types:
                    roster_only.add(alias)
                owners.setdefault(alias, set()).add(p.id)
                types.setdefault(alias, Counter())["NAME"] += 1
        for span in sorted(types, key=len, reverse=True):
            if span.isdigit() and len(span) < 4:
                # A bare "9" tagged as an age stays redacted where it was tagged,
                # but sweeping it would also mask "9 am", "9 mg", ... (years are kept).
                continue
            mtype = types[span].most_common(1)[0][0]
            pid = next(iter(owners[span])) if len(owners[span]) == 1 else None
            source = "roster" if span in roster_only else "sweep"
            for s, e in _find(text, span):
                claim(s, e, mtype, pid, source, None)

        claims.sort(key=lambda m: m.start)
        for i, m in enumerate(claims, start=1):
            m.id = f"M{i}"
        return claims

    # -------------------------------------------------------------- public
    def deidentify(self, text: str, trace: bool = False) -> V2Result:
        stats: Dict[str, Any] = dict(llm_calls=0, failed_calls=0, unparseable_responses=0,
                                     unknown_person_ids=0, dropped_not_in_text=0,
                                     dropped_role_words=0, chunks=0)
        tr: Optional[Dict[str, Any]] = {"chunks": []} if trace else None
        if not text or not text.strip():
            return V2Result(text, text, [], [], asdict(self.config), dict(stats), tr)

        roster = self._build_roster(text, stats, tr)
        tagged = self._tag_chunks(text, roster, stats, tr)
        mentions = self._locate(text, tagged, roster)

        for m in mentions:
            if m.person_id in roster:
                roster[m.person_id].add_evidence(m)

        redacted = self._redact(text, mentions)
        people = list(roster.values())
        stats.update({
            "people": len(people),
            "mentions": len(mentions),
            "attached": sum(1 for m in mentions if m.person_id),
            "unattached": sum(1 for m in mentions if not m.person_id),
            "by_type": dict(Counter(m.type for m in mentions)),
            "by_source": dict(Counter(m.source for m in mentions)),
        })
        return V2Result(text, redacted, people, mentions, asdict(self.config), dict(stats), tr)

    def _redact(self, text: str, mentions: List[Mention]) -> str:
        out, pos = [], 0
        for m in mentions:  # sorted, non-overlapping
            out.append(text[pos:m.start])
            if self.config.placeholder_style == "person" and m.person_id:
                out.append(f"[{m.type}:{m.person_id}]")
            else:
                out.append(f"[{m.type}]")
            pos = m.end
        out.append(text[pos:])
        return "".join(out)
