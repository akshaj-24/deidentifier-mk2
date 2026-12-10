"""Offline stand-in for the v2 LLM calls (no model needed).

Answers both v2 prompts with rules so the v2 pipeline runs end-to-end in tests
and demos. Spans come from v1's regex engine; the roster is just the subject
plus regex-detected names. It cannot resolve "my sister" or attribute details
to people -- that is the LLM's job -- so it tags only names.
"""

from __future__ import annotations

import json
import re
from typing import Dict, List

from ..entities import CLINICAL_PROFILE
from ..llm.base import LLMClient
from ..llm.deterministic import DeterministicDeIDEngine
from .prompts import INPUT_BEGIN, INPUT_END, MENTION_TASK, ROSTER_TASK, extract_section
from .types import normalize_type

_ROSTER_LINE = re.compile(r'^- (P\d+) \([^)]*\): .*?(?:\. Known names: (.*))?$')


def _v2_type(v1_type: str):
    t = normalize_type(v1_type)
    if t:
        return t
    cat = CLINICAL_PROFILE.eval_category(v1_type)
    return cat if cat in ("ID", "CONTACT") else None


class OfflinePersonEngine(LLMClient):
    def __init__(self) -> None:
        self._v1 = DeterministicDeIDEngine(CLINICAL_PROFILE)

    def _spans(self, text: str) -> List[tuple]:
        out = []
        for v1_type, spans in self._v1.extract(text).items():
            t = _v2_type(v1_type)
            if t:
                out.extend((s, t) for s in spans)
        return out

    def complete(self, prompt: str, *, temperature: float = 0.0, json_schema=None) -> str:
        text = extract_section(prompt, INPUT_BEGIN, INPUT_END)
        if prompt.startswith(ROSTER_TASK):
            people = [{"label": "the subject", "role": "subject", "relation": "self", "names": []}]
            return json.dumps({"people": people})
        if prompt.startswith(MENTION_TASK):
            aliases: Dict[str, str] = {}
            for line in prompt.splitlines():
                m = _ROSTER_LINE.match(line)
                if m and m.group(2):
                    for name in json.loads(f"[{m.group(2)}]"):
                        aliases[name.lower()] = m.group(1)
            mentions = []
            for span, t in self._spans(text):
                if t == "NAME":
                    about = aliases.get(span.lower(), f"NEW: person named {span}")
                else:
                    about = "NONE"
                mentions.append({"text": span, "type": t, "about": about})
            return json.dumps({"mentions": mentions})
        return "{}"
