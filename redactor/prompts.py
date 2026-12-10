"""Auto De-ID prompt construction (paper Appendix B.1).

The paper does not release verbatim prompts; Appendix B.1 gives a high-level
template with these sections, which we instantiate here:

  * ``{{role}}``                        -> De-Identification Specialist role.
  * ``{{entity_extraction_guidelines}}``-> how to treat text / exclusions.
  * ``{{controls}}``                    -> the enumerated PHI/PII categories.
  * ``{{context_awareness}}``           -> context-sensitive extraction.
  * output-format instructions          -> strict JSON, all keys present.
  * ``{{self_checklist}}``              -> validation checks.
  * ``{{input_text}}``                  -> the clinical text to process.

The output is a JSON object mapping every entity type to a list of extracted
spans (empty list allowed), parseable by ``json.loads`` (Appendix B.1).

The input text is wrapped in explicit delimiters so offline / rule-based
backends can recover it, while real LLMs simply treat them as part of the
prompt.
"""

from __future__ import annotations

import json
import re
from typing import Dict, List

from .entities import EntityRegistry

INPUT_BEGIN = "===BEGIN INPUT TEXT==="
INPUT_END = "===END INPUT TEXT==="


_ROLE = (
    "You are a meticulous clinical De-Identification Specialist. Your task is "
    "to find and extract every instance of Protected Health Information (PHI) "
    "and Personally Identifiable Information (PII) in the clinical text below, "
    "in accordance with privacy regulations such as HIPAA. Favour high recall: "
    "it is safer to extract a borderline identifier than to miss one, but do "
    "not extract purely clinical content (diagnoses, symptoms, medications, "
    "dosages, lab values, vital signs)."
)

_GUIDELINES = (
    "Guidelines:\n"
    "- Extract the exact text span as it appears (preserve original casing, "
    "punctuation and spacing).\n"
    "- For each entity, include just enough surrounding context in the span to "
    "pin down its meaning and position (e.g. extract '76 years old', not the "
    "bare '76'; extract 'Dr. John Smith' including the title).\n"
    "- Do NOT redact medication names, diagnoses, procedures, symptoms, or "
    "numeric clinical values (dosages, vitals, labs).\n"
    "- Distinguish similar types carefully: a full street address is ADDRESS, "
    "a bare city/state/country is LOCATION, a named hospital/clinic/company is "
    "ORGANIZATION.\n"
    "- Do not include pronouns (he, she, they) or bare role words ('the "
    "patient') as PERSON."
)

_CONTEXT_AWARENESS = (
    "Context awareness: the same string can be PHI in one place and harmless "
    "in another. In 'The patient is 76 years old and takes 76 mg of aspirin', "
    "only '76 years old' is an AGE; '76 mg' is a dosage and must NOT be "
    "extracted. Associate each extracted span with the specific occurrence its "
    "context identifies, rather than matching bare strings."
)


def _controls(registry: EntityRegistry) -> str:
    lines = [
        "Extract ONLY the following PHI/PII categories. "
        "For each, the guidance in parentheses says what to include/exclude:"
    ]
    for t in registry:
        lines.append(f"- {t.name}: {t.description}")
    return "\n".join(lines)


def _output_instructions(registry: EntityRegistry) -> str:
    names = registry.names()
    skeleton = {name: ["..."] if i == 0 else [] for i, name in enumerate(names[:2])}
    example = json.dumps(skeleton, indent=2)
    return (
        "Output format: respond with ONLY a single JSON object and nothing "
        "else (no prose, no code fences). The object MUST contain every one of "
        "the entity types above as a key, mapping to a list of the extracted "
        "spans for that type. Use an empty list [] for types with no matches. "
        "Do not add any key that is not in the list above. The output must be "
        "parseable by Python's json.loads. For example it looks like:\n"
        f"{example}\n"
        "(every type must appear as a key)."
    )


def _self_checklist(registry: EntityRegistry) -> str:
    return (
        "Before responding, verify: (1) every key is one of the allowed entity "
        "types; (2) PERSON contains no pronouns or bare role words; (3) AGE "
        "spans refer to a person's age, not dosages/vitals/labs/durations; (4) "
        "dates are under DATE (or BIRTH_DATE_TIME / DEATH_DATE_TIME when "
        "explicitly such), and every DATE span is a calendar date or holiday, "
        "not a duration, relative time ('today', '3 days'), clock time or "
        "season; (5) ORGANIZATION spans carry a proper name, not just a "
        "department or service type; (6) names inside relationship phrases "
        "are listed under PERSON; (7) the response is valid JSON with all "
        "types present."
    )


PASS_NOTE = (
    "Note: some PHI/PII has already been detected and replaced in the "
    "text below with bracketed masks like [PERSON] or [DATE]. Ignore "
    "those masks and focus on finding any remaining, previously-missed "
    "PHI/PII."
)


def static_prompt_prefix(registry: EntityRegistry) -> str:
    """The part of the prompt that never changes for a given registry."""
    return "\n".join([
        _ROLE, "", _GUIDELINES, "", _controls(registry), "",
        _CONTEXT_AWARENESS, "", _output_instructions(registry), "",
        _self_checklist(registry),
    ])


def build_auto_deid_prompt(
    text: str, registry: EntityRegistry, pass_index: int = 0
) -> str:
    """Build the Auto De-ID extraction prompt for one chunk and one pass.

    Args:
        text: The (possibly partially-masked) chunk text to analyse.
        registry: The entity registry defining the allowed types.
        pass_index: 0-based pass number. For passes after the first, a note is
            added explaining that already-found entities appear as ``[TYPE]``
            masks and the model should focus on the remaining PHI/PII.

    Returns:
        The full prompt string.
    """
    # Everything up to the pass note is identical for every chunk and every
    # pass, so an inference server with prefix caching (e.g. vLLM) can reuse
    # it. Only the pass note and the chunk text vary, so they come last.
    parts: List[str] = static_prompt_prefix(registry).split("\n")
    parts.append("")

    if pass_index > 0:
        parts.append(PASS_NOTE)
        parts.append("")

    parts.append("Here is the input text:")
    parts.append(INPUT_BEGIN)
    parts.append(text)
    parts.append(INPUT_END)
    return "\n".join(parts)


def extract_input_text(prompt: str) -> str:
    """Recover the input text region from a prompt built above.

    Used by offline / rule-based backends. Returns an empty string if the
    delimiters are not found.
    """
    start = prompt.find(INPUT_BEGIN)
    end = prompt.find(INPUT_END)
    if start == -1 or end == -1 or end < start:
        return ""
    return prompt[start + len(INPUT_BEGIN):end].strip("\n")


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_entity_json(raw: str) -> Dict[str, List[str]]:
    """Parse a model response into an ``{entity_type: [spans]}`` dict.

    Tolerates code fences and leading/trailing prose by extracting the first
    balanced ``{...}`` block. Returns ``{}`` on failure.
    """
    if not raw:
        return {}
    text = raw.strip()
    text = _FENCE_RE.sub("", text).strip()

    candidate = text
    if not (candidate.startswith("{") and candidate.endswith("}")):
        # Extract the first balanced JSON object.
        start = text.find("{")
        if start == -1:
            return {}
        depth = 0
        end = -1
        for i in range(start, len(text)):
            c = text[i]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end == -1:
            return {}
        candidate = text[start:end + 1]

    try:
        data = json.loads(candidate)
    except (json.JSONDecodeError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}

    result: Dict[str, List[str]] = {}
    for key, value in data.items():
        if not isinstance(key, str):
            continue
        if isinstance(value, list):
            spans = [str(v).strip() for v in value if str(v).strip()]
        elif isinstance(value, str) and value.strip():
            spans = [value.strip()]
        else:
            continue
        if spans:
            result[key] = spans
    return result
