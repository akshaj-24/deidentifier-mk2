import json

from redactor.v2 import OfflinePersonEngine, PersonDeID, V2Config
from redactor.v2.prompts import (
    INPUT_BEGIN,
    INPUT_END,
    MENTION_TASK,
    ROSTER_TASK,
    extract_section,
    parse_about,
    parse_json_object,
)


class ScriptedModel:
    """Fake LLM: fixed roster; tags each configured span present in the chunk."""

    def __init__(self, roster, spans, broken_calls=0):
        self.roster = roster
        self.spans = spans  # [(text, type, about)]
        self.broken_calls = broken_calls
        self.prompts = []

    def complete(self, prompt, *, temperature=0.0, json_schema=None):
        self.prompts.append(prompt)
        if self.broken_calls:
            self.broken_calls -= 1
            return "sorry, not JSON"
        text = extract_section(prompt, INPUT_BEGIN, INPUT_END)
        if prompt.startswith(ROSTER_TASK):
            return json.dumps({"people": self.roster})
        assert prompt.startswith(MENTION_TASK)
        found = [{"text": t, "type": ty, "about": a} for t, ty, a in self.spans if t in text]
        return json.dumps({"mentions": found})


SUBJECT = {"label": "the subject", "role": "subject", "relation": "self",
           "names": ["Wei Tanaka", "Mr. Tanaka"]}
DOCTOR = {"label": "family doctor", "role": "clinician", "relation": "doctor",
          "names": ["Dr. Anna Kowal", "Dr. Kowal"]}

TRANSCRIPT = (
    "Assistant: I am Dr. Anna Kowal's assistant. Your appointment is June 01.\n"
    "User: My name is Wei Tanaka. I was born March 3, 1970 and I am a retired "
    "teacher. I am married with two kids. My sister Mei lives in Burnaby and works "
    "as a nurse at Northside General Hospital.\n"
    "Assistant: Thank you Mr. Tanaka.\n"
)

SPANS = [
    ("Dr. Anna Kowal", "NAME", "P2"),
    ("June 01", "DATE", "NONE"),
    ("Wei Tanaka", "NAME", "P1"),
    ("March 3, 1970", "BIRTH_DATE", "P1"),
    ("retired teacher", "OCCUPATION", "P1"),
    ("married", "MARITAL_STATUS", "P1"),
    ("two kids", "PARENTHOOD", "P1"),
    ("Mei", "NAME", "NEW: subject's sister"),
    ("Burnaby", "LOCATION", "NEW: subject's sister"),
    ("nurse", "OCCUPATION", "NEW: subject's sister"),
    ("Northside General Hospital", "ORGANIZATION", "NEW: subject's sister"),
]


def run(roster, spans, text, **cfg):
    model = ScriptedModel(roster, spans)
    return PersonDeID(model, V2Config(**cfg)).deidentify(text, trace=True), model


def test_builds_person_profiles_and_redacts_everything():
    res, _ = run([SUBJECT, DOCTOR], SPANS, TRANSCRIPT)
    subject, doctor, sister = res.people
    assert subject.id == "P1" and subject.role == "subject"
    assert subject.names == ["Wei Tanaka", "Mr. Tanaka"]
    assert subject.attributes == {
        "BIRTH_DATE": ["March 3, 1970"],
        "OCCUPATION": ["retired teacher"],
        "MARITAL_STATUS": ["married"],
        "PARENTHOOD": ["two kids"],
    }
    assert doctor.role == "clinician" and doctor.names == ["Dr. Anna Kowal"]
    assert sister.origin == "discovered" and sister.role == "family"
    assert sister.relation == "sister" and sister.names == ["Mei"]
    assert sister.attributes == {"OCCUPATION": ["nurse"]}
    assert sister.context == {"LOCATION": ["Burnaby"], "ORGANIZATION": ["Northside General Hospital"]}

    for span, _t, _a in SPANS:
        assert span not in res.redacted_text
    assert "Mr. Tanaka" not in res.redacted_text  # roster alias, never tagged by the mention pass
    assert "[NAME:P1]" in res.redacted_text and "[DATE]" in res.redacted_text
    assert [m.text for m in res.unattached] == ["June 01"]
    # Every profile fact points back to a located mention.
    by_id = {m.id: m for m in res.mentions}
    for p in res.people:
        for mid in p.mention_ids:
            m = by_id[mid]
            assert res.original_text[m.start:m.end] == m.text and m.person_id == p.id


def test_same_name_in_different_chunks_stays_two_people():
    text = ("My father John is 80 years old. " + "filler " * 40 +
            "My son John is 12 years old.")
    spans = [("John is 80", "NAME", "NEW: subject's father"),
             ("John is 12", "NAME", "NEW: subject's son")]
    # Spans include context so each chunk only tags its own John.
    res, _ = run([SUBJECT], spans, text, max_words=20, chunk_overlap_words=0)
    labels = {p.label: p for p in res.people}
    assert labels["subject's father"].id != labels["subject's son"].id


def test_ambiguous_name_is_redacted_but_unattached():
    text = "John called. " + "x " * 30 + "John came by. " + "y " * 30 + "Later, John left."
    model = ScriptedModel([SUBJECT], [])

    def complete(prompt, *, temperature=0.0, json_schema=None):
        if prompt.startswith(ROSTER_TASK):
            return json.dumps({"people": [SUBJECT]})
        body = extract_section(prompt, INPUT_BEGIN, INPUT_END)
        if "called" in body and "came" not in body:
            return json.dumps({"mentions": [{"text": "John", "type": "NAME", "about": "NEW: neighbour"}]})
        if "came by" in body and "called" not in body:
            return json.dumps({"mentions": [{"text": "John", "type": "NAME", "about": "NEW: coworker"}]})
        return json.dumps({"mentions": []})

    model.complete = complete
    res = PersonDeID(model, V2Config(max_words=15, chunk_overlap_words=0)).deidentify(text)
    assert "John" not in res.redacted_text
    neighbour, coworker = res.people[1], res.people[2]
    assert neighbour.label == "neighbour" and coworker.label == "coworker"  # not merged on "John"
    swept = [m for m in res.mentions if m.source == "sweep"]
    assert swept and all(m.person_id is None for m in swept)  # two owners -> not guessed


def test_global_sweep_links_unambiguous_later_mentions():
    # Only the first chunk tags the name; the sweep finds the later occurrence
    # and links it to P1 because every tag for that string agreed.
    text = "Wei Tanaka came in. " + "words " * 40 + "Wei Tanaka returned."

    def complete(prompt, *, temperature=0.0, json_schema=None):
        if prompt.startswith(ROSTER_TASK):
            return json.dumps({"people": [{**SUBJECT, "names": []}]})
        body = extract_section(prompt, INPUT_BEGIN, INPUT_END)
        if "Wei Tanaka came" in body:
            return json.dumps({"mentions": [{"text": "Wei Tanaka", "type": "NAME", "about": "P1"}]})
        return '{"mentions": []}'

    model = ScriptedModel([], [])
    model.complete = complete
    res = PersonDeID(model, V2Config(max_words=20, chunk_overlap_words=0)).deidentify(text)
    assert "Tanaka" not in res.redacted_text
    assert [m.person_id for m in res.mentions] == ["P1", "P1"]
    assert [m.source for m in res.mentions] == ["model", "sweep"]


def test_longer_span_absorbs_shorter_one():
    # Chunk 1 tags the full name; chunk 3 only tags "Smith". The sweep must
    # still redact the whole "Dr. John Smith" there, not leave "Dr. John".
    text = "Referred to Dr. John Smith. " + "z " * 15 + "Dr. John Smith called."
    doc = {"label": "doctor", "role": "clinician", "relation": "doctor", "names": []}

    def complete(prompt, *, temperature=0.0, json_schema=None):
        if prompt.startswith(ROSTER_TASK):
            return json.dumps({"people": [SUBJECT, doc]})
        body = extract_section(prompt, INPUT_BEGIN, INPUT_END)
        if "Referred" in body and "[" not in body:
            return json.dumps({"mentions": [{"text": "Dr. John Smith", "type": "NAME", "about": "P2"}]})
        if "called" in body and "[" not in body:
            return json.dumps({"mentions": [{"text": "Smith", "type": "NAME", "about": "P2"}]})
        return '{"mentions": []}'

    model = ScriptedModel([], [])
    model.complete = complete
    res = PersonDeID(model, V2Config(max_words=10, chunk_overlap_words=0)).deidentify(text)
    assert "John" not in res.redacted_text and "Dr." not in res.redacted_text
    assert res.person("P2").names == ["Dr. John Smith"]
    assert [m.person_id for m in res.mentions] == ["P2", "P2"]


def test_hallucinated_spans_dropped_unknown_ids_unattached():
    text = "Patient lives in Surrey."
    spans = [("Surrey", "LOCATION", "P9"), ("Vancouver", "LOCATION", "P1")]
    model = ScriptedModel([SUBJECT], spans)
    model.complete_orig = model.complete

    def complete(prompt, **kw):
        if prompt.startswith(MENTION_TASK):
            return json.dumps({"mentions": [{"text": t, "type": ty, "about": a} for t, ty, a in spans]})
        return model.complete_orig(prompt, **kw)

    model.complete = complete
    res = PersonDeID(model, V2Config(max_passes=1)).deidentify(text)
    assert [m.text for m in res.mentions] == ["Surrey"]
    assert res.mentions[0].person_id is None
    assert res.stats["unknown_person_ids"] == 1 and res.stats["dropped_not_in_text"] == 1


def test_retries_unparseable_output():
    model = ScriptedModel([SUBJECT], SPANS, broken_calls=1)
    res = PersonDeID(model, V2Config()).deidentify(TRANSCRIPT)
    assert res.stats["unparseable_responses"] == 1
    assert res.stats["failed_calls"] == 0
    assert "Wei Tanaka" not in res.redacted_text


def test_plain_placeholders_and_json_schema_passed():
    res, model = run([SUBJECT, DOCTOR], SPANS, TRANSCRIPT, placeholder_style="plain")
    assert "[NAME]" in res.redacted_text and ":P" not in res.redacted_text
    d = res.to_dict()
    assert d["version"] == "v2" and d["people"][0]["id"] == "P1"
    assert d["trace"]["chunks"][0]["passes"][0]["found"]


def test_offline_engine_end_to_end():
    res = PersonDeID(OfflinePersonEngine()).deidentify(
        "Mr. John Smith, aged 76, called (415) 555-9087 on 01/02/2024.")
    assert "555-9087" not in res.redacted_text
    assert res.people[0].role == "subject"
    assert res.stats["failed_calls"] == 0


def test_parsers():
    assert parse_about("P3") == ("id", "P3")
    assert parse_about("NEW: subject's cousin") == ("new", "subject's cousin")
    assert parse_about("none") == ("none", None)
    assert parse_json_object('```json\n{"a": "}"}\n```') == {"a": "}"}
    assert parse_json_object('Here: {"mentions": []} done') == {"mentions": []}


def test_clean_name_drops_role_words_and_trims_determiners():
    from redactor.v2.pipeline import clean_name
    assert clean_name("the patient") is None
    assert clean_name("mom") is None and clean_name("Parents") is None
    assert clean_name("my friend Sam") == "Sam"
    assert clean_name("Dr. Kowal’s") == "Dr. Kowal"
    assert clean_name("jen") == "jen"  # lowercase names allowed in tagged mentions...
    assert clean_name("jen", require_capital=True) is None  # ...but not in roster names


def test_role_word_roster_alias_is_not_swept():
    # Regression: the roster listed "the patient" as a subject name, and the
    # sweep then redacted every "the patient" in a 90k-word transcript.
    text = "Wei Tanaka is the patient. " + "w " * 30 + "I asked the patient about mom."
    roster = [{**SUBJECT, "names": ["Wei Tanaka", "the patient", "patient"]}]
    spans = [("Wei Tanaka", "NAME", "P1"), ("mom", "NAME", "NEW: subject's mother")]
    res, _ = run(roster, spans, text, max_words=15, chunk_overlap_words=0)
    assert res.redacted_text.count("the patient") == 2
    assert "mom" in res.redacted_text and "Wei Tanaka" not in res.redacted_text
    assert res.people[0].names == ["Wei Tanaka"] and len(res.people) == 1
    assert res.stats["dropped_role_words"] >= 3 and res.stats["dropped_not_in_text"] == 0


def test_mention_prompt_covers_ages_at_past_events():
    from redactor.v2.prompts import build_mention_prompt
    prompt = build_mention_prompt("x", [])
    assert "when I was 25" in prompt and "durations" in prompt


def test_bare_short_numbers_are_not_swept():
    text = "My son is 9. " + "q " * 30 + "I take my pills at 9 every day. Born 1970, moved 1970."
    spans_first_chunk_only = [("9", "AGE", "NEW: subject's son"), ("1970", "DATE", "NONE")]

    def complete(prompt, *, temperature=0.0, json_schema=None):
        if prompt.startswith(ROSTER_TASK):
            return json.dumps({"people": [SUBJECT]})
        body = extract_section(prompt, INPUT_BEGIN, INPUT_END)
        if "My son" in body and "[" not in body:
            return json.dumps({"mentions": [{"text": t, "type": ty, "about": a}
                                            for t, ty, a in spans_first_chunk_only if t == "9"]})
        if "Born" in body and "[" not in body:
            return json.dumps({"mentions": [{"text": "1970", "type": "DATE", "about": "NONE"}]})
        return '{"mentions": []}'

    model = ScriptedModel([], [])
    model.complete = complete
    res = PersonDeID(model, V2Config(max_words=12, chunk_overlap_words=0)).deidentify(text)
    assert res.redacted_text.startswith("My son is [AGE:P2].")
    assert "pills at 9 every day" in res.redacted_text  # not swept
    assert "1970" not in res.redacted_text  # 4-digit years still swept
