import json
import threading
import time

from redactor import RedactOR
from redactor.config import RedactORConfig
from redactor.entities import CLINICAL_PROFILE
from redactor.postfilter import filter_entities, has_date_anchor, keep_span, value_bounds
from redactor.prompts import build_auto_deid_prompt, extract_input_text, static_prompt_prefix
from redactor.replacer import apply_redaction, locate_spans


def test_date_filter_drops_durations_and_relative_times():
    for s in ["3 days", "today", "yesterday", "this morning", "about 9 weeks",
              "48 hours", "08:15", "Monday", "2-3 days", "1.5 weeks", "last winter"]:
        assert not keep_span("DATE", s), s


def test_date_filter_keeps_calendar_dates():
    for s in ["12/03/2021", "23/09", "2021-03-12", "12.03.2021", "16 March",
              "March 2024", "Mar. 3", "2019", "Christmas", "early June",
              "Monday 12/03/2021", "31/04/2025"]:
        assert keep_span("DATE", s), s


def test_month_words_need_a_word_boundary():
    assert not has_date_anchor("marching band")
    assert has_date_anchor("seen in Dec")


def test_phone_filter_drops_short_codes_only():
    assert not keep_span("TELEPHONE_NUMBER", "999")
    assert not keep_span("TELEPHONE_NUMBER", "NHS 111")
    assert keep_span("TELEPHONE_NUMBER", "(650) 555-1234")


def test_filter_entities_removes_empty_types():
    out = filter_entities({"DATE": ["today"], "PERSON": ["Ann Lee"]})
    assert out == {"PERSON": ["Ann Lee"]}


def test_value_bounds_trims_leading_labels():
    span = "NHS number 943 476 5919"
    a, b = value_bounds("MEDICAL_RECORD_NUMBER", span)
    assert span[a:b] == "943 476 5919"
    span = "National Insurance number: NK 92 58 79 A"
    a, b = value_bounds("SSN_OR_TAXPAYER", span)
    assert span[a:b] == "NK 92 58 79 A"
    span = "Patient ID no. 12345"
    a, b = value_bounds("GUID", span)
    assert span[a:b] == "12345"
    span = "DOB: 12/09/1980"
    a, b = value_bounds("DATE", span)
    assert span[a:b] == "12/09/1980"
    span = "aged 76"
    a, b = value_bounds("AGE", span)
    assert span[a:b] == "76"
    # Nothing to trim / no value found -> whole span.
    assert value_bounds("AGE", "76 years old") == (0, len("76 years old"))
    assert value_bounds("PERSON", "Dr. Mary Smith") == (0, len("Dr. Mary Smith"))
    assert value_bounds("MEDICAL_RECORD_NUMBER", "MRN unknown") == (0, len("MRN unknown"))


def test_value_only_masking_keeps_label_words():
    text = "MRN: 12345678. DOB: 12/09/1980. Patient aged 76."
    fact = {"MEDICAL_RECORD_NUMBER": ["MRN: 12345678"], "DATE": ["DOB: 12/09/1980"],
            "AGE": ["aged 76"]}
    out = apply_redaction(text, fact, CLINICAL_PROFILE, value_only=True)
    assert out == "MRN: [MEDICAL_RECORD_NUMBER]. DOB: [DATE]. Patient aged [AGE]."
    full = apply_redaction(text, fact, CLINICAL_PROFILE, value_only=False)
    assert full == "[MEDICAL_RECORD_NUMBER]. [DATE]. Patient [AGE]."
    spans = locate_spans(text, fact, CLINICAL_PROFILE, value_only=True)
    assert [s["text"] for s in spans] == ["12345678", "12/09/1980", "76"]


def test_pass_note_does_not_break_shared_prefix():
    prefix = static_prompt_prefix(CLINICAL_PROFILE)
    for i in (0, 1):
        prompt = build_auto_deid_prompt("some text", CLINICAL_PROFILE, pass_index=i)
        assert prompt.startswith(prefix)
        assert extract_input_text(prompt) == "some text"


class _SlowEchoClient:
    """Returns every capitalised word as PERSON after a short sleep."""

    def __init__(self, delay=0.05):
        self.delay = delay
        self.active = 0
        self.peak = 0
        self.lock = threading.Lock()

    def complete(self, prompt, temperature=0.0, json_schema=None):
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        time.sleep(self.delay)
        with self.lock:
            self.active -= 1
        text = extract_input_text(prompt)
        names = [w for w in text.split() if w[:1].isupper() and w.isalpha()]
        return json.dumps({"PERSON": names})


def _note(n_words):
    words = []
    for i in range(n_words):
        words.append(f"Name{chr(65 + i % 26)}" if i % 10 == 0 else "word")
    return " ".join(words)


def test_parallel_chunks_match_sequential_and_overlap():
    text = _note(700)  # 3 chunks at 256 words
    seq_client, par_client = _SlowEchoClient(), _SlowEchoClient()
    seq = RedactOR(client=seq_client, config=RedactORConfig(max_passes=1))
    par = RedactOR(client=par_client,
                   config=RedactORConfig(max_passes=1, parallel_chunks=True))
    a = seq.deidentify_text(text)
    b = par.deidentify_text(text)
    assert a.entities == b.entities
    assert a.redacted_text == b.redacted_text
    assert seq_client.peak == 1
    assert par_client.peak > 1


def test_timing_is_reported():
    res = RedactOR(client=_SlowEchoClient(0.01),
                   config=RedactORConfig(max_passes=2)).deidentify_text(
        _note(300), trace=True)
    t = res.timing
    assert t["llm_calls"] >= 2
    assert t["seconds"] >= t["llm_seconds"] > 0
    assert len(t["chunk_seconds"]) == res.num_chunks == 2
    assert all("seconds" in p for c in res.trace for p in c["passes"])
    assert "timing" in res.to_dict()
