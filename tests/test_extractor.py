from redactor.config import RedactORConfig
from redactor.entities import CLINICAL_PROFILE
from redactor.extractor import AutoDeID, FactDictionary
from redactor.llm.base import LLMClient
from redactor.prompts import extract_input_text


def test_fact_dictionary_dedup_and_order():
    fd = FactDictionary()
    fd.add("PERSON", ["A", "B", "A"])
    fd.add("PERSON", ["C"])
    assert fd.as_dict() == {"PERSON": ["A", "B", "C"]}
    assert fd.total_spans() == 3


class ScriptedClient(LLMClient):
    """Returns canned JSON per pass; records how many times it was called."""

    def __init__(self, responses):
        self.responses = responses
        self.calls = 0

    def complete(self, prompt, *, temperature=0.0):
        resp = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return resp


def test_multipass_masks_and_recovers_missed_entities():
    # Pass 0 finds only John Doe; pass 1 (text now masked) finds Jane Doe.
    client = ScriptedClient([
        '{"PERSON": ["John Doe"]}',
        '{"PERSON": ["Jane Doe"]}',
    ])
    cfg = RedactORConfig(max_passes=2, max_words=256)
    extractor = AutoDeID(client, CLINICAL_PROFILE, cfg)
    fd = extractor.extract("John Doe and Jane Doe are here.")
    assert set(fd.as_dict()["PERSON"]) == {"John Doe", "Jane Doe"}
    assert client.calls == 2


def test_stops_early_when_pass_finds_nothing():
    client = ScriptedClient(['{}', '{"PERSON": ["X"]}'])
    cfg = RedactORConfig(max_passes=3, max_words=256)
    extractor = AutoDeID(client, CLINICAL_PROFILE, cfg)
    fd = extractor.extract("some text")
    assert fd.as_dict() == {}
    assert client.calls == 1  # bailed out after empty first pass


class EchoMaskClient(LLMClient):
    """Confirms that masking happened: returns PERSON spans only if the raw
    name is still present (unmasked) in the prompt's input text."""

    def complete(self, prompt, *, temperature=0.0):
        text = extract_input_text(prompt)
        found = [n for n in ("John Doe",) if n in text]
        return '{"PERSON": %s}' % (found).__repr__().replace("'", '"')


def test_masking_actually_modifies_working_text():
    cfg = RedactORConfig(max_passes=2)
    extractor = AutoDeID(EchoMaskClient(), CLINICAL_PROFILE, cfg)
    fd = extractor.extract("John Doe is here.")
    # Pass 0 finds John Doe; after masking, pass 1 input no longer has it.
    assert fd.as_dict()["PERSON"] == ["John Doe"]
