from redactor.entities import CLINICAL_PROFILE
from redactor.prompts import (
    build_auto_deid_prompt,
    extract_input_text,
    parse_entity_json,
)


def test_prompt_contains_all_entity_types_and_input():
    prompt = build_auto_deid_prompt("hello world", CLINICAL_PROFILE)
    for name in CLINICAL_PROFILE.names():
        assert name in prompt
    assert "hello world" in prompt


def test_extract_input_text_roundtrip():
    text = "Patient John Doe\nseen today."
    prompt = build_auto_deid_prompt(text, CLINICAL_PROFILE)
    assert extract_input_text(prompt) == text


def test_later_pass_mentions_masks():
    prompt = build_auto_deid_prompt("x", CLINICAL_PROFILE, pass_index=1)
    assert "already been detected" in prompt


def test_parse_plain_json():
    assert parse_entity_json('{"PERSON": ["A", "B"], "AGE": []}') == {"PERSON": ["A", "B"]}


def test_parse_with_code_fence_and_prose():
    raw = 'Here you go:\n```json\n{"PERSON": ["A"]}\n```\nDone.'
    assert parse_entity_json(raw) == {"PERSON": ["A"]}


def test_parse_handles_string_value():
    assert parse_entity_json('{"AGE": "53"}') == {"AGE": ["53"]}


def test_parse_bad_json_returns_empty():
    assert parse_entity_json("not json at all") == {}
