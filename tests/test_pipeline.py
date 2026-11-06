import json
import os

from redactor import RedactOR
from redactor.processor import pseudonymize

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = os.path.join(os.path.dirname(HERE), "examples")


def test_pseudonymize_is_stable_and_salted():
    a = pseudonymize("A12345", "salt1")
    b = pseudonymize("A12345", "salt1")
    c = pseudonymize("A12345", "salt2")
    assert a == b
    assert a != c
    assert a.startswith("HASH(")


def test_record_pipeline_reproduces_a9_modes():
    with open(os.path.join(EXAMPLES, "paper_a9_schema.json")) as fh:
        schema_def = json.load(fh)
    with open(os.path.join(EXAMPLES, "paper_a9_record.json")) as fh:
        record = json.load(fh)

    pipeline = RedactOR()
    pipeline.register_schema(schema_def)
    result = pipeline.deidentify_record(record)

    assert result.field_modes["PatientId"] == "shouldHash"
    assert result.field_modes["MRN"] == "shouldHash"
    assert result.field_modes["AGE"] == "shouldMask"
    assert result.field_modes["note"] == "autoDeID"

    # Structured rule outcomes (deterministic, independent of the LLM).
    assert result.record["AGE"] == "[AGE]"
    assert result.record["PatientId"].startswith("HASH(")
    assert result.record["MRN"].startswith("HASH(")
    # dataType is a meta field with no rule -> passthrough.
    assert result.record["dataType"] == "clinicalRecord"


def test_text_pipeline_redacts_common_phi_offline():
    pipeline = RedactOR()
    text = ("John Doe, a 45-year-old male, was seen on 03/16/2025. "
            "Call (650) 555-1234 or email jd@example.com. SSN 987-65-4321.")
    result = pipeline.deidentify_text(text)

    # The offline deterministic engine should at least catch the structured
    # identifiers and the age.
    assert "[AGE]" in result.redacted_text
    assert "[DATE]" in result.redacted_text
    assert "[TELEPHONE_NUMBER]" in result.redacted_text
    assert "[EMAIL]" in result.redacted_text
    assert "[SSN_OR_TAXPAYER]" in result.redacted_text
    # Original identifiers must be gone.
    assert "555-1234" not in result.redacted_text
    assert "987-65-4321" not in result.redacted_text


def test_schema_identifier_uses_record_datatype():
    with open(os.path.join(EXAMPLES, "paper_a9_schema.json")) as fh:
        schema_def = json.load(fh)
    pipeline = RedactOR()
    pipeline.register_schema(schema_def)
    # No explicit data_type: resolved from record["dataType"].
    result = pipeline.deidentify_record({"dataType": "clinicalRecord", "AGE": "50 years"})
    assert result.record["AGE"] == "[AGE]"
