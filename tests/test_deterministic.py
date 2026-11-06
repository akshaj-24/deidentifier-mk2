from redactor import RedactOR
from redactor.entities import CLINICAL_PROFILE
from redactor.llm.deterministic import DeterministicDeIDEngine


def test_titled_name_fully_captured_no_leak():
    eng = DeterministicDeIDEngine(CLINICAL_PROFILE)
    found = eng.extract("He was referred by Dr. Sarah Lin of the clinic.")
    assert "Dr. Sarah Lin" in found["PERSON"]
    # No truncated 'Dr. Sarah L' span.
    assert all(s == "Dr. Sarah Lin" for s in found["PERSON"])


def test_middle_initial_name():
    eng = DeterministicDeIDEngine(CLINICAL_PROFILE)
    found = eng.extract("Michael R. Thompson presented for evaluation.")
    assert "Michael R. Thompson" in found["PERSON"]


def test_labelled_mrn_captures_number_only():
    eng = DeterministicDeIDEngine(CLINICAL_PROFILE)
    found = eng.extract("MRN 7731902 on file.")
    assert found["MEDICAL_RECORD_NUMBER"] == ["7731902"]


def test_section_header_not_treated_as_person():
    eng = DeterministicDeIDEngine(CLINICAL_PROFILE)
    found = eng.extract("Social Security Number: 987-65-4321.")
    assert "PERSON" not in found or not any(
        "Social" in s for s in found.get("PERSON", [])
    )
    assert found["SSN_OR_TAXPAYER"] == ["987-65-4321"]


def test_no_original_identifier_survives_redaction():
    pipeline = RedactOR()
    text = ("Dr. Sarah Lin saw John Doe on 03/16/2025. "
            "Phone (217) 555-0183, MRN 7731902.")
    redacted = pipeline.deidentify_text(text).redacted_text
    for leaked in ["Sarah Lin", "John Doe", "03/16/2025", "555-0183", "7731902"]:
        assert leaked not in redacted, f"PHI leaked: {leaked!r}"
