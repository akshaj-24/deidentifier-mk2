from redactor.entities import CLINICAL_PROFILE
from redactor.replacer import apply_redaction, replace_spans


def test_longest_span_first():
    text = "Dr. Mary Smith examined Smith's chart."
    out = replace_spans(text, [("Smith", "[PERSON]"), ("Dr. Mary Smith", "[PERSON]")])
    assert out == "[PERSON] examined [PERSON]'s chart."


def test_word_boundary_not_inside_word():
    # "76" should not match inside "760".
    out = replace_spans("value 760 and 76 years", [("76", "[AGE]")])
    assert out == "value 760 and [AGE] years"


def test_context_span_preserves_dosage():
    text = "The patient is 76 years old and takes 76 mg of aspirin daily."
    out = replace_spans(text, [("76 years old", "[AGE]")])
    assert out == "The patient is [AGE] and takes 76 mg of aspirin daily."


def test_punctuation_bounded_span():
    out = replace_spans("Call (650) 555-1234 now", [("(650) 555-1234", "[TELEPHONE_NUMBER]")])
    assert out == "Call [TELEPHONE_NUMBER] now"


def test_apply_redaction_uses_placeholders():
    fact = {"PERSON": ["John Doe"], "AGE": ["45-year-old"]}
    out = apply_redaction("John Doe is a 45-year-old man.", fact, CLINICAL_PROFILE)
    assert out == "[PERSON] is a [AGE] man."


def test_apply_redaction_skips_unknown_type():
    fact = {"NOT_A_TYPE": ["xyz"]}
    out = apply_redaction("keep xyz here", fact, CLINICAL_PROFILE)
    assert out == "keep xyz here"
