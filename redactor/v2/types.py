"""Identifier types for v2 person-centric De-ID.

v2 uses a deliberately small, coarse set of types so a ~30B model can tell
them apart reliably. Fine-grained ID kinds (SSN vs MRN vs passport) all fold
into ``ID``; phone / email / URL into ``CONTACT``.

Each type is either:

* a **name** of a person (``NAME``),
* a **person attribute**: a detail that describes one person (their age,
  job, marital status...). These are what build a person's profile.
* a **context** identifier: places, organizations, dates, contact details and
  IDs. These can still belong to a person (their phone number, the town they
  live in) or be unattached (the clinic visited).

All types are redacted. The distinction only affects how the model is
prompted and how the profile is grouped.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class IdentifierType:
    name: str
    description: str
    group: str  # "name" | "attribute" | "context"
    i2b2: Optional[str]  # i2b2 2014 evaluation category, if any


IDENTIFIER_TYPES: List[IdentifierType] = [
    IdentifierType("NAME", "A person's name, nickname, initials or surname, with any "
                   "title bound to it (e.g. 'Dr. Mary Smith', 'Mr. Tanaka', 'Jen').",
                   "name", "NAME"),
    IdentifierType("AGE", "A person's age, now or at a past event, with its context, "
                   "e.g. '45-year-old', 'in my sixties', 'when I was 25', "
                   "'at ages 25 and 28', 'she's 12'. Not dosages, vitals, lab values "
                   "or durations ('for 5 years').",
                   "attribute", "AGE"),
    IdentifierType("BIRTH_DATE", "A date of birth, or part of one.", "attribute", "DATE"),
    IdentifierType("DEATH_DATE", "A date of death, or when someone died.", "attribute", "DATE"),
    IdentifierType("OCCUPATION", "A job, profession, job title or field of work, "
                   "e.g. 'retired teacher', 'works in construction'.",
                   "attribute", "PROFESSION"),
    IdentifierType("MARITAL_STATUS", "Marital or relationship status, e.g. 'married', "
                   "'divorced', 'widowed', 'my husband'.", "attribute", None),
    IdentifierType("PARENTHOOD", "Having children or how many, e.g. 'two kids', "
                   "'mother of three', 'no children'.", "attribute", None),
    IdentifierType("RACE_ETHNICITY", "Race, ethnicity, nationality or ancestry, "
                   "e.g. 'Chinese', 'Indigenous', 'Punjabi'.", "attribute", None),
    IdentifierType("DATE", "Any other calendar date or date part, e.g. 'June 01', "
                   "'March 2024', '2019'.", "context", "DATE"),
    IdentifierType("LOCATION", "A city, region, country, neighbourhood or named place "
                   "(not a full street address).", "context", "LOCATION"),
    IdentifierType("ADDRESS", "A street or mailing address, possibly with city / "
                   "postal code.", "context", "LOCATION"),
    IdentifierType("ORGANIZATION", "A named organization: hospital, clinic, company, "
                   "school, employer, church, team.", "context", "LOCATION"),
    IdentifierType("CONTACT", "A phone or fax number, email address, URL, social "
                   "media handle or IP address.", "context", "CONTACT"),
    IdentifierType("ID", "Any identifying number or code: health card, medical "
                   "record, SSN/SIN, licence, passport, account, plate, etc.",
                   "context", "ID"),
]

TYPES_BY_NAME: Dict[str, IdentifierType] = {t.name: t for t in IDENTIFIER_TYPES}
TYPE_NAMES: List[str] = [t.name for t in IDENTIFIER_TYPES]
ATTRIBUTE_TYPES: List[str] = [t.name for t in IDENTIFIER_TYPES if t.group == "attribute"]

# Roles a person can have in the document.
ROLES = ["subject", "clinician", "family", "other"]


def normalize_type(raw: str) -> Optional[str]:
    """Map a model-produced type label onto a v2 type name (or ``None``)."""
    key = (raw or "").strip().upper().replace(" ", "_").replace("-", "_")
    if key in TYPES_BY_NAME:
        return key
    return _ALIASES.get(key)


_ALIASES = {
    "PERSON": "NAME",
    "PERSON_NAME": "NAME",
    "BIRTH_DATE_TIME": "BIRTH_DATE",
    "DOB": "BIRTH_DATE",
    "DATE_OF_BIRTH": "BIRTH_DATE",
    "DEATH_DATE_TIME": "DEATH_DATE",
    "PROFESSION": "OCCUPATION",
    "JOB": "OCCUPATION",
    "RACE": "RACE_ETHNICITY",
    "ETHNICITY": "RACE_ETHNICITY",
    "NATIONALITY": "RACE_ETHNICITY",
    "CITY": "LOCATION",
    "PLACE": "LOCATION",
    "ORG": "ORGANIZATION",
    "HOSPITAL": "ORGANIZATION",
    "PHONE": "CONTACT",
    "TELEPHONE_NUMBER": "CONTACT",
    "EMAIL": "CONTACT",
    "URL": "CONTACT",
    "IP_ADDRESS": "CONTACT",
}
