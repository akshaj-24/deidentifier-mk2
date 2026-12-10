"""PHI/PII entity taxonomy for RedactOR.

RedactOR supports a *dynamic* list of entity types (Section 3.2). The paper
reports two relevant taxonomies:

  * The **33 production entity types** listed verbatim in Appendix C.
  * The **7 i2b2 2014 evaluation categories** used for the experiments
    (Section 4.1): AGE, CONTACT, DATE, ID, LOCATION, NAME (PERSON), PROFESSION.

Because clinical / psychiatry notes need a general ``DATE`` concept (the i2b2
and N-GRID corpora annotate *all* dates, not just birth/death), the default
``clinical`` profile is a superset aligned to the 7 i2b2 categories, with each
fine-grained type mapping to exactly one evaluation category. Types that are
indirect identifiers without an i2b2 category (e.g. RACE, MARITAL_STATUS) have
``eval_category = None`` and are therefore ignored by the (later) i2b2 scorer
while still being redacted.

Each extracted entity is redacted by replacing its text span with a
type-specific placeholder, e.g. ``[PERSON]`` (Section 3.2, "regex-based
replacer").
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional


@dataclass(frozen=True)
class EntityType:
    """A single PHI/PII category.

    Attributes:
        name: Canonical type name (used as the JSON key the LLM must emit).
        description: Short guidance shown to the model in the prompt's
            ``controls`` section (what to include / exclude).
        eval_category: One of the 7 i2b2 categories (AGE, CONTACT, DATE, ID,
            LOCATION, NAME, PROFESSION) or ``None`` if the type has no i2b2
            analogue. Used only for evaluation alignment.
    """

    name: str
    description: str
    eval_category: Optional[str] = None

    @property
    def placeholder(self) -> str:
        """The mask inserted into redacted text, e.g. ``[PERSON]``."""
        return f"[{self.name}]"


class EntityRegistry:
    """An ordered collection of :class:`EntityType` definitions."""

    def __init__(self, types: Iterable[EntityType], name: str = "custom"):
        self.profile_name = name
        self._types: Dict[str, EntityType] = {}
        for t in types:
            self._types[t.name] = t

    # -- lookups -------------------------------------------------------------
    def __iter__(self):
        return iter(self._types.values())

    def __len__(self) -> int:
        return len(self._types)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._types

    def has(self, name: str) -> bool:
        return name in self._types

    def names(self) -> List[str]:
        return list(self._types.keys())

    def get(self, name: str) -> Optional[EntityType]:
        return self._types.get(name)

    def placeholder(self, name: str) -> Optional[str]:
        t = self._types.get(name)
        return t.placeholder if t else None

    def eval_category(self, name: str) -> Optional[str]:
        t = self._types.get(name)
        return t.eval_category if t else None


# ---------------------------------------------------------------------------
# Default "clinical" profile: superset aligned to the 7 i2b2 2014 categories.
# Recommended for clinical / psychiatry de-identification.
# ---------------------------------------------------------------------------
_CLINICAL_TYPES: List[EntityType] = [
    # --- NAME ---
    EntityType("PERSON", "Any person name: patients, family members, "
               "clinicians, staff. Include titles bound to the name "
               "(e.g. 'Dr. Mary Smith'). Extract names in any casing, "
               "including all-lowercase ('john smith') and ALL-CAPS, and "
               "names that are also ordinary words ('Hope', 'Rose', 'Will') "
               "when used as a name. When a name follows a family or "
               "relationship word ('his mother, Jane Doe'), extract the name "
               "here on its own. Exclude pronouns and role words used without "
               "a name (e.g. 'the patient', 'his wife').",
               "NAME"),
    # --- PROFESSION ---
    EntityType("OCCUPATION", "The patient's (or a relative's) profession, "
               "job title, or employer role, e.g. 'software engineer', "
               "'teacher'. Not clinician roles describing care providers.",
               "PROFESSION"),
    # --- LOCATION ---
    EntityType("ADDRESS", "A street / mailing address, possibly including "
               "street, city, state and ZIP, e.g. '123 Main St, Palo Alto, "
               "CA 94301'.", "LOCATION"),
    EntityType("LOCATION", "Geographic locations that are not full street "
               "addresses: city, town, village, state, country, region, named "
               "places. Include single-word place names that look like "
               "ordinary words ('Reading', 'Bath', 'Normal', 'Liberty'), "
               "especially in letterheads, addresses and signature blocks.",
               "LOCATION"),
    EntityType("ORGANIZATION", "A specific organization identified by a "
               "proper name: a hospital, clinic, practice, care home, health "
               "system, company, school or club, e.g. 'Stanford Medical "
               "Center', 'Riverside Care Home', 'TechNova Corp'. Do NOT extract "
               "generic department or service names with no proper name "
               "('Clinical Genetics Laboratory', 'Pulmonary Medicine Clinic', "
               "'the cardiology ward'), or national services and authorities "
               "('NHS', 'NHS 111', 'Medicare', 'Ministry of Health').",
               "LOCATION"),
    # --- AGE ---
    EntityType("AGE", "The age of a person, with its surrounding context, "
               "e.g. '45-year-old', '53 years old', 'aged 76'. Do NOT extract "
               "bare numbers that are vitals, dosages or lab values, durations "
               "('has lived here for 12 years'), or vague age groups with no "
               "number ('adolescent', 'school-age child').", "AGE"),
    # --- DATE ---
    EntityType("DATE", "A calendar date or part of one (day, month and/or "
               "year), in numbers or words, e.g. '03/16/2025', '16 March', "
               "'March 2024', 'early June', '2019', and named holidays such as "
               "'Christmas'. Include a weekday only when it is directly next "
               "to a date ('Monday 12/03/2021'). Do NOT extract durations "
               "('3 days', 'about 9 weeks', '48 hours'), relative times "
               "('today', 'yesterday', 'this morning', 'last week', 'on "
               "Monday'), clock times ('08:15'), or seasons ('last winter').",
               "DATE"),
    EntityType("BIRTH_DATE_TIME", "A date/time explicitly identified as a "
               "birth date.", "DATE"),
    EntityType("DEATH_DATE_TIME", "A date/time explicitly identified as a "
               "date of death.", "DATE"),
    # --- CONTACT ---
    EntityType("TELEPHONE_NUMBER", "Phone or fax numbers in any format, "
               "e.g. '(650) 555-1234'. Do NOT extract public emergency or "
               "helpline short codes ('911', '999', '111', '988').",
               "CONTACT"),
    EntityType("EMAIL", "Email addresses.", "CONTACT"),
    EntityType("URL", "Web URLs / web addresses.", "CONTACT"),
    EntityType("IP_ADDRESS", "IPv4 or IPv6 addresses.", "CONTACT"),
    # --- ID ---
    EntityType("SSN_OR_TAXPAYER", "US Social Security Numbers or taxpayer "
               "identifiers, e.g. '987-65-4321'.", "ID"),
    EntityType("MEDICAL_RECORD_NUMBER", "Medical record numbers (MRN).", "ID"),
    EntityType("HEALTH_PLAN_ID", "Health plan / insurance beneficiary IDs.",
               "ID"),
    EntityType("FIN", "Financial / insurance identifiers, e.g. 'INS-789456123'.",
               "ID"),
    EntityType("GUID", "Generic globally-unique identifiers / account numbers "
               "not covered by another ID type, including bare number strings "
               "that identify a person or record (e.g. a number written after "
               "a clinician's or patient's name).", "ID"),
    EntityType("CERTIFICATE_NUMBER", "License, certificate or professional "
               "registration numbers, including clinician registration "
               "numbers (e.g. GMC, NPI).", "ID"),
    EntityType("DRIVER_ID_US", "US driver's license numbers.", "ID"),
    EntityType("PASSPORT_NUMBER_US", "US passport numbers.", "ID"),
    EntityType("BANK_ACCOUNT_NUMBER", "Bank account numbers.", "ID"),
    EntityType("CREDIT_DEBIT_NUMBER", "Credit or debit card numbers.", "ID"),
    EntityType("VEHICLE_LICENSE_PLATE_US", "US vehicle license plates.", "ID"),
    EntityType("VEHICLE_IDENTIFIER_US", "Vehicle identification numbers (VIN).",
               "ID"),
    EntityType("MAC_ADDRESS", "Hardware / MAC addresses or device identifiers.",
               "ID"),
    # --- Indirect identifiers without an i2b2 category (still redacted) ---
    EntityType("MARITAL_STATUS", "Marital status words tied to the patient, "
               "e.g. 'wife', 'husband', 'married', 'widowed'. The relationship "
               "word only: never include a person's name in this span (put the "
               "name under PERSON).", None),
    EntityType("PARENTHOOD", "Parenthood references, e.g. 'mother of three'. "
               "The relationship words only: never include a person's name in "
               "this span (put the name under PERSON).", None),
    EntityType("RACE", "Race descriptors.", None),
    EntityType("ETHNICITY", "Ethnicity descriptors.", None),
]

CLINICAL_PROFILE = EntityRegistry(_CLINICAL_TYPES, name="clinical")


# ---------------------------------------------------------------------------
# "production" profile: the 33 entity types listed verbatim in Appendix C.
# eval_category mappings to the 7 i2b2 categories are our best-reasoned
# alignment (the paper post-processes production outputs to the 7 categories).
# ---------------------------------------------------------------------------
_PRODUCTION_TYPES: List[EntityType] = [
    EntityType("ADDRESS", "Street / mailing address.", "LOCATION"),
    EntityType("SSN_OR_TAXPAYER", "SSN or taxpayer id.", "ID"),
    EntityType("EMAIL", "Email address.", "CONTACT"),
    EntityType("PASSPORT_NUMBER_US", "US passport number.", "ID"),
    EntityType("TELEPHONE_NUMBER", "Phone / fax number.", "CONTACT"),
    EntityType("DRIVER_ID_US", "US driver's license.", "ID"),
    EntityType("BANK_ACCOUNT_NUMBER", "Bank account number.", "ID"),
    EntityType("BANK_SWIFT", "Bank SWIFT/BIC code.", "ID"),
    EntityType("BANK_ROUTING", "Bank routing number.", "ID"),
    EntityType("CREDIT_DEBIT_NUMBER", "Credit/debit card number.", "ID"),
    EntityType("MEDICAL_RECORD_NUMBER", "Medical record number.", "ID"),
    EntityType("HEALTH_PLAN_ID", "Health plan id.", "ID"),
    EntityType("CERTIFICATE_NUMBER", "Certificate / license number.", "ID"),
    EntityType("FIN", "Financial/insurance identifier.", "ID"),
    EntityType("VEHICLE_LICENSE_PLATE_US", "US license plate.", "ID"),
    EntityType("VEHICLE_IDENTIFIER_US", "Vehicle VIN.", "ID"),
    EntityType("GUID", "Generic unique identifier.", "ID"),
    EntityType("PERSON", "Person name.", "NAME"),
    # Healthcare facilities fold into i2b2 LOCATION (like HOSPITAL/ORGANIZATION).
    EntityType("DIAGNOSTIC_LABS", "Named diagnostic laboratory.", "LOCATION"),
    EntityType("PHARMACY", "Named pharmacy.", "LOCATION"),
    EntityType("ORGANIZATION", "Organization / hospital / company.", "LOCATION"),
    EntityType("AGE", "Age of a person.", "AGE"),
    EntityType("LOCATION", "Geographic location.", "LOCATION"),
    EntityType("PARENTHOOD", "Parenthood reference.", None),
    EntityType("MARITAL_STATUS", "Marital status.", None),
    EntityType("OCCUPATION", "Occupation / profession.", "PROFESSION"),
    EntityType("RACE", "Race.", None),
    EntityType("ETHNICITY", "Ethnicity.", None),
    EntityType("BIRTH_DATE_TIME", "Birth date/time.", "DATE"),
    EntityType("DEATH_DATE_TIME", "Death date/time.", "DATE"),
    EntityType("IP_ADDRESS", "IP address.", "CONTACT"),
    EntityType("URL", "Web URL.", "CONTACT"),
    EntityType("MAC_ADDRESS", "MAC / device address.", "ID"),
]

PRODUCTION_PROFILE = EntityRegistry(_PRODUCTION_TYPES, name="production")


# The 7 i2b2 2014 evaluation categories (Section 4.1).
I2B2_CATEGORIES = ["NAME", "PROFESSION", "LOCATION", "AGE", "DATE", "CONTACT", "ID"]


def get_profile(name: str) -> EntityRegistry:
    """Return a built-in entity registry by name (``clinical`` or ``production``)."""
    profiles = {
        "clinical": CLINICAL_PROFILE,
        "production": PRODUCTION_PROFILE,
    }
    try:
        return profiles[name]
    except KeyError:
        raise ValueError(
            f"Unknown entity profile {name!r}. Available: {sorted(profiles)}"
        )
